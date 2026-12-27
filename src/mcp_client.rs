//! Tools for the page: starts the MCP servers of `<beebit_home>/mcp.json` and calls their tools.
//!
//! The file has the form other programs use: `{"mcpServers": {"name": {"command": "...", "args": [...], "env": {...}}}}`.
//! Only the user edits it. The page can start what is written there and asks before every call, nothing else.

use crate::mcp::{parse_json, JsonValue};
use crate::server::json_escape;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const PROTOCOL: &str = "2025-06-18";
/// The first start may download the server (`npx`, `uvx`).
const START_TIME: Duration = Duration::from_secs(90);
const CALL_TIME: Duration = Duration::from_secs(120);
/// Longest line taken from a server, and longest answer handed on.
const MAX_LINE: u64 = 16 << 20;
const MAX_ANSWER: usize = 200_000;

pub fn config_file() -> PathBuf {
    crate::pull::beebit_home().join("mcp.json")
}

/// How to start one server.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

/// The servers of the file, each with the reason when it cannot be started.
pub fn read_config(text: &str) -> Result<Vec<Result<Entry, (String, String)>>, String> {
    let root = parse_json(text.trim_start_matches('\u{feff}'))?;
    let Some(JsonValue::Object(servers)) = root.get("mcpServers") else {
        return Err("no \"mcpServers\" in it".into());
    };
    let text_of = |v: &JsonValue| match v {
        JsonValue::Str(s) => Some(s.clone()),
        JsonValue::Number(_, raw) => Some(raw.clone()),
        JsonValue::Bool(b) => Some(b.to_string()),
        _ => None,
    };
    let entry = |name: &String, v: &JsonValue| {
        let no = |why: &str| Err((name.clone(), why.to_string()));
        let Some(command) = v.get("command").and_then(JsonValue::as_str).filter(|c| !c.trim().is_empty()) else {
            return no(if v.get("url").is_some() { "servers with a \"url\" are not supported yet, only \"command\"" } else { "no \"command\"" });
        };
        let args = match v.get("args") {
            None => Vec::new(),
            Some(JsonValue::Array(a)) => a.iter().filter_map(text_of).collect(),
            Some(_) => return no("\"args\" must be a list"),
        };
        let env = match v.get("env") {
            Some(JsonValue::Object(e)) => e.iter().filter_map(|(k, v)| Some((k.clone(), text_of(v)?))).collect(),
            _ => Vec::new(),
        };
        Ok(Entry { name: name.clone(), command: command.to_string(), args, env })
    };
    let off = |v: &JsonValue| v.get("disabled").and_then(JsonValue::as_bool) == Some(true);
    Ok(servers.iter().filter(|(_, v)| !off(v)).map(|(n, v)| entry(n, v)).collect())
}

/// Windows starts only `.exe` by a bare name, but `npx` and others are `.cmd` files.
fn find_program(command: &str) -> PathBuf {
    let plain = PathBuf::from(command);
    if !cfg!(windows) || plain.extension().is_some() {
        return plain;
    }
    let dirs: Vec<PathBuf> = if plain.components().count() > 1 {
        vec![PathBuf::new()]
    } else {
        std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default()
    };
    let with = |d: &Path, ext: &str| d.join(format!("{command}.{ext}"));
    dirs.iter().flat_map(|d| ["exe", "cmd", "bat"].map(|e| with(d, e))).find(|p| p.is_file()).unwrap_or(plain)
}

/// One tool; `schema` is the JSON schema of its arguments.
#[derive(Debug, Clone)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub schema: String,
}

/// A running server. Dropping it closes its input, which tells it to end.
pub struct Client {
    entry: Entry,
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
    /// The end of what it wrote to its error output.
    errors: Arc<Mutex<String>>,
    next_id: u64,
    pub tools: Vec<Tool>,
}

impl Client {
    pub fn start(entry: &Entry) -> Result<Client, String> {
        let mut cmd = Command::new(find_program(&entry.command));
        cmd.args(&entry.args).envs(entry.env.iter().map(|(k, v)| (k, v)));
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // no console window
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start '{}': {e}", entry.command))?;
        let (out, err) = (child.stdout.take().expect("piped"), child.stderr.take().expect("piped"));
        let (send, lines) = channel();
        std::thread::spawn(move || {
            let mut out = BufReader::new(out);
            loop {
                let mut line = Vec::new();
                match out.by_ref().take(MAX_LINE).read_until(b'\n', &mut line) {
                    Ok(n) if n > 0 => {}
                    _ => break,
                }
                if send.send(String::from_utf8_lossy(&line).trim().to_string()).is_err() {
                    break;
                }
            }
        });
        let errors = Arc::new(Mutex::new(String::new()));
        let last = errors.clone();
        std::thread::spawn(move || {
            let (mut err, mut buf) = (err, [0u8; 4096]);
            while let Ok(n @ 1..) = err.read(&mut buf) {
                let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
                last.push_str(&String::from_utf8_lossy(&buf[..n]));
                if last.len() > 4000 {
                    let cut = (last.len() - 2000..last.len()).find(|&i| last.is_char_boundary(i)).unwrap_or(0);
                    last.drain(..cut);
                }
            }
        });
        let stdin = child.stdin.take();
        let mut c = Client { entry: entry.clone(), child, stdin, lines, errors, next_id: 1, tools: Vec::new() };
        let hello = format!(
            "{{\"protocolVersion\":\"{PROTOCOL}\",\"capabilities\":{{}},\"clientInfo\":{{\"name\":\"beebit\",\"version\":\"{}\"}}}}",
            env!("CARGO_PKG_VERSION")
        );
        c.request("initialize", &hello, START_TIME)?;
        c.send("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}")?;
        c.read_tools()?;
        Ok(c)
    }

    fn read_tools(&mut self) -> Result<(), String> {
        let mut params = "{}".to_string();
        // A server may give its list in pages.
        for _ in 0..50 {
            let page = self.request("tools/list", &params, START_TIME)?;
            if let Some(JsonValue::Array(tools)) = page.get("tools") {
                for t in tools {
                    let Some(name) = t.get("name").and_then(JsonValue::as_str) else { continue };
                    let description = t.get("description").and_then(JsonValue::as_str).unwrap_or("").to_string();
                    let schema = t.get("inputSchema").map_or_else(|| "{\"type\":\"object\"}".to_string(), to_text);
                    self.tools.push(Tool { name: name.to_string(), description, schema });
                }
            }
            match page.get("nextCursor").and_then(JsonValue::as_str) {
                Some(c) => params = format!("{{\"cursor\":\"{}\"}}", json_escape(c)),
                None => break,
            }
        }
        Ok(())
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        let sent = self.stdin.as_mut().is_some_and(|i| i.write_all(line.as_bytes()).and_then(|_| i.write_all(b"\n")).and_then(|_| i.flush()).is_ok());
        if sent { Ok(()) } else { Err(self.why_ended()) }
    }

    fn why_ended(&mut self) -> String {
        std::thread::sleep(Duration::from_millis(100)); // the last words may still be on the way
        let said = self.errors.lock().unwrap_or_else(|e| e.into_inner()).trim().to_string();
        let tail: Vec<&str> = said.lines().rev().take(4).collect();
        let said: Vec<&str> = tail.into_iter().rev().collect();
        if said.is_empty() { "the server ended".into() } else { format!("the server ended: {}", said.join(" | ")) }
    }

    fn request(&mut self, method: &str, params: &str, time: Duration) -> Result<JsonValue, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&format!("{{\"jsonrpc\":\"2.0\",\"id\":{id},\"method\":\"{method}\",\"params\":{params}}}"))?;
        let end = Instant::now() + time;
        loop {
            let line = match self.lines.recv_timeout(end.saturating_duration_since(Instant::now())) {
                Ok(l) => l,
                Err(RecvTimeoutError::Timeout) => {
                    let _ = self.send(&format!("{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{{\"requestId\":{id}}}}}"));
                    return Err(format!("no answer after {} seconds", time.as_secs()));
                }
                Err(RecvTimeoutError::Disconnected) => return Err(self.why_ended()),
            };
            // Some servers also print plain text: not for us.
            let Ok(msg) = parse_json(&line) else { continue };
            if msg.get("method").is_some() {
                // A question of the server. We offer nothing, so only `ping` has an answer.
                if let Some(their) = msg.get("id").and_then(JsonValue::to_raw_id) {
                    let ping = msg.get("method").and_then(JsonValue::as_str) == Some("ping");
                    let what = if ping { "\"result\":{}" } else { "\"error\":{\"code\":-32601,\"message\":\"Method not found\"}" };
                    self.send(&format!("{{\"jsonrpc\":\"2.0\",\"id\":{their},{what}}}"))?;
                }
                continue;
            }
            if msg.get("id").and_then(JsonValue::as_u64) != Some(id) {
                continue; // the late answer to a request that was given up
            }
            if let Some(e) = msg.get("error") {
                return Err(e.get("message").and_then(JsonValue::as_str).unwrap_or("the server gave an error").to_string());
            }
            return Ok(msg.get("result").cloned().unwrap_or(JsonValue::Null));
        }
    }

    /// Runs a tool with `args` (a JSON object). The answer as text, and whether the tool says it failed.
    pub fn call(&mut self, tool: &str, args: &str) -> Result<(String, bool), String> {
        let res = self.request("tools/call", &format!("{{\"name\":\"{}\",\"arguments\":{args}}}", json_escape(tool)), CALL_TIME)?;
        let mut parts = Vec::new();
        if let Some(JsonValue::Array(items)) = res.get("content") {
            for c in items {
                let kind = c.get("type").and_then(JsonValue::as_str).unwrap_or("");
                let inner = c.get("resource").and_then(|r| r.get("text"));
                match c.get("text").or(inner).and_then(JsonValue::as_str) {
                    Some(t) => parts.push(t.to_string()),
                    None => parts.push(format!("[{kind}: not text, left out]")),
                }
            }
        }
        if parts.is_empty() {
            parts.extend(res.get("structuredContent").map(to_text));
        }
        let mut text = parts.join("\n");
        if text.len() > MAX_ANSWER {
            let cut = (0..=MAX_ANSWER).rev().find(|&i| text.is_char_boundary(i)).unwrap_or(0);
            text.truncate(cut);
            text.push_str("\n[the rest was cut]");
        }
        Ok((text, res.get("isError").and_then(JsonValue::as_bool) == Some(true)))
    }

    fn running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        drop(self.stdin.take());
        let end = Instant::now() + Duration::from_secs(2);
        while self.running() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub fn to_text(v: &JsonValue) -> String {
    match v {
        JsonValue::Null => "null".into(),
        JsonValue::Bool(b) => b.to_string(),
        JsonValue::Number(_, raw) => raw.clone(),
        JsonValue::Str(s) => format!("\"{}\"", json_escape(s)),
        JsonValue::Array(a) => format!("[{}]", a.iter().map(to_text).collect::<Vec<_>>().join(",")),
        JsonValue::Object(o) => {
            format!("{{{}}}", o.iter().map(|(k, v)| format!("\"{}\":{}", json_escape(k), to_text(v))).collect::<Vec<_>>().join(","))
        }
    }
}

type Slot = Arc<Mutex<Option<Client>>>;
static RUNNING: Mutex<BTreeMap<String, Slot>> = Mutex::new(BTreeMap::new());

fn open<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the servers of the file that do not run yet, ends those that are no longer in it, and lists all tools:
/// `{"file":..,"servers":[{"name":..,"error":..}|{"name":..,"tools":[{"name","description","inputSchema"}]}]}`.
pub fn start_all(file: &Path) -> String {
    let path = json_escape(&file.display().to_string());
    let entries = match std::fs::read_to_string(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return format!("{{\"file\":\"{path}\",\"missing\":true,\"servers\":[]}}"),
        Err(e) => Err(e.to_string()),
        Ok(text) => read_config(&text),
    };
    let entries = match entries {
        Ok(e) => e,
        Err(why) => return format!("{{\"file\":\"{path}\",\"error\":\"{}\",\"servers\":[]}}", json_escape(&why)),
    };
    let slots: Vec<Option<Slot>> = {
        let mut all = open(&RUNNING);
        all.retain(|n, _| entries.iter().flatten().any(|e| e.name == *n));
        entries.iter().map(|e| e.as_ref().ok().map(|e| all.entry(e.name.clone()).or_default().clone())).collect()
    };
    let one = |entry: &Result<Entry, (String, String)>, slot: Option<Slot>| {
        let (name, res) = match (entry, slot) {
            (Ok(e), Some(slot)) => {
                let mut c = open(&slot);
                if !c.as_mut().is_some_and(|c| c.entry == *e && c.running()) {
                    *c = None; // ends the old one first
                }
                let started = if c.is_some() { Ok(()) } else { Client::start(e).map(|new| *c = Some(new)) };
                (&e.name, started.map(|_| c.as_ref().map(|c| c.tools.clone()).unwrap_or_default()))
            }
            (Err((name, why)), _) => (name, Err(why.clone())),
            (Ok(e), None) => (&e.name, Err("not started".into())),
        };
        let name = json_escape(name);
        match res {
            Err(why) => format!("{{\"name\":\"{name}\",\"error\":\"{}\"}}", json_escape(&why)),
            Ok(tools) => {
                let item = |t: &Tool| format!("{{\"name\":\"{}\",\"description\":\"{}\",\"inputSchema\":{}}}", json_escape(&t.name), json_escape(&t.description), t.schema);
                format!("{{\"name\":\"{name}\",\"tools\":[{}]}}", tools.iter().map(item).collect::<Vec<_>>().join(","))
            }
        }
    };
    let list: Vec<String> = std::thread::scope(|s| {
        let jobs: Vec<_> = entries.iter().zip(slots).map(|(e, slot)| s.spawn(move || one(e, slot))).collect();
        jobs.into_iter().map(|j| j.join().unwrap_or_else(|_| "{\"name\":\"?\",\"error\":\"internal error\"}".into())).collect()
    });
    format!("{{\"file\":\"{path}\",\"servers\":[{}]}}", list.join(","))
}

pub fn stop_all() {
    let all = std::mem::take(&mut *open(&RUNNING));
    drop(all);
}

/// Calls a tool of a started server.
pub fn call(server: &str, tool: &str, args: &str) -> Result<(String, bool), String> {
    let slot = open(&RUNNING).get(server).cloned().ok_or("this server is not started")?;
    let mut c = open(&slot);
    let client = c.as_mut().ok_or("this server is not started")?;
    if !client.tools.iter().any(|t| t.name == tool) {
        return Err(format!("'{server}' has no tool '{tool}'"));
    }
    client.call(tool, args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_answers_are_read_fast() {
        let text = "ə line\\n".repeat(400_000);
        let start = Instant::now();
        let v = parse_json(&format!("{{\"text\":\"{text}\"}}")).unwrap();
        assert_eq!(v.get("text").and_then(JsonValue::as_str), Some("ə line\n".repeat(400_000).as_str()));
        assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
    }

    #[test]
    fn config_of_other_programs() {
        let text = "\u{feff}{\"mcpServers\": {\"files\": {\"command\": \"npx\", \"args\": [\"-y\", \"x\", 7], \"env\": {\"A\": \"b\", \"N\": 1}},
            \"web\": {\"url\": \"http://x\"}, \"off\": {\"command\": \"y\", \"disabled\": true}, \"bad\": {\"command\": \"z\", \"args\": \"a\"}, \"none\": {}}}";
        let got = read_config(text).unwrap();
        let files = Entry { name: "files".into(), command: "npx".into(), args: vec!["-y".into(), "x".into(), "7".into()], env: vec![("A".into(), "b".into()), ("N".into(), "1".into())] };
        assert_eq!(got[0], Ok(files));
        assert!(got[1].as_ref().is_err_and(|(n, why)| n == "web" && why.contains("url")));
        assert!(got.len() == 4 && got[2].is_err() && got[3].is_err());
        assert!(read_config("{}").is_err() && read_config("{\"mcpServers\": ").is_err());
    }
}
