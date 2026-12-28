//! Tools in a chat: what the model is told about them, and the calls in its reply. Every family was trained with its own
//! form, and models also write one they were not asked for, so all known forms are read.

use crate::mcp::{parse_json, JsonValue};
use crate::mcp_client::to_text;
use crate::server::{json_escape, spaced_json};
use crate::tokenizer::ChatTemplateFamily;

/// How a call begins: Hermes and Qwen, Muse Glimmer, Gemma 4, Qwen3-Coder without the outer mark.
const MARKS: [&str; 4] = ["<tool_call>", "<atem:function_calls>", "<|tool_call>", "<function="];

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    /// Arguments as a JSON object text.
    pub args: String,
}

/// A reply with calls as the chat repeats it to the model.
pub fn written(content: &str, calls: &[ToolCall]) -> String {
    if calls.is_empty() {
        return content.to_string();
    }
    let mut parts = vec![content.trim_end().to_string()];
    parts.retain(|c| !c.is_empty());
    for c in calls {
        // The same text however the client writes its JSON.
        let args = parse_json(&c.args).map_or_else(|_| c.args.clone(), |a| to_text(&a));
        parts.push(format!("<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>", json_escape(&c.name), spaced_json(&args)));
    }
    parts.join("\n")
}

/// The system text that offers `tools` (JSON, one for each).
pub fn instructions(family: ChatTemplateFamily, tools: &[String]) -> String {
    let list = |inner: bool| {
        tools.iter().fold(String::new(), |mut s, t| {
            let f = parse_json(t).ok().filter(|_| inner);
            s.push('\n');
            s.push_str(&f.as_ref().and_then(|t| t.get("function")).map_or_else(|| t.clone(), to_text));
            s
        })
    };
    if family == ChatTemplateFamily::Qwen4 {
        return format!(
            "{}You are provided with function signatures within <tools></tools> XML tags:\n<tools>{}\n</tools>\n\n\
             If you choose to call a function, use exactly this format:\n<tool_call>\n<function={{function-name}}>\n\
             <parameter={{parameter-name}}>\n{{parameter-value}}\n</parameter>\n</function>\n</tool_call>",
            crate::tokenizer::QWEN4_TOOLS,
            list(false)
        );
    }
    if family == ChatTemplateFamily::Muse {
        // From its own template.
        return format!(
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
             You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
             <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
             String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
             Here are the functions available in JSONSchema format:\n\
             // Tool metadata\n{{\"name\": \"\", \"description\": \"\"}}\n// Function schemas{}\n\n\
             Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n\
             (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n\
             to=example_tool_name_1.example_function_name_1\n\n\
             <atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n\
             to=example_tool_name_2.example_function_name_2\n\n\
             <atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n\
             Tool Use Constraints:\n\
             You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
            list(true)
        );
    }
    let mut s = format!(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>{}\n</tools>\n\n\
         For each function call, return a json object with function name and \
         arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n\
         {{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>",
        list(false)
    );
    if matches!(family, ChatTemplateFamily::Llama3 | ChatTemplateFamily::Gemma | ChatTemplateFamily::Phi3 | ChatTemplateFamily::Phi4 | ChatTemplateFamily::Phi4Sep) {
        // These call again after the result, or when nothing is to be called.
        s.push_str("\n\nThe result comes back to you: use it to answer the user. Answer everything that needs no function in plain words.");
    }
    s
}

/// The reply without its calls, and the calls. A reply that is only bare `{"name": ..., "parameters": ...}` objects naming
/// offered tools (Llama 3, Gemma 3) counts too. The arguments get the types that `tools` asks for.
pub fn extract(text: &str, tools: &[String]) -> (String, Vec<ToolCall>) {
    // A call that the model only thinks about is not one.
    if let Some(end) = text.find("</think>").map(|e| e + "</think>".len()) {
        let (rest, calls) = extract(&text[end..], tools);
        return ([&text[..end], &rest].concat(), calls);
    }
    let offered: Vec<JsonValue> = tools.iter().filter_map(|t| parse_json(t).ok()).collect();
    let offered: Vec<&JsonValue> = offered.iter().map(|t| t.get("function").unwrap_or(t)).collect();
    let (mut rest, mut calls, mut s) = (String::new(), Vec::new(), text);
    while let Some((at, mark)) = first_mark(s) {
        rest.push_str(&s[..at]);
        let after = &s[at + mark.len()..];
        let got = match mark {
            "<tool_call>" => json_call(after).or_else(|| after.trim_start().strip_prefix("<function=").and_then(tagged_call)),
            "<atem:function_calls>" => atem_call(after),
            "<|tool_call>" => gemma_call(after),
            _ => Some(after).filter(|a| a.contains("</function>")).and_then(tagged_call),
        };
        match got {
            Some((call, next)) => {
                calls.push(call);
                s = next;
                for end in ["</tool_call>", "</atem:function_calls>", "<tool_call|>"] {
                    s = s.trim_start().strip_prefix(end).unwrap_or(s);
                }
            }
            // Not a call: it stays in the text.
            None => {
                rest.push_str(mark);
                s = after;
            }
        }
    }
    rest.push_str(s);
    if calls.is_empty() {
        let mut s = text.trim();
        s = s.strip_prefix("<|python_tag|>").unwrap_or(s);
        let known = |name: &str| offered.iter().any(|t| t.get("name").and_then(JsonValue::as_str) == Some(name));
        while let Some((call, next)) = json_call(s).filter(|c| known(&c.0 .0)) {
            calls.push(call);
            s = next.trim_start_matches(|c: char| c.is_whitespace() || c == ';' || c == ',');
        }
        if s.is_empty() {
            rest = if calls.is_empty() { rest } else { String::new() };
        } else {
            calls.clear();
        }
    }
    let typed = calls.into_iter().map(|(name, args)| {
        let schema = offered.iter().find(|t| t.get("name").and_then(JsonValue::as_str) == Some(&name)).and_then(|t| t.get("parameters"));
        ToolCall { args: to_text(&with_types(args, schema)), name }
    });
    (rest.trim().to_string(), typed.collect())
}

type Call = (String, JsonValue);

fn first_mark(s: &str) -> Option<(usize, &'static str)> {
    MARKS.iter().filter_map(|&m| s.find(m).map(|at| (at, m))).min()
}

/// Models write numbers as text, and the tagged forms have only text.
fn with_types(args: JsonValue, schema: Option<&JsonValue>) -> JsonValue {
    let JsonValue::Object(args) = args else { return JsonValue::Object(Vec::new()) };
    let typed = args.into_iter().map(|(k, v)| {
        let kind = schema.and_then(|s| s.get("properties")?.get(&k)?.get("type")?.as_str());
        let new = v.as_str().and_then(|t| parse_json(t.trim()).ok()).filter(|n| {
            matches!(
                (kind, n),
                (Some("number"), JsonValue::Number(..))
                    | (Some("boolean"), JsonValue::Bool(_))
                    | (Some("array"), JsonValue::Array(_))
                    | (Some("object"), JsonValue::Object(_))
            ) || kind == Some("integer") && matches!(n, JsonValue::Number(x, _) if x.fract() == 0.0)
        });
        (k, new.unwrap_or(v))
    });
    JsonValue::Object(typed.collect())
}

/// `{"name": ..., "arguments": {...}}`, also in a code fence, and what comes after it.
fn json_call(s: &str) -> Option<(Call, &str)> {
    let t = s.trim_start();
    let t = t.strip_prefix("```json").or_else(|| t.strip_prefix("```")).unwrap_or(t).trim_start();
    if !t.starts_with('{') {
        return None;
    }
    let end = crate::server::skip_json_value(t.as_bytes(), 0)?;
    let call = parse_json(&t[..end]).ok()?;
    let name = call.get("name")?.as_str()?.to_string();
    let args = match call.get("arguments").or_else(|| call.get("parameters")) {
        Some(JsonValue::Str(text)) => parse_json(text).unwrap_or(JsonValue::Null),
        Some(a) => a.clone(),
        None => JsonValue::Null,
    };
    let next = t[end..].trim_start();
    Some(((name, args), next.strip_prefix("```").unwrap_or(next)))
}

/// Text up to `end`, and what comes after it; all of `s` when the end is missing.
fn until<'a>(s: &'a str, end: &str) -> (&'a str, &'a str) {
    s.split_once(end).unwrap_or((s, ""))
}

/// Qwen3-Coder, after `<function=`: `name>\n<parameter=key>\nvalue\n</parameter>\n</function>`.
fn tagged_call(s: &str) -> Option<(Call, &str)> {
    let (name, body) = s.split_once('>')?;
    let (mut body, next) = until(body, "</function>");
    let mut args = Vec::new();
    while let Some((_, p)) = body.split_once("<parameter=") {
        let (key, value) = p.split_once('>')?;
        let (value, rest) = until(value, "</parameter>");
        let value = value.strip_prefix('\n').unwrap_or(value);
        args.push((key.trim().to_string(), JsonValue::Str(value.strip_suffix('\n').unwrap_or(value).to_string())));
        body = rest;
    }
    Some(((name.trim().to_string(), JsonValue::Object(args)), next))
}

/// Muse Glimmer: `<atem:invoke name="..."><atem:parameter name="key">value</atem:parameter></atem:invoke>`.
fn atem_call(s: &str) -> Option<(Call, &str)> {
    let (name, body) = s.trim_start().strip_prefix("<atem:invoke name=\"")?.split_once("\">")?;
    let (mut body, next) = until(body, "</atem:invoke>");
    let mut args = Vec::new();
    while let Some((_, p)) = body.split_once("<atem:parameter name=\"") {
        let (key, value) = p.split_once("\">")?;
        let (value, rest) = until(value, "</atem:parameter>");
        args.push((key.to_string(), JsonValue::Str(value.to_string())));
        body = rest;
    }
    Some(((name.to_string(), JsonValue::Object(args)), next))
}

/// The same form for an earlier call that Muse Glimmer sees again.
pub fn atem(call: &ToolCall) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", call.name);
    if let Ok(JsonValue::Object(args)) = parse_json(&call.args) {
        for (k, v) in &args {
            s.push_str(&format!("<atem:parameter name=\"{k}\">{}</atem:parameter>\n", v.as_str().map_or_else(|| to_text(v), str::to_string)));
        }
    }
    s + "</atem:invoke>\n</atem:function_calls>"
}

/// The form of Qwen3-Coder and Qwen4 for an earlier call that the model sees again.
pub fn tagged(call: &ToolCall) -> String {
    let mut s = format!("<tool_call>\n<function={}>\n", call.name);
    if let Ok(JsonValue::Object(args)) = parse_json(&call.args) {
        for (k, v) in &args {
            let v = v.as_str().map_or_else(|| spaced_json(&to_text(v)), str::to_string);
            s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
        }
    }
    s + "</function>\n</tool_call>"
}

/// Gemma 4: `call:name{key:<|"|>text<|"|>,n:5}`; it also puts JSON there.
fn gemma_call(s: &str) -> Option<(Call, &str)> {
    let t = s.trim_start();
    let t = t.strip_prefix("call:").unwrap_or(t).trim_start();
    if t.starts_with('{') {
        return json_call(t);
    }
    let at = t.find('{')?;
    let name = t[..at].trim();
    if name.is_empty() || name.contains(['<', '\n']) {
        return None;
    }
    let mut rest = &t[at..];
    let args = gemma_value(&mut rest, 0)?;
    Some(((name.to_string(), args), rest))
}

fn gemma_value(s: &mut &str, depth: usize) -> Option<JsonValue> {
    *s = s.trim_start();
    if depth > 32 {
        return None;
    }
    for quote in ["<|\"|>", "\""] {
        if let Some(t) = s.strip_prefix(quote) {
            if quote == "\"" {
                let end = crate::server::skip_json_value(s.as_bytes(), 0)?;
                let v = parse_json(&s[..end]).ok()?;
                *s = &s[end..];
                return Some(v);
            }
            let (text, next) = t.split_once(quote)?;
            *s = next;
            return Some(JsonValue::Str(text.to_string()));
        }
    }
    let list = s.starts_with('[');
    if list || s.starts_with('{') {
        let end = if list { ']' } else { '}' };
        *s = &s[1..];
        let (mut items, mut fields) = (Vec::new(), Vec::new());
        loop {
            *s = s.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
            if let Some(next) = s.strip_prefix(end) {
                *s = next;
                return Some(if list { JsonValue::Array(items) } else { JsonValue::Object(fields) });
            }
            if list {
                items.push(gemma_value(s, depth + 1)?);
                continue;
            }
            let (key, next) = s.split_once(':')?;
            let key = key.trim().trim_start_matches("<|\"|>").trim_end_matches("<|\"|>").trim_matches('"').to_string();
            *s = next;
            fields.push((key, gemma_value(s, depth + 1)?));
        }
    }
    let end = s.find([',', '}', ']'])?;
    let word = s[..end].trim();
    let v = parse_json(word).unwrap_or_else(|_| JsonValue::Str(word.to_string()));
    *s = &s[end..];
    Some(v)
}

/// The text of a reply that may still turn into a call, and how much of it was sent.
#[derive(Default)]
pub struct BeforeCalls {
    pub text: String,
    pub sent: usize,
}

impl BeforeCalls {
    /// Adds a piece and gives the text that can go out now: nothing after the mark of a call, nothing that may be the start
    /// of one, and nothing of a reply that begins like a bare JSON call (Llama 3).
    pub fn push(&mut self, piece: &str) -> &str {
        self.text.push_str(piece);
        let begin = self.text.trim_start();
        if begin.is_empty() || begin.starts_with(['{', '`']) || begin.starts_with("<|") {
            return "";
        }
        let end = first_mark(&self.text).map_or_else(
            || {
                let open = |m: &&str| (1..m.len()).rev().find(|&n| self.text.ends_with(&m[..n])).unwrap_or(0);
                self.text.len() - MARKS.iter().map(|m| open(&m)).max().unwrap_or(0)
            },
            |m| m.0,
        );
        let from = self.sent.min(end);
        self.sent = self.sent.max(end);
        &self.text[from..end]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Vec<String> {
        vec![r#"{"type":"function","function":{"name":"set","description":"d","parameters":{"type":"object","properties":{"item":{"type":"string"},"n":{"type":"integer"},"tags":{"type":"array"}}}}}"#.into()]
    }

    #[test]
    fn a_call_in_the_thoughts_is_not_one() {
        let call = |n: u32| format!("<tool_call>\n{{\"name\": \"set\", \"arguments\": {{\"n\": {n}}}}}\n</tool_call>");
        let (text, calls) = extract(&format!("<think>\nmaybe {}\n</think>\n\n{}", call(1), call(2)), &tools());
        assert_eq!(calls, [ToolCall { name: "set".into(), args: r#"{"n":2}"#.into() }]);
        assert!(text.starts_with("<think>\nmaybe <tool_call>") && text.trim_end().ends_with("</think>"), "{text}");
        // One that is only thought about.
        assert!(extract(&format!("<think>{}</think>No.", call(1)), &tools()).1.is_empty());
    }

    #[test]
    fn calls_of_every_family() {
        let want = ToolCall { name: "set".into(), args: r#"{"item":"red \"pears\"","n":5}"#.into() };
        let json = r#"{"name": "set", "parameters": {"item": "red \"pears\"", "n": "5"}}"#;
        let coder = "<function=set>\n<parameter=item>\nred \"pears\"\n</parameter>\n<parameter=n>\n5\n</parameter>\n</function>";
        let muse = "<atem:function_calls>\n<atem:invoke name=\"set\">\n<atem:parameter name=\"item\">red \"pears\"</atem:parameter>\n<atem:parameter name=\"n\">5</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let gemma = "<|tool_call>call:set{item:<|\"|>red \"pears\"<|\"|>,n:5}<tool_call|>";
        for (text, n) in [
            (format!("<tool_call>\n{json}\n</tool_call>"), 1),
            (format!("<tool_call>\n{json} \n<tool_call>\n{json}"), 2),
            (format!("<tool_call>\n```json\n{json}\n```\n</tool_call>"), 1),
            (format!("<|python_tag|>{json}; {json}"), 2),
            (format!("{json}\n{json}\n"), 2),
            (format!("```json\n{json}\n```\n```json\n{json}\n```"), 2),
            (format!("<tool_call>\n{coder}\n</tool_call>\n<tool_call>\n{coder}\n</tool_call>"), 2),
            (coder.to_string(), 1),
            (format!("{muse}\n\n{muse}"), 2),
            (format!("{gemma}{gemma}"), 2),
            (format!("<|tool_call>call: {json}\n<|tool_call>call: {json}\n"), 2),
            (r#"<|tool_call>call:set{item: "red \"pears\"", n: 5}"#.to_string(), 1),
        ] {
            assert_eq!(extract(&text, &tools()), (String::new(), vec![want.clone(); n]), "{text}");
        }
        let (text, calls) = extract(&format!("Let me look.\n{gemma}"), &tools());
        assert_eq!((text.as_str(), calls.len()), ("Let me look.", 1));
        let nested = "<|tool_call>call:set{tags:[<|\"|>a, b<|\"|>,2,{x:true}],item:<|\"|><|\"|>}<tool_call|>";
        assert_eq!(extract(nested, &tools()).1[0].args, r#"{"tags":["a, b",2,{"x":true}],"item":""}"#);
    }

    #[test]
    fn calls_are_repeated_in_one_form() {
        let call = |args: &str| ToolCall { name: "set".into(), args: args.into() };
        let one = "<tool_call>\n{\"name\": \"set\", \"arguments\": {\"item\": \"ə\", \"n\": 5}}\n</tool_call>";
        for args in [r#"{"item":"ə","n":5}"#, r#"{ "item" : "\u0259", "n": 5 }"#] {
            assert_eq!(written("Look.\n", &[call(args), call(args)]), format!("Look.\n{one}\n{one}"));
            assert_eq!(written("", &[call(args)]), one);
        }
        assert_eq!(written(" text ", &[]), " text ");
    }

    #[test]
    fn what_is_told_about_the_tools() {
        let qwen = instructions(ChatTemplateFamily::Qwen3, &tools());
        assert!(qwen.starts_with("# Tools\n\nYou may call") && qwen.contains("<tools>\n{\"type\":\"function\"") && qwen.ends_with("</tool_call>"));
        assert!(instructions(ChatTemplateFamily::Llama3, &tools()).starts_with(&qwen));
        let muse = instructions(ChatTemplateFamily::Muse, &tools());
        assert!(muse.contains("// Function schemas\n{\"name\":\"set\",") && !muse.contains("<tool_call>"));
    }

    #[test]
    fn what_is_not_a_call_stays_in_the_text() {
        let json = r#"{"name": "set", "parameters": {}}"#;
        for text in [
            format!("{json} is a call."),
            format!("Use {json}"),
            format!("{json}\n{{\"x\": 1}}"),
            r#"{"name": "Ann", "age": 5}"#.to_string(),
            "Write <tool_call> before it.".to_string(),
            "<|tool_call>call:set{item:".to_string(),
            "<tool_call>\n{\"name\": \"set\", \"argu".to_string(),
        ] {
            assert_eq!(extract(&text, &tools()), (text.clone(), Vec::new()));
        }
        assert_eq!(extract("<tool_call>{\"name\": \"other\"}</tool_call>", &tools()).1, [ToolCall { name: "other".into(), args: "{}".into() }]);
    }

    #[test]
    fn text_before_a_tool_call_goes_out_at_once() {
        let run = |pieces: &[&str]| {
            let mut b = BeforeCalls::default();
            let out: Vec<String> = pieces.iter().map(|p| b.push(p).to_string()).collect();
            (out, b.text[b.sent..].to_string())
        };
        assert_eq!(run(&["Let me ", "look. <to", "ol_call>\n{", "}</tool_call>"]).0, ["Let me ", "look. ", "", ""]);
        assert_eq!(run(&["a <", "b> c"]).0, ["a ", "<b> c"]);
        assert_eq!(run(&["ends <tool"]).1, "<tool");
        assert_eq!(run(&["ə", "<", "ş"]).0, ["ə", "", "<ş"]);
        assert_eq!(run(&["Now <at", "em:function_calls>", "x"]).0, ["Now ", "", ""]);
        assert_eq!(run(&["\n{\"name\"", ": 1}"]).0, ["", ""]);
    }
}
