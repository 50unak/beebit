//! What the app window was last told to use: model, context, processor or card, power. Kept as `key=value`
//! lines in `<beebit_home>/app.txt`. Only `beebit app` reads and writes it; a server does what its flags say.

use crate::engine::AUTO_CONTEXT;
use crate::gpu::GpuLayersMode;
use crate::server::ServerState;
use crate::threadpool::ThermalProfile;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

/// From now on [`keep`] writes. Called by the app only.
pub fn turn_on() {
    ON.store(true, Ordering::Relaxed);
}

pub fn file() -> PathBuf {
    crate::pull::beebit_home().join("app.txt")
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Remembered {
    pub model: Option<PathBuf>,
    /// `None`: found by the engine.
    pub ctx: Option<usize>,
    /// `None`: found by the engine.
    pub gpu: Option<GpuLayersMode>,
    pub power: Option<ThermalProfile>,
    /// Starts in a row that ended while the model was loading.
    pub unfinished: u32,
}

impl Remembered {
    /// A missing file or a line that says nothing is as if nothing was remembered.
    pub fn read(file: &Path) -> Self {
        let mut r = Self::default();
        for (k, v) in std::fs::read_to_string(file).unwrap_or_default().lines().filter_map(|l| l.split_once('=')) {
            match k {
                "model" if !v.is_empty() => r.model = Some(PathBuf::from(v)),
                "ctx" => r.ctx = v.parse().ok().filter(|&n| n >= 256),
                "gpu" => {
                    r.gpu = match v {
                        "cpu" => Some(GpuLayersMode::CpuOnly),
                        "all" => Some(GpuLayersMode::All),
                        _ => None,
                    }
                }
                "power" => r.power = ThermalProfile::parse(v),
                "unfinished" => r.unfinished = v.parse().unwrap_or(0),
                _ => {}
            }
        }
        r
    }

    pub fn write(&self, file: &Path) -> std::io::Result<()> {
        let mut s = String::new();
        if let Some(m) = self.model.as_ref().and_then(|m| m.to_str()).filter(|m| !m.contains(['\n', '\r'])) {
            s += &format!("model={m}\n");
        }
        if let Some(n) = self.ctx {
            s += &format!("ctx={n}\n");
        }
        match self.gpu {
            Some(GpuLayersMode::CpuOnly) => s += "gpu=cpu\n",
            Some(GpuLayersMode::All) => s += "gpu=all\n",
            _ => {}
        }
        if let Some(p) = self.power {
            s += &format!("power={}\n", p.as_str());
        }
        if self.unfinished > 0 {
            s += &format!("unfinished={}\n", self.unfinished);
        }
        if let Some(dir) = file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = file.with_extension("tmp");
        std::fs::write(&tmp, s)?;
        std::fs::rename(&tmp, file)
    }
}

/// Keeps what the page has just chosen.
pub fn keep(st: &ServerState) {
    if !ON.load(Ordering::Relaxed) {
        return;
    }
    crate::server::START_NOTE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let Some(d) = st.dynamic_models.as_ref() else { return };
    let now = Remembered {
        model: Some(std::path::absolute(&d.active_path).unwrap_or_else(|_| d.active_path.clone())),
        ctx: Some(d.ctx_len).filter(|&n| n != AUTO_CONTEXT),
        gpu: Some(d.gpu_mode).filter(|m| matches!(m, GpuLayersMode::CpuOnly | GpuLayersMode::All)),
        power: Some(st.pool.thermal_profile()),
        unfinished: 0,
    };
    if let Err(e) = now.write(&file()) {
        eprintln!("[BeeBit App] The choice is not remembered ({}): {e}", file().display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_come_back_and_damage_is_ignored() {
        let dir = std::env::temp_dir().join(format!("beebit remembered ə {}", std::process::id()));
        let f = dir.join("app.txt");
        assert_eq!(Remembered::read(&f), Remembered::default());
        let all = Remembered {
            model: Some(PathBuf::from("D:\\models\\a = b ə.gguf")),
            ctx: Some(8192),
            gpu: Some(GpuLayersMode::CpuOnly),
            power: Some(ThermalProfile::Cool),
            unfinished: 2,
        };
        all.write(&f).unwrap();
        assert_eq!(Remembered::read(&f), all);
        Remembered::default().write(&f).unwrap();
        assert_eq!(Remembered::read(&f), Remembered::default());
        std::fs::write(&f, "model=\nctx=many\ngpu=\npower=x\nunfinished=-1\nother\n").unwrap();
        assert_eq!(Remembered::read(&f), Remembered::default());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
