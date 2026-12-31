//! Configuration, approval modes, and built-in local NPU/Vulkan SLM presets (`docs/design.md` §2).
//!
//! Invariant: `AxonConfig` implements `Default` manually (never `#[derive(Default)]` alongside
//! `#[serde(default)]`).

use std::{
    env, fmt, fs,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::sampling::{ReasoningEffort, SamplingParams};

pub const DEFAULT_ENDPOINT_URL: &str = "http://127.0.0.1:52625/v1";
pub const DEFAULT_MODEL: &str = "dory2-loopdraft:4b";
pub const DEFAULT_AGENT_ID: &str = "AXON";
pub const DEFAULT_MAX_TOOL_STEPS: usize = 12;
pub const DEFAULT_BASH_TIMEOUT_SECS: u64 = 30;

/// Interactive human-in-the-loop approval policy (`CHARTER.md` `D5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Gate `write_file`, `edit_file`, `bash`, and guarded `cerebro_act`.
    Ask,
    /// Auto-allow workspace file edits and pure read-only single-command `bash`; gate mutating `bash` and guarded `cerebro_act`.
    #[default]
    AutoSafe,
    /// Auto-allow workspace tools (still honors server-side `cerebro_act` `confirm_id` challenges).
    Yolo,
}

impl ApprovalMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::AutoSafe => "auto_safe",
            Self::Yolo => "yolo",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::AutoSafe => Self::Ask,
            Self::Ask => Self::Yolo,
            Self::Yolo => Self::AutoSafe,
        }
    }
}

impl fmt::Display for ApprovalMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ApprovalMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ask" | "strict" => Ok(Self::Ask),
            "auto_safe" | "autosafe" | "safe" | "auto" => Ok(Self::AutoSafe),
            "yolo" | "trust" | "all" => Ok(Self::Yolo),
            other => Err(format!(
                "unknown approval_mode '{other}' (expected ask|auto_safe|yolo)"
            )),
        }
    }
}

/// Named local SLM preset (`FastFlowLM` `:52625` & `ApexRouter-RS` `:8888`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelPreset {
    pub alias: &'static str,
    pub model: &'static str,
    pub endpoint_url: &'static str,
    pub label: &'static str,
}

pub const BUILTIN_PRESETS: &[ModelPreset] = &[
    ModelPreset {
        alias: "dory-npu",
        model: "dory2-loopdraft:4b",
        endpoint_url: "http://127.0.0.1:52625/v1",
        label: "XDNA2 Dory2.0-4B (DFlash-2 Hybrid)",
    },
    ModelPreset {
        alias: "bolt-npu",
        model: "nemotron3.5-bolt-dflash:e4b",
        endpoint_url: "http://127.0.0.1:52625/v1",
        label: "XDNA2 Nemotron-3.5-Bolt E4B (DFlash)",
    },
    ModelPreset {
        alias: "bonsai-npu",
        model: "bonsai:8b",
        endpoint_url: "http://127.0.0.1:52625/v1",
        label: "XDNA2 Bonsai-8B",
    },
    ModelPreset {
        alias: "router-npu",
        model: "dory-npu",
        endpoint_url: "http://127.0.0.1:8888/v1",
        label: "ApexRouter -> XDNA2 NPU",
    },
    ModelPreset {
        alias: "router-vulkan",
        model: "dory",
        endpoint_url: "http://127.0.0.1:8888/v1",
        label: "ApexRouter -> Radeon 840M Vulkan",
    },
];

/// Runtime configuration for `Axon-RS`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AxonConfig {
    pub endpoint_url: String,
    #[serde(skip)]
    pub api_key: Option<String>,
    pub model: String,
    pub reasoning_effort: ReasoningEffort,
    pub approval_mode: ApprovalMode,
    pub workspace_root: PathBuf,
    pub cerebro_mcp_bin: PathBuf,
    pub cerebro_data_dir: Option<PathBuf>,
    pub cerebro_enabled: bool,
    pub agent_id: String,
    pub max_tool_steps: usize,
    pub bash_timeout_secs: u64,
    pub temperature_override: Option<f32>,
    pub top_p_override: Option<f32>,
    pub max_tokens_override: Option<u32>,
    /// Optional `<think>` character ceiling override (`Some(0)` = unlimited, `None` = effort default).
    pub max_think_chars_override: Option<usize>,
}

impl Default for AxonConfig {
    fn default() -> Self {
        let workspace_root = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self {
            endpoint_url: DEFAULT_ENDPOINT_URL.to_string(),
            api_key: None,
            model: DEFAULT_MODEL.to_string(),
            reasoning_effort: ReasoningEffort::None,
            approval_mode: ApprovalMode::AutoSafe,
            workspace_root,
            cerebro_mcp_bin: default_cerebro_bin(),
            cerebro_data_dir: None,
            cerebro_enabled: true,
            agent_id: DEFAULT_AGENT_ID.to_string(),
            max_tool_steps: DEFAULT_MAX_TOOL_STEPS,
            bash_timeout_secs: DEFAULT_BASH_TIMEOUT_SECS,
            temperature_override: None,
            top_p_override: None,
            max_tokens_override: None,
            max_think_chars_override: None,
        }
    }
}

impl AxonConfig {
    /// Default config path: `$XDG_CONFIG_HOME/axon/config.toml` or `~/.config/axon/config.toml`.
    pub fn default_config_path() -> Option<PathBuf> {
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME")
            && !xdg.trim().is_empty()
        {
            return Some(PathBuf::from(xdg).join("axon").join("config.toml"));
        }
        env::var("HOME")
            .ok()
            .filter(|h| !h.trim().is_empty())
            .map(|h| PathBuf::from(h).join(".config/axon/config.toml"))
    }

    /// Load optional TOML config file and layer `AXON_*` environment overrides.
    pub fn load(explicit_path: Option<&Path>) -> Result<Self> {
        let path = explicit_path
            .map(Path::to_path_buf)
            .or_else(Self::default_config_path);

        let mut cfg = if let Some(ref p) = path
            && p.is_file()
        {
            let raw = fs::read_to_string(p)
                .with_context(|| format!("failed to read config {}", p.display()))?;
            toml::from_str::<Self>(&raw)
                .with_context(|| format!("failed to parse TOML in {}", p.display()))?
        } else {
            Self::default()
        };

        cfg.apply_env_overrides()?;
        cfg.normalize_paths();
        Ok(cfg)
    }

    pub fn apply_env_overrides(&mut self) -> Result<()> {
        if let Ok(v) = env::var("AXON_ENDPOINT_URL")
            && !v.trim().is_empty()
        {
            self.endpoint_url = v.trim().trim_end_matches('/').to_string();
        }
        if let Ok(v) = env::var("AXON_API_KEY").or_else(|_| env::var("OPENAI_API_KEY"))
            && !v.trim().is_empty()
        {
            self.api_key = Some(v.trim().to_string());
        }
        if let Ok(v) = env::var("AXON_MODEL")
            && !v.trim().is_empty()
        {
            self.apply_preset_or_model(v.trim());
        }
        if let Ok(v) = env::var("AXON_REASONING_EFFORT")
            && !v.trim().is_empty()
        {
            self.reasoning_effort = v.parse().map_err(anyhow::Error::msg)?;
        }
        if let Ok(v) = env::var("AXON_APPROVAL_MODE")
            && !v.trim().is_empty()
        {
            self.approval_mode = v.parse().map_err(anyhow::Error::msg)?;
        }
        if let Ok(v) = env::var("AXON_WORKSPACE")
            && !v.trim().is_empty()
        {
            self.workspace_root = PathBuf::from(v.trim());
        }
        if let Ok(v) = env::var("AXON_CEREBRO_BIN")
            && !v.trim().is_empty()
        {
            self.cerebro_mcp_bin = expand_tilde(v.trim());
        }
        if let Ok(v) = env::var("CEREBRO_DATA_DIR")
            && !v.trim().is_empty()
        {
            self.cerebro_data_dir = Some(expand_tilde(v.trim()));
        }
        if let Ok(v) = env::var("AXON_CEREBRO_ENABLED")
            && !v.trim().is_empty()
        {
            self.cerebro_enabled = !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
        if let Ok(v) = env::var("AXON_AGENT_ID")
            && !v.trim().is_empty()
        {
            self.agent_id = v.trim().to_string();
        }
        if let Ok(v) = env::var("AXON_MAX_STEPS")
            && let Ok(n) = v.trim().parse::<usize>()
            && n > 0
        {
            self.max_tool_steps = n;
        }
        if let Ok(v) = env::var("AXON_BASH_TIMEOUT")
            && let Ok(n) = v.trim().parse::<u64>()
            && n > 0
        {
            self.bash_timeout_secs = n;
        }
        if let Ok(v) = env::var("AXON_MAX_TOKENS")
            && let Ok(n) = v.trim().parse::<u32>()
            && n >= 128
        {
            self.max_tokens_override = Some(n);
        }
        if let Ok(v) = env::var("AXON_TEMPERATURE")
            && let Ok(t) = v.trim().parse::<f32>()
            && (0.0..=2.0).contains(&t)
        {
            self.temperature_override = Some(t);
        }
        if let Ok(v) = env::var("AXON_MAX_THINK_CHARS")
            && !v.trim().is_empty()
        {
            let norm = v.trim().to_ascii_lowercase();
            match norm.as_str() {
                "auto" => self.max_think_chars_override = None,
                "off" | "unlimited" | "none" => self.max_think_chars_override = Some(0),
                _ => {
                    if let Ok(n) = norm.parse::<usize>() {
                        self.max_think_chars_override = Some(n);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn normalize_paths(&mut self) {
        self.endpoint_url = self.endpoint_url.trim().trim_end_matches('/').to_string();
        if let Ok(canon) = self.workspace_root.canonicalize() {
            self.workspace_root = canon;
        }
        self.cerebro_mcp_bin = expand_tilde(&self.cerebro_mcp_bin.to_string_lossy());
    }

    pub fn sampling_params(&self) -> SamplingParams {
        SamplingParams::for_effort(
            self.reasoning_effort,
            self.temperature_override,
            self.top_p_override,
            self.max_tokens_override,
        )
        .with_max_think_chars_override(self.max_think_chars_override)
    }

    /// Match a built-in preset alias (`dory-npu`, `bolt-npu`, ...) or set raw `model` directly.
    pub fn apply_preset_or_model(&mut self, name: &str) -> Option<ModelPreset> {
        let trimmed = name.trim();
        if let Some(preset) = BUILTIN_PRESETS
            .iter()
            .copied()
            .find(|p| p.alias.eq_ignore_ascii_case(trimmed))
        {
            self.model = preset.model.to_string();
            self.endpoint_url = preset.endpoint_url.to_string();
            return Some(preset);
        }
        self.model = trimmed.to_string();
        BUILTIN_PRESETS.iter().copied().find(|p| {
            p.model == self.model && p.endpoint_url == self.endpoint_url.trim_end_matches('/')
        })
    }

    /// Cycle through [`BUILTIN_PRESETS`] (`Ctrl+M` in TUI).
    pub fn cycle_preset(&mut self) -> ModelPreset {
        let current_idx = BUILTIN_PRESETS.iter().position(|p| {
            p.model == self.model && p.endpoint_url == self.endpoint_url.trim_end_matches('/')
        });
        let next_idx = match current_idx {
            Some(i) => (i + 1) % BUILTIN_PRESETS.len(),
            None => 0,
        };
        let preset = BUILTIN_PRESETS[next_idx];
        self.model = preset.model.to_string();
        self.endpoint_url = preset.endpoint_url.to_string();
        preset
    }
}

pub fn expand_tilde(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Ok(home) = env::var("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

fn default_cerebro_bin() -> PathBuf {
    if let Ok(home) = env::var("HOME") {
        let candidate = PathBuf::from(&home).join(".local/bin/cerebro-mcp");
        if candidate.is_file() {
            return candidate;
        }
    }
    PathBuf::from("cerebro-mcp")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_toml_preserves_manual_defaults_and_never_serializes_api_key() {
        let mut cfg: AxonConfig = toml::from_str("").expect("empty toml parses");
        assert_eq!(cfg.endpoint_url, DEFAULT_ENDPOINT_URL);
        assert_eq!(cfg.model, DEFAULT_MODEL);
        assert_eq!(cfg.approval_mode, ApprovalMode::AutoSafe);
        assert_eq!(cfg.max_tool_steps, DEFAULT_MAX_TOOL_STEPS);

        cfg.api_key = Some("sk-secret-must-never-serialize".to_string());
        let serialized = toml::to_string(&cfg).expect("serializes");
        assert!(!serialized.contains("sk-secret"));
    }

    #[test]
    fn preset_switching_and_cycling_updates_model_and_endpoint() {
        let mut cfg = AxonConfig::default();
        let hit = cfg.apply_preset_or_model("router-vulkan");
        assert!(hit.is_some());
        assert_eq!(cfg.model, "dory");
        assert_eq!(cfg.endpoint_url, "http://127.0.0.1:8888/v1");

        let cycled = cfg.cycle_preset();
        assert_eq!(cycled.alias, "dory-npu");
        assert_eq!(cfg.model, "dory2-loopdraft:4b");
        assert_eq!(cfg.endpoint_url, "http://127.0.0.1:52625/v1");
    }
}
