//! Reasoning-effort coupled sampling policy (`CHARTER.md` `D3`).
//!
//! Small `4B`-`8B` reasoning models spiral in `<think>` at greedy `temperature = 0.0` on
//! tricky borrows, yet produce crisp `22-66 tok/s` direct tool calls & code at `0.0` when
//! `reasoning_effort = none`.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

/// Reasoning budget tier forwarded as OpenAI / `FastFlowLM` `reasoning_effort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    #[default]
    None,
    Low,
    Medium,
    High,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    pub const fn short_label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "med",
            Self::High => "high",
        }
    }

    /// Cycle effort tier (`Ctrl+E` in TUI / pill click in Web UI).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::None => Self::Low,
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::None,
        }
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReasoningEffort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" => Ok(Self::None),
            "low" | "l" | "1" => Ok(Self::Low),
            "medium" | "med" | "m" | "2" => Ok(Self::Medium),
            "high" | "h" | "3" => Ok(Self::High),
            other => Err(format!(
                "unknown reasoning_effort '{other}' (expected none|low|medium|high)"
            )),
        }
    }
}

/// Concrete per-turn sampling parameters coupled to [`ReasoningEffort`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub reasoning_effort: ReasoningEffort,
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub max_tokens: u32,
}

impl SamplingParams {
    /// Compute SLM-safe 64K-context sampling defaults for `effort`, honoring optional explicit overrides.
    ///
    /// - `None`: slight entropy (`temp = 0.2, top_p = 0.95, presence_penalty = 0.15`) prevents greedy
    ///   open-ended HTML/CSS div repetition loops while keeping tool calls sharp, with `8,192` output
    ///   tokens so full single-file web apps/modules complete without mid-tag truncation.
    /// - `Low..High`: `temp = 0.6, top_p = 0.95, presence_penalty = 0.15` prevents greedy `<think>`
    ///   borrow-checker spirals, with `12,288..24,576` tokens covering both `<think>` and large files.
    pub fn for_effort(
        effort: ReasoningEffort,
        temperature_override: Option<f32>,
        top_p_override: Option<f32>,
        max_tokens_override: Option<u32>,
    ) -> Self {
        let (default_temp, default_top_p, default_max) = match effort {
            ReasoningEffort::None => (0.2, 0.95, 8192),
            ReasoningEffort::Low => (0.6, 0.95, 12288),
            ReasoningEffort::Medium => (0.6, 0.95, 16384),
            ReasoningEffort::High => (0.6, 0.95, 24576),
        };
        Self {
            reasoning_effort: effort,
            temperature: temperature_override.unwrap_or(default_temp),
            top_p: top_p_override.unwrap_or(default_top_p),
            presence_penalty: 0.15,
            max_tokens: max_tokens_override.unwrap_or(default_max),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_couples_expected_slm_sampling_defaults() {
        let none = SamplingParams::for_effort(ReasoningEffort::None, None, None, None);
        assert!((none.temperature - 0.2).abs() < 1e-6);
        assert!((none.top_p - 0.95).abs() < 1e-6);
        assert!((none.presence_penalty - 0.15).abs() < 1e-6);
        assert_eq!(none.max_tokens, 8192);

        let low = SamplingParams::for_effort(ReasoningEffort::Low, None, None, None);
        assert!((low.temperature - 0.6).abs() < 1e-6);
        assert!((low.top_p - 0.95).abs() < 1e-6);
        assert_eq!(low.max_tokens, 12288);

        let med = SamplingParams::for_effort(ReasoningEffort::Medium, None, None, None);
        assert_eq!(med.max_tokens, 16384);

        let high = SamplingParams::for_effort(ReasoningEffort::High, None, None, None);
        assert_eq!(high.max_tokens, 24576);
    }

    #[test]
    fn explicit_overrides_win_and_cycle_wraps() {
        let custom =
            SamplingParams::for_effort(ReasoningEffort::Medium, Some(0.2), Some(0.9), Some(1024));
        assert!((custom.temperature - 0.2).abs() < 1e-6);
        assert!((custom.top_p - 0.9).abs() < 1e-6);
        assert_eq!(custom.max_tokens, 1024);

        assert_eq!(
            ReasoningEffort::None.next().next().next().next(),
            ReasoningEffort::None
        );
        assert_eq!(
            "med".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Medium
        );
    }
}
