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

    /// Default `<think>` character ceiling (`0` = disabled/unlimited) before the Phase-2
    /// `continue_final_message: true` spiral circuit-breaker snaps reasoning (`CHARTER.md` `D3`).
    pub const fn default_max_think_chars(self) -> usize {
        match self {
            Self::None => 0,
            Self::Low => 1_400,
            Self::Medium => 2_600,
            Self::High => 5_200,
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

pub const DEFAULT_PRESENCE_PENALTY: f32 = 0.10;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.04;

const fn default_repetition_penalty() -> f32 {
    DEFAULT_REPETITION_PENALTY
}

/// Concrete per-turn sampling parameters coupled to [`ReasoningEffort`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub reasoning_effort: ReasoningEffort,
    pub temperature: f32,
    pub top_p: f32,
    pub presence_penalty: f32,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    pub max_tokens: u32,
    /// Character ceiling on unclosed `<think>` before Phase-2 `continue_final_message` cutover (`0` = unlimited).
    #[serde(default)]
    pub max_think_chars: usize,
}

impl SamplingParams {
    /// Compute SLM-safe 64K-context sampling defaults for `effort`, honoring optional explicit overrides.
    ///
    /// - `None`: slight entropy (`temp = 0.2, top_p = 0.95, presence_penalty = 0.10, repetition_penalty = 1.04`)
    ///   prevents 4B post-`<think>` / codegen & HTML/CSS repetition loops (`MSG-077`: lifts 10W XDNA 2 NPU
    ///   `finish=stop` from `7/12 -> 11/12` and C11 compile rate `4x`) while keeping tool calls sharp,
    ///   with `8,192` output tokens so full single-file web apps/modules complete without mid-tag truncation.
    /// - `Low..High`: `temp = 0.6, top_p = 0.95, presence_penalty = 0.10, repetition_penalty = 1.04` prevents
    ///   greedy `<think>` borrow-checker spirals, paired with `max_think_chars` (`1,400 / 2,600 / 5,200`,
    ///   `0` = unlimited) and `12,288..24,576` output tokens covering both `<think>` and large files.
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
            presence_penalty: DEFAULT_PRESENCE_PENALTY,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            max_tokens: max_tokens_override.unwrap_or(default_max),
            max_think_chars: effort.default_max_think_chars(),
        }
    }

    /// Apply an explicit `presence_penalty` override.
    #[must_use]
    pub const fn with_presence_penalty_override(mut self, override_penalty: Option<f32>) -> Self {
        if let Some(p) = override_penalty {
            self.presence_penalty = p;
        }
        self
    }

    /// Apply an explicit `repetition_penalty` override (`Some(1.0)` disables sending `repetition_penalty`).
    #[must_use]
    pub const fn with_repetition_penalty_override(mut self, override_penalty: Option<f32>) -> Self {
        if let Some(r) = override_penalty {
            self.repetition_penalty = r;
        }
        self
    }

    /// Apply an explicit `max_think_chars` override (`Some(0)` disables the circuit-breaker).
    #[must_use]
    pub const fn with_max_think_chars_override(mut self, override_chars: Option<usize>) -> Self {
        if let Some(chars) = override_chars {
            self.max_think_chars = chars;
        }
        self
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
        assert!((none.presence_penalty - 0.10).abs() < 1e-6);
        assert!((none.repetition_penalty - 1.04).abs() < 1e-6);
        assert_eq!(none.max_tokens, 8192);
        assert_eq!(none.max_think_chars, 0);

        let low = SamplingParams::for_effort(ReasoningEffort::Low, None, None, None);
        assert!((low.temperature - 0.6).abs() < 1e-6);
        assert!((low.top_p - 0.95).abs() < 1e-6);
        assert!((low.presence_penalty - 0.10).abs() < 1e-6);
        assert!((low.repetition_penalty - 1.04).abs() < 1e-6);
        assert_eq!(low.max_tokens, 12288);
        assert_eq!(low.max_think_chars, 1_400);

        let med = SamplingParams::for_effort(ReasoningEffort::Medium, None, None, None);
        assert!((med.presence_penalty - 0.10).abs() < 1e-6);
        assert!((med.repetition_penalty - 1.04).abs() < 1e-6);
        assert_eq!(med.max_tokens, 16384);
        assert_eq!(med.max_think_chars, 2_600);

        let high = SamplingParams::for_effort(ReasoningEffort::High, None, None, None);
        assert!((high.presence_penalty - 0.10).abs() < 1e-6);
        assert!((high.repetition_penalty - 1.04).abs() < 1e-6);
        assert_eq!(high.max_tokens, 24576);
        assert_eq!(high.max_think_chars, 5_200);
        assert_eq!(
            high.with_max_think_chars_override(Some(0)).max_think_chars,
            0
        );
    }

    #[test]
    fn explicit_overrides_win_and_cycle_wraps() {
        let custom =
            SamplingParams::for_effort(ReasoningEffort::Medium, Some(0.2), Some(0.9), Some(1024))
                .with_presence_penalty_override(Some(0.25))
                .with_repetition_penalty_override(Some(1.0));
        assert!((custom.temperature - 0.2).abs() < 1e-6);
        assert!((custom.top_p - 0.9).abs() < 1e-6);
        assert!((custom.presence_penalty - 0.25).abs() < 1e-6);
        assert!((custom.repetition_penalty - 1.0).abs() < 1e-6);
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
