//! `axon-core` — Pure-Rust Colony harness core for 4B-8B NPU/edge reasoning models.
//!
//! Pairs session-immutable SLM tool presets (`minimal` <= 800 tok, `coding`, `research`,
//! `colony` <= 1,150 tok across `cerebro-mcp`, `hadron-mcp`, and `occipital-mcp` `--profile=slm`)
//! with `12k–16k` CPU-anchored KV auto-compaction, JSONL trajectory harvesting, and live NPU telemetry.

pub mod config;
pub mod harvest;
pub mod llm;
pub mod mcp;
pub mod sampling;
pub mod session;
pub mod tools;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use config::{
    ApprovalMode, AxonConfig, BUILTIN_PRESETS, McpConfig, McpServerOverride, ModelPreset,
    ToolPreset,
};
pub use harvest::{
    ApprovalHarvestRecord, CompactionRecord, SessionHarvester, SessionHeaderRecord,
    SessionLogRecord, StepHarvestRecord, ToolCallHarvestRecord, TurnHarvestRecord,
    compute_prefix_sha256, sha256_hex,
};
pub use llm::{
    AssistantTurnOutput, ChatMessage, ChatRequest, LlmClient, StreamDelta, ToolCallSpec,
    TurnTelemetry, has_degenerate_repetition, snap_think_to_clause_boundary,
    trim_degenerate_repetition,
};
pub use mcp::{
    CerebroMcpClient, CerebroStatus, GuardedConfirmChallenge, McpServerSpec, McpStdioClient,
    SidecarHealth, format_sidecar_badge,
};
pub use sampling::{ReasoningEffort, SamplingParams};
pub use session::{
    ActiveCapabilities, AgentSession, ApprovalBroker, ApprovalDecision, CpuCompactionPlan,
    PendingApprovalView, SessionEvent, SessionSnapshot, TranscriptItem,
};
pub use tools::{FunctionSchema, SafetyVerdict, ToolExecResult, ToolSchema};
