//! `axon-core` — Pure-Rust agentic engine for 4B-8B NPU/edge reasoning models.
//!
//! Pairs a tight ~650-token 7-tool prompt budget (`read_file`, `write_file`, `edit_file`,
//! `bash` + `cerebro-mcp --profile=slm` 3-verb memory) with SLM-coupled reasoning
//! sampling and live NPU telemetry extraction.

pub mod config;
pub mod llm;
pub mod mcp;
pub mod sampling;
pub mod session;
pub mod tools;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use config::{ApprovalMode, AxonConfig, BUILTIN_PRESETS, ModelPreset};
pub use llm::{
    AssistantTurnOutput, ChatMessage, ChatRequest, LlmClient, StreamDelta, ToolCallSpec,
    TurnTelemetry, snap_think_to_clause_boundary,
};
pub use mcp::{CerebroMcpClient, CerebroStatus, GuardedConfirmChallenge};
pub use sampling::{ReasoningEffort, SamplingParams};
pub use session::{
    AgentSession, ApprovalBroker, ApprovalDecision, PendingApprovalView, SessionEvent,
    SessionSnapshot, TranscriptItem,
};
pub use tools::{FunctionSchema, SafetyVerdict, ToolExecResult, ToolSchema};
