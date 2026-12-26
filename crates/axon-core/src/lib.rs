//! `axon-core` — Pure-Rust agentic engine for 4B-8B NPU/edge reasoning models.
//!
//! Pairs a tight ~650-token 7-tool prompt budget (`bash`, `read_file`, `write_file`,
//! `edit_file` + `cerebro-mcp --profile=slm` 3-verb memory) with SLM-coupled reasoning
//! sampling and live NPU telemetry extraction.

/// Workspace crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
