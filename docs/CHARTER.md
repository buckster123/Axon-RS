# Axon-RS — Charter

> **The decisions log below is BINDING.** Amend it with a dated entry; never silently.
> Where this document and the code disagree, one of them is a bug — say which.
> Where a later doc and `D1`–`D8` disagree, **`D1`–`D8` win**.

## What this is

`Axon-RS` is an ultra-lean pure-Rust agentic harness (`axon` CLI/TUI + embedded Web UI + `axon-core` library) tailored specifically for `4B`–`8B` local NPU and edge reasoning models (`Dory2.0-4B-NPU2`, `Nemotron-3.5-Bolt`, `Bonsai-8B`, `Dory-Vulkan`) paired with `CerebroCortex-RS` in 3-verb SLM mode (`cerebro-mcp --profile=slm`). It treats prefill tokens, KV-cache occupancy, prefix-cache stability, and `<think>` sampling dynamics as first-class physical constraints so a 10W laptop NPU feels snappy, safe, and genuinely useful.

## What it is not

- **Not a frontier-model kitchen-sink IDE.** No 18,000-token system prompt, no 60-tool schema dump, no subagent swarm orchestrator, and no LSP/AST indexer.
- **Not a model runtime, router, or quantizer.** `FastFlowLM` (`:52625`), `llama.cpp` (`:8100`), and `ApexRouter-RS` (`:8888`) serve tokens; `Axon-RS` speaks OpenAI `/v1/chat/completions` to them.
- **Not a memory database.** Persistent episodic/semantic/procedural cognition lives in `CerebroCortex-RS` via `cerebro-mcp --profile=slm`; `Axon-RS` holds only active conversation state and optional local JSONL transcript logs.

## Decisions

- **D1 (2026-12-27) — Pure-Rust MIT Workspace (`axon-core` + `axon-cli`).** Rust `edition = "2024"`, 100% commercial-safe MIT/Apache-2.0 crates (`reqwest` `rustls-tls`, `axum 0.8`, `ratatui 0.30`, `crossterm 0.29`, `tokio 1`, `clap 4.5`). Rules out OpenSSL linking, copyleft dependencies, and Node/npm frontend build chains.
- **D2 (2026-12-27) — Hard `<= 800`-Token System + 7-Tool Prompt Budget.** `Axon-RS` exposes a static ~150-token system prompt and at most 7 compact function tools (`bash`, `read_file`, `write_file`, `edit_file`, `cerebro_ask`, `cerebro_save`, `cerebro_act` — ~650 tokens combined) in deterministic order with zero per-turn timestamp injection in the prefix, guaranteeing `< 7 s` cold NPU prefill and `flm_prefix_cache` hits (`~0.02 s`) on subsequent turns.
- **D3 (2026-12-27, amended 2026-12-31) — Reasoning-Effort Coupled 64K Sampling, `<think>` Spiral Circuit-Breaker & Truncation Breaker.** Small `4B` reasoning models spiral inside `<think>` (up to `12k–22k` chars of redundant verification) on multi-constraint prompts even at `temperature = 0.6`, and lock into repetitive HTML/CSS `<div>` blocks at `0.0` on open-ended single-file creative generations. `Axon-RS` couples `ReasoningEffort::None -> (temp 0.2, top_p 0.95, presence_penalty 0.15, max_tokens 8192, max_think_chars 0)` and `Low | Medium | High -> (temp 0.6, top_p 0.95, presence_penalty 0.15, max_tokens 12288..24576, max_think_chars 1400 / 2600 / 5200)` (`0` = unlimited via `--max-think-chars 0` / `AXON_MAX_THINK_CHARS=0`). When unclosed `<think>` exceeds `max_think_chars` before `</think>`, visible text, or `tool_calls` appear, `axon-core` drops the Phase-1 SSE socket (`FastFlowLM` `is_cancelled()`), snaps reasoning safely on a UTF-8 char/clause boundary, and executes Phase 2 via `"continue_final_message": true` (`temperature = 0.2`, hit-cached prefix + `~2 s` delta prefill, graceful HTTP `400` fallback for strict OpenAI servers), paired with the `finish_reason == "length"` mid-tool-call circuit-breaker.
- **D4 (2026-12-27) — Hand-Rolled Stdio MCP Client Locked to `--profile=slm`.** Spawns `cerebro-mcp --profile=slm` over newline-delimited JSON-RPC 2.0 (`"2024-11-05"`), drains `stderr` asynchronously so `stdout` never deadlocks or corrupts frames, auto-stamps `agent_id` (`"AXON"` default) and `session_id`, and degrades honestly (`cerebro: offline (<reason>)`) if `cerebro-mcp` is unavailable, leaving the 4 workspace tools fully operational.
- **D5 (2026-12-27) — Explicit Human Approval & `cerebro_act` `confirm_id` Gate.** Three approval modes (`Ask`, `AutoSafe`, `Yolo`, default `AutoSafe`): read-only inspection (`read_file`, `cerebro_ask`, `cerebro_save`, and strictly read-only single-command `bash` probes in `AutoSafe`) execute immediately; mutating shell commands, file mutations (in `Ask` mode or outside workspace), and `cerebro_act` destructive/paid dry-run `confirm_id` previews emit `SessionEvent::ApprovalRequired` and block on explicit user approval (`Approve` / `Deny`).
- **D6 (2026-12-27) — Deterministic Context-Safe Tool Output Caps.** Every tool response returned into `messages` is head+tail truncated (`bash`: 8,192 bytes + 30s default timeout; `read_file`: 12,288 bytes / 250 lines default window) with explicit truncation markers so a verbose cargo/log output never blows out a 16K–32K NPU KV budget.
- **D7 (2026-12-27) — Dual Interactive Surfaces (`ratatui` TUI + `axum 0.8` Web UI) + Headless Verification.** A single `axon` binary ships `axon` / `axon tui` (single-cell Unicode glyphs only for border integrity), `axon serve` (`127.0.0.1:7380` default, embedded single-file `ui/index.html` + SSE), `axon run "<prompt>"` (oneshot CLI), and `axon tui --dump-tui "<prompt>"` (headless `TestBackend` frame snapshot).
- **D8 (2026-12-27) — First-Class NPU & Prefix-Cache Telemetry.** Parses `FastFlowLM` `usage` extensions (`decoding_speed_tps`, `prefill_speed_tps`, `prefill_duration_ttft`, `kv_token_occupancy_rate_percentage`, `flm_prefix_cache`) directly into `TurnTelemetry`, falling back cleanly to client-measured TTFT and decode `tok/s` on `ApexRouter` / `llama.cpp` / generic OpenAI servers.

## Phases

| Phase | Scope | Done when |
|-------|-------|-----------|
| **S0** | Bootstrap repo, charter, pinned `docs/design.md`, CI, public GitHub repo | `cargo test --workspace` passes & `buckster123/Axon-RS` live on GitHub |
| **S1** | `axon-core`: config, sampling, OpenAI/FLM SSE + fallback XML parser, 4 workspace tools, `cerebro-mcp --profile=slm` client, approval gate, session loop | Unit tests pass offline with captured `FastFlowLM` + `cerebro-mcp` fixtures |
| **S2** | `axon-cli`: `ratatui` TUI, `--dump-tui`, `axon run`, and `axum 0.8` embedded Web UI (`axon serve`) | `cargo clippy --workspace --all-targets -- -D warnings` & `axon tui --dump-tui` clean |
| **S3** | Live 10W `XDNA 2` NPU (`Dory2.0-4B-NPU2` `:52625`) + live `cerebro-mcp --profile=slm` field verification | Live multi-tool recall + file read verified across `axon run`, `--dump-tui`, and `axon serve` |
| **S4** | Pure-Rust `<think>` spiral circuit-breaker (`max_think_chars` + Phase-2 `"continue_final_message": true`) | Multi-byte UTF-8 boundary tests, mock SSE Phase-2 + HTTP `400` fallback tests, and live `:52625`/`:8888` + `Cerebro v1.4.0` verification green |

## Deliberately out of v1

**Permanently out**
- 67-tool raw MCP exposure to 4B models — `cerebro-mcp --profile=slm` exists specifically to keep the SLM tool surface at 3 high-signal verbs.
- Heavy JS/Node frontend bundlers — `ui/index.html` stays zero-build vanilla HTML/CSS/JS embedded via `include_str!`.

**Out of v1, honestly deferred**
- Multi-server arbitrary MCP muxing — v1 wires `cerebro-mcp --profile=slm` natively; extra SLM-safe MCP sidecars can be added if kept under the `D2` token ceiling.
- Automatic context compaction / rolling summarization via SLM — deferred to `v1.1` once multi-turn KV occupancy patterns on 32K–128K NPU contexts are measured in daily use.

## Open questions

- Optimal automatic KV-occupancy threshold (`e.g., 75%`) at which `Axon-RS` should auto-checkpoint older turns into `cerebro_save` and trim rolling history.

---

## Amendments

- **2026-12-27** — Charter `D1`–`D8` adopted at project bootstrap.
- **2026-12-31** — Amended `D3` (`S4`): added effort-coupled `max_think_chars` (`0 / 1400 / 2600 / 5200`) `<think>` spiral circuit-breaker with UTF-8 clause snapping, Phase-2 `"continue_final_message": true` (`temperature = 0.2`) completion, disarm-on-output, and HTTP `400` upstream fallback.
