# Axon-RS — Charter

> **The decisions log below is BINDING.** Amend it with a dated entry; never silently.
> Where this document and the code disagree, one of them is a bug — say which.
> Where a later doc and `D1`–`D10` disagree, **`D1`–`D10` win**.

## What this is

`Axon-RS` is an ultra-lean pure-Rust Colony harness (`axon` CLI/TUI + embedded Web UI + `axon-core` library) tailored specifically for `4B`–`8B` local NPU and edge reasoning models (`Dory2.0-4B-NPU2`, `Nemotron-3.5-Bolt`, `Bonsai-8B`, `Dory-Vulkan`) driving `--profile=slm` Colony siblings (`CerebroCortex-RS`, `Hadron-RS`, `Occipital-RS`, and optional `Prefrontal-RS`). It treats prefill tokens, KV-cache occupancy, prefix-cache stability, tail re-prefill latency, and `<think>` sampling dynamics as first-class physical constraints so a 10W laptop NPU feels snappy, safe, and genuinely useful.

## What it is not

- **Not a frontier-model kitchen-sink IDE.** No 18,000-token system prompt, no 67-tool raw schema dump, no subagent swarm orchestrator, and no heavy JS frontend build chain.
- **Not a model runtime, router, or quantizer.** `FastFlowLM` (`:52625`), `llama.cpp` (`:8100`), and `ApexRouter-RS` (`:8888`) serve tokens; `Axon-RS` speaks OpenAI `/v1/chat/completions` to them.
- **Not a memory database.** Persistent episodic/semantic/procedural cognition lives in `CerebroCortex-RS` via `cerebro-mcp --profile=slm`; `Axon-RS` holds active conversation state and local JSONL trajectory logs (`~/.local/share/axon/sessions/<id>.jsonl`).

## Decisions

- **D1 (2026-12-27) — Pure-Rust MIT Workspace (`axon-core` + `axon-cli`).** Rust `edition = "2024"`, 100% commercial-safe MIT/Apache-2.0 crates (`reqwest` `rustls-tls`, `axum 0.8`, `ratatui 0.30`, `crossterm 0.29`, `tokio 1`, `clap 4.5`). Rules out OpenSSL linking, copyleft dependencies, and Node/npm frontend build chains.
- **D2 (2026-12-27, amended 2027-01-01) — Session-Immutable Prefix Token Ceilings (`<= 800` Minimal / `<= 1,150` Colony).** Default `--preset minimal` exposes 4 workspace tools + 3 `cerebro` tools (`7` tools) inside `<= 800` total prefix tokens (`< 7 s` cold NPU prefill). Multi-sibling `--preset coding` (`10` tools), `--preset research` (`9` tools), and `--preset colony` (`12` tools across `axon + cerebro + hadron + occipital`) stay `<= 1,150` tokens (`< 13 s` cold NPU prefill) in fixed canonical order (`workspace -> cerebro -> hadron -> occipital -> optional prefrontal`) with zero per-turn volatile strings and **zero mid-session tool list mutations**, guaranteeing `flm_prefix_cache` hits (`~0.02 s`) on subsequent turns.
- **D3 (2026-12-27, amended 2026-12-31) — Reasoning-Effort Coupled 64K Sampling, `<think>` Spiral Circuit-Breaker & Truncation Breaker.** Couples `ReasoningEffort::None -> (temp 0.2, top_p 0.95, presence_penalty 0.15, max_tokens 8192, max_think_chars 0)` and `Low | Medium | High -> (temp 0.6, top_p 0.95, presence_penalty 0.15, max_tokens 12288..24576, max_think_chars 1400 / 2600 / 5200)` (`0` = unlimited). When unclosed `<think>` exceeds `max_think_chars` before `</think>`, visible text, or `tool_calls` appear, `axon-core` drops Phase 1 (`FastFlowLM` `is_cancelled()`), snaps reasoning on a UTF-8 clause boundary, and executes Phase 2 via `"continue_final_message": true` (`temperature = 0.2`, HTTP `400` fallback), paired with the `finish_reason == "length"` mid-tool-call recovery breaker.
- **D4 (2026-12-27, amended 2027-01-01) — Multi-Server Stdio MCP Client Locked to `--profile=slm`.** Spawns enabled Colony sidecars (`cerebro-mcp`, `hadron-mcp`, `occipital-mcp` with `OCCIPITAL_AUTO_DISTILL=off`) over newline-delimited JSON-RPC 2.0 (`"2024-11-05"`, `75s` RPC timeout covering `hadron_watch(wait_secs <= 60)`), drains `stderr` asynchronously into a bounded 32-line ring, auto-stamps `session_id` + `agent_id` onto `cerebro_*`, and degrades honestly per sidecar when unavailable.
- **D5 (2026-12-27, amended 2027-01-01) — Explicit Human Approval & Generic MCP `confirm_id` Gate.** Three approval modes (`Ask`, `AutoSafe`, `Yolo`, default `AutoSafe`): read-only inspection (`read_file`, `cerebro_ask`, `cerebro_save`, `web_search`, `web_read`, `hadron_watch`, `garden_query`, and pure read-only single-command `bash` in `AutoSafe`) execute immediately; mutating shell commands, file mutations in `Ask` mode, and any MCP `pending_confirmation.confirm_id` preview (`cerebro_act`, `hadron_dispatch(apply=true)`, `hadron_steer(amend|force_extract|pivot)`) emit `SessionEvent::ApprovalRequired` and re-invoke with `confirm=true, confirm_id=<id>` merged into the original tool arguments only on user approval.
- **D6 (2026-12-27) — Deterministic Context-Safe Tool Output Caps.** Every tool response returned into `messages` is head+tail truncated (`bash`: 8,192 bytes + 30s default timeout; `read_file`: 12,288 bytes / 250 lines default window; `garden_query`: 3,200 bytes; `occipital` `web_read`: 4,800–6,144 chars with `<untrusted_web_content>` prompt-injection fence).
- **D7 (2026-12-27) — Dual Interactive Surfaces (`ratatui` TUI + `axum 0.8` Web UI) + Headless Verification.** Single `axon` binary ships `axon` / `axon tui` (single-cell Unicode glyphs only), `axon serve` (`127.0.0.1:7380` default, embedded `ui/index.html` + SSE), `axon run "<prompt>"`, and `axon tui --dump-tui`.
- **D8 (2026-12-27) — First-Class NPU & Prefix-Cache Telemetry.** Parses `FastFlowLM` `usage` extensions (`decoding_speed_tps`, `prefill_speed_tps`, `prefill_duration_ttft`, `kv_token_occupancy_rate_percentage`, `flm_prefix_cache`) directly into `TurnTelemetry`, falling back cleanly to client-measured TTFT and decode `tok/s` on generic OpenAI servers.
- **D9 (2027-01-01) — Autonomous Green-CI Merge Authority.** Feature slices ship on reviewable branches off `origin/main` via `gh pr create`; once local `fmt`, `clippy --all-targets -- -D warnings`, `cargo test --workspace`, and GitHub Actions CI pass green (`0` failing, `0` cancelled), agents may merge (`gh pr merge --merge --delete-branch`) and sync `~/.local/bin/axon`.
- **D10 (2027-01-01) — `12k–16k` CPU-Anchored KV Auto-Compaction & JSONL Trajectory Harvester (`RFC-COLONY-2027`).** Because splicing early turns invalidates causal KV positions for surviving messages after the splice on `:52625` (and sending a separate LLM summarization prompt to `:52625` would evict `flm_prefix_cache`), compaction triggers at `soft_compact_tokens = 14,336` (`AXON_COMPACT_TOKENS`, `0` = off, or `/compact`), builds a deterministic CPU-side digest persisted via `cerebro_save` (`[#anchor_id]`), leaves `messages[0]` (`system`) untouched, and retains at most `keep_recent_turns = 2` intact `user -> assistant(tool_calls) -> tool` blocks (`<= 1,800` tail tokens, `< 20 s` delta re-prefill). Sessions log append-only JSONL records (`header` w/ `tools_sha256`, `compaction`, and `turn` w/ `recovered_from_error_call_id` + approval verdicts) to `~/.local/share/axon/sessions/<id>.jsonl` for `--resume <id|latest>` and Wave-3 `DoryAxon-Agent-4B` training.

## Phases

| Phase | Scope | Done when |
|-------|-------|-----------|
| **S0–S4** | Bootstrap, `axon-core` v1, TUI/Web UI, live 10W NPU verification, and `<think>` circuit-breaker | Completed `2026-12-27..31` |
| **S5** | `Axon-RS v2` Colony Driver: `--preset minimal\|coding\|research\|colony`, multi-MCP (`cerebro + hadron + occipital`), generic `confirm_id`, `12k–16k` CPU-anchored KV compaction, JSONL `--resume` & Wave-3 harvester | `28/28` workspace tests, green CI, and live 10W `XDNA 2` NPU `colony` multi-sibling verification |

---

## Amendments

- **2026-12-27** — Charter `D1`–`D8` adopted at project bootstrap.
- **2026-12-31** — Amended `D3` (`S4`): added effort-coupled `max_think_chars` `<think>` spiral circuit-breaker.
- **2027-01-01** — Amended `D2`, `D4`, `D5` and added `D9`–`D10` (`S5` / `RFC-COLONY-2027` Wave 1C): multi-MCP Colony presets (`<= 1,150` tokens), generic `confirm_id` re-invocation, `12k–16k` CPU-anchored KV auto-compaction, JSONL `--resume` harvester, and green-CI merge authority.
