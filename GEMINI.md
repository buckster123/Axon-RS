---
description: "Project operating charter for Axon-RS — locked decisions, 2-crate architecture, ~650-token SLM + Cerebro 3-verb contract, verification gate, and self-evolutionary maintenance rules."
---

# GEMINI.md — Axon-RS Agent & Developer Guide

> **Agent Identity:** `FORGE` (↯ — Axon-RS Edge/NPU Agent Harness)
> **Repository:** `buckster123/Axon-RS`
> **Core Mission:** Ultra-lean pure-Rust agentic harness (`ratatui` TUI + embedded `axum` Web UI + headless CLI) built specifically for 4B–8B local NPU/edge reasoning SLMs (`Dory2.0-4B-NPU2`, `Nemotron-3.5-Bolt`, `Bonsai-8B`) paired with `CerebroCortex-RS` 3-verb SLM memory (`cerebro-mcp --profile=slm`).

Bootstrapped `2026-12-27` from `~/Projects/Launchpad-RS/`. Machine-wide rules (`~/.gemini/GEMINI.md`) and modular domain rules (`~/.gemini/config/rules/*.md`) are active in Antigravity (`agy`).

**Read [`docs/CHARTER.md`](docs/CHARTER.md) before any non-trivial change — its decisions log (`D1`–`D8`) is binding.** Amend it with a dated entry when a decision changes, never silently. Where the charter and this file disagree, the charter wins.

Siblings: `../CerebroCortex-RS` (`cerebro-mcp --profile=slm` memory engine) · `../ApexRouter-RS` (`:8888` local model proxy) · `../ApexOS-RS` (edge node consumer).

---

## 1. What This Is

`Axon-RS` gives small local reasoning models (`4B`–`8B`) an interactive coding, shell, and cognitive-memory harness without drowning their prefill budget or context window in 15,000-token frontier prompts. A single `axon` binary exposes a `ratatui` terminal chat TUI (`axon` / `axon tui`), a zero-build dark-terminal Web UI (`axon serve` on `127.0.0.1:7380`), and headless execution (`axon run` / `--dump-tui`) over `axon-core`.

```text
crates/
  axon-core/        # Pure-Rust engine: config, SLM sampling, OpenAI/FLM SSE client, 4 workspace tools, stdio MCP client (`cerebro-mcp --profile=slm`), approval gate, session state machine
  axon-cli/         # `axon` binary: `ratatui` TUI, embedded `axum 0.8` Web UI (`ui/index.html`), and headless `axon run` / `--dump-tui`
scripts/
  install-local.sh  # Release build + `~/.local/bin/axon` sync + SHA-256 verification
docs/CHARTER.md     # Binding decisions D1-D8, scope fence, phases
docs/design.md      # Pinned ~650-token 7-tool SLM contract, SSE wire, MCP stdio & approval state machine
docs/gotchas.md     # Failure-earned invariant ledger — grep BEFORE touching a subsystem
BACKLOG.md          # Slice ledger S0-S3 + post-v1 parking
```

---

## 2. Locked Decisions (`docs/CHARTER.md` `D1`–`D8`)

- **Language & Pure-Rust Baseline (`D1`):** Rust `edition = "2024"`, 100% commercial-safe MIT/Apache-2.0 crates (`reqwest` `rustls-tls`, `axum 0.8`, `ratatui 0.30`, `crossterm 0.29`, `tokio 1`, `clap 4.5`), zero C TLS linking, `clippy -D warnings` clean from commit 0.
- **Hard ~700-Token System + 7-Tool Prompt Ceiling (`D2`):** Total system prompt + all 7 OpenAI tool schemas (`bash`, `read_file`, `write_file`, `edit_file` + `cerebro_ask`, `cerebro_save`, `cerebro_act`) MUST stay `<= 800` tokens (~650 target) so cold NPU prefill finishes in `< 7 s` once and locks into `flm_prefix_cache` (`~0.02 s` subsequent turns).
- **Reasoning-Effort Coupled 64K Sampling & `<think>` Circuit-Breaker (`D3`):** `reasoning_effort = none` auto-couples `(temperature = 0.2, top_p = 0.95, presence_penalty = 0.15, max_tokens = 8192, max_think_chars = 0)` for fast tool turns and full single-file generations without greedy `<div>` loops; `low | medium | high` auto-couples `(temperature = 0.6, top_p = 0.95, presence_penalty = 0.15, max_tokens = 12288..24576, max_think_chars = 1400 / 2600 / 5200)` with a UTF-8-safe `<think>` spiral circuit-breaker (Phase-2 `"continue_final_message": true` at `temperature = 0.2` + HTTP `400` fallback) and `finish_reason == "length"` mid-tool-call recovery breaker.
- **3-Verb Cerebro MCP over Sacred Stdio (`D4`):** Hand-rolled newline-delimited JSON-RPC 2.0 (`"2024-11-05"`) stdio client spawning `cerebro-mcp --profile=slm` with child `stderr` drained separately and honest offline degrade when absent.
- **Interactive Approval & `confirm_id` Gate (`D5`):** Mutating `bash`, file writes outside `AutoSafe`, and `cerebro_act` dry-run `confirm_id` challenges pause the loop cleanly with `SessionEvent::ApprovalRequired` for 1-key (`y/n`) or 1-click confirmation.
- **Bounded Tool Outputs (`D6`):** Every tool output fed back to the SLM is deterministically head+tail capped (`bash` 8 KB, `read_file` 12 KB) so one noisy build log never evicts a 4B model's KV cache.
- **Dual Interactive Faces + Headless Frame Dump (`D7`):** `axon-core` owns zero UI dependencies; `axon-cli` renders both `ratatui` TUI (single-cell glyphs only) and `axum 0.8` Web UI (`127.0.0.1:7380`) plus `--dump-tui` plain-text frame verification.
- **First-Class NPU Telemetry (`D8`):** Extracts `FastFlowLM` `decoding_speed_tps`, `prefill_speed_tps`, `flm_prefix_cache`, and `kv_token_occupancy_rate_percentage` directly from `usage`, falling back to wall-clock tok/s on generic OpenAI endpoints.

---

## 3. House Playbook & Git Discipline

1. **Ask Prefrontal first** (`prefrontal` `search` / `colony_status`) before writing utilities that may exist in `~/Projects/`.
2. **Contract first; docs travel with code.** Pin wire/API/schema in `docs/design.md` before coding; update docs and `docs/gotchas.md` in the same PR.
3. **Slices, not marathons.** Never commit to `main` after `S0` bootstrap. Cut feature branches (`feat/…`, `fix/…`, `docs/…`) off `origin/main`, verify CI green, and merge cleanly. Never force-push or amend pushed commits.
4. **Pure-fn tests + field truth.** Test parsers, sampling, tool truncation, and SSE/MCP frames offline with captured `FastFlowLM` & `cerebro-mcp` fixtures; verify live against `:52625` / `:8888` before marking slices `✅`.
5. **Secrets & spend hygiene.** Zero cloud spend in `cargo test`; never print or commit API keys, `.env`, or `notes/`.

---

## 4. Verification & Ops Commands

```bash
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo fmt --all -- --check
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo clippy --workspace --all-targets --locked -- -D warnings
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo test --workspace --locked
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo build --release --workspace --locked
./scripts/install-local.sh
```

Live smoke commands (10W local XDNA 2 NPU + Cerebro 3-verb):
```bash
axon run "Ask cerebro for our Dory2.0-4B-NPU2 v2.0 speeds and summarize in 3 bullets"
axon tui --dump-tui "Read Cargo.toml and list workspace crates"
axon serve --port 7380
```

---

## 5. Dynamic CerebroCortex Exo-Brain Protocol

All Cerebro development calls use **`agent_id="FORGE"`** (runtime user sessions inside `axon` default to **`agent_id="AXON"`**):

1. **Boot:** `cognitive_bootstrap(query="Axon-RS status slice progress", agent_id="FORGE", mode="standard")`.
2. **Capture:** `remember(..., agent_id="FORGE", visibility="shared", tags=["project:axon-rs", ...])` + `associate()`.
3. **Wrap-Up:** `session_save(agent_id="FORGE", priority="HIGH", session_type="technical", ...)`.

---

## 6. Docs Map & Self-Evolutionary Charter Loop

| File | Load when working on |
|---|---|
| [`docs/CHARTER.md`](docs/CHARTER.md) | **Binding decisions `D1`–`D8`, scope fence, phases** |
| [`docs/design.md`](docs/design.md) | **Pinned 7-tool SLM contract, SSE wire, MCP stdio, approval state machine** |
| [`docs/gotchas.md`](docs/gotchas.md) | **Failure-earned invariant ledger — grep first** |
| [`BACKLOG.md`](BACKLOG.md) | **Slice ledger `S0`–`S3` and post-v1 parking** |

Keep this file under ~150 lines / 10 KB. Whenever a decision, route, env var, or sharp edge changes, update `docs/CHARTER.md`, `docs/design.md`, `docs/gotchas.md`, and this file in the same PR.
