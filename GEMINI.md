---
description: "Project operating charter for Axon-RS — locked decisions D1-D10, 2-crate architecture, Colony --profile=slm presets (<=800 minimal / <=1,150 colony), 12k-16k CPU KV compaction, JSONL harvester, and verification gate."
---

# GEMINI.md — Axon-RS Agent & Developer Guide

> **Agent Identity:** `FORGE` (↯ — Axon-RS Edge/NPU Colony Harness)
> **Repository:** `buckster123/Axon-RS`
> **Core Mission:** Ultra-lean pure-Rust Colony harness (`ratatui` TUI + embedded `axum` Web UI + headless CLI) built specifically for 4B–8B local NPU/edge reasoning SLMs (`Dory2.0-4B-NPU2`, `Nemotron-3.5-Bolt`, `Bonsai-8B`) driving `--profile=slm` Colony siblings (`cerebro-mcp`, `hadron-mcp`, `occipital-mcp`, optional `prefrontald :7320`).

Bootstrapped `2026-12-27` from `~/Projects/Launchpad-RS/`. Machine-wide rules (`~/.gemini/GEMINI.md`) and modular domain rules (`~/.gemini/config/rules/*.md`) are active in Antigravity (`agy`).

**Read [`docs/CHARTER.md`](docs/CHARTER.md) before any non-trivial change — its decisions log (`D1`–`D10`) is binding.** Amend it with a dated entry when a decision changes, never silently. Where the charter and this file disagree, the charter wins.

Siblings: `../CerebroCortex-RS` (`cerebro-mcp --profile=slm` 3-verb memory) · `../Hadron-RS` (`hadron-mcp --profile=slm` 3-verb accelerator) · `../Occipital-RS` (`occipital-mcp --profile=slm` 2-verb web reader) · `../Prefrontal-RS` (`:7320` garden index) · `../ApexRouter-RS` (`:8888` local model proxy).

---

## 1. What This Is

`Axon-RS` (`v0.2.1`) gives small local reasoning models (`4B`–`8B`) an interactive coding, web-research, background-accelerator, and cognitive-memory harness without drowning their prefill budget or context window in 15,000-token frontier prompts. A single `axon` binary exposes a `ratatui` terminal chat TUI (`axon` / `axon tui`), a zero-build dark-terminal Web UI (`axon serve` on `127.0.0.1:7380`), and headless execution (`axon run` / `--dump-tui` / `--resume`) over `axon-core`.

```text
crates/
  axon-core/        # Pure-Rust engine: config, Colony presets, SLM sampling, OpenAI/FLM SSE client, 4 workspace tools (+ opt garden_query), multi-MCP stdio client, CPU KV compaction, JSONL harvester
  axon-cli/         # `axon` binary: `ratatui` TUI, embedded `axum 0.8` Web UI (`ui/index.html`), and headless `axon run` / `--dump-tui` / `--resume`
scripts/
  install-local.sh  # Release build + `~/.local/bin/axon` sync + SHA-256 verification
docs/CHARTER.md     # Binding decisions D1-D10, scope fence, phases
docs/design.md      # Pinned SLM preset contracts, SSE wire, multi-MCP stdio, KV compaction & JSONL harvester
docs/gotchas.md     # Failure-earned invariant ledger — grep BEFORE touching a subsystem
BACKLOG.md          # Slice ledger S0-S6 + Wave-2/3 roadmap
```

---

## 2. Locked Decisions (`docs/CHARTER.md` `D1`–`D10`)

- **Language & Pure-Rust Baseline (`D1`):** Rust `edition = "2024"`, 100% commercial-safe MIT/Apache-2.0 crates (`reqwest` `rustls-tls`, `axum 0.8`, `ratatui 0.30`, `crossterm 0.29`, `tokio 1`, `clap 4.5`), zero C TLS linking, `clippy --all-targets -- -D warnings` clean.
- **Session-Immutable Tool Presets & Prefix Token Ceilings (`D2`, `D10`):** Default `--preset minimal` (`4` workspace + `3` `cerebro` = `7` tools) stays `<= 800` tokens; `--preset coding` (`+ hadron` = `10` tools), `--preset research` (`+ occipital` = `9` tools), and `--preset colony` (`4` workspace + `3` `cerebro` + `3` `hadron` + `2` `occipital` = `12` tools, optional `--with-prefrontal` `garden_query`) stay `<= 1,150` tokens (`12` tools) and **never mutate mid-session** so `FastFlowLM` `flm_prefix_cache` hits (`~0.02 s`) every turn.
- **Reasoning-Effort Coupled 64K Sampling, `<think>` Breaker & Repetition Breaker (`D3`):** `none -> (temp 0.2, top_p 0.95, presence_penalty 0.10, repetition_penalty 1.04, max_tokens 8192, max_think_chars 0)`; `low | medium | high -> (temp 0.6, top_p 0.95, presence_penalty 0.10, repetition_penalty 1.04, max_tokens 12288..24576, max_think_chars 1400 / 2600 / 5200)` with HTTP `400`/`422` `"repetition_penalty"` strip-and-retry fallback, UTF-8 clause snapping + Phase-2 `"continue_final_message": true` (`temperature = 0.2`, HTTP `400` fallback), and incremental UTF-8 rolling `has_degenerate_repetition` SSE stream abort (`finish_reason = "repetition_breaker"`).
- **Multi-Server `--profile=slm` Stdio MCP & Generic `confirm_id` Gate (`D4`, `D5`, `D10`):** Spawns enabled siblings (`cerebro-mcp`, `hadron-mcp`, `occipital-mcp` with `OCCIPITAL_AUTO_DISTILL=off`) in canonical order over JSON-RPC 2.0 (`"2024-11-05"`, `75s` RPC timeout covering `hadron_watch(wait_secs <= 60)`), drains `stderr` asynchronously, degrades honestly when any binary is absent, and intercepts `pending_confirmation.confirm_id` generically across `cerebro_act`, `hadron_dispatch(apply=true)`, and `hadron_steer`.
- **Bounded Tool Outputs & `12k–16k` CPU-Anchored KV Auto-Compaction (`D6`, `D10`):** Tool outputs are deterministically head+tail capped (`bash` 8 KB, `read_file` 12 KB, `web_read` 4.8–6 KB). At `soft_compact_tokens` (`14,336` default, `AXON_COMPACT_TOKENS`, or `/compact`), older turns are distilled CPU-side (zero `:52625` LLM calls, preserving `flm_prefix_cache`), persisted via `cerebro_save` (`[#anchor_id]`), and spliced to `<= 2` intact `user -> assistant(tool_calls) -> tool` blocks (`<= 1,800` tail tokens, `< 20 s` delta re-prefill).
- **Dual UIs, First-Class NPU Telemetry, JSONL `--resume` & Green-CI Merge Authority (`D7`–`D10`):** Single-cell-glyph `ratatui` TUI + `axum 0.8` Web UI (`:7380`) + `--dump-tui`; append-only `~/.local/share/axon/sessions/<id>.jsonl` transcripts with `tools_sha256`, error->recovery linkage, and `--resume <id|latest>`; autonomous PR merge once local gauntlet + GitHub Actions CI pass green (`D9`).

---

## 3. Verification & Ops Commands

```bash
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo fmt --all -- --check
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo clippy --workspace --all-targets --locked -- -D warnings
CARGO_TARGET_DIR=/fast/cargo-targets/Axon-RS cargo test --workspace --locked
./scripts/install-local.sh
```

Live 10W local XDNA 2 NPU Colony smoke commands:
```bash
axon --preset colony run "List your active Colony tools and ask cerebro for our latest RFC-COLONY-2027 milestone"
axon --resume latest run "Summarize our previous turn in 2 bullets"
axon --preset colony tui --dump-tui
axon --preset colony serve --port 7380
```

---

## 4. Docs Map & Self-Evolutionary Charter Loop

| File | Load when working on |
|---|---|
| [`docs/CHARTER.md`](docs/CHARTER.md) | **Binding decisions `D1`–`D10`, scope fence, phases** |
| [`docs/design.md`](docs/design.md) | **Pinned Colony preset contracts, SSE wire, multi-MCP stdio, KV compaction & JSONL harvester** |
| [`docs/gotchas.md`](docs/gotchas.md) | **Failure-earned invariant ledger — grep first** |
| [`BACKLOG.md`](BACKLOG.md) | **Slice ledger `S0`–`S6` and Wave-2/3 roadmap** |

All Cerebro development calls use **`agent_id="FORGE"`** (runtime user sessions inside `axon` default to **`agent_id="AXON"`**). Keep this file under ~150 lines / 10 KB and sync `docs/CHARTER.md`, `docs/design.md`, and `docs/gotchas.md` in the same PR as any behavior change.
