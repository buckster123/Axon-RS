# Axon-RS ↯

**Ultra-lean pure-Rust agent harness (`ratatui` TUI + embedded `axum` Web UI) engineered specifically for `4B`–`8B` local NPU & edge reasoning models paired with [`CerebroCortex-RS`](https://github.com/buckster123/CerebroCortex-RS) 3-verb SLM memory.**

Frontier agent harnesses dump 15,000+ tokens of system instructions and dozens of verbose MCP schemas onto every turn — crushing 10W NPU prefill latency, starving KV cache, and confusing small reasoning models. **`Axon-RS`** flips the budget on its head:

- **~650-Token Prefix-Cache-Stable Contract:** Static ~135-token system prompt + **7 compact tools** (`read_file`, `write_file`, `edit_file`, `bash` + `cerebro_ask`, `cerebro_save`, `cerebro_act` via `cerebro-mcp --profile=slm`). Cold prefill finishes once in seconds on an AMD Krackan `XDNA 2` NPU, then hits `flm_prefix_cache` in **`~0.02 s`** on every follow-up turn.
- **4B Reasoning-Coupled 64K Sampling:** Automatically couples `reasoning_effort = none` with `temperature = 0.2, top_p = 0.95, presence_penalty = 0.15, max_tokens = 8192` (`22–66 tok/s` crisp tool calls & full single-file HTML/code gens without greedy `<div>` loops) and `low | medium | high` with `temperature = 0.6, top_p = 0.95, max_tokens = 12288..24576` + a mid-`<tool_call>` `length` circuit-breaker.
- **Live NPU Telemetry HUD:** Surfaces real-time `FastFlowLM` / OpenAI prefill `tok/s`, decode `tok/s`, TTFT, `flm_prefix_cache` HIT/MISS, and KV-cache occupancy right in the header bar.
- **Two Zero-Bloat Interactive Surfaces + Headless CLI in One Binary (`axon`):**
  - **`axon` / `axon tui`** — Crisp `ratatui` terminal chat UI with collapsible `<think>` & tool cards, hotkeys for model/effort switching, and inline `Y/N` approval for mutating `bash` and `cerebro_act` `confirm_id` challenges.
  - **`axon serve`** (`127.0.0.1:7380`) — Embedded `axum 0.8` single-file dark-terminal Web UI with live SSE streaming, one-click code copy, model/effort pills, and inline approval cards.
  - **`axon run "<prompt>"`** & **`axon tui --dump-tui "<prompt>"`** — Oneshot CLI execution and headless TUI frame rendering for scripting and automated verification.

---

## Quick Start

```bash
# Build & install ~/.local/bin/axon
./scripts/install-local.sh

# 1. Launch interactive terminal TUI (defaults to FastFlowLM :52625 dory2-loopdraft:4b)
axon

# 2. Launch embedded dark-terminal Web UI on http://127.0.0.1:7380
axon serve --port 7380

# 3. Run a headless oneshot task with Cerebro 3-verb recall + workspace tools
axon run "Ask cerebro for our latest XDNA 2 NPU benchmark numbers and summarize them"
```

## Built-in Model Presets

Switch live with `Ctrl+M` / `/model <preset>` in TUI or the top-bar selector in Web UI:

| Preset | Model ID | Endpoint | Target |
|---|---|---|---|
| `dory-npu` *(default)* | `dory2-loopdraft:4b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (`Dory2.0-4B-NPU2` `DFlash-2` hybrid) |
| `bolt-npu` | `nemotron3.5-bolt-dflash:e4b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (`Nemotron-3.5-Bolt` `DFlash`) |
| `bonsai-npu` | `bonsai:8b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (`Bonsai-8B`) |
| `router-npu` | `dory-npu` | `http://127.0.0.1:8888/v1` | `ApexRouter-RS` NPU route |
| `router-vulkan` | `dory` | `http://127.0.0.1:8888/v1` | `ApexRouter-RS` Radeon 840M Vulkan `llama.cpp` |

## Architecture

- [`docs/CHARTER.md`](docs/CHARTER.md) — Binding design decisions `D1`–`D8` and scope fence.
- [`docs/design.md`](docs/design.md) — Pinned 7-tool SLM prompt contract, SSE wire, `cerebro-mcp` stdio lifecycle, and approval state machine.
- [`docs/gotchas.md`](docs/gotchas.md) — Failure-earned SLM, NPU, MCP, `axum 0.8`, and `ratatui` invariants.

## License

MIT (`LICENSE`). Pure-Rust commercial-safe dependency tree (`rustls-tls`, zero copyleft crates).
