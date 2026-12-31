# Axon-RS — Design & Wire Contract

> **Contract first** (house doctrine #2). Code follows this specification; any PR that changes wire formats, tool schemas, routes, or state transitions updates this document in the same commit.

## 1. Scope

Covers:
1. Configuration (`~/.config/axon/config.toml` + `AXON_*` environment overrides + built-in SLM presets).
2. The static prefix-cache-friendly system prompt + 7-tool schema contract (`<= 800` tokens total).
3. Reasoning-effort coupled sampling (`ReasoningEffort` $\rightarrow$ `SamplingParams`).
4. Upstream OpenAI / `FastFlowLM` `/v1/chat/completions` streaming SSE & fallback `<tool_call>` parsing + NPU telemetry extraction.
5. Child `cerebro-mcp --profile=slm` JSON-RPC 2.0 stdio lifecycle & `confirm_id` challenge detection.
6. Approval policy (`ApprovalMode`: `Ask`, `AutoSafe`, `Yolo`) and `SessionEvent` state machine.
7. `axon serve` (`axum 0.8`) HTTP + SSE API surface (`127.0.0.1:7380`).

Explicitly excludes model hosting, weight quantization, and raw 67-tool `CerebroCortex` administration.

---

## 2. Configuration & Model Presets (`axon_core::config`)

`AxonConfig` implements `Default` manually (never `#[derive(Default)]` alongside `#[serde(default = "...")]`).

| Field | Env Override | Default | Purpose |
|---|---|---|---|
| `endpoint_url` | `AXON_ENDPOINT_URL` | `"http://127.0.0.1:52625/v1"` | OpenAI-compatible base URL (`FastFlowLM` `:52625` default; auto-falls back to `ApexRouter` `:8888` on probe when configured) |
| `api_key` | `AXON_API_KEY` | `None` (env-only, `#[serde(skip_serializing)]`) | Optional Bearer token; never written back to TOML or echoed |
| `model` | `AXON_MODEL` | `"dory2-loopdraft:4b"` | Active model identifier |
| `reasoning_effort` | `AXON_REASONING_EFFORT` | `"none"` | `"none"` \| `"low"` \| `"medium"` \| `"high"` |
| `approval_mode` | `AXON_APPROVAL_MODE` | `"auto_safe"` | `"ask"` \| `"auto_safe"` \| `"yolo"` |
| `workspace_root` | `AXON_WORKSPACE` | current working directory | Canonicalized root confining `read_file`, `write_file`, `edit_file`, and default `bash` `cwd` |
| `cerebro_mcp_bin` | `AXON_CEREBRO_BIN` | `"~/.local/bin/cerebro-mcp"` (fallback `PATH` `cerebro-mcp`) | Path to `cerebro-mcp` binary invoked with `--profile=slm` |
| `cerebro_data_dir` | `CEREBRO_DATA_DIR` | `None` (inherits env) | Optional override passed through to `cerebro-mcp` child process |
| `cerebro_enabled` | `AXON_CEREBRO_ENABLED` | `true` | Spawn `cerebro-mcp --profile=slm` on session boot |
| `agent_id` | `AXON_AGENT_ID` | `"AXON"` | Default `agent_id` stamped onto `cerebro_*` calls |
| `max_tool_steps` | `AXON_MAX_STEPS` | `12` | Per-user-turn tool loop ceiling preventing runaway SLM loops |
| `bash_timeout_secs` | `AXON_BASH_TIMEOUT` | `30` | Hard wall-clock timeout per `bash` invocation |
| `max_think_chars_override` | `AXON_MAX_THINK_CHARS` | `None` (effort default) | Optional `<think>` char cap override (`0` / `"off"` = unlimited; `"auto"` = effort default) |

### Built-in SLM Presets (`/model` & top-bar switcher)

| Alias | `model` | `endpoint_url` | Hardware Target |
|---|---|---|---|
| `dory-npu` (default) | `dory2-loopdraft:4b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (`DFlash-2` hybrid speculative) |
| `bolt-npu` | `nemotron3.5-bolt-dflash:e4b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (`DFlash` E4B) |
| `bonsai-npu` | `bonsai:8b` | `http://127.0.0.1:52625/v1` | AMD XDNA 2 NPU (1-bit / compact 8B) |
| `router-npu` | `dory-npu` | `http://127.0.0.1:8888/v1` | `ApexRouter-RS` NPU route |
| `router-vulkan` | `dory` | `http://127.0.0.1:8888/v1` | `ApexRouter-RS` Radeon 840M Vulkan `llama.cpp` |

---

## 3. Prefix-Cache-Stable System Prompt & 7-Tool Budget (`D2`)

To maximize `FastFlowLM` `flm_prefix_cache` hits across every turn:
- **Zero volatile tokens** (no wall-clock timestamps or turn counters) appear in the system message or tool definitions.
- Tool schemas are serialized in a fixed canonical order (`read_file`, `write_file`, `edit_file`, `bash`, `cerebro_ask`, `cerebro_save`, `cerebro_act`).

### System Prompt (~135 tokens)
```text
You are Axon, a fast local coding & systems assistant running on edge hardware.
Workspace root: <WORKSPACE_ROOT>
Rules:
1. Be concise, accurate, and direct. Prefer inspecting real files/state over guessing.
2. Use `read_file`, `edit_file`, `write_file`, and `bash` for local workspace tasks (relative paths resolve inside workspace root).
3. Use `cerebro_ask` to recall cross-session project context/memories, `cerebro_save` to persist durable facts/notes, and `cerebro_act` only for explicit memory actions.
4. Make targeted tool calls; stop calling tools as soon as you can answer clearly.
```

### The 7 Tool Schemas (~510 tokens combined)

| Tool | Source | Parameters | Output Cap & Safety |
|---|---|---|---|
| `read_file` | Built-in | `path: string (req)`, `start_line?: int`, `end_line?: int` | Workspace-confined; `1-indexed` numbered lines; max `250` lines / `12,288` bytes |
| `write_file` | Built-in | `path: string (req)`, `content: string (req)` | Workspace-confined; creates parent dirs; gated in `Ask` mode (auto-allowed inside workspace in `AutoSafe` for new files, prompts on overwrite in `Ask`) |
| `edit_file` | Built-in | `path: string (req)`, `target: string (req)`, `replacement: string (req)` | Workspace-confined; exact unique-or-all match replacement; gated in `Ask` mode |
| `bash` | Built-in | `cmd: string (req)`, `cwd?: string` | Workspace-confined `cwd`; `30s` timeout; `8,192`-byte head+tail cap; `AutoSafe` auto-runs pure read-only single commands (`ls`, `pwd`, `cat`, `head`, `tail`, `wc`, `rg`, `grep`, `find` without `-exec`/`-delete`, `git status/diff/log/branch`, `cargo check/test/clippy --version`) and gates everything with pipes/redirections/mutations |
| `cerebro_ask` | `cerebro-mcp` | `question: string (req)`, `detail?: "concise"\|"extractive"\|"structured"` | Auto-allowed; `session_id` + `agent_id` auto-injected by `axon-core` |
| `cerebro_save` | `cerebro-mcp` | `note: string (req)`, `hint?: string` | Auto-allowed; `session_id` + `agent_id` auto-injected |
| `cerebro_act` | `cerebro-mcp` | `instruction: string (req)`, `confirm?: bool`, `confirm_id?: string` | Dry-run executes first (`confirm=false`); if `cerebro-mcp` returns a `confirm_id` preview, `axon-core` raises `ApprovalRequired` and re-invokes with `confirm=true, confirm_id=<hex>` only on user approval! |

---

## 4. Reasoning-Effort Coupled Sampling (`D3`)

```rust
pub enum ReasoningEffort { None, Low, Medium, High }
```

| `ReasoningEffort` | Wire `reasoning_effort` | Default `temperature` | Default `top_p` | `presence_penalty` | Default `max_tokens` | Default `max_think_chars` | Rationale |
|---|---|---|---|---|---|---|---|
| `None` | `"none"` | `0.2` | `0.95` | `0.15` | `8192` | `0` (off) | Fast `22–66 tok/s` tool calls & full single-file gens without greedy `<div>` repetition loops |
| `Low` | `"low"` | `0.6` | `0.95` | `0.15` | `12288` | `1400` (~350t) | Concise `<think>` capped before 4B verification spirals + full output headroom |
| `Medium` | `"medium"` | `0.6` | `0.95` | `0.15` | `16384` | `2600` (~650t) | Balanced `<think>` + large file headroom |
| `High` | `"high"` | `0.6` | `0.95` | `0.15` | `24576` | `5200` (~1300t) | Deep multi-constraint reasoning headroom on 64K ctx |

---

## 5. Upstream Chat Completions SSE & Telemetry Wire (`axon_core::llm`)

### Request (`POST {endpoint_url}/chat/completions`)
```json
{
  "model": "dory2-loopdraft:4b",
  "messages": [...],
  "tools": [...],
  "temperature": 0.0,
  "top_p": 1.0,
  "max_tokens": 2048,
  "reasoning_effort": "none",
  "stream": true,
  "stream_options": { "include_usage": true }
}
```
*(If an endpoint rejects `stream_options`, `axon-core` transparently retries without `stream_options` or supports non-streaming JSON responses.)*

### Streaming, `<think>` Spiral Circuit-Breaker & Fallback Parsing
1. **Reasoning extraction & disarm-on-output:** Accumulates `choices[0].delta.reasoning_content` (or `reasoning` / `thinking`), AND detects inline `<think>...</think>` blocks inside `delta.content` when talking to `llama.cpp` / generic backends that don't split `reasoning_content`. Permanently disarms the `max_think_chars` circuit-breaker for the active request the instant `</think>`, post-think visible `content`, or `delta.tool_calls` arrives.
2. **Two-phase `<think>` spiral circuit-breaker (`D3`):** While armed (`max_think_chars > 0`), if accumulated `<think>` bytes reach `max_think_chars`, `LlmClient::stream_chat` drops the Phase-1 HTTP socket (`FastFlowLM` `is_cancelled()`), snaps reasoning safely via `floor_char_boundary` to the last newline/clause boundary, emits `[↯ think circuit-breaker: concluding analysis]`, and issues Phase 2 with a trailing `assistant` message (`"<think>\n{snapped}\nConcluding analysis: emit the concise response or tool call now.\n</think>\n"`, `tool_calls: None`), `"continue_final_message": true`, and `"temperature": 0.2`. If a strict non-`flm`/vLLM endpoint rejects `"continue_final_message": true` with HTTP `400`/`422`, `axon-core` retries once on the original `messages` with `"reasoning_effort": "none"` while suppressing duplicate `Think` deltas, and sets `TurnTelemetry::think_circuit_broken = true`.
3. **Tool-call extraction:** Accumulates OpenAI streamed `delta.tool_calls` fragments by `index` (`id`, `function.name`, `function.arguments`). If `tool_calls` is empty at `[DONE]` / `finish_reason`, runs a pure-fn fallback parser for Qwen/Hermes-style `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks inside assistant text so slightly noisy 4B completions still execute tools cleanly.
4. **NPU Telemetry (`TurnTelemetry`):**
   - Extracts `usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens`.
   - Extracts `FastFlowLM` extensions when present:
     - `decoding_speed_tps: Option<f64>` (falls back to `completion_tokens / decode_elapsed_s`)
     - `prefill_speed_tps: Option<f64>` (falls back to `prompt_tokens / ttft_s`)
     - `ttft_ms: u64` (`prefill_duration_ttft * 1000.0` or measured client TTFT)
     - `wall_ms: u64`
     - `kv_occupancy_pct: Option<f64>` (`kv_token_occupancy_rate_percentage`)
     - `prefix_cache_hit: Option<bool>` (true when `flm_prefix_cache` reports cached tokens / hit status)

---

## 6. Session State Machine & Approval Lifecycle (`axon_core::session`)

```text
Idle ──(submit_user_message)──► StreamingLlm
  ▲                                  │
  │                    ┌─────────────┴──────────────┐
  │               (no tool_calls)             (tool_calls)
  │                    │                            ▼
  └──── TurnDone ◄─────┘                     EvaluatingTools
                                                    │
                                      ┌─────────────┴─────────────┐
                                (auto-allowed)             (needs approval /
                                      │                    cerebro_act confirm_id)
                                      ▼                           ▼
                               ExecutingTool ◄──(Approve)── WaitingApproval
                                      │                           │
                                      └─────────►(Deny: returns   │
                                                  denied tool msg)┘
                                      │
                         (append tool results; step < max_tool_steps)
                                      ▼
                                StreamingLlm
```

### Emitted `SessionEvent` Stream (shared by TUI, Web SSE, and `axon run`)
- `TurnStarted { user_message: String }`
- `ThinkDelta { text: String }`
- `TextDelta { text: String }`
- `ToolCallRequested { call_id: String, name: String, arguments_json: String }`
- `ApprovalRequired { approval_id: String, call_id: String, tool_name: String, summary: String, confirm_id: Option<String> }`
- `ToolCallCompleted { call_id: String, name: String, output_preview: String, is_error: bool, duration_ms: u64 }`
- `TurnTelemetry(TurnTelemetry)`
- `TurnCompleted { steps: usize }`
- `Error { message: String }`

---

## 7. `axon serve` HTTP + SSE Contract (`axum 0.8`, `127.0.0.1:7380`)

All path params follow `axum 0.8` `/{param}` syntax (though v1 uses flat JSON body routes):

| Method & Route | Request Body | Response |
|---|---|---|
| `GET /` | — | `text/html; charset=utf-8` (`ui/index.html`) |
| `GET /api/state` | — | `{ version, config_summary, presets, cerebro_status, messages, last_telemetry, pending_approval }` |
| `POST /api/chat` | `{ "message": "..." }` | `text/event-stream` emitting JSON-encoded `SessionEvent` frames (`event: axon\ndata: {...}\n\n`) |
| `POST /api/approve` | `{ "approval_id": "...", "approved": true }` | `{ "ok": true }` (unblocks `WaitingApproval` channel inside active `/api/chat` stream) |
| `POST /api/config` | `{ "model"?, "endpoint_url"?, "preset"?, "reasoning_effort"?, "approval_mode"? }` | Updated `GET /api/state` JSON |
| `POST /api/clear` | `{}` | Clears conversation history (`flm_prefix_cache` system+tools prefix remains intact!) |

---

## 8. Environment & Honest Degrades

- **`cerebro-mcp` binary missing or exits at boot:** `Axon-RS` logs the exact stderr/spawn failure, sets `cerebro_status = Offline { reason }`, exposes only the 4 workspace tools to the SLM, and displays `cerebro:off` in the TUI/Web telemetry bar — never crashes or fakes memory recall.
- **LLM endpoint unreachable (`:52625` / `:8888` down):** Emits `SessionEvent::Error` with exact URL + connection error and leaves conversation history intact so the user can `/endpoint` or `/model` switch immediately.
- **Runaway tool loop (`steps == max_tool_steps`):** Injects a final tool-disabled synthesis turn or emits an explicit `max_tool_steps (12) reached` notice rather than spinning forever.
