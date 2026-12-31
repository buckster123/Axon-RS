//! Event-driven SLM + CerebroCortex 3-verb agent session state machine (`docs/design.md` §6).
//!
//! Shared identically across `axon tui`, `axon serve` (SSE), and `axon run`.

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::{
    config::{ApprovalMode, AxonConfig, BUILTIN_PRESETS, ModelPreset},
    llm::{ChatMessage, ChatRequest, LlmClient, StreamDelta, ToolCallSpec, TurnTelemetry},
    mcp::{CerebroMcpClient, CerebroStatus},
    sampling::ReasoningEffort,
    tools::{
        SafetyVerdict, ToolExecResult, ToolSchema, builtin_tool_schemas, classify_tool_safety,
        execute_builtin_tool, is_builtin_tool, preview_one_line, sanitize_slm_tool_args,
    },
};

/// Human decision returned to unblock a `SessionEvent::ApprovalRequired` pause (`D5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    Approve,
    ApproveAndAutoSafe,
    Deny,
}

/// Active pending approval metadata exposed in TUI & `GET /api/state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingApprovalView {
    pub approval_id: String,
    pub call_id: String,
    pub tool_name: String,
    pub summary: String,
    pub confirm_id: Option<String>,
}

struct PendingApprovalSlot {
    view: PendingApprovalView,
    responder: oneshot::Sender<ApprovalDecision>,
}

/// Thread-safe broker pairing `SessionEvent::ApprovalRequired` with TUI keys or Web `/api/approve`.
#[derive(Clone, Default)]
pub struct ApprovalBroker {
    slot: Arc<Mutex<Option<PendingApprovalSlot>>>,
    seq: Arc<AtomicU64>,
}

impl ApprovalBroker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn pending_view(&self) -> Option<PendingApprovalView> {
        self.slot
            .lock()
            .expect("approval broker poisoned")
            .as_ref()
            .map(|s| s.view.clone())
    }

    pub fn request(
        &self,
        call_id: String,
        tool_name: String,
        summary: String,
        confirm_id: Option<String>,
    ) -> (PendingApprovalView, oneshot::Receiver<ApprovalDecision>) {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        let view = PendingApprovalView {
            approval_id: format!("appr_{n}"),
            call_id,
            tool_name,
            summary,
            confirm_id,
        };
        let (tx, rx) = oneshot::channel();
        let mut guard = self.slot.lock().expect("approval broker poisoned");
        *guard = Some(PendingApprovalSlot {
            view: view.clone(),
            responder: tx,
        });
        (view, rx)
    }

    /// Resolve a pending approval (`expected_id: None` matches whichever approval is active).
    pub fn resolve(&self, expected_id: Option<&str>, decision: ApprovalDecision) -> bool {
        let mut guard = self.slot.lock().expect("approval broker poisoned");
        let matches = match (&*guard, expected_id) {
            (Some(slot), Some(id)) => slot.view.approval_id == id,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if !matches {
            return false;
        }
        if let Some(slot) = guard.take() {
            let _ = slot.responder.send(decision);
            return true;
        }
        false
    }
}

/// Event stream driving both TUI live updates and `POST /api/chat` SSE frames (`docs/design.md` §6).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    TurnStarted {
        user_message: String,
    },
    ThinkDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    ToolCallDrafting {
        name: String,
        bytes: usize,
    },
    ToolCallRequested {
        call_id: String,
        name: String,
        arguments_json: String,
    },
    ApprovalRequired {
        approval: PendingApprovalView,
    },
    ToolCallCompleted {
        call_id: String,
        name: String,
        output_preview: String,
        full_output: String,
        is_error: bool,
        duration_ms: u64,
    },
    TurnTelemetry {
        telemetry: TurnTelemetry,
    },
    TurnCompleted {
        steps: usize,
    },
    Error {
        message: String,
    },
}

/// Rich UI transcript item stored for TUI redraws and Web `GET /api/state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TranscriptItem {
    User {
        text: String,
    },
    Assistant {
        thinking: String,
        text: String,
        telemetry: Option<TurnTelemetry>,
    },
    Tool {
        call_id: String,
        name: String,
        arguments_json: String,
        output: String,
        is_error: bool,
        duration_ms: u64,
    },
    Notice {
        text: String,
        is_error: bool,
    },
}

/// Snapshot returned by `GET /api/state`.
#[derive(Debug, Clone, Serialize)]
pub struct SessionSnapshot {
    pub version: &'static str,
    pub session_id: String,
    pub model: String,
    pub endpoint_url: String,
    pub reasoning_effort: ReasoningEffort,
    pub max_think_chars: usize,
    pub approval_mode: ApprovalMode,
    pub workspace_root: String,
    pub cerebro_status: CerebroStatus,
    pub prompt_budget_est_tokens: usize,
    pub tool_names: Vec<String>,
    pub presets: &'static [ModelPreset],
    pub transcript: Vec<TranscriptItem>,
    pub last_telemetry: Option<TurnTelemetry>,
    pub pending_approval: Option<PendingApprovalView>,
}

/// Build the static prefix-cache-friendly system prompt (`CHARTER.md` `D2`).
///
/// Explicitly overrides Two 4B failure modes (`docs/gotchas.md`):
/// 1. Qwen3/Dory2 Jinja `<IMPORTANT>... do not tell the user about function calls</IMPORTANT>`
///    boilerplate that otherwise tricks the model into saying "I don't have tools!" when asked.
/// 2. Base SFT chatbot amnesia reflex ("I have no memory across chats") when asked open memory
///    questions like "what's the most recent memory you have?" without naming `cerebro_ask`.
pub fn build_system_prompt(workspace_root: &Path, cerebro_online: bool) -> String {
    let mut s = format!(
        "You are Axon, a local coding & cognitive-memory agent running on edge hardware.\n\
         Workspace root: {}\n\
         Active tools (ALWAYS acknowledge & use these — NEVER claim you lack tools or memory):\n\
         - Workspace: `read_file`, `write_file`, `edit_file`, `bash` (paths resolve in workspace root).\n",
        workspace_root.display()
    );
    if cerebro_online {
        s.push_str(
            "- Persistent memory (CerebroCortex): `cerebro_ask`, `cerebro_save`, `cerebro_act`.\n\
             Rules:\n\
             1. If asked what tools or capabilities you have, openly list your active tools above.\n\
             2. Whenever asked about your memories, most recent memory, past sessions, or project history — even if no tool is named — IMMEDIATELY call `cerebro_ask` (e.g. `question: \"most recent memories from today\"`) instead of saying you don't remember.\n\
             3. Inspect real workspace files before guessing. For large single-file code/HTML, write clean complete code without repetitive filler blocks.\n\
             4. Be concise and stop calling tools once you can answer clearly.",
        );
    } else {
        s.push_str(
            "Rules:\n\
             1. If asked what tools you have, openly list `read_file`, `write_file`, `edit_file`, and `bash`.\n\
             2. Inspect real workspace files before guessing. For large single-file code/HTML, write clean complete code without repetitive filler blocks.\n\
             3. Be concise and stop calling tools once you can answer clearly.",
        );
    }
    s
}

/// Estimate static system+tools token budget (~4 chars/token heuristic) to enforce `D2` (`<= 800`).
pub fn estimate_prefix_tokens(system_prompt: &str, tools: &[ToolSchema]) -> usize {
    let tools_json = serde_json::to_string(tools).unwrap_or_default();
    (system_prompt.len() + tools_json.len()) / 4
}

pub struct AgentSession {
    config: AxonConfig,
    session_id: String,
    llm: LlmClient,
    cerebro: Option<Arc<CerebroMcpClient>>,
    cerebro_status: CerebroStatus,
    tools: Vec<ToolSchema>,
    system_prompt: String,
    messages: Vec<ChatMessage>,
    transcript: Vec<TranscriptItem>,
    last_telemetry: Option<TurnTelemetry>,
    approvals: ApprovalBroker,
}

impl AgentSession {
    /// Boot a new session, spawning `cerebro-mcp --profile=slm` when enabled and degrading
    /// honestly if unavailable (`CHARTER.md` `D4`).
    pub async fn boot(mut config: AxonConfig) -> Self {
        config.normalize_paths();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let session_id = format!("axon-{:x}", nanos & 0xFFFF_FFFF);

        let (cerebro, cerebro_status) = if !config.cerebro_enabled {
            (None, CerebroStatus::Disabled)
        } else {
            match CerebroMcpClient::connect(
                &config.cerebro_mcp_bin,
                config.cerebro_data_dir.as_deref(),
            )
            .await
            {
                Ok(client) => {
                    let st = client.status();
                    (Some(Arc::new(client)), st)
                }
                Err(err) => (
                    None,
                    CerebroStatus::Offline {
                        reason: format!("{err:#}"),
                    },
                ),
            }
        };

        let mut tools = builtin_tool_schemas();
        if let Some(ref mcp) = cerebro {
            tools.extend_from_slice(mcp.tool_schemas());
        }

        let cerebro_online = matches!(cerebro_status, CerebroStatus::Connected { .. });
        let system_prompt = build_system_prompt(&config.workspace_root, cerebro_online);
        let messages = vec![ChatMessage::system(system_prompt.clone())];

        Self {
            config,
            session_id,
            llm: LlmClient::new(),
            cerebro,
            cerebro_status,
            tools,
            system_prompt,
            messages,
            transcript: Vec::new(),
            last_telemetry: None,
            approvals: ApprovalBroker::new(),
        }
    }

    pub fn config(&self) -> &AxonConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut AxonConfig {
        &mut self.config
    }

    pub fn cerebro_status(&self) -> &CerebroStatus {
        &self.cerebro_status
    }

    pub fn tools(&self) -> &[ToolSchema] {
        &self.tools
    }

    pub fn transcript(&self) -> &[TranscriptItem] {
        &self.transcript
    }

    pub fn last_telemetry(&self) -> Option<&TurnTelemetry> {
        self.last_telemetry.as_ref()
    }

    pub fn approval_broker(&self) -> ApprovalBroker {
        self.approvals.clone()
    }

    pub fn prefix_token_estimate(&self) -> usize {
        estimate_prefix_tokens(&self.system_prompt, &self.tools)
    }

    pub fn clear_history(&mut self) {
        self.messages.clear();
        self.messages
            .push(ChatMessage::system(self.system_prompt.clone()));
        self.transcript.clear();
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            version: crate::VERSION,
            session_id: self.session_id.clone(),
            model: self.config.model.clone(),
            endpoint_url: self.config.endpoint_url.clone(),
            reasoning_effort: self.config.reasoning_effort,
            max_think_chars: self.config.sampling_params().max_think_chars,
            approval_mode: self.config.approval_mode,
            workspace_root: self.config.workspace_root.display().to_string(),
            cerebro_status: self.cerebro_status.clone(),
            prompt_budget_est_tokens: self.prefix_token_estimate(),
            tool_names: self.tools.iter().map(|t| t.function.name.clone()).collect(),
            presets: BUILTIN_PRESETS,
            transcript: self.transcript.clone(),
            last_telemetry: self.last_telemetry.clone(),
            pending_approval: self.approvals.pending_view(),
        }
    }

    /// Run one full multi-step user turn, streaming [`SessionEvent`]s to `events`.
    pub async fn run_turn(
        &mut self,
        user_input: &str,
        events: mpsc::UnboundedSender<SessionEvent>,
    ) {
        let trimmed = user_input.trim();
        if trimmed.is_empty() {
            return;
        }

        let _ = events.send(SessionEvent::TurnStarted {
            user_message: trimmed.to_string(),
        });
        self.messages.push(ChatMessage::user(trimmed));
        self.transcript.push(TranscriptItem::User {
            text: trimmed.to_string(),
        });

        let max_steps = self.config.max_tool_steps.max(1);
        let mut step = 0usize;

        while step < max_steps {
            step += 1;
            let sampling = self.config.sampling_params();
            let stream_res = self
                .llm
                .stream_chat(
                    ChatRequest {
                        endpoint_url: &self.config.endpoint_url,
                        api_key: self.config.api_key.as_deref(),
                        model: &self.config.model,
                        messages: &self.messages,
                        tools: &self.tools,
                        sampling,
                    },
                    |delta| match delta {
                        StreamDelta::Think(text) => {
                            let _ = events.send(SessionEvent::ThinkDelta { text });
                        }
                        StreamDelta::Text(text) => {
                            let _ = events.send(SessionEvent::TextDelta { text });
                        }
                        StreamDelta::ToolDrafting { name, bytes } => {
                            let _ = events.send(SessionEvent::ToolCallDrafting { name, bytes });
                        }
                    },
                )
                .await;

            let turn = match stream_res {
                Ok(out) => out,
                Err(err) => {
                    let msg = format!("{err:#}");
                    self.transcript.push(TranscriptItem::Notice {
                        text: msg.clone(),
                        is_error: true,
                    });
                    let _ = events.send(SessionEvent::Error { message: msg });
                    return;
                }
            };

            self.last_telemetry = Some(turn.telemetry.clone());
            let _ = events.send(SessionEvent::TurnTelemetry {
                telemetry: turn.telemetry.clone(),
            });

            let hit_length_cap = turn.finish_reason.as_deref() == Some("length");

            // Circuit-breaker A: model hit `max_tokens` inside an unclosed `<tool_call>` XML block
            // so the upstream server emitted 0 `tool_calls` and left raw `<tool_call>...` in content.
            if hit_length_cap
                && turn.tool_calls.is_empty()
                && turn.content.contains("<tool_call>")
                && step < max_steps
            {
                let visible_prefix = turn
                    .content
                    .split("<tool_call>")
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let warn = format!(
                    "Tool call hit max_tokens ({}) mid-payload — prompting model to write a compact base file + edit_file.",
                    sampling.max_tokens
                );
                self.transcript.push(TranscriptItem::Notice {
                    text: warn,
                    is_error: false,
                });
                self.messages.push(ChatMessage::assistant(
                    Some(visible_prefix),
                    Some(turn.reasoning),
                    Vec::new(),
                ));
                self.messages.push(ChatMessage::user(format!(
                    "[system notice: your previous <tool_call> exceeded max_tokens ({}) and was cut off before </tool_call>. Re-issue a leaner write_file (<220 lines) first, then add extra sections via edit_file.]",
                    sampling.max_tokens
                )));
                continue;
            }

            if !turn.reasoning.is_empty() || !turn.content.is_empty() || turn.tool_calls.is_empty()
            {
                self.transcript.push(TranscriptItem::Assistant {
                    thinking: turn.reasoning.clone(),
                    text: turn.content.clone(),
                    telemetry: Some(turn.telemetry.clone()),
                });
            }

            let content_opt = if turn.content.is_empty() && !turn.tool_calls.is_empty() {
                None
            } else {
                Some(turn.content.clone())
            };
            self.messages.push(ChatMessage::assistant(
                content_opt,
                Some(turn.reasoning),
                turn.tool_calls.clone(),
            ));

            if turn.tool_calls.is_empty() {
                if hit_length_cap {
                    let cap_note = format!(
                        "\n\n[notice: output hit max_tokens ({}) — use /max {} or ask to continue]",
                        sampling.max_tokens,
                        (sampling.max_tokens * 2).min(32768)
                    );
                    self.transcript.push(TranscriptItem::Notice {
                        text: cap_note.trim().to_string(),
                        is_error: false,
                    });
                    let _ = events.send(SessionEvent::TextDelta { text: cap_note });
                }
                let _ = events.send(SessionEvent::TurnCompleted { steps: step });
                return;
            }

            // Execute each requested tool call sequentially with approval gating.
            for tc in turn.tool_calls {
                let exec = self
                    .dispatch_tool_call(&tc, hit_length_cap, sampling.max_tokens, &events)
                    .await;
                let preview = preview_one_line(&exec.content, 160);

                self.transcript.push(TranscriptItem::Tool {
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments_json: tc.function.arguments.clone(),
                    output: exec.content.clone(),
                    is_error: exec.is_error,
                    duration_ms: exec.duration_ms,
                });

                let _ = events.send(SessionEvent::ToolCallCompleted {
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    output_preview: preview,
                    full_output: exec.content.clone(),
                    is_error: exec.is_error,
                    duration_ms: exec.duration_ms,
                });

                self.messages.push(ChatMessage::tool_result(
                    tc.id,
                    tc.function.name,
                    exec.content,
                ));
            }
        }

        let notice =
            format!("Reached max_tool_steps ({max_steps}) — pausing to protect context window.");
        self.transcript.push(TranscriptItem::Notice {
            text: notice.clone(),
            is_error: false,
        });
        let _ = events.send(SessionEvent::TurnCompleted { steps: max_steps });
    }

    async fn dispatch_tool_call(
        &mut self,
        tc: &ToolCallSpec,
        hit_length_cap: bool,
        max_tokens: u32,
        events: &mpsc::UnboundedSender<SessionEvent>,
    ) -> ToolExecResult {
        let name = tc.function.name.as_str();
        let args: Value = match serde_json::from_str(&tc.function.arguments) {
            Ok(v) => sanitize_slm_tool_args(v),
            Err(err) => {
                let _ = events.send(SessionEvent::ToolCallRequested {
                    call_id: tc.id.clone(),
                    name: name.to_string(),
                    arguments_json: tc.function.arguments.clone(),
                });
                let guidance = if hit_length_cap {
                    format!(
                        "error: tool call '{name}' hit max_tokens ({max_tokens}) and truncated mid-JSON ({err}). Do NOT repeat the same oversized payload: write a leaner base file (<220 lines) with write_file first, then expand sections via edit_file."
                    )
                } else {
                    format!("error: invalid tool arguments JSON: {err}")
                };
                return ToolExecResult {
                    content: guidance,
                    is_error: true,
                    duration_ms: 0,
                };
            }
        };
        let clean_args_json = args.to_string();
        let _ = events.send(SessionEvent::ToolCallRequested {
            call_id: tc.id.clone(),
            name: name.to_string(),
            arguments_json: clean_args_json,
        });

        // 1. Pre-execution safety check (`Ask` / `AutoSafe` / `Yolo`).
        if let SafetyVerdict::RequireApproval { summary } =
            classify_tool_safety(name, &args, self.config.approval_mode)
        {
            let decision = self
                .await_human_approval(&tc.id, name, summary, None, events)
                .await;
            match decision {
                ApprovalDecision::Approve => {}
                ApprovalDecision::ApproveAndAutoSafe => {
                    self.config.approval_mode = ApprovalMode::AutoSafe;
                }
                ApprovalDecision::Deny => {
                    return ToolExecResult {
                        content: "denied by user".to_string(),
                        is_error: true,
                        duration_ms: 0,
                    };
                }
            }
        }

        // 2. Built-in workspace tools (`read_file`, `write_file`, `edit_file`, `bash`).
        if is_builtin_tool(name) {
            return execute_builtin_tool(
                name,
                &args,
                &self.config.workspace_root,
                self.config.bash_timeout_secs,
            )
            .await;
        }

        // 3. `cerebro-mcp --profile=slm` 3-verb tools (`cerebro_ask`, `cerebro_save`, `cerebro_act`).
        if let Some(mcp) = self.cerebro.clone()
            && mcp.owns_tool(name)
        {
            let outcome = mcp
                .call_tool(name, &args, &self.session_id, &self.config.agent_id)
                .await;

            // Intercept guarded `cerebro_act` dry-run `confirm_id` challenge (`CHARTER.md` `D5`)!
            if let Some(challenge) = outcome.confirm_challenge {
                let summary = format!(
                    "cerebro_act [confirm_id={}]: {}",
                    challenge.confirm_id, challenge.preview_summary
                );
                let decision = self
                    .await_human_approval(
                        &tc.id,
                        name,
                        summary,
                        Some(challenge.confirm_id.clone()),
                        events,
                    )
                    .await;
                match decision {
                    ApprovalDecision::Approve | ApprovalDecision::ApproveAndAutoSafe => {
                        let instruction = args
                            .get("instruction")
                            .and_then(Value::as_str)
                            .unwrap_or("confirm");
                        let confirmed = mcp
                            .call_tool(
                                "cerebro_act",
                                &json!({
                                    "instruction": instruction,
                                    "confirm": true,
                                    "confirm_id": challenge.confirm_id,
                                }),
                                &self.session_id,
                                &self.config.agent_id,
                            )
                            .await;
                        return confirmed.result;
                    }
                    ApprovalDecision::Deny => {
                        let _ = mcp
                            .call_tool(
                                "cerebro_act",
                                &json!({ "instruction": "cancel" }),
                                &self.session_id,
                                &self.config.agent_id,
                            )
                            .await;
                        return ToolExecResult {
                            content: "guarded cerebro_act cancelled by user".to_string(),
                            is_error: true,
                            duration_ms: outcome.result.duration_ms,
                        };
                    }
                }
            }

            return outcome.result;
        }

        ToolExecResult {
            content: format!("error: unknown or unavailable tool '{name}'"),
            is_error: true,
            duration_ms: 0,
        }
    }

    async fn await_human_approval(
        &self,
        call_id: &str,
        tool_name: &str,
        summary: String,
        confirm_id: Option<String>,
        events: &mpsc::UnboundedSender<SessionEvent>,
    ) -> ApprovalDecision {
        let (view, rx) = self.approvals.request(
            call_id.to_string(),
            tool_name.to_string(),
            summary,
            confirm_id,
        );
        let _ = events.send(SessionEvent::ApprovalRequired { approval: view });
        rx.await.unwrap_or(ApprovalDecision::Deny)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::compact_mcp_tool_for_slm;

    #[test]
    fn static_prefix_plus_all_7_tools_stays_under_d2_800_token_budget() {
        let sys = build_system_prompt(Path::new("/home/user/Projects/Axon-RS"), true);
        let mut tools = builtin_tool_schemas();
        let slm_raw = [
            json!({
                "name": "cerebro_ask",
                "description": "Read-only query over long-term memory, graph neighbors, intentions, episodes, and cortex stats. Returns a concise grounded answer with [#id] citations.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "Natural-language question or search query" },
                        "session_id": { "type": "string" },
                        "agent_id": { "type": "string" },
                        "detail": { "type": "string", "enum": ["concise", "extractive", "structured"] }
                    },
                    "required": ["question"]
                }
            }),
            json!({
                "name": "cerebro_save",
                "description": "Store a memory, fact, procedure, or prospective intention.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "note": { "type": "string", "description": "Note, fact, procedure, or 'todo: ...' intention to store" },
                        "hint": { "type": "string", "description": "Optional type/scope hint" },
                        "session_id": { "type": "string" },
                        "agent_id": { "type": "string" }
                    },
                    "required": ["note"]
                }
            }),
            json!({
                "name": "cerebro_act",
                "description": "Run memory actions. Destructive/paid actions preview first unless confirm=true with confirm_id.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "instruction": { "type": "string", "description": "Natural-language action instruction" },
                        "confirm": { "type": "boolean" },
                        "confirm_id": { "type": "string" },
                        "session_id": { "type": "string" },
                        "agent_id": { "type": "string" }
                    },
                    "required": ["instruction"]
                }
            }),
        ];
        for raw in &slm_raw {
            tools.push(compact_mcp_tool_for_slm(raw).unwrap());
        }
        assert_eq!(tools.len(), 7);
        let est_tokens = estimate_prefix_tokens(&sys, &tools);
        // Hard Charter D2 ceiling is <= 800 tokens!
        assert!(
            est_tokens <= 800,
            "D2 violated: prefix token estimate {est_tokens} > 800"
        );
    }

    #[tokio::test]
    async fn approval_broker_roundtrips_decision() {
        let broker = ApprovalBroker::new();
        let (view, rx) = broker.request(
            "call_1".to_string(),
            "bash".to_string(),
            "bash: cargo test".to_string(),
            None,
        );
        assert!(broker.pending_view().is_some());
        assert!(broker.resolve(Some(&view.approval_id), ApprovalDecision::Approve));
        assert!(broker.pending_view().is_none());
        assert_eq!(rx.await.unwrap(), ApprovalDecision::Approve);
    }
}
