//! `ratatui` terminal chat TUI + headless `--dump-tui` frame snapshot (`CHARTER.md` `D7`).
//!
//! Invariant (`docs/gotchas.md`): uses single-cell (`unicode-width == 1`) glyphs ONLY
//! (`↯`, `▸`, `▾`, `✓`, `✗`, `●`) so box borders align cleanly in terminals and snapshots.

use std::{io, time::Duration};

use anyhow::Result;
use axon_core::{
    AgentSession, ApprovalBroker, ApprovalDecision, ApprovalMode, PendingApprovalView,
    ReasoningEffort, SessionEvent, TranscriptItem, TurnTelemetry,
};
use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Frame, Terminal,
    backend::{CrosstermBackend, TestBackend},
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
};
use tokio::sync::mpsc;

/// Pure UI view state shared between interactive terminal rendering and `--dump-tui`.
pub struct TuiViewState {
    pub model: String,
    pub endpoint_url: String,
    pub effort: ReasoningEffort,
    pub approval_mode: ApprovalMode,
    pub cerebro_badge: String,
    pub prefix_tokens: usize,
    pub tool_count: usize,
    pub transcript: Vec<TranscriptItem>,
    pub live_thinking: String,
    pub live_text: String,
    pub active_tool: Option<String>,
    pub last_telemetry: Option<TurnTelemetry>,
    pub pending_approval: Option<PendingApprovalView>,
    pub input: String,
    pub busy: bool,
    pub show_thinking: bool,
    pub show_tool_details: bool,
    pub scroll_from_bottom: u16,
    pub status_hint: String,
}

impl TuiViewState {
    pub fn from_session(session: &AgentSession) -> Self {
        Self {
            model: session.config().model.clone(),
            endpoint_url: session.config().endpoint_url.clone(),
            effort: session.config().reasoning_effort,
            approval_mode: session.config().approval_mode,
            cerebro_badge: session.sidecar_badge(),
            prefix_tokens: session.prefix_token_estimate(),
            tool_count: session.tools().len(),
            transcript: session.transcript().to_vec(),
            live_thinking: String::new(),
            live_text: String::new(),
            active_tool: None,
            last_telemetry: session.last_telemetry().cloned(),
            pending_approval: None,
            input: String::new(),
            busy: false,
            show_thinking: false,
            show_tool_details: false,
            scroll_from_bottom: 0,
            status_hint:
                "Enter:send · Ctrl+M:model · Ctrl+E:effort · Ctrl+G:gate · Ctrl+T:think · Ctrl+O:tools · /help"
                    .to_string(),
        }
    }

    pub fn apply_event(&mut self, ev: SessionEvent) {
        match ev {
            SessionEvent::TurnStarted { user_message } => {
                self.busy = true;
                self.live_thinking.clear();
                self.live_text.clear();
                self.active_tool = None;
                self.scroll_from_bottom = 0;
                self.transcript
                    .push(TranscriptItem::User { text: user_message });
            }
            SessionEvent::ContextCompacted {
                anchor_id,
                evicted_turns,
                before_est_tokens,
                after_est_tokens,
            } => {
                self.transcript.push(TranscriptItem::Notice {
                    text: format!(
                        "Compacted {evicted_turns} turns -> anchor [#{anchor_id}] ({before_est_tokens} -> ~{after_est_tokens} tok)"
                    ),
                    is_error: false,
                });
            }
            SessionEvent::ThinkDelta { text } => {
                self.live_thinking.push_str(&text);
            }
            SessionEvent::TextDelta { text } => {
                self.live_text.push_str(&text);
            }
            SessionEvent::ToolCallDrafting { name, bytes } => {
                self.active_tool =
                    Some(format!("drafting {name}… {:.1} KB", bytes as f64 / 1024.0));
            }
            SessionEvent::ToolCallRequested {
                name,
                arguments_json,
                ..
            } => {
                self.flush_live_assistant();
                self.active_tool = Some(format!("{name}({arguments_json})"));
            }
            SessionEvent::ApprovalRequired { approval } => {
                self.pending_approval = Some(approval);
            }
            SessionEvent::ToolCallCompleted {
                call_id,
                name,
                full_output,
                is_error,
                duration_ms,
                ..
            } => {
                let args = self.active_tool.take().unwrap_or_else(|| name.clone());
                self.pending_approval = None;
                self.transcript.push(TranscriptItem::Tool {
                    call_id,
                    name,
                    arguments_json: args,
                    output: full_output,
                    is_error,
                    duration_ms,
                });
            }
            SessionEvent::TurnTelemetry { telemetry } => {
                self.last_telemetry = Some(telemetry);
            }
            SessionEvent::TurnCompleted { .. } => {
                self.flush_live_assistant();
                self.active_tool = None;
                self.pending_approval = None;
                self.busy = false;
            }
            SessionEvent::Error { message } => {
                self.flush_live_assistant();
                self.active_tool = None;
                self.pending_approval = None;
                self.busy = false;
                self.transcript.push(TranscriptItem::Notice {
                    text: message,
                    is_error: true,
                });
            }
        }
    }

    fn flush_live_assistant(&mut self) {
        let thinking = self.live_thinking.trim().to_string();
        let text = self.live_text.trim().to_string();
        if !thinking.is_empty() || !text.is_empty() {
            self.transcript.push(TranscriptItem::Assistant {
                thinking,
                text,
                telemetry: self.last_telemetry.clone(),
            });
        }
        self.live_thinking.clear();
        self.live_text.clear();
    }
}

enum WorkerCmd {
    Prompt(String),
    Slash(SlashAction),
}

enum SlashAction {
    CycleModel,
    SetModel(String),
    SetEndpoint(String),
    CycleEffort,
    SetEffort(ReasoningEffort),
    CycleGate,
    SetGate(ApprovalMode),
    SetMaxTokens(Option<u32>),
    SetMaxThinkChars(Option<usize>),
    SetTemp(Option<f32>),
    Compact,
    Clear,
}

enum WorkerReply {
    Synced(Box<SnapshotSync>),
    Notice(String, bool),
}

struct SnapshotSync {
    model: String,
    endpoint_url: String,
    effort: ReasoningEffort,
    approval_mode: ApprovalMode,
    cerebro_badge: String,
    prefix_tokens: usize,
    tool_count: usize,
    transcript: Vec<TranscriptItem>,
    last_telemetry: Option<TurnTelemetry>,
}

impl SnapshotSync {
    fn capture(s: &AgentSession) -> Self {
        Self {
            model: s.config().model.clone(),
            endpoint_url: s.config().endpoint_url.clone(),
            effort: s.config().reasoning_effort,
            approval_mode: s.config().approval_mode,
            cerebro_badge: s.sidecar_badge(),
            prefix_tokens: s.prefix_token_estimate(),
            tool_count: s.tools().len(),
            transcript: s.transcript().to_vec(),
            last_telemetry: s.last_telemetry().cloned(),
        }
    }

    fn apply_to(self, ui: &mut TuiViewState) {
        ui.model = self.model;
        ui.endpoint_url = self.endpoint_url;
        ui.effort = self.effort;
        ui.approval_mode = self.approval_mode;
        ui.cerebro_badge = self.cerebro_badge;
        ui.prefix_tokens = self.prefix_tokens;
        ui.tool_count = self.tool_count;
        ui.transcript = self.transcript;
        ui.last_telemetry = self.last_telemetry;
    }
}

/// Render a deterministic plain-text frame of `TuiViewState` via `ratatui::backend::TestBackend`.
pub fn render_frame_to_string(ui: &TuiViewState, width: u16, height: u16) -> Result<String> {
    let backend = TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend)?;
    terminal.draw(|f| draw_ui(f, ui))?;
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        let mut row = String::new();
        for x in 0..buf.area.width {
            row.push_str(buf[(x, y)].symbol());
        }
        out.push_str(row.trim_end());
        out.push('\n');
    }
    Ok(out)
}

/// Run an interactive `ratatui` terminal session.
pub async fn run_interactive_tui(mut session: AgentSession) -> Result<()> {
    let mut ui = TuiViewState::from_session(&session);
    let approvals: ApprovalBroker = session.approval_broker();

    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<WorkerCmd>();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<SessionEvent>();
    let (reply_tx, mut reply_rx) = mpsc::unbounded_channel::<WorkerReply>();

    tokio::spawn(async move {
        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                WorkerCmd::Prompt(prompt) => {
                    session.run_turn(&prompt, ev_tx.clone()).await;
                    let _ = reply_tx.send(WorkerReply::Synced(Box::new(SnapshotSync::capture(
                        &session,
                    ))));
                }
                WorkerCmd::Slash(act) => {
                    match act {
                        SlashAction::CycleModel => {
                            let preset = session.config_mut().cycle_preset();
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!(
                                    "Switched model -> {} ({} @ {})",
                                    preset.alias, preset.model, preset.endpoint_url
                                ),
                                false,
                            ));
                        }
                        SlashAction::SetModel(name) => {
                            session.config_mut().apply_preset_or_model(&name);
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!(
                                    "Model -> {} ({})",
                                    session.config().model,
                                    session.config().endpoint_url
                                ),
                                false,
                            ));
                        }
                        SlashAction::SetEndpoint(url) => {
                            session.config_mut().endpoint_url =
                                url.trim().trim_end_matches('/').to_string();
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!("Endpoint -> {}", session.config().endpoint_url),
                                false,
                            ));
                        }
                        SlashAction::CycleEffort => {
                            let next = session.config().reasoning_effort.next();
                            session.config_mut().reasoning_effort = next;
                        }
                        SlashAction::SetEffort(e) => {
                            session.config_mut().reasoning_effort = e;
                        }
                        SlashAction::CycleGate => {
                            let next = session.config().approval_mode.next();
                            session.config_mut().approval_mode = next;
                        }
                        SlashAction::SetGate(g) => {
                            session.config_mut().approval_mode = g;
                        }
                        SlashAction::SetMaxTokens(mt) => {
                            session.config_mut().max_tokens_override = mt;
                            let active = session.config().sampling_params().max_tokens;
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!("max_tokens -> {active}"),
                                false,
                            ));
                        }
                        SlashAction::SetMaxThinkChars(mtc) => {
                            session.config_mut().max_think_chars_override = mtc;
                            let active = session.config().sampling_params().max_think_chars;
                            let label = if active == 0 {
                                "unlimited (0)".to_string()
                            } else {
                                format!("{active} chars")
                            };
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!("max_think_chars -> {label}"),
                                false,
                            ));
                        }
                        SlashAction::SetTemp(t) => {
                            session.config_mut().temperature_override = t;
                            let active = session.config().sampling_params().temperature;
                            let _ = reply_tx.send(WorkerReply::Notice(
                                format!("temperature -> {active:.2}"),
                                false,
                            ));
                        }
                        SlashAction::Compact => {
                            if session.compact_context(true, None).await.is_none() {
                                let _ = reply_tx.send(WorkerReply::Notice(
                                    "Nothing to compact yet (fewer than 3 complete turns)."
                                        .to_string(),
                                    false,
                                ));
                            }
                        }
                        SlashAction::Clear => {
                            session.clear_history();
                        }
                    }
                    let _ = reply_tx.send(WorkerReply::Synced(Box::new(SnapshotSync::capture(
                        &session,
                    ))));
                }
            }
        }
    });

    let orig_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        orig_hook(info);
    }));

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let loop_res = run_event_loop(
        &mut terminal,
        &mut ui,
        &approvals,
        &cmd_tx,
        &mut ev_rx,
        &mut reply_rx,
    )
    .await;

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();
    loop_res
}

async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    ui: &mut TuiViewState,
    approvals: &ApprovalBroker,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
    ev_rx: &mut mpsc::UnboundedReceiver<SessionEvent>,
    reply_rx: &mut mpsc::UnboundedReceiver<WorkerReply>,
) -> Result<()> {
    loop {
        while let Ok(ev) = ev_rx.try_recv() {
            ui.apply_event(ev);
        }
        while let Ok(rep) = reply_rx.try_recv() {
            match rep {
                WorkerReply::Synced(sync) => sync.apply_to(ui),
                WorkerReply::Notice(msg, is_err) => {
                    ui.transcript.push(TranscriptItem::Notice {
                        text: msg,
                        is_error: is_err,
                    });
                }
            }
        }

        terminal.draw(|f| draw_ui(f, ui))?;

        if event::poll(Duration::from_millis(30))?
            && let Event::Key(key) = event::read()?
        {
            if key.kind != KeyEventKind::Press {
                continue;
            }
            if handle_key_press(key, ui, approvals, cmd_tx) {
                break;
            }
        }
    }
    Ok(())
}

/// Returns `true` when the user requests application exit.
fn handle_key_press(
    key: KeyEvent,
    ui: &mut TuiViewState,
    approvals: &ApprovalBroker,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) -> bool {
    // 1. Pending approval bar intercepts Y / A / N / Esc immediately!
    if ui.pending_approval.is_some() {
        match key.code {
            KeyCode::Char('y') | KeyCode::Char('Y') => {
                approvals.resolve(None, ApprovalDecision::Approve);
                ui.pending_approval = None;
                return false;
            }
            KeyCode::Char('a') | KeyCode::Char('A') => {
                approvals.resolve(None, ApprovalDecision::ApproveAndAutoSafe);
                ui.approval_mode = ApprovalMode::AutoSafe;
                ui.pending_approval = None;
                return false;
            }
            KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                approvals.resolve(None, ApprovalDecision::Deny);
                ui.pending_approval = None;
                return false;
            }
            _ => {}
        }
    }

    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('c') | KeyCode::Char('q') => return true,
            KeyCode::Char('e') => {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleEffort));
                return false;
            }
            KeyCode::Char('m') => {
                if !ui.busy {
                    let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleModel));
                }
                return false;
            }
            KeyCode::Char('g') => {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleGate));
                return false;
            }
            KeyCode::Char('t') => {
                ui.show_thinking = !ui.show_thinking;
                return false;
            }
            KeyCode::Char('o') => {
                ui.show_tool_details = !ui.show_tool_details;
                return false;
            }
            KeyCode::Char('l') => {
                if !ui.busy {
                    let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::Clear));
                }
                return false;
            }
            _ => {}
        }
    }

    match key.code {
        KeyCode::Esc => {
            if ui.input.is_empty() && !ui.busy {
                return true;
            }
            ui.input.clear();
        }
        KeyCode::PageUp => {
            ui.scroll_from_bottom = ui.scroll_from_bottom.saturating_add(8);
        }
        KeyCode::PageDown => {
            ui.scroll_from_bottom = ui.scroll_from_bottom.saturating_sub(8);
        }
        KeyCode::Up if ui.input.is_empty() => {
            ui.scroll_from_bottom = ui.scroll_from_bottom.saturating_add(2);
        }
        KeyCode::Down if ui.input.is_empty() => {
            ui.scroll_from_bottom = ui.scroll_from_bottom.saturating_sub(2);
        }
        KeyCode::Backspace => {
            ui.input.pop();
        }
        KeyCode::Enter => {
            let submitted = ui.input.trim().to_string();
            if submitted.is_empty() {
                return false;
            }
            ui.input.clear();
            if submitted.starts_with('/') {
                return handle_slash_command(&submitted, ui, cmd_tx);
            }
            if !ui.busy {
                ui.busy = true;
                let _ = cmd_tx.send(WorkerCmd::Prompt(submitted));
            }
        }
        KeyCode::Char(ch) => {
            ui.input.push(ch);
        }
        _ => {}
    }
    false
}

fn handle_slash_command(
    raw: &str,
    ui: &mut TuiViewState,
    cmd_tx: &mpsc::UnboundedSender<WorkerCmd>,
) -> bool {
    let mut parts = raw.splitn(2, char::is_whitespace);
    let verb = parts.next().unwrap_or("");
    let arg = parts.next().map(str::trim).unwrap_or("");

    match verb {
        "/quit" | "/exit" | "/q" => return true,
        "/compact" => {
            if !ui.busy {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::Compact));
            }
        }
        "/clear" => {
            if !ui.busy {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::Clear));
            }
        }
        "/think" => {
            ui.show_thinking = !ui.show_thinking;
        }
        "/tools" => {
            ui.show_tool_details = !ui.show_tool_details;
        }
        "/model" => {
            if arg.is_empty() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleModel));
            } else {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetModel(arg.to_string())));
            }
        }
        "/endpoint" => {
            if !arg.is_empty() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetEndpoint(arg.to_string())));
            }
        }
        "/effort" => {
            if arg.is_empty() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleEffort));
            } else if let Ok(e) = arg.parse::<ReasoningEffort>() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetEffort(e)));
            } else {
                ui.transcript.push(TranscriptItem::Notice {
                    text: "Usage: /effort <none|low|medium|high>".to_string(),
                    is_error: true,
                });
            }
        }
        "/gate" | "/approval" => {
            if arg.is_empty() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::CycleGate));
            } else if let Ok(g) = arg.parse::<ApprovalMode>() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetGate(g)));
            } else {
                ui.transcript.push(TranscriptItem::Notice {
                    text: "Usage: /gate <auto_safe|ask|yolo>".to_string(),
                    is_error: true,
                });
            }
        }
        "/max" | "/max_tokens" => {
            if arg.is_empty() || arg.eq_ignore_ascii_case("auto") {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetMaxTokens(None)));
            } else if let Ok(n) = arg.parse::<u32>()
                && n >= 128
            {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetMaxTokens(Some(n))));
            } else {
                ui.transcript.push(TranscriptItem::Notice {
                    text: "Usage: /max <128..65536|auto>".to_string(),
                    is_error: true,
                });
            }
        }
        "/think_cap" => {
            if arg.is_empty() || arg.eq_ignore_ascii_case("auto") {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetMaxThinkChars(None)));
            } else if matches!(arg.to_ascii_lowercase().as_str(), "off" | "unlimited") {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetMaxThinkChars(Some(0))));
            } else if let Ok(n) = arg.parse::<usize>() {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetMaxThinkChars(Some(n))));
            } else {
                ui.transcript.push(TranscriptItem::Notice {
                    text: "Usage: /think_cap <chars|0|off|auto>".to_string(),
                    is_error: true,
                });
            }
        }
        "/temp" => {
            if arg.is_empty() || arg.eq_ignore_ascii_case("auto") {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetTemp(None)));
            } else if let Ok(t) = arg.parse::<f32>()
                && (0.0..=2.0).contains(&t)
            {
                let _ = cmd_tx.send(WorkerCmd::Slash(SlashAction::SetTemp(Some(t))));
            } else {
                ui.transcript.push(TranscriptItem::Notice {
                    text: "Usage: /temp <0.0..2.0|auto>".to_string(),
                    is_error: true,
                });
            }
        }
        "/help" => {
            ui.transcript.push(TranscriptItem::Notice {
                text: "Commands: /model [<preset|id>] · /effort [none|low|med|high] · /think_cap [<chars>|0|auto] · /gate [auto_safe|ask|yolo] · /max [<tok>|auto] · /temp [<0..2>|auto] · /endpoint <url> · /compact · /think · /tools · /clear · /quit".to_string(),
                is_error: false,
            });
        }
        other => {
            ui.transcript.push(TranscriptItem::Notice {
                text: format!("Unknown command '{other}' (try /help)"),
                is_error: true,
            });
        }
    }
    false
}

fn draw_ui(f: &mut Frame<'_>, ui: &TuiViewState) {
    let has_approval = ui.pending_approval.is_some();
    let constraints = if has_approval {
        vec![
            Constraint::Length(3),
            Constraint::Min(6),
            Constraint::Length(3),
            Constraint::Length(3),
        ]
    } else {
        vec![
            Constraint::Length(3),
            Constraint::Min(6),
            Constraint::Length(3),
        ]
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(f.area());

    // 1. Header Telemetry Bar (single-cell glyphs only!)
    let (pp_str, tg_str, cache_str, kv_str) = match ui.last_telemetry {
        Some(ref t) => {
            let pp = t
                .prefill_tps
                .map_or_else(|| "-".to_string(), |v| format!("{v:.0}t/s"));
            let tg = t
                .decode_tps
                .map_or_else(|| "-".to_string(), |v| format!("{v:.1}t/s"));
            let cache = match t.is_cache_hit() {
                Some(true) => "HIT",
                Some(false) => "MISS",
                None => "-",
            };
            let kv = t
                .kv_occupancy_pct
                .map_or_else(|| "-".to_string(), |v| format!("{v:.1}%"));
            (pp, tg, cache.to_string(), kv)
        }
        None => (
            "-".to_string(),
            "-".to_string(),
            "-".to_string(),
            "-".to_string(),
        ),
    };

    let header_line = Line::from(vec![
        Span::styled(
            " ↯ AXON ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("│ "),
        Span::styled(&ui.model, Style::default().fg(Color::White)),
        Span::raw(" │ eff:"),
        Span::styled(
            ui.effort.short_label(),
            Style::default().fg(Color::LightMagenta),
        ),
        Span::raw(" │ gate:"),
        Span::styled(
            ui.approval_mode.as_str(),
            Style::default().fg(Color::Yellow),
        ),
        Span::raw(if ui.cerebro_badge.contains("c:") {
            " │ mcp:"
        } else {
            " │ cerebro:"
        }),
        Span::styled(
            &ui.cerebro_badge,
            Style::default().fg(if ui.cerebro_badge.contains("OK") {
                Color::LightGreen
            } else {
                Color::DarkGray
            }),
        ),
        Span::raw(format!(
            " │ pp:{pp_str} tg:{tg_str} {cache_str} kv:{kv_str}"
        )),
    ]);

    let header = Paragraph::new(header_line).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::DarkGray))
            .title(format!(
                " ~{} tok prefix ({} tools) ",
                ui.prefix_tokens, ui.tool_count
            )),
    );
    f.render_widget(header, chunks[0]);

    // 2. Conversation Transcript
    let lines = build_transcript_lines(ui);
    let inner_h = chunks[1].height.saturating_sub(2);
    let inner_w = chunks[1].width.saturating_sub(2).max(1) as usize;
    let wrapped_count: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 { 1 } else { w.div_ceil(inner_w) }
        })
        .sum();
    let max_scroll = (wrapped_count as u16).saturating_sub(inner_h);
    let scroll_y = max_scroll.saturating_sub(ui.scroll_from_bottom);

    let feed = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll_y, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::DarkGray))
                .title(if ui.busy {
                    " Conversation [● streaming…] "
                } else {
                    " Conversation "
                }),
        );
    f.render_widget(feed, chunks[1]);

    // 3. Optional Inline Approval Banner
    let input_chunk_idx = if let Some(ref appr) = ui.pending_approval {
        let banner = Paragraph::new(Line::from(vec![
            Span::styled(
                " ! APPROVE? ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(&appr.summary, Style::default().fg(Color::Yellow)),
            Span::raw("  ──► "),
            Span::styled(
                "[Y] Approve  [A] AutoSafe  [N] Deny",
                Style::default()
                    .fg(Color::LightGreen)
                    .add_modifier(Modifier::BOLD),
            ),
        ]))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow)),
        );
        f.render_widget(banner, chunks[2]);
        3
    } else {
        2
    };

    // 4. Input Composer
    let prompt_line = Line::from(vec![
        Span::styled(
            " ▸ ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(&ui.input),
        Span::styled("█", Style::default().fg(Color::Cyan)),
    ]);
    let composer = Paragraph::new(prompt_line).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(format!(" {} ", ui.status_hint)),
    );
    f.render_widget(composer, chunks[input_chunk_idx]);
}

fn build_transcript_lines(ui: &TuiViewState) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    if ui.transcript.is_empty() && !ui.busy {
        lines.push(Line::from(Span::styled(
            "  Axon-RS ready. Local NPU + CerebroCortex 3-verb SLM memory connected.",
            Style::default().fg(Color::DarkGray),
        )));
        lines.push(Line::from(Span::styled(
            "  Type a prompt or /help for model, effort, and approval controls.",
            Style::default().fg(Color::DarkGray),
        )));
        return lines;
    }

    for item in &ui.transcript {
        match item {
            TranscriptItem::User { text } => {
                lines.push(Line::from(""));
                lines.push(Line::from(vec![
                    Span::styled(
                        "▸ you: ",
                        Style::default()
                            .fg(Color::Cyan)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(text.clone(), Style::default().fg(Color::White)),
                ]));
            }
            TranscriptItem::Assistant {
                thinking,
                text,
                telemetry,
            } => {
                if !thinking.is_empty() {
                    let words = thinking.split_whitespace().count();
                    if ui.show_thinking {
                        lines.push(Line::from(Span::styled(
                            format!("  [▾ think · {words} words]"),
                            Style::default().fg(Color::LightMagenta),
                        )));
                        for tl in thinking.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("    {tl}"),
                                Style::default().fg(Color::DarkGray),
                            )));
                        }
                    } else {
                        lines.push(Line::from(Span::styled(
                            format!("  [▸ think · {words} words · Ctrl+T to expand]"),
                            Style::default().fg(Color::LightMagenta),
                        )));
                    }
                }
                if !text.is_empty() {
                    let mut first = true;
                    for al in text.lines() {
                        if first {
                            lines.push(Line::from(vec![
                                Span::styled(
                                    "↯ axon: ",
                                    Style::default()
                                        .fg(Color::LightGreen)
                                        .add_modifier(Modifier::BOLD),
                                ),
                                Span::raw(al.to_string()),
                            ]));
                            first = false;
                        } else {
                            lines.push(Line::from(format!("  {al}")));
                        }
                    }
                }
                if let Some(t) = telemetry
                    && let Some(tg) = t.decode_tps
                {
                    lines.push(Line::from(Span::styled(
                        format!(
                            "  ({} tok @ {tg:.1} tok/s · {}ms ttft)",
                            t.completion_tokens, t.ttft_ms
                        ),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
            }
            TranscriptItem::Tool {
                name,
                arguments_json,
                output,
                is_error,
                duration_ms,
                ..
            } => {
                let glyph = if *is_error { "✗" } else { "✓" };
                let color = if *is_error {
                    Color::LightRed
                } else {
                    Color::LightGreen
                };
                let short_args = axon_core::tools::preview_one_line(arguments_json, 72);
                lines.push(Line::from(Span::styled(
                    format!("  [{glyph} tool · {name}({short_args}) · {duration_ms}ms]"),
                    Style::default().fg(color),
                )));
                if ui.show_tool_details {
                    for ol in output.lines().take(24) {
                        lines.push(Line::from(Span::styled(
                            format!("    {ol}"),
                            Style::default().fg(Color::DarkGray),
                        )));
                    }
                } else {
                    let preview = axon_core::tools::preview_one_line(output, 100);
                    lines.push(Line::from(Span::styled(
                        format!("    └─ {preview}"),
                        Style::default().fg(Color::DarkGray),
                    )));
                }
            }
            TranscriptItem::Notice { text, is_error } => {
                let color = if *is_error {
                    Color::LightRed
                } else {
                    Color::Yellow
                };
                lines.push(Line::from(Span::styled(
                    format!("  ● {text}"),
                    Style::default().fg(color),
                )));
            }
        }
    }

    // Live streaming buffers
    if !ui.live_thinking.is_empty() {
        let words = ui.live_thinking.split_whitespace().count();
        lines.push(Line::from(Span::styled(
            format!("  [● thinking… {words} words]"),
            Style::default().fg(Color::LightMagenta),
        )));
        if ui.show_thinking {
            for tl in ui.live_thinking.lines() {
                lines.push(Line::from(Span::styled(
                    format!("    {tl}"),
                    Style::default().fg(Color::DarkGray),
                )));
            }
        }
    }
    if !ui.live_text.is_empty() {
        let mut first = true;
        for al in ui.live_text.lines() {
            if first {
                lines.push(Line::from(vec![
                    Span::styled(
                        "↯ axon: ",
                        Style::default()
                            .fg(Color::LightGreen)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(al.to_string()),
                ]));
                first = false;
            } else {
                lines.push(Line::from(format!("  {al}")));
            }
        }
    }
    if let Some(ref tool) = ui.active_tool {
        lines.push(Line::from(Span::styled(
            format!("  [● running {tool}…]"),
            Style::default().fg(Color::Yellow),
        )));
    }

    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_tui_frame_renders_aligned_single_cell_borders() {
        let ui = TuiViewState {
            model: "dory2-loopdraft:4b".to_string(),
            endpoint_url: "http://127.0.0.1:52625/v1".to_string(),
            effort: ReasoningEffort::None,
            approval_mode: ApprovalMode::AutoSafe,
            cerebro_badge: "3-verb OK".to_string(),
            prefix_tokens: 590,
            tool_count: 7,
            transcript: vec![
                TranscriptItem::User {
                    text: "Ping NPU".to_string(),
                },
                TranscriptItem::Assistant {
                    thinking: String::new(),
                    text: "XDNA 2 humming at 52 tok/s.".to_string(),
                    telemetry: None,
                },
            ],
            live_thinking: String::new(),
            live_text: String::new(),
            active_tool: None,
            last_telemetry: None,
            pending_approval: None,
            input: String::new(),
            busy: false,
            show_thinking: false,
            show_tool_details: false,
            scroll_from_bottom: 0,
            status_hint: "Enter:send".to_string(),
        };

        let dump = render_frame_to_string(&ui, 100, 20).unwrap();
        assert!(dump.contains("↯ AXON"));
        assert!(dump.contains("3-verb OK"));
        assert!(dump.contains("XDNA 2 humming at 52 tok/s."));
        // Verify every rendered row has exact 100-column right border alignment!
        for line in dump.lines() {
            assert!(
                line.ends_with('┐') || line.ends_with('│') || line.ends_with('┘'),
                "misaligned TUI border row: {line}"
            );
        }
    }
}
