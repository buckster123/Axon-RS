mod tui;
mod web;

use std::{
    io::{self, IsTerminal, Write},
    path::PathBuf,
};

use anyhow::Result;
use axon_core::{
    AgentSession, ApprovalDecision, ApprovalMode, AxonConfig, ReasoningEffort, SessionEvent,
    ToolPreset,
};
use clap::{Parser, Subcommand};
use tokio::sync::mpsc;

#[derive(Debug, Parser)]
#[command(
    name = "axon",
    version,
    about = "Ultra-lean pure-Rust Colony harness (TUI + Web UI + CLI) for 4B-8B NPU/edge SLMs + --profile=slm siblings"
)]
struct Cli {
    /// Model ID or preset alias (`dory-npu`, `bolt-npu`, `bonsai-npu`, `router-npu`, `router-vulkan`).
    #[arg(short, long, global = true)]
    model: Option<String>,

    /// Session-immutable Colony tool preset (`minimal`, `coding`, `research`, `colony`).
    #[arg(short = 'P', long, global = true)]
    preset: Option<String>,

    /// Resume a saved JSONL session (`latest` or `<session_id>`).
    #[arg(long, global = true)]
    resume: Option<String>,

    /// Enable optional 1-verb `garden_query` tool against `prefrontald` (`127.0.0.1:7320`).
    #[arg(long, global = true)]
    with_prefrontal: bool,

    /// Soft prompt-token threshold for CPU-anchored KV auto-compaction (`0` = disabled, default `14336`).
    #[arg(long, global = true)]
    compact_tokens: Option<usize>,

    /// Disable persistent `~/.local/share/axon/sessions/<id>.jsonl` session logging.
    #[arg(long, global = true)]
    no_session_log: bool,

    /// OpenAI-compatible `/v1` endpoint URL (default `http://127.0.0.1:52625/v1`).
    #[arg(long, global = true)]
    endpoint: Option<String>,

    /// Reasoning effort (`none`, `low`, `medium`, `high`).
    #[arg(short, long, global = true)]
    effort: Option<String>,

    /// Tool approval mode (`auto_safe`, `ask`, `yolo`).
    #[arg(short, long, global = true)]
    approval: Option<String>,

    /// Override per-turn `max_tokens` output budget (defaults: 8192..24576 by effort).
    #[arg(long, global = true)]
    max_tokens: Option<u32>,

    /// Override `<think>` spiral circuit-breaker char cap (`0` = unlimited; defaults: 0/1400/2600/5200 by effort).
    #[arg(long, global = true)]
    max_think_chars: Option<usize>,

    /// Override sampling `temperature` (0.0..2.0).
    #[arg(long, global = true)]
    temp: Option<f32>,

    /// Override sampling `repetition_penalty` (default `1.04`; `1.0` disables).
    #[arg(long, alias = "rep-penalty", global = true)]
    repetition_penalty: Option<f32>,

    /// Override sampling `presence_penalty` (default `0.10`).
    #[arg(long, global = true)]
    presence_penalty: Option<f32>,

    /// Workspace root directory confining file & shell tools.
    #[arg(short = 'C', long, global = true)]
    workspace: Option<PathBuf>,

    /// Disable spawning `cerebro-mcp --profile=slm`.
    #[arg(long, global = true)]
    no_cerebro: bool,

    /// Explicit path to `hadron-mcp` binary (`--profile=slm`).
    #[arg(long, global = true)]
    hadron_bin: Option<PathBuf>,

    /// Explicit path to `occipital-mcp` binary (`--profile=slm`).
    #[arg(long, global = true)]
    occipital_bin: Option<PathBuf>,

    /// Optional explicit `config.toml` path.
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Launch the interactive `ratatui` terminal chat UI (default when no subcommand is given).
    Tui {
        /// Render a headless plain-text TUI snapshot (optionally running a prompt first) and exit.
        #[arg(long)]
        dump_tui: Option<Option<String>>,
        #[arg(long, default_value_t = 110)]
        width: u16,
        #[arg(long, default_value_t = 30)]
        height: u16,
    },
    /// Launch the embedded `axum` dark-terminal Web UI + SSE server (`127.0.0.1:7380`).
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 7380)]
        port: u16,
    },
    /// Run a oneshot prompt in the terminal and exit.
    Run {
        /// User prompt to execute.
        prompt: String,
        /// Auto-approve workspace tool calls (`ApprovalMode::Yolo`).
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(io::stderr)
        .init();

    let cli = Cli::parse();
    let mut cfg = AxonConfig::load(cli.config.as_deref())?;
    let preset_overridden = cli.preset.is_some() || cli.with_prefrontal;

    if let Some(ref p) = cli.preset {
        cfg.tool_preset = p.parse::<ToolPreset>().map_err(anyhow::Error::msg)?;
    }
    if cli.with_prefrontal {
        cfg.with_prefrontal = true;
    }
    if let Some(ct) = cli.compact_tokens {
        cfg.soft_compact_tokens = ct;
    }
    if cli.no_session_log {
        cfg.session_log_dir = None;
    }
    if let Some(ref url) = cli.endpoint {
        cfg.endpoint_url = url.trim().trim_end_matches('/').to_string();
    }
    if let Some(ref m) = cli.model {
        cfg.apply_preset_or_model(m);
        if let Some(ref url) = cli.endpoint {
            cfg.endpoint_url = url.trim().trim_end_matches('/').to_string();
        }
    }
    if let Some(ref eff) = cli.effort {
        cfg.reasoning_effort = eff.parse::<ReasoningEffort>().map_err(anyhow::Error::msg)?;
    }
    if let Some(ref app) = cli.approval {
        cfg.approval_mode = app.parse::<ApprovalMode>().map_err(anyhow::Error::msg)?;
    }
    if let Some(mt) = cli.max_tokens {
        cfg.max_tokens_override = Some(mt.max(128));
    }
    if let Some(mtc) = cli.max_think_chars {
        cfg.max_think_chars_override = Some(mtc);
    }
    if let Some(t) = cli.temp {
        cfg.temperature_override = Some(t.clamp(0.0, 2.0));
    }
    if let Some(rp) = cli.repetition_penalty {
        cfg.repetition_penalty_override = Some(rp.clamp(0.5, 2.5));
    }
    if let Some(pp) = cli.presence_penalty {
        cfg.presence_penalty_override = Some(pp.clamp(-2.0, 2.0));
    }
    if let Some(ws) = cli.workspace {
        cfg.workspace_root = ws;
    }
    if cli.no_cerebro {
        cfg.cerebro_enabled = false;
    }
    if let Some(hb) = cli.hadron_bin {
        cfg.hadron_mcp_bin = hb;
    }
    if let Some(ob) = cli.occipital_bin {
        cfg.occipital_mcp_bin = ob;
    }
    cfg.normalize_paths();

    let resume_target = cli.resume.clone();

    match cli.command.unwrap_or(Commands::Tui {
        dump_tui: None,
        width: 110,
        height: 30,
    }) {
        Commands::Tui {
            dump_tui: Some(opt_prompt),
            width,
            height,
        } => {
            let mut session =
                boot_or_resume(cfg, resume_target.as_deref(), preset_overridden).await?;
            if let Some(prompt) = opt_prompt
                && !prompt.trim().is_empty()
            {
                let (tx, mut rx) = mpsc::unbounded_channel();
                let approvals = session.approval_broker();
                tokio::spawn(async move {
                    while let Some(ev) = rx.recv().await {
                        if let SessionEvent::ApprovalRequired { approval } = ev {
                            approvals.resolve(Some(&approval.approval_id), ApprovalDecision::Deny);
                        }
                    }
                });
                session.run_turn(&prompt, tx).await;
            }
            let ui = tui::TuiViewState::from_session(&session);
            let frame = tui::render_frame_to_string(&ui, width, height)?;
            print!("{frame}");
            Ok(())
        }
        Commands::Tui { dump_tui: None, .. } => {
            let session = boot_or_resume(cfg, resume_target.as_deref(), preset_overridden).await?;
            tui::run_interactive_tui(session).await
        }
        Commands::Serve { host, port } => {
            let session = boot_or_resume(cfg, resume_target.as_deref(), preset_overridden).await?;
            web::run_web_server(session, &host, port).await
        }
        Commands::Run { prompt, yes } => {
            if yes {
                cfg.approval_mode = ApprovalMode::Yolo;
            }
            let mut session =
                boot_or_resume(cfg, resume_target.as_deref(), preset_overridden).await?;
            run_oneshot_cli(&mut session, &prompt).await
        }
    }
}

async fn boot_or_resume(
    cfg: AxonConfig,
    resume_target: Option<&str>,
    preset_overridden: bool,
) -> Result<AgentSession> {
    if let Some(target) = resume_target {
        AgentSession::resume(cfg, target, preset_overridden).await
    } else {
        Ok(AgentSession::boot(cfg).await)
    }
}

async fn run_oneshot_cli(session: &mut AgentSession, prompt: &str) -> Result<()> {
    eprintln!(
        "↯ axon {} · id:{} · preset:{} · model:{} · effort:{} · mcp:{} · prefix:~{} tok ({} tools)",
        axon_core::VERSION,
        session.session_id(),
        session.config().tool_preset,
        session.config().model,
        session.config().reasoning_effort,
        session.sidecar_badge(),
        session.prefix_token_estimate(),
        session.tools().len()
    );

    let (tx, mut rx) = mpsc::unbounded_channel::<SessionEvent>();
    let approvals = session.approval_broker();
    let is_tty = io::stdin().is_terminal();

    let printer = tokio::spawn(async move {
        let mut in_think = false;
        let mut printed_text = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                SessionEvent::ContextCompacted {
                    anchor_id,
                    evicted_turns,
                    before_est_tokens,
                    after_est_tokens,
                } => {
                    eprintln!(
                        "\x1b[33m  ● compacted {evicted_turns} turns -> anchor [#{anchor_id}] ({before_est_tokens} -> ~{after_est_tokens} tok)\x1b[0m"
                    );
                }
                SessionEvent::ThinkDelta { text } => {
                    if !in_think {
                        eprint!("\x1b[2m[think] ");
                        in_think = true;
                    }
                    eprint!("{text}");
                    let _ = io::stderr().flush();
                }
                SessionEvent::TextDelta { text } => {
                    if in_think {
                        eprintln!("\x1b[0m");
                        in_think = false;
                    }
                    print!("{text}");
                    let _ = io::stdout().flush();
                    printed_text = true;
                }
                SessionEvent::ToolCallDrafting { name, bytes } => {
                    if in_think {
                        eprintln!("\x1b[0m");
                        in_think = false;
                    }
                    if bytes >= 256 {
                        eprint!(
                            "\r\x1b[2m  … drafting {name} ({:.1} KB)\x1b[0m   ",
                            bytes as f64 / 1024.0
                        );
                        let _ = io::stderr().flush();
                    }
                }
                SessionEvent::ToolCallRequested {
                    name,
                    arguments_json,
                    ..
                } => {
                    if in_think {
                        eprintln!("\x1b[0m");
                        in_think = false;
                    }
                    if printed_text {
                        println!();
                        printed_text = false;
                    }
                    eprint!("\r");
                    eprintln!(
                        "\x1b[36m  ▸ tool: {name}({})\x1b[0m",
                        axon_core::tools::preview_one_line(&arguments_json, 110)
                    );
                }
                SessionEvent::ApprovalRequired { approval } => {
                    if !is_tty {
                        eprintln!(
                            "\x1b[33m  ! non-interactive stdin — denying '{}'\x1b[0m",
                            approval.summary
                        );
                        approvals.resolve(Some(&approval.approval_id), ApprovalDecision::Deny);
                        continue;
                    }
                    eprint!("\x1b[33m  ! Approve {}? [y/N]: \x1b[0m", approval.summary);
                    let _ = io::stderr().flush();
                    let mut ans = String::new();
                    let ok = io::stdin().read_line(&mut ans).is_ok()
                        && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes");
                    approvals.resolve(
                        Some(&approval.approval_id),
                        if ok {
                            ApprovalDecision::Approve
                        } else {
                            ApprovalDecision::Deny
                        },
                    );
                }
                SessionEvent::ToolCallCompleted {
                    name,
                    output_preview,
                    is_error,
                    duration_ms,
                    ..
                } => {
                    let (glyph, color) = if is_error {
                        ("✗", "\x1b[31m")
                    } else {
                        ("✓", "\x1b[32m")
                    };
                    eprintln!("{color}  {glyph} {name} ({duration_ms}ms): {output_preview}\x1b[0m");
                }
                SessionEvent::TurnTelemetry { telemetry } => {
                    if in_think {
                        eprintln!("\x1b[0m");
                        in_think = false;
                    }
                    if printed_text {
                        println!();
                        printed_text = false;
                    }
                    let pp = telemetry
                        .prefill_tps
                        .map_or_else(|| "-".to_string(), |v| format!("{v:.1} tok/s"));
                    let tg = telemetry
                        .decode_tps
                        .map_or_else(|| "-".to_string(), |v| format!("{v:.1} tok/s"));
                    let cache = telemetry
                        .prefix_cache_lookup
                        .as_deref()
                        .unwrap_or("-")
                        .to_uppercase();
                    let think_cap = if telemetry.think_circuit_broken {
                        " · think_cap=TRIPPED"
                    } else {
                        ""
                    };
                    let rep_cap = if telemetry.repetition_circuit_broken {
                        " · rep_cap=TRIPPED"
                    } else {
                        ""
                    };
                    eprintln!(
                        "\x1b[2m  [npu: prompt={} tok ({pp}) · gen={} tok ({tg}) · ttft={}ms · cache={cache}{think_cap}{rep_cap}]\x1b[0m",
                        telemetry.prompt_tokens, telemetry.completion_tokens, telemetry.ttft_ms
                    );
                }
                SessionEvent::Error { message } => {
                    if in_think {
                        eprintln!("\x1b[0m");
                        in_think = false;
                    }
                    eprintln!("\x1b[31merror: {message}\x1b[0m");
                }
                SessionEvent::TurnStarted { .. } | SessionEvent::TurnCompleted { .. } => {}
            }
        }
        if printed_text {
            println!();
        }
    });

    session.run_turn(prompt, tx).await;
    let _ = printer.await;
    Ok(())
}
