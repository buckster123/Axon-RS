//! Streaming OpenAI / `FastFlowLM` `/v1/chat/completions` SSE client, inline `<think>` &
//! `<tool_call>` fallback parsers, and first-class NPU telemetry (`CHARTER.md` `D3`, `D8`).

use std::{collections::BTreeMap, time::Instant};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{sampling::SamplingParams, tools::ToolSchema};

/// Wire message in `/v1/chat/completions` conversation history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallSpec>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCallSpec>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content,
            // Do not re-send old `<think>` blocks in multi-turn history — saves NPU prefill & KV!
            reasoning_content: reasoning_content.filter(|s| !s.is_empty()).and(None),
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallSpec {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// First-class NPU / OpenAI turn performance telemetry (`CHARTER.md` `D8`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnTelemetry {
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub active_kv_tokens: Option<u32>,
    pub max_kv_tokens: Option<u32>,
    pub kv_occupancy_pct: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub ttft_ms: u64,
    pub wall_ms: u64,
    pub prefix_cache_lookup: Option<String>,
}

impl TurnTelemetry {
    pub fn is_cache_hit(&self) -> Option<bool> {
        if let Some(ref lookup) = self.prefix_cache_lookup {
            return Some(!lookup.eq_ignore_ascii_case("miss"));
        }
        if self.cached_tokens > 0 {
            return Some(true);
        }
        None
    }
}

/// Incremental delta callbacks emitted while reading an SSE completion stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Think(String),
    Text(String),
    ToolDrafting { name: String, bytes: usize },
}

/// Completed assistant response assembled from SSE or JSON response.
#[derive(Debug, Clone)]
pub struct AssistantTurnOutput {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallSpec>,
    pub finish_reason: Option<String>,
    pub telemetry: TurnTelemetry,
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Parameters for a single `/v1/chat/completions` invocation.
pub struct ChatRequest<'a> {
    pub endpoint_url: &'a str,
    pub api_key: Option<&'a str>,
    pub model: &'a str,
    pub messages: &'a [ChatMessage],
    pub tools: &'a [ToolSchema],
    pub sampling: SamplingParams,
}

impl LlmClient {
    pub fn new() -> Self {
        let http = Client::builder()
            .tcp_keepalive(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("reqwest rustls client builds");
        Self { http }
    }

    /// Execute one streaming `/v1/chat/completions` turn, invoking `on_delta` live as tokens arrive.
    pub async fn stream_chat<F>(
        &self,
        req_spec: ChatRequest<'_>,
        mut on_delta: F,
    ) -> Result<AssistantTurnOutput>
    where
        F: FnMut(StreamDelta),
    {
        let ChatRequest {
            endpoint_url,
            api_key,
            model,
            messages,
            tools,
            sampling,
        } = req_spec;
        let url = format!("{}/chat/completions", endpoint_url.trim_end_matches('/'));
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "presence_penalty": sampling.presence_penalty,
            "max_tokens": sampling.max_tokens,
            "reasoning_effort": sampling.reasoning_effort.as_str(),
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        if !tools.is_empty() {
            body["tools"] = serde_json::to_value(tools)?;
        }

        let started = Instant::now();
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
            req = req.bearer_auth(key);
        }

        let mut resp = req
            .send()
            .await
            .with_context(|| format!("failed to connect to LLM endpoint {url}"))?;

        // Fallback if a strict OpenAI-compatible server rejects `stream_options` or `reasoning_effort`.
        if resp.status() == reqwest::StatusCode::BAD_REQUEST {
            let mut fallback_body = body.clone();
            if let Some(obj) = fallback_body.as_object_mut() {
                obj.remove("stream_options");
            }
            let mut retry_req = self.http.post(&url).json(&fallback_body);
            if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                retry_req = retry_req.bearer_auth(key);
            }
            let retry_resp = retry_req.send().await?;
            if retry_resp.status().is_success() {
                resp = retry_resp;
            }
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            bail!("LLM HTTP {status} from {url}: {}", truncate_err(&err_body));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        // Support servers that ignore `stream: true` and return plain `application/json`.
        if content_type.contains("application/json") && !content_type.contains("event-stream") {
            let raw = resp.text().await?;
            let wall_ms = started.elapsed().as_millis() as u64;
            let out = parse_non_streaming_response(&raw, model, wall_ms)?;
            if !out.reasoning.is_empty() {
                on_delta(StreamDelta::Think(out.reasoning.clone()));
            }
            if !out.content.is_empty() {
                on_delta(StreamDelta::Text(out.content.clone()));
            }
            return Ok(out);
        }

        let mut acc = SseAssembler::new(model.to_string(), started);
        let mut line_buf = String::new();
        let mut byte_stream = resp.bytes_stream();

        while let Some(chunk_res) = byte_stream.next().await {
            let chunk = chunk_res.context("error reading SSE stream chunk")?;
            let text = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text);

            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                acc.feed_line(&line, &mut on_delta)?;
            }
        }
        if !line_buf.trim().is_empty() {
            let tail = line_buf.trim_end_matches('\r').to_string();
            acc.feed_line(&tail, &mut on_delta)?;
        }

        Ok(acc.finish())
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Stateful pure-Rust SSE frame assembler supporting both `delta.reasoning_content`
/// and inline `<think>...</think>` tag splitting plus `<tool_call>` fallback extraction.
pub struct SseAssembler {
    model: String,
    started: Instant,
    first_token_at: Option<Instant>,
    reasoning: String,
    raw_content: String,
    emitted_visible_len: usize,
    in_inline_think: bool,
    inline_scan_buf: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    finish_reason: Option<String>,
    usage_json: Option<Value>,
}

impl SseAssembler {
    pub fn new(model: String, started: Instant) -> Self {
        Self {
            model,
            started,
            first_token_at: None,
            reasoning: String::new(),
            raw_content: String::new(),
            emitted_visible_len: 0,
            in_inline_think: false,
            inline_scan_buf: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            usage_json: None,
        }
    }

    pub fn feed_line<F>(&mut self, line: &str, on_delta: &mut F) -> Result<()>
    where
        F: FnMut(StreamDelta),
    {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return Ok(());
        }
        let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if data == "[DONE]" {
            return Ok(());
        }

        let frame: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid SSE JSON chunk: {}", truncate_err(data)))?;

        if let Some(m) = frame.get("model").and_then(Value::as_str)
            && !m.is_empty()
        {
            self.model = m.to_string();
        }
        if let Some(u) = frame.get("usage")
            && u.is_object()
        {
            self.usage_json = Some(u.clone());
        }

        if let Some(choices) = frame.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    self.finish_reason = Some(fr.to_string());
                }
                let Some(delta) = choice.get("delta") else {
                    continue;
                };

                // 1. Dedicated `reasoning_content` / `reasoning` delta (`FastFlowLM`, vLLM, DeepSeek/Nemotron).
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    self.mark_first_token();
                    self.reasoning.push_str(rc);
                    on_delta(StreamDelta::Think(rc.to_string()));
                }

                // 2. Visible `content` delta (with inline `<think>...</think>` state machine for `llama.cpp`).
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    self.mark_first_token();
                    self.feed_content_with_inline_think(c, on_delta);
                }

                // 3. Streamed `tool_calls` fragments.
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    self.mark_first_token();
                    for (pos, tc) in tcs.iter().enumerate() {
                        let idx = tc
                            .get("index")
                            .and_then(Value::as_u64)
                            .map_or(pos, |i| i as usize);
                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(Value::as_str)
                            && !id.is_empty()
                        {
                            entry.id = id.to_string();
                        }
                        if let Some(func) = tc.get("function") {
                            let mut announce = false;
                            if let Some(name) = func.get("name").and_then(Value::as_str)
                                && !name.is_empty()
                            {
                                entry.name.push_str(name);
                                announce = true;
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                let prev_bucket = entry.arguments.len() / 256;
                                entry.arguments.push_str(args);
                                if entry.arguments.len() / 256 != prev_bucket {
                                    announce = true;
                                }
                            }
                            if announce && !entry.name.is_empty() {
                                on_delta(StreamDelta::ToolDrafting {
                                    name: entry.name.clone(),
                                    bytes: entry.arguments.len(),
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn mark_first_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    fn feed_content_with_inline_think<F>(&mut self, chunk: &str, on_delta: &mut F)
    where
        F: FnMut(StreamDelta),
    {
        self.inline_scan_buf.push_str(chunk);
        loop {
            if !self.in_inline_think {
                if let Some(pos) = self.inline_scan_buf.find("<think>") {
                    let before = self.inline_scan_buf[..pos].to_string();
                    if !before.is_empty() {
                        self.raw_content.push_str(&before);
                        self.emitted_visible_len += before.len();
                        on_delta(StreamDelta::Text(before));
                    }
                    self.inline_scan_buf.drain(..pos + "<think>".len());
                    self.in_inline_think = true;
                    continue;
                }
                // Hold back potential `<think>` prefix at chunk boundary
                let hold = partial_tag_suffix(&self.inline_scan_buf, "<think>");
                let safe_len = self.inline_scan_buf.len() - hold;
                if safe_len > 0 {
                    let emit = self.inline_scan_buf[..safe_len].to_string();
                    self.inline_scan_buf.drain(..safe_len);
                    self.raw_content.push_str(&emit);
                    self.emitted_visible_len += emit.len();
                    on_delta(StreamDelta::Text(emit));
                }
                break;
            } else {
                if let Some(pos) = self.inline_scan_buf.find("</think>") {
                    let thought = self.inline_scan_buf[..pos].to_string();
                    if !thought.is_empty() {
                        self.reasoning.push_str(&thought);
                        on_delta(StreamDelta::Think(thought));
                    }
                    self.inline_scan_buf.drain(..pos + "</think>".len());
                    self.in_inline_think = false;
                    continue;
                }
                let hold = partial_tag_suffix(&self.inline_scan_buf, "</think>");
                let safe_len = self.inline_scan_buf.len() - hold;
                if safe_len > 0 {
                    let thought = self.inline_scan_buf[..safe_len].to_string();
                    self.inline_scan_buf.drain(..safe_len);
                    self.reasoning.push_str(&thought);
                    on_delta(StreamDelta::Think(thought));
                }
                break;
            }
        }
    }

    pub fn finish(mut self) -> AssistantTurnOutput {
        // Flush any held partial tag bytes
        if !self.inline_scan_buf.is_empty() {
            if self.in_inline_think {
                self.reasoning.push_str(&self.inline_scan_buf);
            } else {
                self.raw_content.push_str(&self.inline_scan_buf);
            }
            self.inline_scan_buf.clear();
        }

        let mut assembled_calls: Vec<ToolCallSpec> = self
            .tool_calls
            .into_iter()
            .filter(|(_, tc)| !tc.name.trim().is_empty())
            .map(|(idx, tc)| ToolCallSpec {
                id: if tc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id
                },
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: tc.name,
                    arguments: if tc.arguments.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        tc.arguments
                    },
                },
            })
            .collect();

        let mut cleaned_content = self.raw_content.trim().to_string();
        if assembled_calls.is_empty() {
            let (stripped, fallback_calls) = extract_inline_tool_calls(&cleaned_content);
            if !fallback_calls.is_empty() {
                cleaned_content = stripped;
                assembled_calls = fallback_calls;
            }
        }

        let wall_ms = self.started.elapsed().as_millis() as u64;
        let client_ttft_ms = self.first_token_at.map_or(wall_ms, |t| {
            t.duration_since(self.started).as_millis() as u64
        });

        let telemetry = build_telemetry(
            &self.model,
            self.usage_json.as_ref(),
            client_ttft_ms,
            wall_ms,
            &cleaned_content,
            &self.reasoning,
        );

        AssistantTurnOutput {
            content: cleaned_content,
            reasoning: self.reasoning.trim().to_string(),
            tool_calls: assembled_calls,
            finish_reason: self.finish_reason,
            telemetry,
        }
    }
}

fn partial_tag_suffix(buf: &str, tag: &str) -> usize {
    let max_check = (tag.len() - 1).min(buf.len());
    for len in (1..=max_check).rev() {
        let start = buf.len() - len;
        if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
            return len;
        }
    }
    0
}

fn parse_non_streaming_response(
    raw: &str,
    default_model: &str,
    wall_ms: u64,
) -> Result<AssistantTurnOutput> {
    let root: Value = serde_json::from_str(raw).context("invalid JSON response from LLM")?;
    let model = root
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let choice = root
        .pointer("/choices/0")
        .context("LLM JSON response missing choices[0]")?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let msg = choice
        .get("message")
        .context("LLM JSON response missing choices[0].message")?;

    let mut reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if let Some(start) = content.find("<think>")
        && let Some(end) = content.find("</think>")
        && end > start
    {
        let extracted = &content[start + "<think>".len()..end];
        if !reasoning.is_empty() {
            reasoning.push('\n');
        }
        reasoning.push_str(extracted);
        let mut rest = String::new();
        rest.push_str(&content[..start]);
        rest.push_str(&content[end + "</think>".len()..]);
        content = rest;
    }

    let mut tool_calls: Vec<ToolCallSpec> = msg
        .get("tool_calls")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let mut cleaned_content = content.trim().to_string();
    if tool_calls.is_empty() {
        let (stripped, fallback) = extract_inline_tool_calls(&cleaned_content);
        if !fallback.is_empty() {
            cleaned_content = stripped;
            tool_calls = fallback;
        }
    }

    let telemetry = build_telemetry(
        &model,
        root.get("usage"),
        wall_ms,
        wall_ms,
        &cleaned_content,
        &reasoning,
    );

    Ok(AssistantTurnOutput {
        content: cleaned_content,
        reasoning: reasoning.trim().to_string(),
        tool_calls,
        finish_reason,
        telemetry,
    })
}

fn build_telemetry(
    model: &str,
    usage: Option<&Value>,
    client_ttft_ms: u64,
    wall_ms: u64,
    content: &str,
    reasoning: &str,
) -> TurnTelemetry {
    let mut t = TurnTelemetry {
        model: model.to_string(),
        ttft_ms: client_ttft_ms,
        wall_ms,
        ..TurnTelemetry::default()
    };

    if let Some(u) = usage {
        t.prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
        t.completion_tokens = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        t.cached_tokens = u
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        t.active_kv_tokens = u
            .get("active_kv_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        t.max_kv_tokens = u
            .get("max_kv_token_capacity")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        t.kv_occupancy_pct = u
            .get("kv_token_occupancy_rate_percentage")
            .and_then(Value::as_f64);
        t.prefill_tps = u.get("prefill_speed_tps").and_then(Value::as_f64);
        t.decode_tps = u.get("decoding_speed_tps").and_then(Value::as_f64);
        if let Some(ttft_s) = u.get("prefill_duration_ttft").and_then(Value::as_f64) {
            t.ttft_ms = (ttft_s * 1000.0).round() as u64;
        }
        t.prefix_cache_lookup = u
            .pointer("/flm_prefix_cache/lookup")
            .and_then(Value::as_str)
            .map(str::to_string);
    }

    // Estimate completion tokens & client-side tok/s when talking to servers without FLM metrics.
    if t.completion_tokens == 0 {
        let approx_chars = content.len() + reasoning.len();
        t.completion_tokens = ((approx_chars as u32) / 4).max(u32::from(approx_chars > 0));
    }
    if t.decode_tps.is_none() && t.completion_tokens > 0 {
        let decode_ms = wall_ms.saturating_sub(t.ttft_ms).max(1);
        t.decode_tps = Some(f64::from(t.completion_tokens) / (decode_ms as f64 / 1000.0));
    }
    if t.prefill_tps.is_none() && t.prompt_tokens > 0 && t.ttft_ms > 0 {
        t.prefill_tps = Some(f64::from(t.prompt_tokens) / (t.ttft_ms as f64 / 1000.0));
    }

    t
}

/// Fallback parser for inline Qwen/Hermes `<tool_call>{"name":"...","arguments":{...}}</tool_call>` blocks.
pub fn extract_inline_tool_calls(text: &str) -> (String, Vec<ToolCallSpec>) {
    let mut remaining = String::new();
    let mut calls = Vec::new();
    let mut cursor = text;

    while let Some(start) = cursor.find("<tool_call>") {
        remaining.push_str(&cursor[..start]);
        let after_open = &cursor[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            remaining.push_str(&cursor[start..]);
            return (remaining.trim().to_string(), calls);
        };
        let inner = after_open[..end].trim();
        if let Ok(val) = serde_json::from_str::<Value>(inner)
            && let Some(name) = val.get("name").and_then(Value::as_str)
        {
            let args_val = val
                .get("arguments")
                .or_else(|| val.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let args_str = match args_val {
                Value::String(s) => s,
                other => other.to_string(),
            };
            calls.push(ToolCallSpec {
                id: format!("call_xml_{}", calls.len()),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: name.to_string(),
                    arguments: args_str,
                },
            });
        }
        cursor = &after_open[end + "</tool_call>".len()..];
    }
    remaining.push_str(cursor);
    (remaining.trim().to_string(), calls)
}

fn truncate_err(s: &str) -> String {
    let single = s.trim();
    if single.len() <= 240 {
        single.to_string()
    } else {
        let mut end = 240;
        while end > 0 && !single.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &single[..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real captured `FastFlowLM` `dory2-loopdraft:4b` SSE frames (`2026-12-27`).
    const CAPTURED_FLM_TOOL_SSE: &str = r#"
data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Need to inspect Cargo.toml."},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_t6AOsEebYsWIjelb0Vc4Q3bY","type":"function","function":{"name":"read_file","arguments":"{"}}]},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"path\":\"Cargo.toml\"}"}}]},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","system_fingerprint":"fp_162b1b3dde016685","choices":[{"index":0,"delta":{"content":null},"finish_reason":"tool_calls"}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","system_fingerprint":"fp_162b1b3dde016685","choices":[],"usage":{"prompt_tokens":267,"prompt_tokens_details":{"cached_tokens":250},"completion_tokens":28,"total_tokens":295,"active_kv_tokens":295,"max_kv_token_capacity":32768,"kv_token_occupancy_rate_percentage":0.9002685546875,"load_duration":8.509e-05,"prefill_duration_ttft":0.021,"decoding_duration":0.54,"prefill_speed_tps":12714.2,"decoding_speed_tps":51.85,"flm_prefix_cache":{"lookup":"hit","prompt_tokens":267}}}

data: [DONE]
"#;

    #[test]
    fn parses_captured_fastflowlm_sse_tool_call_and_npu_telemetry() {
        let mut acc = SseAssembler::new("dory2-loopdraft:4b".to_string(), Instant::now());
        let mut deltas = Vec::new();
        for line in CAPTURED_FLM_TOOL_SSE.lines() {
            acc.feed_line(line, &mut |d| deltas.push(d)).unwrap();
        }
        let out = acc.finish();
        assert_eq!(out.reasoning, "Need to inspect Cargo.toml.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_t6AOsEebYsWIjelb0Vc4Q3bY");
        assert_eq!(out.tool_calls[0].function.name, "read_file");
        assert_eq!(
            out.tool_calls[0].function.arguments,
            r#"{"path":"Cargo.toml"}"#
        );
        assert_eq!(out.telemetry.prompt_tokens, 267);
        assert_eq!(out.telemetry.cached_tokens, 250);
        assert_eq!(out.telemetry.is_cache_hit(), Some(true));
        assert!((out.telemetry.decode_tps.unwrap() - 51.85).abs() < 1e-4);
        assert_eq!(out.telemetry.ttft_ms, 21);
    }

    #[test]
    fn splits_inline_think_and_fallback_xml_tool_call() {
        let mut acc = SseAssembler::new("dory".to_string(), Instant::now());
        let chunks = [
            r#"data: {"choices":[{"delta":{"content":"<thi"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"nk>Check file</th"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"ink>Let me check.\n<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"pwd\"}}</tool_call>"}}]}"#,
            "data: [DONE]",
        ];
        for c in chunks {
            acc.feed_line(c, &mut |_| {}).unwrap();
        }
        let out = acc.finish();
        assert_eq!(out.reasoning, "Check file");
        assert_eq!(out.content, "Let me check.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].function.name, "bash");
        assert_eq!(out.tool_calls[0].function.arguments, r#"{"cmd":"pwd"}"#);
    }
}
