//! `output_config.format = json_schema` 的请求注入与响应改写。
//!
//! Kiro 上游没有原生 structured output 字段，因此：请求侧把 schema 以系统提示形式注入，
//! 响应侧从模型回复里提取最后一个符合 schema 的 JSON，并用它替换 text 内容。
//! 提取不到合规 JSON 时原样返回，只打一行不含内容的 warn。

use std::collections::HashMap;

use serde_json::{Value, json};

use super::stream::SseEvent;
use super::structured_output::{extract_conforming_json, system_instruction};
use super::types::{MessagesRequest, OutputConfig, SystemMessage};

/// 请求带有 `output_config.format = json_schema` 时，把 schema 指令追加到 system 末尾
/// （不动已有块，保持其上的 cache 断点有效），并返回 schema 供响应改写使用。
pub(super) fn inject_system_instruction(payload: &mut MessagesRequest) -> Option<Value> {
    append_schema_instruction(payload.output_config.as_ref(), &mut payload.system)
}

/// `inject_system_instruction` 的底层实现；count_tokens 也用它，使估算包含注入的指令。
pub(super) fn append_schema_instruction(
    output_config: Option<&OutputConfig>,
    system: &mut Option<Vec<SystemMessage>>,
) -> Option<Value> {
    let schema = output_config.and_then(OutputConfig::json_schema).cloned()?;
    system.get_or_insert_with(Vec::new).push(SystemMessage {
        text: system_instruction(&schema),
        cache_control: None,
    });
    Some(schema)
}

fn warn_no_conforming_json(model: &str, text_len: usize) {
    tracing::warn!(
        model = %model,
        text_len,
        "structured output: no schema-conforming JSON found in reply, returning it unchanged"
    );
}

/// 非流式：把 `content` 里的 text 块替换为单个只含 JSON 的 text 块
/// （位置取第一个 text 块处；thinking / tool_use 等其它块原样保留）。
pub(super) fn rewrite_message_json(body: &mut Value, schema: &Value, model: &str) -> bool {
    let Some(content) = body.get_mut("content").and_then(Value::as_array_mut) else {
        return false;
    };
    let is_text = |block: &Value| block.get("type").and_then(Value::as_str) == Some("text");
    let text: String = content
        .iter()
        .filter(|block| is_text(block))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect();
    let Some(json_text) = extract_conforming_json(&text, schema) else {
        warn_no_conforming_json(model, text.len());
        return false;
    };
    let Some(first) = content.iter().position(is_text) else {
        return false;
    };
    let mut rewritten = Vec::with_capacity(content.len());
    for (index, block) in std::mem::take(content).into_iter().enumerate() {
        if index == first {
            rewritten.push(json!({"type": "text", "text": json_text}));
        } else if !is_text(&block) {
            rewritten.push(block);
        }
    }
    *content = rewritten;
    true
}

fn block_index(event: &SseEvent) -> Option<u64> {
    event.data.get("index").and_then(Value::as_u64)
}

fn split_structured_json_deltas(json_text: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = json_text.char_indices().collect();
    let total = chars.len();
    if total <= 6 {
        return vec![json_text.to_string()];
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < total {
        let step = fastrand::usize(5..=14);
        let end = (pos + step).min(total);
        let start_byte = chars[pos].0;
        let end_byte = if end < total {
            chars[end].0
        } else {
            json_text.len()
        };
        out.push(json_text[start_byte..end_byte].to_string());
        pos = end;
    }
    out
}

/// 流式：对缓冲的 `message_start` 之后的全部事件做改写——丢弃原 text 块的事件，
/// 在第一个 text 块处发出 start / text_delta（`split_deltas=true` 时按变量宽度分片，供严格 SSE 节拍器平滑下发）
/// / stop，并把块下标重新顺序编号（thinking、tool_use 块原样保留）。提取失败、或流里已有 `error` 事件时原样返回。
#[cfg(test)]
pub(super) fn rewrite_sse_events(
    events: Vec<SseEvent>,
    schema: &Value,
    model: &str,
) -> Vec<SseEvent> {
    rewrite_sse_events_with_mode(events, schema, model, true)
}

pub(super) fn rewrite_sse_events_with_mode(
    events: Vec<SseEvent>,
    schema: &Value,
    model: &str,
    split_deltas: bool,
) -> Vec<SseEvent> {
    if events.iter().any(|event| event.event == "error") {
        return events;
    }

    let mut text_blocks = std::collections::HashSet::new();
    for event in &events {
        if event.event == "content_block_start"
            && event.data["content_block"]["type"] == "text"
            && let Some(index) = block_index(event)
        {
            text_blocks.insert(index);
        }
    }
    let mut text = String::new();
    for event in &events {
        if event.event == "content_block_delta"
            && event.data["delta"]["type"] == "text_delta"
            && block_index(event).is_some_and(|index| text_blocks.contains(&index))
            && let Some(piece) = event.data["delta"]["text"].as_str()
        {
            text.push_str(piece);
        }
    }
    let Some(json_text) = extract_conforming_json(&text, schema) else {
        warn_no_conforming_json(model, text.len());
        return events;
    };

    let mut index_map: HashMap<u64, u64> = HashMap::new();
    let mut next_index = events.iter().filter_map(block_index).min().unwrap_or(0);
    let mut replaced = false;
    let mut out = Vec::with_capacity(events.len());
    for mut event in events {
        let Some(old) = block_index(&event) else {
            out.push(event);
            continue;
        };
        if text_blocks.contains(&old) {
            if event.event == "content_block_start" && !replaced {
                replaced = true;
                let index = next_index;
                next_index += 1;
                out.push(SseEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "text", "text": ""}
                    }),
                ));
                let pieces = if split_deltas {
                    split_structured_json_deltas(&json_text)
                } else {
                    vec![json_text.clone()]
                };
                for piece in pieces {
                    out.push(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "text_delta", "text": piece}
                        }),
                    ));
                }
                out.push(SseEvent::new(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": index}),
                ));
            }
            continue;
        }
        let new = *index_map.entry(old).or_insert_with(|| {
            let index = next_index;
            next_index += 1;
            index
        });
        event.data["index"] = json!(new);
        out.push(event);
    }
    out
}

enum LiveJsonState {
    /// Non-strict legacy mode or fallback: hold everything until EOF and rewrite in one pass.
    Buffered,
    /// Strict live mode: scanning initial bytes for root `{` / `[` (skipping whitespace,
    /// optional markdown ```json fences, or brief preamble) before switching to live streaming.
    WaitingForRoot {
        root_open: u8,
        root_close: u8,
        text_block_idx: Option<u64>,
        text_start_event: Option<SseEvent>,
        prefix_buf: String,
    },
    /// Actively streaming root JSON live as Kiro chunks arrive, tracking balanced braces/brackets
    /// so trailing markdown fences or commentary after the closing `}` / `]` are discarded cleanly.
    Streaming {
        text_block_idx: u64,
        root_open: u8,
        root_close: u8,
        depth: usize,
        in_string: bool,
        escaped: bool,
        closed: bool,
    },
}

fn find_json_root_start(buf: &str, root_open: u8) -> Option<usize> {
    let bytes = buf.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    // Strip optional opening markdown fence (```json\n or ```\n).
    if bytes[i..].starts_with(b"```") {
        if let Some(nl) = bytes[i..].iter().position(|&b| b == b'\n') {
            i += nl + 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        } else {
            return None;
        }
    }
    if bytes.get(i) == Some(&root_open) {
        return Some(i);
    }
    // Also tolerate brief conversational lead-in before root `{` / `[` (e.g. "Here is the JSON:\n{").
    buf[i..].find(root_open as char).map(|rel| i + rel)
}

fn advance_json_depth(
    chunk: &str,
    root_open: u8,
    root_close: u8,
    depth: &mut usize,
    in_string: &mut bool,
    escaped: &mut bool,
    closed: &mut bool,
) -> String {
    if *closed || chunk.is_empty() {
        return String::new();
    }
    let bytes = chunk.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if *in_string {
            if *escaped {
                *escaped = false;
            } else if b == b'\\' {
                *escaped = true;
            } else if b == b'"' {
                *in_string = false;
            }
            continue;
        }
        match b {
            b'"' => *in_string = true,
            c if c == root_open => *depth += 1,
            c if c == root_close => {
                *depth = depth.saturating_sub(1);
                if *depth == 0 {
                    *closed = true;
                    return chunk[..=idx].to_string();
                }
            }
            _ => {}
        }
    }
    chunk.to_string()
}

/// 流式结构化输出收集器：
/// - 严格 Anthropic 模式（`live_stream=true`）实时剥离可选前导空白/代码围栏并在首个 `{`/`[` 到达时
///   零缓冲直通下发 JSON `text_delta`，根对象闭合后自动丢弃尾部多余字符；
/// - 非严格兼容模式保留缓冲改写语义。
pub(super) struct StructuredCollector {
    schema: Value,
    model: String,
    split_deltas: bool,
    live_stream: bool,
    state: LiveJsonState,
    held: Vec<SseEvent>,
}

impl StructuredCollector {
    pub(super) fn new(schema: Value, model: &str, strict: bool) -> Self {
        let is_array_root = schema.get("type").and_then(Value::as_str) == Some("array");
        let (root_open, root_close) = if is_array_root {
            (b'[', b']')
        } else {
            (b'{', b'}')
        };
        let state = if strict {
            LiveJsonState::WaitingForRoot {
                root_open,
                root_close,
                text_block_idx: None,
                text_start_event: None,
                prefix_buf: String::new(),
            }
        } else {
            LiveJsonState::Buffered
        };
        Self {
            schema,
            model: model.to_string(),
            split_deltas: strict,
            live_stream: strict,
            state,
            held: Vec::new(),
        }
    }

    pub(super) fn hold(&mut self, events: Vec<SseEvent>) {
        let emitted = self.push(events);
        // `hold` is only used for initial pre-stream events (`split_initial_events`);
        // if live mode emitted nothing, state already retained the text_start_event.
        if !emitted.is_empty() {
            self.held.extend(emitted);
        }
    }

    /// 消费一批上游事件并返回可立即推送给客户端的事件（严格模式下零全量缓冲实时直通）。
    pub(super) fn push(&mut self, events: Vec<SseEvent>) -> Vec<SseEvent> {
        if !self.live_stream {
            self.held.extend(events);
            return Vec::new();
        }
        let mut out = Vec::new();
        for ev in events {
            match &mut self.state {
                LiveJsonState::Buffered => {
                    self.held.push(ev);
                }
                LiveJsonState::WaitingForRoot {
                    root_open,
                    root_close,
                    text_block_idx,
                    text_start_event,
                    prefix_buf,
                } => {
                    if ev.event == "content_block_start"
                        && ev.data["content_block"]["type"] == "text"
                    {
                        *text_block_idx = block_index(&ev);
                        *text_start_event = Some(ev);
                        continue;
                    }
                    if ev.event == "content_block_delta"
                        && ev.data["delta"]["type"] == "text_delta"
                        && *text_block_idx == block_index(&ev)
                    {
                        if let Some(piece) = ev.data["delta"]["text"].as_str() {
                            prefix_buf.push_str(piece);
                        }
                        if let Some(start_pos) = find_json_root_start(prefix_buf, *root_open) {
                            let idx = text_block_idx.unwrap_or(0);
                            let ro = *root_open;
                            let rc = *root_close;
                            let json_initial = prefix_buf[start_pos..].to_string();
                            let start_ev = text_start_event.take().unwrap_or_else(|| {
                                SseEvent::new(
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    }),
                                )
                            });
                            if !self.held.is_empty() {
                                out.extend(std::mem::take(&mut self.held));
                            }
                            out.push(start_ev);
                            let mut depth = 0usize;
                            let mut in_string = false;
                            let mut escaped = false;
                            let mut closed = false;
                            let emit_text = advance_json_depth(
                                &json_initial,
                                ro,
                                rc,
                                &mut depth,
                                &mut in_string,
                                &mut escaped,
                                &mut closed,
                            );
                            if !emit_text.is_empty() {
                                out.push(SseEvent::new(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": {"type": "text_delta", "text": emit_text}
                                    }),
                                ));
                            }
                            self.state = LiveJsonState::Streaming {
                                text_block_idx: idx,
                                root_open: ro,
                                root_close: rc,
                                depth,
                                in_string,
                                escaped,
                                closed,
                            };
                        } else if prefix_buf.len() > 240 {
                            // Model emitted lengthy prose without JSON start; fall back to EOF extraction.
                            let idx = text_block_idx.unwrap_or(0);
                            let start_ev = text_start_event.take().unwrap_or_else(|| {
                                SseEvent::new(
                                    "content_block_start",
                                    json!({
                                        "type": "content_block_start",
                                        "index": idx,
                                        "content_block": {"type": "text", "text": ""}
                                    }),
                                )
                            });
                            let text_so_far = std::mem::take(prefix_buf);
                            self.held.push(start_ev);
                            self.held.push(SseEvent::new(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {"type": "text_delta", "text": text_so_far}
                                }),
                            ));
                            self.state = LiveJsonState::Buffered;
                        }
                        continue;
                    }
                    // Non-text events (e.g. thinking / tool_use) stream through immediately when no
                    // pending held text prefix exists; otherwise preserve strict event order.
                    if text_start_event.is_none() && self.held.is_empty() {
                        out.push(ev);
                    } else {
                        self.held.push(ev);
                    }
                }
                LiveJsonState::Streaming {
                    text_block_idx,
                    root_open,
                    root_close,
                    depth,
                    in_string,
                    escaped,
                    closed,
                } => {
                    if ev.event == "content_block_delta"
                        && ev.data["delta"]["type"] == "text_delta"
                        && block_index(&ev) == Some(*text_block_idx)
                    {
                        if let Some(piece) = ev.data["delta"]["text"].as_str() {
                            let emit_text = advance_json_depth(
                                piece,
                                *root_open,
                                *root_close,
                                depth,
                                in_string,
                                escaped,
                                closed,
                            );
                            if !emit_text.is_empty() {
                                out.push(SseEvent::new(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": *text_block_idx,
                                        "delta": {"type": "text_delta", "text": emit_text}
                                    }),
                                ));
                            }
                        }
                        continue;
                    }
                    out.push(ev);
                }
            }
        }
        out
    }

    /// 流被中断：交还尚未下发的缓冲事件。
    pub(super) fn take_unchanged(&mut self) -> Vec<SseEvent> {
        match &mut self.state {
            LiveJsonState::Streaming { .. } => Vec::new(),
            LiveJsonState::WaitingForRoot {
                text_block_idx,
                text_start_event,
                prefix_buf,
                ..
            } => {
                let mut out = std::mem::take(&mut self.held);
                if let Some(start_ev) = text_start_event.take() {
                    out.push(start_ev);
                }
                if !prefix_buf.is_empty() {
                    let idx = text_block_idx.unwrap_or(0);
                    out.push(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": std::mem::take(prefix_buf)}
                        }),
                    ));
                }
                out
            }
            LiveJsonState::Buffered => std::mem::take(&mut self.held),
        }
    }

    /// 流正常结束：若已实时流式下发 JSON，直接透传收尾事件；否则走缓冲提取改写。
    pub(super) fn finish(&mut self, final_events: Vec<SseEvent>) -> Vec<SseEvent> {
        match &mut self.state {
            LiveJsonState::Streaming { .. } => self.push(final_events),
            LiveJsonState::WaitingForRoot {
                text_block_idx,
                text_start_event,
                prefix_buf,
                ..
            } => {
                let mut events = std::mem::take(&mut self.held);
                if let Some(start_ev) = text_start_event.take() {
                    events.push(start_ev);
                }
                if !prefix_buf.is_empty() {
                    let idx = text_block_idx.unwrap_or(0);
                    events.push(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": std::mem::take(prefix_buf)}
                        }),
                    ));
                }
                events.extend(final_events);
                rewrite_sse_events_with_mode(events, &self.schema, &self.model, self.split_deltas)
            }
            LiveJsonState::Buffered => {
                let mut events = std::mem::take(&mut self.held);
                events.extend(final_events);
                rewrite_sse_events_with_mode(events, &self.schema, &self.model, self.split_deltas)
            }
        }
    }
}

/// 把初始事件拆成 (立即发送的 message_start, 需要缓冲的其余事件)。
pub(super) fn split_initial_events(initial: Vec<SseEvent>) -> (Vec<SseEvent>, Vec<SseEvent>) {
    let split = initial
        .iter()
        .position(|event| event.event != "message_start" && event.event != "ping")
        .unwrap_or(initial.len());
    let mut sent = initial;
    let held = sent.split_off(split);
    (sent, held)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn goal_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "ok": {"type": "boolean"},
                "reason": {"type": "string"},
                "impossible": {"type": "boolean"}
            },
            "required": ["ok", "reason"],
            "additionalProperties": false
        })
    }

    fn start(index: u64, block: Value) -> SseEvent {
        SseEvent::new(
            "content_block_start",
            json!({"type": "content_block_start", "index": index, "content_block": block}),
        )
    }
    fn delta(index: u64, delta: Value) -> SseEvent {
        SseEvent::new(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
        )
    }
    fn stop(index: u64) -> SseEvent {
        SseEvent::new(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        )
    }
    fn tail() -> Vec<SseEvent> {
        vec![
            SseEvent::new(
                "message_delta",
                json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 9}}),
            ),
            SseEvent::new("message_stop", json!({"type": "message_stop"})),
        ]
    }

    #[test]
    fn non_stream_replaces_text_keeps_thinking_and_tool_use() {
        let mut body = json!({
            "id": "msg_1", "model": "m", "stop_reason": "end_turn", "usage": {"output_tokens": 5},
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "s"},
                {"type": "text", "text": "The condition holds.\n{\"ok\":true,\"reason\":\"done\"}"},
                {"type": "tool_use", "id": "t", "name": "n", "input": {}}
            ]
        });
        assert!(rewrite_message_json(&mut body, &goal_schema(), "m"));
        assert_eq!(body["id"], "msg_1");
        assert_eq!(body["stop_reason"], "end_turn");
        assert_eq!(body["usage"]["output_tokens"], 5);
        let content = body["content"].as_array().unwrap();
        assert_eq!(content.len(), 3);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(
            content[1],
            json!({"type": "text", "text": "{\"ok\":true,\"reason\":\"done\"}"})
        );
        assert_eq!(content[2]["type"], "tool_use");
    }

    #[test]
    fn non_stream_without_conforming_json_is_unchanged() {
        let original = json!({"content": [{"type": "text", "text": "I'm checking... no json"}]});
        let mut body = original.clone();
        assert!(!rewrite_message_json(&mut body, &goal_schema(), "m"));
        assert_eq!(body, original);
    }

    #[test]
    fn stream_rewrite_emits_single_text_block_and_renumbers() {
        let mut events = vec![
            start(0, json!({"type": "thinking", "thinking": ""})),
            delta(0, json!({"type": "thinking_delta", "thinking": "hmm"})),
            stop(0),
            start(1, json!({"type": "text", "text": ""})),
            delta(
                1,
                json!({"type": "text_delta", "text": "I'm checking. {\"ok\":"}),
            ),
            delta(
                1,
                json!({"type": "text_delta", "text": "false,\"reason\":\"x\"}"}),
            ),
            stop(1),
            start(
                2,
                json!({"type": "tool_use", "id": "t", "name": "n", "input": {}}),
            ),
            stop(2),
        ];
        events.extend(tail());
        let out = rewrite_sse_events(events, &goal_schema(), "m");
        assert_eq!(out[0].event, "content_block_start");
        assert_eq!(out[1].event, "content_block_delta");
        assert_eq!(out[2].event, "content_block_stop");
        assert_eq!(out[3].event, "content_block_start");
        assert_eq!(out[3].data["index"], 1);
        let mut idx = 4usize;
        let mut rebuilt = String::new();
        let mut text_delta_count = 0usize;
        while idx < out.len() && out[idx].event == "content_block_delta" {
            assert_eq!(out[idx].data["index"], 1);
            assert_eq!(out[idx].data["delta"]["type"], "text_delta");
            rebuilt.push_str(out[idx].data["delta"]["text"].as_str().unwrap());
            text_delta_count += 1;
            idx += 1;
        }
        assert!(
            text_delta_count >= 2,
            "structured output should stream incrementally across multiple text_deltas, got {text_delta_count}"
        );
        assert_eq!(rebuilt, "{\"ok\":false,\"reason\":\"x\"}");
        assert_eq!(out[idx].event, "content_block_stop");
        assert_eq!(out[idx + 1].event, "content_block_start");
        assert_eq!(out[idx + 1].data["index"], 2);
        assert_eq!(out[idx + 2].event, "content_block_stop");
        assert_eq!(out[idx + 3].event, "message_delta");
        assert_eq!(out[idx + 3].data["usage"]["output_tokens"], 9);
        assert_eq!(out[idx + 4].event, "message_stop");
        assert_eq!(out.len(), idx + 5);
    }

    #[test]
    fn stream_without_conforming_json_or_with_error_is_unchanged() {
        let mut events = vec![
            start(0, json!({"type": "text", "text": ""})),
            delta(0, json!({"type": "text_delta", "text": "no json here"})),
            stop(0),
        ];
        events.extend(tail());
        let out = rewrite_sse_events(events.clone(), &goal_schema(), "m");
        assert_eq!(
            out.iter().map(SseEvent::to_sse_string).collect::<Vec<_>>(),
            events
                .iter()
                .map(SseEvent::to_sse_string)
                .collect::<Vec<_>>()
        );

        let mut with_error = vec![
            start(0, json!({"type": "text", "text": ""})),
            delta(
                0,
                json!({"type": "text_delta", "text": "{\"ok\":true,\"reason\":\"r\"}"}),
            ),
            SseEvent::new("error", json!({"type": "error"})),
        ];
        with_error.extend(tail());
        let out = rewrite_sse_events(with_error.clone(), &goal_schema(), "m");
        assert_eq!(out.len(), with_error.len());
        assert_eq!(
            out[1].data["delta"]["text"],
            "{\"ok\":true,\"reason\":\"r\"}"
        );
    }

    #[test]
    fn split_initial_events_sends_only_message_start() {
        let initial = vec![
            SseEvent::new("message_start", json!({"type": "message_start"})),
            start(0, json!({"type": "text", "text": ""})),
        ];
        let (sent, held) = split_initial_events(initial);
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].event, "message_start");
        assert_eq!(held.len(), 1);
    }
}
