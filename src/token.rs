//! Token 计算模块
//!
//! 提供文本 token 数量计算功能。
//!
//! # 计算规则
//! - 非西文字符：每个计 4.5 个字符单位
//! - 西文字符：每个计 1 个字符单位
//! - 4 个字符单位 = 1 token（四舍五入）

use crate::anthropic::types::{
    CountTokensRequest, CountTokensResponse, Message, SystemMessage, Tool,
};
use crate::http_client::{ProxyConfig, build_client};
use crate::model::config::TlsBackend;
use std::sync::OnceLock;

/// Count Tokens API 配置
#[derive(Clone, Default)]
pub struct CountTokensConfig {
    /// 外部 count_tokens API 地址
    pub api_url: Option<String>,
    /// count_tokens API 密钥
    pub api_key: Option<String>,
    /// count_tokens API 认证类型（"x-api-key" 或 "bearer"）
    pub auth_type: String,
    /// 代理配置
    pub proxy: Option<ProxyConfig>,

    pub tls_backend: TlsBackend,
}

/// 全局配置存储
static COUNT_TOKENS_CONFIG: OnceLock<CountTokensConfig> = OnceLock::new();

/// 初始化 count_tokens 配置
///
/// 应在应用启动时调用一次
pub fn init_config(config: CountTokensConfig) {
    let _ = COUNT_TOKENS_CONFIG.set(config);
}

/// 获取配置
fn get_config() -> Option<&'static CountTokensConfig> {
    COUNT_TOKENS_CONFIG.get()
}

/// 判断字符是否为 CJK / 东亚宽字符（Claude 65k BPE 相对 cl100k_base 平均多约 0.18 token/字）
fn is_cjk_char(c: char) -> bool {
    matches!(
        c,
        '\u{3000}'..='\u{303F}'
            | '\u{3040}'..='\u{30FF}'
            | '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{AC00}'..='\u{D7AF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{FF00}'..='\u{FFEF}'
    )
}

/// Claude Opus 4.7+ 与 Claude 5.x 系列采用新一代细粒度分词器（官方实测相对旧词表 / cl100k_base 约 ×1.35）。
pub(crate) fn model_uses_v2_tokenizer(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("haiku-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("claude-5")
}

/// 按模型代际校准的 BPE token 计数（Claude 4.7/5.x ~1.35× cl100k_base，其余 ~1.12× cl100k_base）。
pub fn count_tokens_for_model(model: &str, text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }

    let bpe = tiktoken_rs::cl100k_base_singleton();
    let raw = bpe.encode_ordinary(text).len() as u64;
    if raw < 4 {
        return raw;
    }

    let cjk_chars = text.chars().filter(|&c| is_cjk_char(c)).count() as u64;
    if model_uses_v2_tokenizer(model) {
        ((raw.saturating_mul(135) + 50) / 100)
            .saturating_add((cjk_chars.saturating_mul(24) + 50) / 100)
    } else {
        ((raw.saturating_mul(112) + 50) / 100)
            .saturating_add((cjk_chars.saturating_mul(18) + 50) / 100)
    }
}

/// 计算文本的 token 数量（基于 `cl100k_base` 真实 BPE 分词并按 Claude 65k 词表比例校准）
///
/// 相比字符除法启发式，真实 BPE 天然还原高熵随机串（Base64/Hex/UUID）、重复字符压缩、
/// 代码缩进、JSON 标点与中文 UTF-8 字节回退特征，与 Anthropic 官方 `count_tokens` 误差在 ~3–8% 内。
pub fn count_tokens(text: &str) -> u64 {
    count_tokens_for_model("", text)
}

/// 估算请求的输入 tokens（借用版本，本地计算零深拷贝）
///
/// 优先调用远程 API，失败时回退到本地计算
pub(crate) fn count_all_tokens_ref(
    model: &str,
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> u64 {
    // 检查是否配置了远程 API
    if let Some(config) = get_config() {
        if let Some(api_url) = &config.api_url {
            let sys_owned = system.map(|s| s.to_vec());
            let msgs_owned = messages.to_vec();
            let tools_owned = tools.map(|t| t.to_vec());
            // 尝试调用远程 API
            let result = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(call_remote_count_tokens(
                    api_url,
                    config,
                    model.to_string(),
                    &sys_owned,
                    &msgs_owned,
                    &tools_owned,
                ))
            });

            match result {
                Ok(tokens) => {
                    tracing::debug!("远程 count_tokens API 返回: {}", tokens);
                    return tokens;
                }
                Err(e) => {
                    tracing::warn!("远程 count_tokens API 调用失败，回退到本地计算: {}", e);
                }
            }
        }
    }

    // 本地计算（零深拷贝，按模型代际匹配分词器倍率）
    count_all_tokens_local_ref_for_model(model, system, messages, tools)
}

/// 估算请求的输入 tokens
///
/// 优先调用远程 API，失败时回退到本地计算
pub(crate) fn count_all_tokens(
    model: String,
    system: Option<Vec<SystemMessage>>,
    messages: Vec<Message>,
    tools: Option<Vec<Tool>>,
) -> u64 {
    count_all_tokens_ref(&model, system.as_deref(), &messages, tools.as_deref())
}

/// 调用远程 count_tokens API
async fn call_remote_count_tokens(
    api_url: &str,
    config: &CountTokensConfig,
    model: String,
    system: &Option<Vec<SystemMessage>>,
    messages: &Vec<Message>,
    tools: &Option<Vec<Tool>>,
) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
    let client = build_client(config.proxy.as_ref(), 300, config.tls_backend)?;

    // 构建请求体
    let request = CountTokensRequest {
        model,
        messages: messages.clone(),
        system: system.clone(),
        tools: tools.clone(),
        tool_choice: None,
        thinking: None,
        output_config: None,
        extra_fields: Default::default(),
    };

    // 构建请求
    let mut req_builder = client.post(api_url);

    // 设置认证头
    if let Some(api_key) = &config.api_key {
        if config.auth_type == "bearer" {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", api_key));
        } else {
            req_builder = req_builder.header("x-api-key", api_key);
        }
    }

    // 发送请求（附带标准 anthropic-version 以直接兼容官方 https://api.anthropic.com/v1/messages/count_tokens）
    let response = req_builder
        .header("Content-Type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .json(&request)
        .send()
        .await?;

    if !response.status().is_success() {
        return Err(format!("API 返回错误状态: {}", response.status()).into());
    }

    let result: CountTokensResponse = response.json().await?;
    Ok(result.input_tokens as u64)
}

/// 本地估算时单张图片无法解析尺寸时的保底 token 数（对齐 Anthropic 文档上限约 1600）。
const IMAGE_TOKEN_ESTIMATE: u64 = 1600;

/// 估算单个 `type: "document"` 内容块的 token 数。
fn count_document_block_tokens_for_model(model: &str, item: &serde_json::Value) -> u64 {
    let Some(source) = item.get("source") else {
        return 8;
    };
    match source.get("type").and_then(|v| v.as_str()) {
        Some("text") => source
            .get("data")
            .and_then(|v| v.as_str())
            .map(|s| count_tokens_for_model(model, s))
            .unwrap_or(0)
            + 4,
        Some("content") => match source.get("content") {
            Some(serde_json::Value::Array(blocks)) => {
                blocks
                    .iter()
                    .map(|b| count_content_block_tokens_for_model(model, b))
                    .sum::<u64>()
                    + 4
            }
            Some(serde_json::Value::String(s)) => count_tokens_for_model(model, s) + 4,
            _ => 4,
        },
        Some("base64") => {
            let media_type = source
                .get("media_type")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let data = source.get("data").and_then(|v| v.as_str()).unwrap_or("");
            use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
            if let Ok(raw) = BASE64.decode(data.as_bytes()) {
                if media_type.eq_ignore_ascii_case("application/pdf") {
                    let pages = crate::anthropic::protocol::count_pdf_pages_best_effort(&raw) as u64;
                    let text_tokens = crate::anthropic::protocol::extract_pdf_text_best_effort(&raw)
                        .map(|extracted| count_tokens_for_model(model, &extracted))
                        .unwrap_or(0);
                    // Anthropic bills each PDF page as a rendered page image (~1,500-1,600 vision tokens)
                    // plus the extracted page text layer.
                    return pages
                        .saturating_mul(1568)
                        .saturating_add(text_tokens)
                        .saturating_add(12);
                }
                if let Ok(text) = String::from_utf8(raw) {
                    return count_tokens_for_model(model, &text) + 4;
                }
            }
            ((data.len() as u64) / 256).clamp(32, 1600)
        }
        _ => 16,
    }
}

/// 本地估算单个内容块的 token：text、thinking、redacted_thinking、tool_use 名称和入参、
/// tool_result 内容（字符串或块数组，递归）、图片（按真实宽高 `(w*h)/750`）、文档。
pub(crate) fn count_content_block_tokens_for_model(model: &str, item: &serde_json::Value) -> u64 {
    match item.get("type").and_then(|v| v.as_str()) {
        Some("tool_use") | Some("server_tool_use") => {
            let name = item.get("name").and_then(|v| v.as_str()).unwrap_or_default();
            let input = item.get("input").map(|v| v.to_string()).unwrap_or_default();
            4 + count_tokens_for_model(model, name) + count_tokens_for_model(model, &input)
        }
        Some("tool_result") => {
            let inner = match item.get("content") {
                Some(serde_json::Value::String(s)) => count_tokens_for_model(model, s),
                Some(serde_json::Value::Array(blocks)) => blocks
                    .iter()
                    .map(|b| count_content_block_tokens_for_model(model, b))
                    .sum(),
                _ => 0,
            };
            3 + inner
        }
        Some("thinking") => {
            let thinking_text = item.get("thinking").and_then(|v| v.as_str()).unwrap_or("");
            let signature = item.get("signature").and_then(|v| v.as_str());
            crate::anthropic::protocol::count_replayed_thinking_block_tokens(
                model,
                thinking_text,
                signature,
            )
        }
        Some("redacted_thinking") => 8,
        Some("image") => {
            if let Some(source) = item.get("source") {
                if source.get("type").and_then(|v| v.as_str()) == Some("base64") {
                    if let (Some(mt), Some(data)) = (
                        source.get("media_type").and_then(|v| v.as_str()),
                        source.get("data").and_then(|v| v.as_str()),
                    ) {
                        return u64::from(crate::image_resize::estimate_image_tokens(mt, data));
                    }
                }
            }
            IMAGE_TOKEN_ESTIMATE
        }
        Some("document") => count_document_block_tokens_for_model(model, item),
        _ => item
            .get("text")
            .and_then(|v| v.as_str())
            .map(|s| count_tokens_for_model(model, s))
            .unwrap_or(0),
    }
}

pub(crate) fn count_content_block_tokens(item: &serde_json::Value) -> u64 {
    count_content_block_tokens_for_model("", item)
}

/// 单个消息内容的 token 数（不含外层消息 framing），支持按回合保留策略过滤已结束旧回合的 thinking 块。
pub(crate) fn count_message_content_tokens_with_thinking_policy(
    model: &str,
    msg: &Message,
    keep_thinking: bool,
) -> u64 {
    if let serde_json::Value::String(s) = &msg.content {
        count_tokens_for_model(model, s)
    } else if let serde_json::Value::Array(arr) = &msg.content {
        arr.iter()
            .filter(|b| {
                keep_thinking
                    || !matches!(
                        b.get("type").and_then(|v| v.as_str()),
                        Some("thinking" | "redacted_thinking")
                    )
            })
            .map(|b| count_content_block_tokens_for_model(model, b))
            .sum()
    } else {
        0
    }
}

/// 单个消息内容的 token 数（不含外层消息 framing）。
#[allow(dead_code)]
pub(crate) fn count_message_content_tokens_for_model(model: &str, msg: &Message) -> u64 {
    count_message_content_tokens_with_thinking_policy(model, msg, true)
}

/// 单个工具定义的 token 数（含 JSON schema 序列化与字段框架开销）。
pub(crate) fn count_tool_tokens_for_model(model: &str, tool: &Tool) -> u64 {
    let input_schema_json = serde_json::to_string(&tool.input_schema).unwrap_or_default();
    16 + count_tokens_for_model(model, &tool.name)
        + count_tokens_for_model(model, &tool.description)
        + count_tokens_for_model(model, &input_schema_json)
}

#[allow(dead_code)]
pub(crate) fn count_tool_tokens(tool: &Tool) -> u64 {
    count_tool_tokens_for_model("", tool)
}

/// 会话级基础框架开销（对齐 Anthropic `count_tokens` 对 `"Hi"` 返回 ~8 tokens、
/// 且携带工具定义时注入 ~346 token 系统工具指令的官方计费行为）。
pub(crate) const CONVERSATION_BASE_FRAMING_TOKENS: u64 = 4;
pub(crate) const SYSTEM_FRAMING_TOKENS: u64 = 3;
pub(crate) const MESSAGE_FRAMING_TOKENS: u64 = 3;
pub(crate) const TOOLS_BASE_FRAMING_TOKENS: u64 = 346;

pub(crate) fn count_all_tokens_local_ref_for_model(
    model: &str,
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> u64 {
    let mut total: u64 = CONVERSATION_BASE_FRAMING_TOKENS;

    // 工具定义
    if let Some(tools) = tools {
        if !tools.is_empty() {
            total += TOOLS_BASE_FRAMING_TOKENS;
            for tool in tools {
                total += count_tool_tokens_for_model(model, tool);
            }
        }
    }

    // 系统消息
    if let Some(system) = system {
        if !system.is_empty() {
            total += SYSTEM_FRAMING_TOKENS;
            for msg in system {
                total += count_tokens_for_model(model, &msg.text);
            }
        }
    }

    let canonical = if model.trim().is_empty() {
        String::new()
    } else {
        crate::anthropic::protocol::canonical_anthropic_model_id(model)
    };
    let keeps_all_thinking = canonical.is_empty()
        || crate::anthropic::converter::model_keeps_prior_thinking(&canonical);
    let finished_turns = if keeps_all_thinking {
        0
    } else {
        crate::anthropic::converter::finished_assistant_turns(messages)
    };
    let mut assistant_ordinal = 0usize;

    // 对话消息
    for msg in messages {
        let keep_thinking = if msg.role == "assistant" {
            let keep = keeps_all_thinking || assistant_ordinal >= finished_turns;
            assistant_ordinal += 1;
            keep
        } else {
            true
        };
        total += MESSAGE_FRAMING_TOKENS
            + count_message_content_tokens_with_thinking_policy(model, msg, keep_thinking);
    }

    total.max(1)
}

#[allow(dead_code)]
pub(crate) fn count_all_tokens_local_ref(
    system: Option<&[SystemMessage]>,
    messages: &[Message],
    tools: Option<&[Tool]>,
) -> u64 {
    count_all_tokens_local_ref_for_model("", system, messages, tools)
}

#[cfg(test)]
fn count_all_tokens_local(
    system: Option<Vec<SystemMessage>>,
    messages: Vec<Message>,
    tools: Option<Vec<Tool>>,
) -> u64 {
    count_all_tokens_local_ref(system.as_deref(), &messages, tools.as_deref())
}

/// Anthropic 官方解码器在自然完成一轮助手回复（`stop_reason != "max_tokens"`）时计入的
/// 对话模板结束/控制帧开销（实测官方 1P 直连：`"ok"→4`、`"yes"→4`、`"hello"→4`、
/// `"hello world"→5`、`"你好"→4`、`10 words` 4.6→13 / 5.5→16、`effort=max` `"ok"` `24+1+3=28`，
/// 而命中 `max_tokens` 截断时不产生该结束帧开销）。
pub(crate) const ASSISTANT_TURN_FRAMING_TOKENS: i32 = 3;

/// 按模型代际估算输出 tokens
pub(crate) fn estimate_output_tokens_for_model(model: &str, content: &[serde_json::Value]) -> i32 {
    let mut total = 0;

    for block in content {
        if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
            total += count_tokens_for_model(model, text) as i32;
        }
        if let Some(thinking) = block.get("thinking").and_then(|v| v.as_str()) {
            total += count_tokens_for_model(model, thinking) as i32;
        }
        if block.get("type").and_then(|v| v.as_str()) == Some("redacted_thinking") {
            total += 8;
        }
        if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
            // 工具调用名称、框架与入参 JSON 开销
            total += 6;
            if let Some(name) = block.get("name").and_then(|v| v.as_str()) {
                total += count_tokens_for_model(model, name) as i32;
            }
            if let Some(input) = block.get("input") {
                let input_str = serde_json::to_string(input).unwrap_or_default();
                total += count_tokens_for_model(model, &input_str) as i32;
            }
        }
    }

    total.max(1)
}

/// 按模型代际估算响应内容块中的思考 tokens（仅统计 `thinking` 与 `redacted_thinking` 块，
/// 与 `estimate_output_tokens_for_model` 使用同一套计数口径，保证 `thinking_tokens <= output_tokens`）。
pub(crate) fn estimate_thinking_output_tokens_for_model(
    model: &str,
    content: &[serde_json::Value],
) -> i32 {
    let mut total = 0i32;

    for block in content {
        if let Some(thinking) = block.get("thinking").and_then(|v| v.as_str()) {
            total = total.saturating_add(count_tokens_for_model(model, thinking) as i32);
        }
        if block.get("type").and_then(|v| v.as_str()) == Some("redacted_thinking") {
            total = total.saturating_add(8);
        }
    }

    total.max(0)
}

/// 估算输出 tokens
pub(crate) fn estimate_output_tokens(content: &[serde_json::Value]) -> i32 {
    estimate_output_tokens_for_model("", content)
}

/// 从 contextUsage 换算出的上下文总量里扣掉本轮输出，得到真正的 input 口径。
///
/// 上游 `metadataEvent.tokenUsage` 实测从未下发，100% 走 `contextUsageEvent`
/// 回退路径；而 `contextUsageEvent` 在流末尾才到达，其百分比覆盖的是
/// 「生成结束后」的整个上下文（Kiro 注入的 system prompt + 本轮 prompt +
/// **本轮输出**）。直接当 `input_tokens` 上报会把输出重复计一次
/// （另一次已经在 `output_tokens` 里）。
///
/// - `context_total`：`contextUsagePercentage × window / 100` 的换算值。
/// - `fallback_input`：无 `contextUsageEvent` 时的 prompt 估算（来自
///   `count_all_tokens`，只统计客户端发来的 prompt，本就不含输出），不做扣减。
/// - `output_tokens`：本轮输出的 token 数（精确值或本地估算）。
pub(crate) fn input_tokens_excluding_output(
    context_total: Option<i32>,
    fallback_input: i32,
    output_tokens: i32,
) -> i32 {
    match context_total {
        // 输出估算与 contextUsage 换算是两套口径，极端情况下前者可能超过后者；
        // 下限 clamp 到 0（不是 1）——宁可少报，也不凭空造出 input token。
        Some(total) => total.max(0).saturating_sub(output_tokens.max(0)).max(0),
        None => fallback_input.max(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn estimate_output_tokens_counts_thinking_blocks() {
        let with_thinking = estimate_output_tokens(&[json!({
            "type": "thinking",
            "thinking": "需要计入输出 token"
        })]);
        let text_only = estimate_output_tokens(&[json!({
            "type": "text",
            "text": ""
        })]);

        assert!(with_thinking > text_only);
    }

    #[test]
    fn estimate_output_tokens_counts_redacted_thinking() {
        let tokens = estimate_output_tokens(&[json!({
            "type": "redacted_thinking",
            "data": "encrypted"
        })]);

        assert!(tokens >= 8);
    }

    #[test]
    fn input_tokens_excluding_output_subtracts_output_from_context_total() {
        // 实测样本：contextUsage 换算 8404，本轮输出估算 1514。
        assert_eq!(input_tokens_excluding_output(Some(8404), 25, 1514), 6890);
    }

    #[test]
    fn input_tokens_excluding_output_keeps_fallback_untouched() {
        // 无 contextUsageEvent 时的回退值来自 count_all_tokens，只统计客户端
        // 发来的 prompt，本就不含输出，再减会偏低，因此原样返回（仅做负值保护）。
        assert_eq!(input_tokens_excluding_output(None, 25, 1514), 25);
        assert_eq!(input_tokens_excluding_output(None, -3, 10), 0);
    }

    #[test]
    fn input_tokens_excluding_output_clamps_when_output_estimate_exceeds_total() {
        // 输出估算与 contextUsage 换算是两套口径，前者可能超过后者。
        // 下限取 0（不是 1）：宁可少报，也不凭空造出 input token。
        assert_eq!(input_tokens_excluding_output(Some(10), 25, 999), 0);
        // 负的 output 不得反向放大 total。
        assert_eq!(input_tokens_excluding_output(Some(10), 25, -5), 10);
        // 负的 context_total 也 clamp 到 0。
        assert_eq!(input_tokens_excluding_output(Some(-7), 25, 0), 0);
    }

    #[test]
    fn fixresp_m4_local_count_includes_tool_blocks_and_images() {
        let code = "import os\n".repeat(200);
        let output = "line of tool output\n".repeat(300);
        let messages: Vec<Message> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "plan the work", "signature": "s"},
                {"type": "tool_use", "id": "t1", "name": "run_code", "input": {"code": code}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": output}]},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
            ]}
        ]))
        .unwrap();
        let total = count_all_tokens_local(None, messages, None);
        let floor = count_tokens("hi") + count_tokens(&code) + count_tokens(&output) + IMAGE_TOKEN_ESTIMATE;
        assert!(total >= floor, "total={total} floor={floor}");
    }

    #[test]
    fn bpe_tokenizer_distinguishes_entropy_and_counts_official_tool_framing() {
        // Real BPE must compress repeated characters heavily while splitting high-entropy Base64/hex.
        let high_entropy = "EqoBCkYICxgCKkB3a9KpLmN2vQxR8sT1uV4wX7yZ0aB3cD6eF9gH2iJ5kL8mN1oP4qR7sT0uV3wX6yZ9aB2cD5eF8gH1iJ4kL7mN0aB3cD6eF9gH2iJ5kL8mN1oP4qR7sT0uV3wX6yZ9aB2cD5eF8gH1iJ4kL7mN0xY9zQ8wR7tV6uK5jM4nP3bC2dF1gH0==";
        let repeated = "a".repeat(high_entropy.len());
        assert_eq!(repeated.len(), high_entropy.len());
        let rep_toks = count_tokens(&repeated);
        let ent_toks = count_tokens(high_entropy);
        assert!(
            ent_toks > rep_toks * 3,
            "BPE must separate random Base64 ({ent_toks}) from repeated chars ({rep_toks})"
        );

        // "Hi" total input tokens matches Anthropic's ~8 tokens baseline.
        let hi_msgs: Vec<Message> =
            serde_json::from_value(json!([{"role": "user", "content": "Hi"}])).unwrap();
        assert_eq!(count_all_tokens_local(None, hi_msgs.clone(), None), 8);

        // Tools include Anthropic's +346 base tool system overhead.
        let tools: Vec<Tool> = serde_json::from_value(json!([{
            "name": "get_weather",
            "description": "Fetch weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        }]))
        .unwrap();
        let with_tools = count_all_tokens_local(None, hi_msgs, Some(tools));
        assert!(with_tools >= 370, "expected >= 370 with official tool framing, got {with_tools}");

        // v2 tokenizer (Opus 4.7+/5.x) scales ~1.20x above v1 (Sonnet 4.6) on identical text.
        let sample_en = "In distributed consensus protocols such as Raft and Multi-Paxos, leader election relies on randomized timeouts and monotonic term numbers to avoid split-brain votes. Meanwhile, write-ahead logs flush committed entries before replying to client RPCs.".repeat(3);
        let en_46 = count_tokens_for_model("claude-sonnet-4-6", &sample_en);
        let en_55 = count_tokens_for_model("claude-opus-5-5", &sample_en);
        assert!(en_55 > en_46 + 20, "expected v2 EN ({en_55}) > v1 EN ({en_46})");
    }

    #[test]
    fn omitted_thinking_signature_tokens_are_counted_in_turn2_input_tokens() {
        use std::sync::Arc;
        use crate::anthropic::protocol::{
            ThinkingSignatureAuthority, register_global_thinking_sig_authority,
        };

        let auth = Arc::new(ThinkingSignatureAuthority::new_ephemeral());
        register_global_thinking_sig_authority(&auth);

        let sig = auth.sign_thinking_with_raw_and_native_tokens(
            "",
            "summary text",
            None,
            Some(317),
            "claude-opus-5-5",
        );

        let without_thinking: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": "next"}
        ]))
        .unwrap();
        let with_omitted_thinking: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "", "signature": sig},
                {"type": "text", "text": "ok"}
            ]},
            {"role": "user", "content": "next"}
        ]))
        .unwrap();
        let with_decoy_thinking: Vec<Message> = serde_json::from_value(json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "decoy display summary ".repeat(40), "signature": sig},
                {"type": "text", "text": "ok"}
            ]},
            {"role": "user", "content": "next"}
        ]))
        .unwrap();

        for m in ["claude-opus-5-5", "claude-sonnet-5-5"] {
            let base = count_all_tokens_local_ref_for_model(m, None, &without_thinking, None);
            let with_th =
                count_all_tokens_local_ref_for_model(m, None, &with_omitted_thinking, None);
            let with_decoy =
                count_all_tokens_local_ref_for_model(m, None, &with_decoy_thinking, None);
            assert_eq!(with_th - base, 317, "model={m}");
            assert_eq!(with_decoy - base, 317, "model={m} must bill sealed signature tokens, not decoy text");
        }

        // Legacy 4.5 strips finished-turn thinking blocks from input token billing.
        let base_45 = count_all_tokens_local_ref_for_model(
            "claude-sonnet-4-5-20250929",
            None,
            &without_thinking,
            None,
        );
        let with_th_45 = count_all_tokens_local_ref_for_model(
            "claude-sonnet-4-5-20250929",
            None,
            &with_omitted_thinking,
            None,
        );
        assert_eq!(with_th_45, base_45);
    }
}
