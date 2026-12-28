//! WebSearch 工具处理模块
//!
//! 实现 Anthropic WebSearch 请求到 Kiro MCP 的转换和响应生成

use std::convert::Infallible;

use axum::{
    body::Body,
    http::{StatusCode, header},
    response::Response,
};
use bytes::Bytes;
use futures::{Stream, stream};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::admin::trace_db::TraceSink;

use super::stream::SseEvent;
use super::types::MessagesRequest;

/// MCP 请求
#[derive(Debug, Serialize)]
pub struct McpRequest {
    pub id: String,
    pub jsonrpc: String,
    pub method: String,
    pub params: McpParams,
}

/// MCP 请求参数
#[derive(Debug, Serialize)]
pub struct McpParams {
    pub name: String,
    pub arguments: McpArguments,
}

/// MCP 参数
#[derive(Debug, Serialize)]
pub struct McpArguments {
    pub query: String,
}

/// MCP 响应
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct McpResponse {
    pub error: Option<McpError>,
    pub id: String,
    pub jsonrpc: String,
    pub result: Option<McpResult>,
}

/// MCP 错误
#[derive(Debug, Deserialize)]
pub struct McpError {
    pub code: Option<i32>,
    pub message: Option<String>,
}

/// MCP 结果
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct McpResult {
    pub content: Vec<McpContent>,
    #[serde(rename = "isError")]
    pub is_error: bool,
}

/// MCP 内容
#[derive(Debug, Deserialize)]
pub struct McpContent {
    #[serde(rename = "type")]
    pub content_type: String,
    pub text: String,
}

/// WebSearch 搜索结果
#[derive(Debug, Deserialize)]
#[allow(dead_code)]
pub struct WebSearchResults {
    pub results: Vec<WebSearchResult>,
    #[serde(rename = "totalResults")]
    pub total_results: Option<i32>,
    pub query: Option<String>,
    pub error: Option<String>,
}

/// 单个搜索结果
#[derive(Debug, Deserialize, Clone)]
#[allow(dead_code)]
pub struct WebSearchResult {
    pub title: String,
    pub url: String,
    pub snippet: Option<String>,
    #[serde(rename = "publishedDate")]
    pub published_date: Option<i64>,
    pub id: Option<String>,
    pub domain: Option<String>,
    #[serde(rename = "maxVerbatimWordLimit")]
    pub max_verbatim_word_limit: Option<i32>,
    #[serde(rename = "publicDomain")]
    pub public_domain: Option<bool>,
}

fn is_native_web_search_tool(t: &crate::anthropic::types::Tool) -> bool {
    t.name == "web_search"
        && t.tool_type
            .as_deref()
            .is_some_and(|typ| typ.starts_with("web_search_"))
}

/// 检查请求是否为纯 WebSearch 请求
///
/// 条件：tools 有且只有一个，且为 Anthropic 原生 web_search 工具。
pub fn has_web_search_tool(req: &MessagesRequest) -> bool {
    req.tools.as_ref().is_some_and(|tools| {
        tools.len() == 1 && tools.first().is_some_and(is_native_web_search_tool)
    })
}

/// 仅当请求为 Claude Code 专用直通搜索格式（`"Perform a web search for the query: ..."`）
/// 时才走绕过 LLM 的 MCP 直通快路径；其他携带 `web_search` 工具的正常对话一律走
/// `run_web_search_loop`，让模型自主决定是否搜索并由模型生成回答。
pub(crate) fn is_explicit_web_search_fast_path(req: &MessagesRequest) -> bool {
    if !has_web_search_tool(req) {
        return false;
    }
    let Some(last_user) = req.messages.iter().rev().find(|m| m.role == "user") else {
        return false;
    };
    let text = match &last_user.content {
        serde_json::Value::String(s) => s.as_str(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .find(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
            .and_then(|b| b.get("text"))
            .and_then(|t| t.as_str())
            .unwrap_or(""),
        _ => "",
    };
    text.starts_with("Perform a web search for the query: ")
}

/// Checks whether the request contains a native `web_search` tool (mixed or single-tool
/// conversational request) that should run through the agentic web search loop.
pub(crate) fn has_web_search_among_tools(req: &MessagesRequest) -> bool {
    req.tools
        .as_ref()
        .is_some_and(|tools| tools.iter().any(is_native_web_search_tool))
        && !is_explicit_web_search_fast_path(req)
}

/// 从消息中提取搜索查询
///
/// 读取最后一条 user 消息里的第一个文本块（多轮对话里要搜的是最新的问题，不是第一条），
/// 并去除 "Perform a web search for the query: " 前缀
pub fn extract_search_query(req: &MessagesRequest) -> Option<String> {
    let last_user = req.messages.iter().rev().find(|m| m.role == "user")?;

    // 提取文本内容
    let text = match &last_user.content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .find(|b| b.get("type").and_then(|t| t.as_str()) == Some("text"))
            .and_then(|b| b.get("text"))
            .and_then(|t| t.as_str())?
            .to_string(),
        _ => return None,
    };

    // 去除前缀 "Perform a web search for the query: "
    const PREFIX: &str = "Perform a web search for the query: ";
    let query = if text.starts_with(PREFIX) {
        text[PREFIX.len()..].to_string()
    } else {
        text
    };

    if query.is_empty() { None } else { Some(query) }
}

/// 生成22位大小写字母和数字的随机字符串
fn generate_random_id_22() -> String {
    const CHARSET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    (0..22)
        .map(|_| {
            let idx = fastrand::usize(..CHARSET.len());
            CHARSET[idx] as char
        })
        .collect()
}

/// 生成8位小写字母和数字的随机字符串
fn generate_random_id_8() -> String {
    const CHARSET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    (0..8)
        .map(|_| {
            let idx = fastrand::usize(..CHARSET.len());
            CHARSET[idx] as char
        })
        .collect()
}

/// 创建 MCP 请求
///
/// ID 格式: web_search_tooluse_{22位随机}_{毫秒时间戳}_{8位随机}
pub fn create_mcp_request(query: &str) -> (String, McpRequest) {
    let random_22 = generate_random_id_22();
    let timestamp = chrono::Utc::now().timestamp_millis();
    let random_8 = generate_random_id_8();

    let request_id = format!(
        "web_search_tooluse_{}_{}_{}",
        random_22, timestamp, random_8
    );

    // 官方 Anthropic server_tool_use ID 格式: `srvtoolu_01<22 base58>`
    let tool_use_id = super::protocol::generate_server_tool_use_id();

    let request = McpRequest {
        id: request_id,
        jsonrpc: "2.0".to_string(),
        method: "tools/call".to_string(),
        params: McpParams {
            name: "web_search".to_string(),
            arguments: McpArguments {
                query: query.to_string(),
            },
        },
    };

    (tool_use_id, request)
}

/// 解析 MCP 响应中的搜索结果
pub fn parse_search_results(mcp_response: &McpResponse) -> Option<WebSearchResults> {
    let result = mcp_response.result.as_ref()?;
    let content = result.content.first()?;

    if content.content_type != "text" {
        return None;
    }

    serde_json::from_str(&content.text).ok()
}

/// 生成 WebSearch SSE 响应流
pub fn create_websearch_sse_stream(
    model: String,
    query: String,
    tool_use_id: String,
    search_results: Option<WebSearchResults>,
    input_tokens: i32,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let events =
        generate_websearch_events(&model, &query, &tool_use_id, search_results, input_tokens);

    stream::iter(
        events
            .into_iter()
            .map(|e| Ok(Bytes::from(e.to_sse_string()))),
    )
}

/// 生成 WebSearch SSE 事件序列
fn generate_websearch_events(
    model: &str,
    query: &str,
    tool_use_id: &str,
    search_results: Option<WebSearchResults>,
    input_tokens: i32,
) -> Vec<SseEvent> {
    let mut events = Vec::new();
    let message_id = super::protocol::generate_message_id();

    // 1. message_start
    events.push(SseEvent::new(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 0,
                        "ephemeral_1h_input_tokens": 0
                    },
                    "service_tier": "standard"
                }
            }
        }),
    ));

    // 1b. ping (matches official Anthropic SSE framing right after message_start)
    events.push(SseEvent::new("ping", json!({ "type": "ping" })));

    // 2. content_block_start (server_tool_use, index 0)
    events.push(SseEvent::new(
        "content_block_start",
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "id": tool_use_id,
                "type": "server_tool_use",
                "name": "web_search",
                "input": {"query": query}
            }
        }),
    ));

    // 3. content_block_stop (server_tool_use)
    events.push(SseEvent::new(
        "content_block_stop",
        json!({
            "type": "content_block_stop",
            "index": 0
        }),
    ));

    // 4. content_block_start (web_search_tool_result, index 1)
    let search_content = websearch_result_content(&search_results);

    events.push(SseEvent::new(
        "content_block_start",
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "web_search_tool_result",
                "tool_use_id": tool_use_id,
                "content": search_content
            }
        }),
    ));

    // 5. content_block_stop (web_search_tool_result)
    events.push(SseEvent::new(
        "content_block_stop",
        json!({
            "type": "content_block_stop",
            "index": 1
        }),
    ));

    // 6. content_block_start (text, index 2)
    events.push(SseEvent::new(
        "content_block_start",
        json!({
            "type": "content_block_start",
            "index": 2,
            "content_block": {
                "type": "text",
                "text": ""
            }
        }),
    ));

    // 7. content_block_delta (text_delta) - 搜索结果列表
    let summary = generate_search_summary(query, &search_results);

    // 分块发送文本
    let chunk_size = 100;
    for chunk in summary.chars().collect::<Vec<_>>().chunks(chunk_size) {
        let text: String = chunk.iter().collect();
        events.push(SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": 2,
                "delta": {
                    "type": "text_delta",
                    "text": text
                }
            }),
        ));
    }

    // 8. content_block_stop (text)
    events.push(SseEvent::new(
        "content_block_stop",
        json!({
            "type": "content_block_stop",
            "index": 2
        }),
    ));

    // 9. message_delta
    let output_tokens = crate::token::count_tokens(&summary).max(1) as i32;
    events.push(SseEvent::new(
        "message_delta",
        json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": "end_turn",
                "stop_sequence": null
            },
            "usage": {
                "input_tokens": input_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": output_tokens,
                "server_tool_use": {
                    "web_search_requests": 1
                },
                "service_tier": "standard"
            }
        }),
    ));

    // 10. message_stop
    events.push(SseEvent::new(
        "message_stop",
        json!({
            "type": "message_stop"
        }),
    ));

    events
}

/// 生成搜索结果列表文字（纯 WebSearch 回包的正文，也是 websearch_loop 回给上游的 tool_result）。
pub(crate) fn generate_search_summary(query: &str, results: &Option<WebSearchResults>) -> String {
    let mut summary = format!("Search results for \"{}\":\n\n", query);

    if let Some(results) = results {
        for (i, result) in results.results.iter().enumerate() {
            summary.push_str(&format!("{}. **{}**\n", i + 1, result.title));
            if let Some(ref snippet) = result.snippet {
                let truncated = match snippet.char_indices().nth(200) {
                    Some((idx, _)) => format!("{}...", &snippet[..idx]),
                    None => snippet.clone(),
                };
                summary.push_str(&format!("   {}\n", truncated));
            }
            summary.push_str(&format!("   Source: {}\n\n", result.url));
        }
    } else {
        summary.push_str("No results found.\n");
    }

    summary
}

/// Formats `published_date` (epoch ms) or falls back to extracting a real `YYYY-MM-DD` /
/// `YYYY/MM/DD` date from the URL or snippet into Anthropic's `"Month D, YYYY"` format.
pub(super) fn infer_page_age(
    published_date: Option<i64>,
    url: &str,
    snippet: &str,
) -> Option<String> {
    if let Some(ms) = published_date {
        if let Some(dt) = chrono::DateTime::from_timestamp_millis(ms) {
            return Some(dt.format("%B %-d, %Y").to_string());
        }
    }
    for haystack in [snippet, url] {
        let bytes = haystack.as_bytes();
        if bytes.len() < 10 {
            continue;
        }
        for i in 0..=bytes.len() - 10 {
            let sep = bytes[i + 4];
            if (sep == b'-' || sep == b'/')
                && bytes[i + 7] == sep
                && bytes[i..i + 4].iter().all(u8::is_ascii_digit)
                && bytes[i + 5..i + 7].iter().all(u8::is_ascii_digit)
                && bytes[i + 8..i + 10].iter().all(u8::is_ascii_digit)
            {
                let y: i32 = std::str::from_utf8(&bytes[i..i + 4]).ok()?.parse().ok()?;
                let m: u32 = std::str::from_utf8(&bytes[i + 5..i + 7]).ok()?.parse().ok()?;
                let d: u32 = std::str::from_utf8(&bytes[i + 8..i + 10]).ok()?.parse().ok()?;
                if (2000..=2030).contains(&y) {
                    if let Some(nd) = chrono::NaiveDate::from_ymd_opt(y, m, d) {
                        return Some(nd.format("%B %-d, %Y").to_string());
                    }
                }
            }
        }
    }
    None
}

/// Strips noisy tracking/referral query parameters (`?ref=...`, `utm_*`, `fbclid`, etc.)
/// so returned `web_search_result` URLs look clean and canonical.
pub(crate) fn clean_search_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let Some((base, query_and_frag)) = trimmed.split_once('?') else {
        return trimmed.to_string();
    };
    let (query, frag) = match query_and_frag.split_once('#') {
        Some((q, f)) => (q, Some(f)),
        None => (query_and_frag, None),
    };
    const TRACKING_KEYS: &[&str] = &[
        "ref", "ref_src", "ref_url", "utm_source", "utm_medium", "utm_campaign", "utm_term",
        "utm_content", "utm_id", "fbclid", "gclid", "mc_cid", "mc_eid", "spm", "from", "source",
        "via", "trk", "si",
    ];
    let kept: Vec<&str> = query
        .split('&')
        .filter(|part| {
            if part.is_empty() {
                return false;
            }
            let key = part.split('=').next().unwrap_or("").to_ascii_lowercase();
            !TRACKING_KEYS.contains(&key.as_str()) && !key.starts_with("utm_")
        })
        .collect();
    let mut out = base.to_string();
    if !kept.is_empty() {
        out.push('?');
        out.push_str(&kept.join("&"));
    }
    if let Some(f) = frag {
        if !f.is_empty() {
            out.push('#');
            out.push_str(f);
        }
    }
    out
}

fn is_non_english_localized_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    const NON_EN_SEGMENTS: &[&str] = &[
        "/es/", "/de/", "/fr/", "/ja/", "/ko/", "/pt/", "/pt-br/", "/ru/", "/it/", "/nl/",
        "/pl/", "/tr/", "/vi/", "/th/", "/id/", "/zh/", "/zh-cn/", "/zh-tw/", "/ar/",
    ];
    NON_EN_SEGMENTS.iter().any(|seg| lower.contains(seg))
}

fn canonical_dedup_key(url: &str) -> String {
    let stripped = url.split('#').next().unwrap_or(url);
    stripped.trim_end_matches('/').to_ascii_lowercase()
}

/// Cleans tracking query params, deduplicates canonical URLs, and prefers English/canonical
/// results over foreign localized mirrors for ASCII/English queries.
pub(crate) fn sanitize_web_search_results(
    query: &str,
    mut results: WebSearchResults,
) -> WebSearchResults {
    let is_english_query = query
        .chars()
        .all(|c| c.is_ascii() || c.is_whitespace() || c.is_ascii_punctuation());

    let mut deduped: Vec<WebSearchResult> = Vec::with_capacity(results.results.len());
    let mut seen = std::collections::HashSet::new();
    for mut item in results.results {
        item.url = clean_search_url(&item.url);
        let key = canonical_dedup_key(&item.url);
        if seen.insert(key) {
            deduped.push(item);
        }
    }

    if is_english_query {
        let (english, foreign): (Vec<_>, Vec<_>) = deduped
            .into_iter()
            .partition(|item| !is_non_english_localized_url(&item.url));
        if english.len() >= 2 {
            deduped = english;
        } else {
            let mut combined = english;
            combined.extend(foreign);
            deduped = combined;
        }
    }

    results.results = deduped;
    results
}

/// Extracts `(allowed_domains, blocked_domains)` from the native `web_search_*` tool definition.
pub(crate) fn extract_web_search_domain_filters(
    req: &MessagesRequest,
) -> (Vec<String>, Vec<String>) {
    let Some(ws) = req
        .tools
        .as_ref()
        .and_then(|tools| tools.iter().find(|t| is_native_web_search_tool(t)))
    else {
        return (Vec::new(), Vec::new());
    };
    let normalize = |list: &Option<Vec<String>>| -> Vec<String> {
        list.as_ref()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|s| normalize_domain_rule(s))
                    .collect()
            })
            .unwrap_or_default()
    };
    (normalize(&ws.allowed_domains), normalize(&ws.blocked_domains))
}

fn normalize_domain_rule(raw: &str) -> Option<String> {
    let mut s = raw.trim().to_ascii_lowercase();
    for prefix in ["https://", "http://"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.to_string();
        }
    }
    if let Some((host, _)) = s.split_once('/') {
        s = host.to_string();
    }
    if let Some((host, _)) = s.split_once(':') {
        s = host.to_string();
    }
    let cleaned = s.trim_start_matches("*.").trim_matches('.');
    (!cleaned.is_empty()).then(|| cleaned.to_string())
}

fn extract_url_host(url: &str) -> Option<String> {
    let trimmed = url.trim();
    let after_scheme = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .unwrap_or(trimmed);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("");
    let host = authority
        .split(':')
        .next()
        .unwrap_or("")
        .trim_end_matches('.')
        .to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

fn host_matches_domain_rule(host: &str, rule: &str) -> bool {
    if host == rule {
        return true;
    }
    host.len() > rule.len()
        && host.ends_with(rule)
        && host.as_bytes()[host.len() - rule.len() - 1] == b'.'
}

/// Appends `-site:` / `site:` directives to the upstream MCP search query when the caller
/// specifies `blocked_domains` or a compact `allowed_domains` set, so upstream search returns
/// matching candidates while preserving the original client-visible `server_tool_use.input.query`.
pub(crate) fn apply_domain_query_directives(
    query: &str,
    allowed_domains: &[String],
    blocked_domains: &[String],
) -> String {
    let mut out = query.trim().to_string();
    let lower = out.to_ascii_lowercase();
    if !blocked_domains.is_empty() {
        for dom in blocked_domains.iter().take(6) {
            let needle = format!("-site:{dom}");
            if !lower.contains(&needle) {
                out.push(' ');
                out.push_str(&needle);
            }
        }
    } else if !allowed_domains.is_empty() && allowed_domains.len() <= 3 {
        let already_scoped = lower.contains("site:");
        if !already_scoped {
            if allowed_domains.len() == 1 {
                out.push_str(&format!(" site:{}", allowed_domains[0]));
            } else {
                let clause = allowed_domains
                    .iter()
                    .map(|d| format!("site:{d}"))
                    .collect::<Vec<_>>()
                    .join(" OR ");
                out.push_str(&format!(" ({clause})"));
            }
        }
    }
    out
}

/// Deterministically enforces `allowed_domains` and `blocked_domains` on search results
/// (matching exact domain or any subdomain, e.g. `claude.com` blocks `platform.claude.com`).
pub(crate) fn filter_web_search_results_by_domains(
    mut results: WebSearchResults,
    allowed_domains: &[String],
    blocked_domains: &[String],
) -> WebSearchResults {
    if allowed_domains.is_empty() && blocked_domains.is_empty() {
        return results;
    }
    results.results.retain(|item| {
        let Some(host) = extract_url_host(&item.url) else {
            return false;
        };
        if blocked_domains
            .iter()
            .any(|rule| host_matches_domain_rule(&host, rule))
        {
            return false;
        }
        if !allowed_domains.is_empty()
            && !allowed_domains
                .iter()
                .any(|rule| host_matches_domain_rule(&host, rule))
        {
            return false;
        }
        true
    });
    results
}

/// Extracts `WebSearchCitationSource` descriptors for grounding final assistant text blocks.
pub(crate) fn extract_citation_sources(
    results: &Option<WebSearchResults>,
) -> Vec<super::protocol::WebSearchCitationSource> {
    let Some(res) = results.as_ref() else {
        return Vec::new();
    };
    res.results
        .iter()
        .enumerate()
        .map(|(idx, item)| {
            let snippet = item.snippet.clone().unwrap_or_default();
            let encrypted_index = super::protocol::encrypt_web_search_blob(
                &item.url,
                &item.title,
                None,
                &format!("idx:{idx}"),
            );
            super::protocol::WebSearchCitationSource {
                url: item.url.clone(),
                title: item.title.clone(),
                snippet,
                encrypted_index,
            }
        })
        .collect()
}

fn websearch_result_content(search_results: &Option<WebSearchResults>) -> Vec<Value> {
    search_results
        .as_ref()
        .map(|results| {
            results
                .results
                .iter()
                .map(|result| {
                    let raw_snippet = result.snippet.as_deref().unwrap_or("");
                    let page_age = infer_page_age(result.published_date, &result.url, raw_snippet);
                    let encrypted = super::protocol::encrypt_web_search_blob(
                        &result.url,
                        &result.title,
                        page_age.as_deref(),
                        raw_snippet,
                    );
                    json!({
                        "type": "web_search_result",
                        "title": result.title,
                        "url": result.url,
                        "encrypted_content": encrypted,
                        "page_age": page_age
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn build_websearch_content(
    query: &str,
    tool_use_id: &str,
    search_results: &Option<WebSearchResults>,
    strict_anthropic: bool,
) -> Vec<Value> {
    let mut blocks = vec![
        json!({
            "id": tool_use_id,
            "type": "server_tool_use",
            "name": "web_search",
            "input": {"query": query}
        }),
        json!({
            "type": "web_search_tool_result",
            "tool_use_id": tool_use_id,
            "content": websearch_result_content(search_results)
        }),
    ];
    let summary = generate_search_summary(query, search_results);
    if strict_anthropic {
        let sources = extract_citation_sources(search_results);
        if let Some(cited) = super::protocol::build_web_search_cited_text_blocks(&summary, &sources) {
            blocks.extend(cited);
            return blocks;
        }
    }
    blocks.push(json!({"type": "text", "text": summary}));
    blocks
}

fn finish_mcp_call_for_surface(
    result: anyhow::Result<McpResponse>,
    strict_anthropic: bool,
    request_id: &str,
) -> Result<Option<WebSearchResults>, Response> {
    match result {
        Ok(response) => Ok(parse_search_results(&response)),
        Err(error) => {
            tracing::warn!("MCP API 调用失败: {}", error);
            Err(super::handlers::map_provider_error_for_surface(
                error,
                strict_anthropic,
                request_id,
            ))
        }
    }
}

#[cfg(test)]
fn finish_mcp_call(
    result: anyhow::Result<McpResponse>,
) -> Result<Option<WebSearchResults>, Response> {
    finish_mcp_call_for_surface(result, false, "")
}

fn render_websearch_response(
    stream_response: bool,
    model: String,
    query: String,
    tool_use_id: String,
    search_results: Option<WebSearchResults>,
    input_tokens: i32,
    strict_anthropic: bool,
) -> Response {
    if stream_response {
        let stream =
            create_websearch_sse_stream(model, query, tool_use_id, search_results, input_tokens);
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .body(Body::from_stream(stream))
            .unwrap()
    } else {
        let content = build_websearch_content(&query, &tool_use_id, &search_results, strict_anthropic);
        let summary = generate_search_summary(&query, &search_results);
        let output_tokens = crate::token::count_tokens(&summary).max(1) as i32;
        super::websearch_loop::render_json_for_surface(
            &model,
            content,
            "end_turn",
            crate::kiro::model::events::TokenUsage {
                uncached_input_tokens: input_tokens,
                output_tokens,
                cache_read_input_tokens: 0,
                cache_write_input_tokens: 0,
            },
            "",
            None,
            strict_anthropic,
        )
    }
}

/// 处理 WebSearch 请求（兼容非严格调用方）
#[allow(dead_code)]
pub async fn handle_websearch_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    payload: &MessagesRequest,
    input_tokens: i32,
    group: Option<&str>,
) -> Response {
    let request_id = super::protocol::generate_request_id();
    handle_websearch_request_for_surface(
        provider,
        payload,
        input_tokens,
        group,
        false,
        &request_id,
    )
    .await
}

/// 处理 WebSearch 请求（区分严格 Anthropic 表面与兼容表面）
pub async fn handle_websearch_request_for_surface(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    payload: &MessagesRequest,
    input_tokens: i32,
    group: Option<&str>,
    strict_anthropic: bool,
    request_id: &str,
) -> Response {
    // 1. 提取搜索查询
    let query = match extract_search_query(payload) {
        Some(q) => q,
        None => {
            return super::protocol::anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "Unable to extract search query from messages",
                request_id,
            );
        }
    };

    tracing::info!(query = %query, "处理 WebSearch 请求");

    // 2. 创建 MCP 请求（若客户端声明了 allowed_domains / blocked_domains，则对上游查询附加过滤并在返回前严格过滤）
    let (allowed_domains, blocked_domains) = extract_web_search_domain_filters(payload);
    let upstream_query = apply_domain_query_directives(&query, &allowed_domains, &blocked_domains);
    let (tool_use_id, mcp_request) = create_mcp_request(&upstream_query);

    // 3. 调用 Kiro MCP API
    let search_results = match finish_mcp_call_for_surface(
        call_mcp_api(&provider, &mcp_request, None, group).await,
        strict_anthropic,
        request_id,
    ) {
        Ok(results) => results.map(|r| {
            let r = if strict_anthropic {
                sanitize_web_search_results(&query, r)
            } else {
                r
            };
            filter_web_search_results_by_domains(r, &allowed_domains, &blocked_domains)
        }),
        Err(response) => return response,
    };

    // 4. 按请求模式生成响应
    let canonical_model = super::protocol::canonical_anthropic_model_id(&payload.model);
    render_websearch_response(
        payload.stream,
        canonical_model,
        query,
        tool_use_id,
        search_results,
        input_tokens,
        strict_anthropic,
    )
}

/// 调用 Kiro MCP API
pub(crate) async fn call_mcp_api(
    provider: &crate::kiro::provider::KiroProvider,
    request: &McpRequest,
    sink: Option<&dyn TraceSink>,
    group: Option<&str>,
) -> anyhow::Result<McpResponse> {
    let request_body = serde_json::to_string(request)?;

    tracing::debug!("MCP request: {}", request_body);

    if let Some(sink) = sink {
        return provider
            .call_mcp_with_trace(
                &request_body,
                sink,
                group,
                parse_mcp_response,
                is_no_results_mcp_error,
            )
            .await;
    }

    let result = provider.call_mcp(&request_body, group).await?;
    let _in_flight = result._in_flight;
    let body = result.response.text().await?;
    parse_mcp_response(&body)
}

fn parse_mcp_response(body: &str) -> anyhow::Result<McpResponse> {
    tracing::debug!("MCP response: {}", body);

    let mcp_response: McpResponse = serde_json::from_str(body)?;

    if let Some(ref error) = mcp_response.error {
        anyhow::bail!(
            "MCP error: {} - {}",
            error.code.unwrap_or(-1),
            error.message.as_deref().unwrap_or("Unknown error")
        );
    }

    Ok(mcp_response)
}

pub(crate) fn is_no_results_mcp_error(error: &anyhow::Error) -> bool {
    error
        .to_string()
        .contains("MCP error: -32602 - Tool returned no results")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mcp_rate_limit_is_not_converted_to_empty_results() {
        let error = crate::kiro::error::UpstreamRateLimitError::new(Some("60".to_string()));
        let response = finish_mcp_call(Err(error.into())).unwrap_err();

        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers().get(header::RETRY_AFTER).unwrap(), "60");
    }

    #[test]
    fn parse_mcp_response_rejects_json_rpc_errors() {
        let error = parse_mcp_response(
            r#"{"jsonrpc":"2.0","id":"1","error":{"code":-32603,"message":"search failed"}}"#,
        )
        .unwrap_err();

        assert_eq!(error.to_string(), "MCP error: -32603 - search failed");
    }

    #[test]
    fn parse_mcp_response_rejects_malformed_bodies() {
        assert!(parse_mcp_response("not-json").is_err());
    }

    #[test]
    fn parse_mcp_response_accepts_successful_results() {
        let response = parse_mcp_response(
            r#"{"jsonrpc":"2.0","id":"1","error":null,"result":{"content":[],"isError":false}}"#,
        )
        .unwrap();

        assert!(response.error.is_none());
        assert!(response.result.is_some());
    }

    #[tokio::test]
    async fn test_non_stream_websearch_response_is_json() {
        let response = render_websearch_response(
            false,
            "claude-sonnet-4".to_string(),
            "rust".to_string(),
            "srvtoolu_test".to_string(),
            None,
            12,
            true,
        );

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["type"], "message");
        assert_eq!(body["stop_reason"], "end_turn");
        assert_eq!(body["usage"]["server_tool_use"]["web_search_requests"], 1);
        assert_eq!(body["usage"]["service_tier"], "standard");
        assert!(
            body["content"].as_array().unwrap().iter().any(|block| {
                block["type"] == "server_tool_use" && block["name"] == "web_search"
            })
        );
    }

    #[test]
    fn test_has_web_search_tool_only_one() {
        use crate::anthropic::types::{Message, Tool};

        let req = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::json!("test"),
            }],
            stream: true,
            system: None,
            tools: Some(vec![Tool {
                tool_type: Some("web_search_20250305".to_string()),
                name: "web_search".to_string(),
                description: String::new(),
                input_schema: Default::default(),
                max_uses: Some(8),
                allowed_domains: None,
                blocked_domains: None,
                cache_control: None,
            }]),
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        };

        assert!(has_web_search_tool(&req));
    }

    #[test]
    fn test_has_web_search_tool_multiple_tools() {
        use crate::anthropic::types::{Message, Tool};

        let req = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::json!("test"),
            }],
            stream: true,
            system: None,
            tools: Some(vec![
                Tool {
                    tool_type: Some("web_search_20250305".to_string()),
                    name: "web_search".to_string(),
                    description: String::new(),
                    input_schema: Default::default(),
                    max_uses: Some(8),
                    allowed_domains: None,
                    blocked_domains: None,
                    cache_control: None,
                },
                Tool {
                    tool_type: None,
                    name: "other_tool".to_string(),
                    description: "Other tool".to_string(),
                    input_schema: Default::default(),
                    max_uses: None,
                    allowed_domains: None,
                    blocked_domains: None,
                    cache_control: None,
                },
            ]),
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        };

        // 多个工具时不应该被识别为纯 websearch 请求
        assert!(!has_web_search_tool(&req));
        assert!(has_web_search_among_tools(&req));
    }

    #[test]
    fn test_regular_tool_named_web_search_does_not_trigger_native_websearch() {
        use crate::anthropic::types::{Message, Tool};

        let req = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::json!("test"),
            }],
            stream: true,
            system: None,
            tools: Some(vec![
                Tool {
                    tool_type: None,
                    name: "web_search".to_string(),
                    description: "Regular client-side search tool".to_string(),
                    input_schema: Default::default(),
                    max_uses: None,
                    allowed_domains: None,
                    blocked_domains: None,
                    cache_control: None,
                },
                Tool {
                    tool_type: None,
                    name: "other_tool".to_string(),
                    description: "Other tool".to_string(),
                    input_schema: Default::default(),
                    max_uses: None,
                    allowed_domains: None,
                    blocked_domains: None,
                    cache_control: None,
                },
            ]),
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        };

        // A regular client-defined tool can be named web_search, but only
        // Anthropic's native web search tool has type=web_search_*.
        assert!(!has_web_search_tool(&req));
        assert!(!has_web_search_among_tools(&req));
    }

    #[test]
    fn test_extract_search_query_with_prefix() {
        use crate::anthropic::types::Message;

        let req = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::json!([{
                    "type": "text",
                    "text": "Perform a web search for the query: rust latest version 2026"
                }]),
            }],
            stream: true,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        };

        let query = extract_search_query(&req);
        // 前缀应该被去除
        assert_eq!(query, Some("rust latest version 2026".to_string()));
    }

    #[test]
    fn test_extract_search_query_plain_text() {
        use crate::anthropic::types::Message;

        let req = MessagesRequest {
            model: "claude-sonnet-4".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::json!("What is the weather today?"),
            }],
            stream: true,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        };

        let query = extract_search_query(&req);
        assert_eq!(query, Some("What is the weather today?".to_string()));
    }

    #[test]
    fn test_create_mcp_request() {
        let (tool_use_id, request) = create_mcp_request("test query");

        assert!(tool_use_id.starts_with("srvtoolu_"));
        assert_eq!(request.jsonrpc, "2.0");
        assert_eq!(request.method, "tools/call");
        assert_eq!(request.params.name, "web_search");
        assert_eq!(request.params.arguments.query, "test query");

        // 验证 ID 格式: web_search_tooluse_{22位}_{时间戳}_{8位}
        assert!(request.id.starts_with("web_search_tooluse_"));
    }

    #[test]
    fn test_mcp_request_id_format() {
        let (_, request) = create_mcp_request("test");

        // 格式: web_search_tooluse_{22位}_{毫秒时间戳}_{8位}
        let id = &request.id;
        assert!(id.starts_with("web_search_tooluse_"));

        let suffix = &id["web_search_tooluse_".len()..];
        let parts: Vec<&str> = suffix.split('_').collect();
        assert_eq!(parts.len(), 3, "应该有3个部分: 22位随机_时间戳_8位随机");

        // 第一部分: 22位大小写字母和数字
        assert_eq!(parts[0].len(), 22);
        assert!(parts[0].chars().all(|c| c.is_ascii_alphanumeric()));

        // 第二部分: 毫秒时间戳
        assert!(parts[1].parse::<i64>().is_ok());

        // 第三部分: 8位小写字母和数字
        assert_eq!(parts[2].len(), 8);
        assert!(
            parts[2]
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        );
    }

    #[test]
    fn test_parse_search_results() {
        let response = McpResponse {
            error: None,
            id: "test_id".to_string(),
            jsonrpc: "2.0".to_string(),
            result: Some(McpResult {
                content: vec![McpContent {
                    content_type: "text".to_string(),
                    text: r#"{"results":[{"title":"Test","url":"https://example.com","snippet":"Test snippet"}],"totalResults":1}"#.to_string(),
                }],
                is_error: false,
            }),
        };

        let results = parse_search_results(&response);
        assert!(results.is_some());
        let results = results.unwrap();
        assert_eq!(results.results.len(), 1);
        assert_eq!(results.results[0].title, "Test");
    }

    #[test]
    fn test_generate_search_summary() {
        let results = WebSearchResults {
            results: vec![WebSearchResult {
                title: "Test Result".to_string(),
                url: "https://example.com".to_string(),
                snippet: Some("This is a test snippet".to_string()),
                published_date: None,
                id: None,
                domain: None,
                max_verbatim_word_limit: None,
                public_domain: None,
            }],
            total_results: Some(1),
            query: Some("test".to_string()),
            error: None,
        };

        let summary = generate_search_summary("test", &Some(results));

        assert!(summary.contains("Test Result"));
        assert!(summary.contains("https://example.com"));
        assert!(summary.contains("This is a test snippet"));
    }

    #[test]
    fn web_search_tool_result_references_server_tool_use_id() {
        let events = generate_websearch_events("claude-sonnet-4.5", "q", "srvtoolu_abc", None, 1);
        let result_block = events
            .iter()
            .find(|e| e.data["content_block"]["type"] == "web_search_tool_result")
            .expect("web_search_tool_result block");
        assert_eq!(result_block.data["content_block"]["tool_use_id"], "srvtoolu_abc");

        let content = build_websearch_content("q", "srvtoolu_abc", &None, false);
        let block = content
            .iter()
            .find(|b| b["type"] == "web_search_tool_result")
            .expect("web_search_tool_result block");
        assert_eq!(block["tool_use_id"], "srvtoolu_abc");
    }

    // ---- fix-req L8：查询取最后一条 user，网关不替模型写话 ----
    #[test]
    fn fixreq_l8_query_comes_from_last_user_message() {
        let req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-sonnet-4",
            "max_tokens": 1024,
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
                {"role": "user", "content": [
                    {"type": "text", "text": "Perform a web search for the query: rust 1.90 release"}
                ]}
            ]
        }))
        .unwrap();
        assert_eq!(extract_search_query(&req).as_deref(), Some("rust 1.90 release"));
    }

    #[test]
    fn fixreq_l8_no_fabricated_assistant_text() {
        let content = build_websearch_content("q", "srvtoolu_x", &None, false);
        assert!(
            !content
                .iter()
                .filter_map(|b| b["text"].as_str())
                .any(|t| t.contains("I'll search for")),
            "{content:?}"
        );
        assert!(!generate_search_summary("q", &None).contains("Please note"));

        let events = generate_websearch_events("m", "q", "srvtoolu_x", None, 1);
        assert!(!events.iter().any(|e| e.data.to_string().contains("I'll search for")));
        let starts: Vec<(i64, String)> = events
            .iter()
            .filter(|e| e.data["type"] == "content_block_start")
            .map(|e| {
                (
                    e.data["index"].as_i64().unwrap(),
                    e.data["content_block"]["type"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(
            starts,
            vec![
                (0, "server_tool_use".to_string()),
                (1, "web_search_tool_result".to_string()),
                (2, "text".to_string()),
            ]
        );
    }
}
