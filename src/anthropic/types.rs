//! Anthropic API 类型定义

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// === 错误响应 ===

/// Official Anthropic API error response envelope:
/// `{"type":"error","error":{"type":"...","message":"..."},"request_id":"req_..."}`
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    #[serde(rename = "type")]
    pub response_type: &'static str,
    pub error: ErrorDetail,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
}

/// 错误详情
#[derive(Debug, Serialize)]
pub struct ErrorDetail {
    #[serde(rename = "type")]
    pub error_type: String,
    pub message: String,
}

impl ErrorResponse {
    /// 创建新的错误响应
    pub fn new(error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            response_type: "error",
            error: ErrorDetail {
                error_type: error_type.into(),
                message: message.into(),
            },
            request_id: Some(super::protocol::generate_request_id()),
        }
    }

    /// 创建绑定指定 `request_id` 的错误响应（与 HTTP `request-id` 响应头严格一致）
    pub fn with_request_id(
        error_type: impl Into<String>,
        message: impl Into<String>,
        request_id: impl Into<String>,
    ) -> Self {
        Self {
            response_type: "error",
            error: ErrorDetail {
                error_type: error_type.into(),
                message: message.into(),
            },
            request_id: Some(request_id.into()),
        }
    }

    /// 创建认证错误响应（无效 API Key）
    #[allow(dead_code)]
    pub fn authentication_error() -> Self {
        Self::new("authentication_error", "invalid x-api-key")
    }

    /// 创建缺少认证头的错误响应
    #[allow(dead_code)]
    pub fn missing_api_key_error() -> Self {
        Self::new("authentication_error", "x-api-key header is required")
    }
}

// === Models 端点类型 ===

/// Official Anthropic `ModelInfo` object returned by `GET /v1/models` and `GET /v1/models/{id}`.
#[derive(Debug, Clone, Serialize)]
pub struct Model {
    #[serde(rename = "type")]
    pub model_type: String,
    pub id: String,
    pub display_name: String,
    pub created_at: String,
}

/// Official Anthropic paginated `GET /v1/models` response.
#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub data: Vec<Model>,
    pub has_more: bool,
    pub first_id: Option<String>,
    pub last_id: Option<String>,
}

// === Messages 端点类型 ===

/// 最大思考预算 tokens（发送给 Kiro 的安全上限）
const MAX_BUDGET_TOKENS: i32 = 24576;

/// Thinking 配置
#[derive(Debug, Clone)]
pub struct Thinking {
    pub thinking_type: String,
    /// Clamped budget used when sending legacy `<max_thinking_length>` to Kiro.
    pub budget_tokens: i32,
    /// Unclamped raw `budget_tokens` supplied by the client (None if omitted).
    pub raw_budget_tokens: Option<i32>,
    /// Official Anthropic `thinking.display` (`"summarized"` or `"omitted"`, None if omitted).
    pub display: Option<String>,
}

impl<'de> Deserialize<'de> for Thinking {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            #[serde(rename = "type")]
            thinking_type: String,
            #[serde(default)]
            budget_tokens: Option<i32>,
            #[serde(default)]
            display: Option<String>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let budget_tokens = raw
            .budget_tokens
            .unwrap_or_else(default_budget_tokens)
            .min(MAX_BUDGET_TOKENS);
        Ok(Self {
            thinking_type: raw.thinking_type,
            budget_tokens,
            raw_budget_tokens: raw.budget_tokens,
            display: raw.display,
        })
    }
}

/// Whether the official Anthropic API defaults `thinking.display` to `"omitted"` when `display`
/// is omitted by the caller (live-verified on official 1P API: Claude 4.7 and 5.x default to
/// `"omitted"`, whereas Claude 3.7–4.6 default to `"summarized"`).
pub fn model_defaults_to_omitted_thinking_display(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("opus-4-8")
        || lower.contains("opus-4.8")
        || lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("haiku-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("claude-5")
}

impl Thinking {
    /// 是否启用了 thinking（enabled、adaptive 或 between_tools）
    pub fn is_enabled(&self) -> bool {
        matches!(
            self.thinking_type.as_str(),
            "enabled" | "adaptive" | "between_tools"
        )
    }

    /// Whether visible thinking text should be omitted (`"thinking": ""` + signature preserved)
    /// according to explicit `thinking.display` or the model's official default.
    pub fn omits_thinking_display(&self, model: &str) -> bool {
        if !self.is_enabled() {
            return false;
        }
        match self.display.as_deref() {
            Some("omitted") => true,
            Some("summarized") => false,
            _ => model_defaults_to_omitted_thinking_display(model),
        }
    }
}

fn default_budget_tokens() -> i32 {
    20000
}

/// OutputConfig 配置
#[derive(Debug, Clone)]
pub struct OutputConfig {
    /// 思考强度。未给出 `effort` 时恒为 `"high"`（与历史行为一致）：
    /// 只要请求带了 `output_config`，无论是否只带 `format`，都按 `effort: "high"` 处理。
    pub effort: String,
    /// 客户端是否显式提供了 `effort` 字段（用于严格参数校验）。
    pub effort_explicit: bool,
    /// `output_config.format`（结构化输出）。Kiro 上游没有对应字段，不会透传。
    pub format: Option<OutputFormat>,
}

/// `output_config.format`，目前只关心 `{"type":"json_schema","schema":{...}}`。
#[derive(Debug, Clone, Deserialize)]
pub struct OutputFormat {
    #[serde(rename = "type", default)]
    pub format_type: String,
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
}

impl OutputFormat {
    /// 仅当 `type == "json_schema"` 且 `schema` 是对象时返回 schema。
    pub fn json_schema(&self) -> Option<&serde_json::Value> {
        (self.format_type == "json_schema")
            .then_some(self.schema.as_ref())
            .flatten()
            .filter(|schema| schema.is_object())
    }
}

impl OutputConfig {
    /// 请求携带的 JSON Schema 结构化输出约束。
    pub fn json_schema(&self) -> Option<&serde_json::Value> {
        self.format.as_ref().and_then(OutputFormat::json_schema)
    }
}

impl<'de> Deserialize<'de> for OutputConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Raw {
            effort: Option<String>,
            // 形状不对的 format 视为未提供，而不是让整个请求 400。
            #[serde(default)]
            format: Option<serde_json::Value>,
        }
        let mut raw = Raw::deserialize(deserializer)?;
        let format = raw
            .format
            .take()
            .and_then(|value| serde_json::from_value::<OutputFormat>(value).ok());
        let effort_explicit = raw.effort.is_some();
        let effort = raw.effort.unwrap_or_else(default_effort);
        Ok(Self {
            effort,
            effort_explicit,
            format,
        })
    }
}

fn default_effort() -> String {
    "high".to_string()
}

/// Claude Code 请求中的 metadata
#[derive(Debug, Clone, Deserialize)]
pub struct Metadata {
    /// 用户 ID，格式如: user_xxx_account__session_0b4445e1-f5be-49e1-87ce-62bbc28ad705
    pub user_id: Option<String>,
}

/// Messages 请求体
#[derive(Debug)]
#[allow(dead_code)]
pub struct MessagesRequest {
    pub model: String,
    pub max_tokens: i32,
    /// True when the client explicitly included `max_tokens` in JSON (required by official Anthropic API).
    pub max_tokens_explicit: bool,
    pub messages: Vec<Message>,
    pub stream: bool,
    pub system: Option<Vec<SystemMessage>>,
    pub tools: Option<Vec<Tool>>,
    pub tool_choice: Option<serde_json::Value>,
    pub thinking: Option<Thinking>,
    pub output_config: Option<OutputConfig>,
    /// Claude Code 请求中的 metadata，包含 session 信息
    pub metadata: Option<Metadata>,
    /// 顶层 cache_control（开启自动提示词缓存）
    pub cache_control: Option<CacheControl>,
    /// Optional stop sequences enforced on output.
    pub stop_sequences: Option<Vec<String>>,
    /// Sampling parameters validated against official Anthropic constraints.
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    /// Requested service tier ("auto" | "standard_only").
    pub service_tier: Option<String>,
    /// Unrecognized top-level JSON keys (rejected in strict Anthropic mode as `Extra inputs are not permitted`).
    pub unknown_fields: Vec<String>,
    /// Unrecognized keys inside `metadata` (Anthropic only allows `metadata.user_id`).
    pub metadata_unknown_fields: Vec<String>,
}

/// Known optional Anthropic beta/extension top-level fields accepted on `POST /v1/messages`.
pub(crate) const ALLOWED_EXTRA_MESSAGES_FIELDS: &[&str] = &[
    "output_format",
    "mcp_servers",
    "container",
    "context_management",
    "speed",
    "inference_geo",
    "betas",
    "user_profile_id",
    "task_budget",
];

impl Default for MessagesRequest {
    fn default() -> Self {
        Self {
            model: String::new(),
            max_tokens: default_max_tokens(),
            max_tokens_explicit: true,
            messages: Vec::new(),
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            stop_sequences: None,
            temperature: None,
            top_p: None,
            top_k: None,
            service_tier: None,
            unknown_fields: Vec::new(),
            metadata_unknown_fields: Vec::new(),
        }
    }
}

impl<'de> Deserialize<'de> for MessagesRequest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawMetadata {
            #[serde(default)]
            user_id: Option<String>,
            #[serde(flatten)]
            extra: std::collections::BTreeMap<String, serde_json::Value>,
        }
        #[derive(Deserialize)]
        struct Raw {
            model: String,
            #[serde(default)]
            max_tokens: Option<i32>,
            messages: Vec<Message>,
            #[serde(default)]
            stream: bool,
            #[serde(default, deserialize_with = "deserialize_system")]
            system: Option<Vec<SystemMessage>>,
            tools: Option<Vec<Tool>>,
            tool_choice: Option<serde_json::Value>,
            thinking: Option<Thinking>,
            output_config: Option<OutputConfig>,
            #[serde(default)]
            output_format: Option<serde_json::Value>,
            metadata: Option<RawMetadata>,
            #[serde(default)]
            cache_control: Option<CacheControl>,
            #[serde(default)]
            stop_sequences: Option<Vec<String>>,
            #[serde(default)]
            temperature: Option<f64>,
            #[serde(default)]
            top_p: Option<f64>,
            #[serde(default)]
            top_k: Option<i32>,
            #[serde(default)]
            service_tier: Option<String>,
            #[serde(flatten)]
            extra: std::collections::BTreeMap<String, serde_json::Value>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let unknown_fields: Vec<String> = raw
            .extra
            .into_keys()
            .filter(|k| !ALLOWED_EXTRA_MESSAGES_FIELDS.contains(&k.as_str()))
            .collect();
        let (metadata, metadata_unknown_fields) = match raw.metadata {
            Some(rm) => (
                Some(Metadata {
                    user_id: rm.user_id,
                }),
                rm.extra.into_keys().collect(),
            ),
            None => (None, Vec::new()),
        };
        let mut output_config = raw.output_config;
        if let Some(raw_fmt) = raw.output_format {
            if let Ok(parsed_fmt) = serde_json::from_value::<OutputFormat>(raw_fmt) {
                match output_config.as_mut() {
                    Some(cfg) if cfg.format.is_none() => cfg.format = Some(parsed_fmt),
                    Some(_) => {}
                    None => {
                        output_config = Some(OutputConfig {
                            effort: default_effort(),
                            effort_explicit: false,
                            format: Some(parsed_fmt),
                        });
                    }
                }
            }
        }
        Ok(Self {
            model: raw.model,
            max_tokens_explicit: raw.max_tokens.is_some(),
            max_tokens: raw.max_tokens.unwrap_or_else(default_max_tokens),
            messages: raw.messages,
            stream: raw.stream,
            system: raw.system,
            tools: raw.tools,
            tool_choice: raw.tool_choice,
            thinking: raw.thinking,
            output_config,
            metadata,
            cache_control: raw.cache_control,
            stop_sequences: raw.stop_sequences,
            temperature: raw.temperature,
            top_p: raw.top_p,
            top_k: raw.top_k,
            service_tier: raw.service_tier,
            unknown_fields,
            metadata_unknown_fields,
        })
    }
}

fn default_max_tokens() -> i32 {
    32_000
}

/// 反序列化 system 字段，支持字符串或数组格式
fn deserialize_system<'de, D>(deserializer: D) -> Result<Option<Vec<SystemMessage>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    // 创建一个 visitor 来处理 string 或 array
    struct SystemVisitor;

    impl<'de> serde::de::Visitor<'de> for SystemVisitor {
        type Value = Option<Vec<SystemMessage>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a string or an array of system messages")
        }

        fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            if value.is_empty() {
                return Ok(None);
            }
            Ok(Some(vec![SystemMessage {
                text: value.to_string(),
                cache_control: None,
            }]))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut messages = Vec::new();
            while let Some(msg) = seq.next_element()? {
                messages.push(msg);
            }
            Ok(if messages.is_empty() {
                None
            } else {
                Some(messages)
            })
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            serde::de::Deserialize::deserialize(deserializer)
        }
    }

    deserializer.deserialize_any(SystemVisitor)
}

/// 消息
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    /// 可以是 string 或 ContentBlock 数组
    pub content: serde_json::Value,
}

/// 系统消息
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SystemMessage {
    pub text: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// cache_control 配置
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CacheControl {
    #[serde(rename = "type")]
    pub cache_type: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<String>,
}

/// 工具定义
///
/// 支持两种格式：
/// 1. 普通工具：{ name, description, input_schema }
/// 2. WebSearch 工具：{ type: "web_search_20250305", name: "web_search", max_uses: 8 }
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Tool {
    /// 工具类型，如 "web_search_20250305"（可选，仅 WebSearch 工具）
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub tool_type: Option<String>,
    /// 工具名称
    #[serde(default)]
    pub name: String,
    /// 工具描述（普通工具必需，WebSearch 工具可选）
    #[serde(default)]
    pub description: String,
    /// 输入参数 schema（普通工具必需，WebSearch 工具无此字段）
    ///
    /// 使用 `BTreeMap` 而非 `HashMap`：key 按字典序稳定迭代，保证序列化
    /// 输出可复现。这对 prompt cache 至关重要——tool 签名参与缓存前缀
    /// 指纹，若顶层 key 顺序抖动会导致后续 system/messages 断点连锁失效。
    #[serde(default)]
    pub input_schema: BTreeMap<String, serde_json::Value>,
    /// 最大使用次数（仅 WebSearch 工具）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_uses: Option<i32>,
    /// 允许搜索的域名白名单（仅 WebSearch 工具）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_domains: Option<Vec<String>>,
    /// 禁止搜索的域名黑名单（仅 WebSearch 工具）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_domains: Option<Vec<String>>,
    /// 缓存控制
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// 内容块
#[derive(Debug, Deserialize, Serialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    /// Upstream signature, preserved byte-for-byte when replaying reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
    /// Base64-encoded opaque redacted reasoning.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_use_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub is_error: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<ImageSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

/// 图片数据源
///
/// 字段都有默认值：url / file 来源没有 media_type 和 data，缺省时整块反序列化失败、
/// 被静默丢掉；有默认值后由转换器识别出 data 为空，留一句占位文字。
#[derive(Debug, Deserialize, Serialize)]
pub struct ImageSource {
    #[serde(rename = "type", default)]
    pub source_type: String,
    #[serde(default)]
    pub media_type: String,
    #[serde(default)]
    pub data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

// === Count Tokens 端点类型 ===

/// Token 计数请求
#[derive(Debug, Serialize, Deserialize)]
pub struct CountTokensRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_system"
    )]
    pub system: Option<Vec<SystemMessage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default, skip_serializing)]
    pub thinking: Option<Thinking>,
    /// 只用于把结构化输出注入的 schema 指令计入估算；不转发给外部 count_tokens API。
    #[serde(default, skip_serializing)]
    pub output_config: Option<OutputConfig>,
    /// Unrecognized top-level keys (rejected on strict `/v1/messages/count_tokens`).
    #[serde(flatten, skip_serializing)]
    pub extra_fields: std::collections::BTreeMap<String, serde_json::Value>,
}

/// Token 计数响应
#[derive(Debug, Serialize, Deserialize)]
pub struct CountTokensResponse {
    pub input_tokens: i32,
}

#[cfg(test)]
mod tests {
    use super::{MessagesRequest, OutputConfig};

    fn request_json(max_tokens: Option<i32>) -> serde_json::Value {
        let mut value = serde_json::json!({
            "model": "claude-sonnet-4.6",
            "messages": [{"role": "user", "content": "hello"}]
        });
        if let Some(max_tokens) = max_tokens {
            value["max_tokens"] = serde_json::json!(max_tokens);
        }
        value
    }

    #[test]
    fn messages_request_defaults_missing_max_tokens() {
        let request: MessagesRequest = serde_json::from_value(request_json(None)).unwrap();
        assert_eq!(request.max_tokens, 32_000);
    }

    #[test]
    fn messages_request_preserves_explicit_max_tokens() {
        let request: MessagesRequest = serde_json::from_value(request_json(Some(4096))).unwrap();
        assert_eq!(request.max_tokens, 4096);
    }

    #[test]
    fn messages_request_deserializes_top_level_cache_control() {
        let json = serde_json::json!({
            "model": "claude-sonnet-4.6",
            "messages": [{"role": "user", "content": "hello"}],
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        });
        let request: MessagesRequest = serde_json::from_value(json).unwrap();
        assert!(request.cache_control.is_some());
        let cc = request.cache_control.unwrap();
        assert_eq!(cc.cache_type, "ephemeral");
        assert_eq!(cc.ttl.as_deref(), Some("1h"));
    }

    fn output_config(value: serde_json::Value) -> OutputConfig {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn output_config_effort_parsing_is_unchanged() {
        assert_eq!(output_config(serde_json::json!({"effort": "max"})).effort, "max");
        assert_eq!(output_config(serde_json::json!({})).effort, "high");
        let effort_only = output_config(serde_json::json!({"effort": "low"}));
        assert!(effort_only.format.is_none());
        assert!(effort_only.json_schema().is_none());
    }

    #[test]
    fn output_config_parses_json_schema_format() {
        let schema = serde_json::json!({"type": "object", "properties": {"ok": {"type": "boolean"}}});
        let config = output_config(serde_json::json!({
            "effort": "low",
            "format": {"type": "json_schema", "schema": schema}
        }));
        assert_eq!(config.effort, "low");
        assert_eq!(config.json_schema(), Some(&schema));

        // 仅 format：effort 仍按 master 的默认值走 "high"。
        let format_only = output_config(serde_json::json!({
            "format": {"type": "json_schema", "schema": schema}
        }));
        assert_eq!(format_only.effort, "high");
        assert_eq!(format_only.json_schema(), Some(&schema));
        // 未知字段（如只有 format 的真实请求）同样落到默认 effort。
        assert_eq!(
            output_config(serde_json::json!({"unknown": 1})).effort,
            "high"
        );
    }

    #[test]
    fn output_config_ignores_non_json_schema_formats() {
        for format in [
            serde_json::json!({"type": "text"}),
            serde_json::json!({"type": "json_schema"}),
            serde_json::json!({"type": "json_schema", "schema": "nope"}),
            serde_json::json!({"schema": {"type": "object"}}),
        ] {
            let config = output_config(serde_json::json!({"format": format}));
            assert!(config.json_schema().is_none(), "{format}");
        }
    }

    #[test]
    fn output_config_tolerates_malformed_format() {
        for format in [
            serde_json::json!("json_schema"),
            serde_json::json!({"type": null}),
            serde_json::json!(42),
        ] {
            let config = output_config(serde_json::json!({"effort": "low", "format": format}));
            assert_eq!(config.effort, "low");
            assert!(config.json_schema().is_none());
        }
    }
}
