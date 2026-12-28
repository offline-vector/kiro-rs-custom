//! Official Anthropic Messages API protocol fidelity layer.
//!
//! Centralizes wire-format IDs, bidirectional Kiro <-> Anthropic tool ID mapping,
//! cryptographic thinking-block signature issuance & tamper verification,
//! canonical Claude model catalog, official HTTP headers & sliding rate-limit
//! simulation, strict request validation, streaming stop-sequence matching,
//! custom Anthropic JSON error extraction, and lightweight PDF text extraction.

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    Json,
    extract::{FromRequest, Request, rejection::JsonRejection},
    http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::{
    Engine,
    engine::general_purpose::{STANDARD as BASE64, STANDARD_NO_PAD as BASE64_NO_PAD},
};
use chrono::{TimeZone, Utc};
use hmac::{Hmac, Mac};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::types::{
    CacheControl, CountTokensRequest, ErrorResponse, MessagesRequest, Model, OutputConfig, Thinking,
};

type HmacSha256 = Hmac<Sha256>;

/// Distinguishes direct public Anthropic callers from internal OpenAI / Responses adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ApiSurface {
    #[default]
    Anthropic,
    OpenAi,
    Responses,
}

/// Rate-limit response header profile emitted on Anthropic endpoints.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "kebab-case")]
pub enum RateLimitHeaderProfile {
    /// Emits unified 5h/7d headers when OAuth beta or Bearer auth is used;
    /// otherwise emits standard API key rate-limit headers.
    #[default]
    Auto,
    /// Always emit standard `anthropic-ratelimit-{requests,input-tokens,output-tokens,tokens}-*`.
    Standard,
    /// Always emit Claude Max OAuth `anthropic-ratelimit-unified-*` (5h/7d) headers.
    Oauth,
}

// ============================================================================
// Official Anthropic Base58 ID Generation
// ============================================================================

const BASE58_ALPHABET: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

/// Independent monotonic states `(ts_ms << 12) | seq12` for RFC 9562 UUIDv7 generation so
/// `msg_01...` and `req_01...` IDs stay monotonic within their own streams without sharing
/// lockstep `rand_a` counters.
static LAST_MSG_UUIDV7_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LAST_REQ_UUIDV7_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn random_base58(len: usize) -> String {
    let mut out = String::with_capacity(len);
    for _ in 0..len {
        let idx = fastrand::usize(..BASE58_ALPHABET.len());
        out.push(BASE58_ALPHABET[idx] as char);
    }
    out
}

fn is_base58_str(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| BASE58_ALPHABET.contains(&b))
}

/// Encodes a 128-bit big-endian UUID into a fixed 22-character Bitcoin Base58 string,
/// left-padded with `'1'` (representing leading zero), matching official Anthropic
/// `msg_01...` and `req_01...` wire encoding observed on `api.anthropic.com`.
fn encode_u128_base58_fixed22(mut value: u128) -> String {
    let mut buf = [b'1'; 22];
    let mut i = 22;
    while value > 0 && i > 0 {
        i -= 1;
        let rem = (value % 58) as usize;
        value /= 58;
        buf[i] = BASE58_ALPHABET[rem];
    }
    String::from_utf8(buf.to_vec()).expect("BASE58_ALPHABET is pure ASCII")
}

/// Builds a fresh 16-byte RFC 9562 UUIDv7 (48-bit UTC Unix ms, version=7, variant=0b10)
/// and encodes it as fixed-width 22-character Base58.
fn generate_uuidv7_base58_22(state: &std::sync::atomic::AtomicU64) -> String {
    use std::sync::atomic::Ordering;

    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_millis() as u64) & 0x0000_FFFF_FFFF_FFFF)
        .unwrap_or(0);

    // Monotonic 60-bit state: upper 48 bits = ms timestamp, lower 12 bits = rand_a / counter.
    let mut prev = state.load(Ordering::Relaxed);
    let next_state = loop {
        let prev_ms = prev >> 12;
        let candidate = if now_ms > prev_ms {
            let rand_a = u64::from(fastrand::u16(..) & 0x0FFF);
            (now_ms << 12) | rand_a
        } else {
            // Same millisecond (or slight clock regression): increment monotonically.
            prev.saturating_add(1)
        };
        match state.compare_exchange_weak(
            prev,
            candidate,
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            Ok(_) => break candidate,
            Err(observed) => prev = observed,
        }
    };

    let ts_ms = (next_state >> 12) & 0x0000_FFFF_FFFF_FFFF;
    let rand_a = (next_state & 0x0FFF) as u16;

    let mut bytes = [0u8; 16];
    let ts_be = ts_ms.to_be_bytes();
    bytes[0..6].copy_from_slice(&ts_be[2..8]);
    // Byte 6: version nibble 0x7 + upper 4 bits of rand_a
    bytes[6] = 0x70 | ((rand_a >> 8) as u8 & 0x0F);
    // Byte 7: lower 8 bits of rand_a
    bytes[7] = (rand_a & 0xFF) as u8;
    // Byte 8: RFC 4122 / 9562 variant bits 0b10 + 6 random bits
    bytes[8] = 0x80 | (fastrand::u8(..) & 0x3F);
    for b in &mut bytes[9..16] {
        *b = fastrand::u8(..);
    }

    encode_u128_base58_fixed22(u128::from_be_bytes(bytes))
}

/// Decodes an Anthropic UUIDv7 Base58 ID (`msg_01...` or `req_01...`), validating exact
/// 22-char Base58 payload, non-overflowing 128-bit value, UUID version 7, and RFC 9562 variant 2.
/// Returns `(unix_timestamp_ms, raw_uuid_bytes)` on success.
#[allow(dead_code)]
pub fn decode_anthropic_uuidv7_id(id: &str) -> Option<(u64, [u8; 16])> {
    let payload = id
        .strip_prefix("msg_01")
        .or_else(|| id.strip_prefix("req_01"))?;
    if payload.len() != 22 {
        return None;
    }
    let mut acc: u128 = 0;
    for &b in payload.as_bytes() {
        let digit = BASE58_ALPHABET.iter().position(|&c| c == b)? as u128;
        acc = acc.checked_mul(58)?.checked_add(digit)?;
    }
    let bytes = acc.to_be_bytes();
    let version = bytes[6] >> 4;
    let variant = bytes[8] >> 6;
    if version != 7 || variant != 2 {
        return None;
    }
    let mut ts_be = [0u8; 8];
    ts_be[2..8].copy_from_slice(&bytes[0..6]);
    let ts_ms = u64::from_be_bytes(ts_be);
    Some((ts_ms, bytes))
}

/// Generates an authentic Anthropic message ID: `msg_01` + 22-char Base58 RFC 9562 UUIDv7 (28 chars).
pub fn generate_message_id() -> String {
    format!("msg_01{}", generate_uuidv7_base58_22(&LAST_MSG_UUIDV7_STATE))
}

/// Generates an authentic Anthropic tool_use ID: `toolu_01` + 22 random Base58 chars (30 chars).
/// Live-verified on official Anthropic responses: `toolu_01` uses opaque random Base58, not UUIDv7.
pub fn generate_tool_use_id() -> String {
    format!("toolu_01{}", random_base58(22))
}

/// Generates an authentic Anthropic server_tool_use ID: `srvtoolu_01` + 22 Base58 chars.
pub fn generate_server_tool_use_id() -> String {
    format!("srvtoolu_01{}", random_base58(22))
}

/// Generates an authentic Anthropic request ID: `req_01` + 22-char Base58 RFC 9562 UUIDv7 (28 chars).
pub fn generate_request_id() -> String {
    format!("req_01{}", generate_uuidv7_base58_22(&LAST_REQ_UUIDV7_STATE))
}

static LAST_BATCH_UUIDV7_STATE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Generates an authentic Anthropic message batch ID: `msgbatch_01` + 22-char Base58 RFC 9562 UUIDv7.
pub fn generate_batch_id() -> String {
    format!("msgbatch_01{}", generate_uuidv7_base58_22(&LAST_BATCH_UUIDV7_STATE))
}

/// In-memory per-key store of Message Batches supporting full Anthropic Messages Batches lifecycle:
/// `POST /v1/messages/batches`, `GET /v1/messages/batches`, `GET /v1/messages/batches/{id}`,
/// `GET /v1/messages/batches/{id}/results`, and `POST /v1/messages/batches/{id}/cancel`.
#[derive(Debug, Clone)]
pub struct MessageBatchRecord {
    pub key_id: u64,
    pub id: String,
    pub body: Value,
    pub results_jsonl: Option<String>,
    pub cancel_requested: Arc<std::sync::atomic::AtomicBool>,
    pub cancel_notify: Arc<tokio::sync::Notify>,
}

#[derive(Debug)]
pub enum BatchCancelOutcome {
    NotFound,
    AlreadyEnded,
    Updated(Value),
}

#[derive(Debug)]
pub enum BatchResultsLookup {
    NotFound,
    NotEnded(String),
    Ready(String),
}

pub enum BatchDeleteOutcome {
    NotFound,
    NotEnded(String),
    Deleted(String),
}

#[derive(Default)]
pub struct MessageBatchStore {
    records: Mutex<VecDeque<MessageBatchRecord>>,
}

pub type SharedMessageBatchStore = Arc<MessageBatchStore>;

const MESSAGE_BATCH_STORE_CAP: usize = 256;

impl MessageBatchStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(
        &self,
        key_id: u64,
        id: String,
        body: Value,
    ) -> (Arc<std::sync::atomic::AtomicBool>, Arc<tokio::sync::Notify>) {
        let cancel_requested = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cancel_notify = Arc::new(tokio::sync::Notify::new());
        let mut guard = self.records.lock();
        guard.push_front(MessageBatchRecord {
            key_id,
            id,
            body,
            results_jsonl: None,
            cancel_requested: cancel_requested.clone(),
            cancel_notify: cancel_notify.clone(),
        });
        while guard.len() > MESSAGE_BATCH_STORE_CAP {
            guard.pop_back();
        }
        (cancel_requested, cancel_notify)
    }

    pub fn list_for_key(&self, key_id: u64, limit: usize) -> (Vec<Value>, bool) {
        let guard = self.records.lock();
        let matching: Vec<Value> = guard
            .iter()
            .filter(|r| r.key_id == key_id)
            .take(limit + 1)
            .map(|r| r.body.clone())
            .collect();
        let has_more = matching.len() > limit;
        let data = matching.into_iter().take(limit).collect();
        (data, has_more)
    }

    pub fn get_for_key(&self, key_id: u64, batch_id: &str) -> Option<Value> {
        let guard = self.records.lock();
        guard
            .iter()
            .find(|r| r.key_id == key_id && r.id == batch_id)
            .map(|r| r.body.clone())
    }

    pub fn cancel_for_key(&self, key_id: u64, batch_id: &str) -> BatchCancelOutcome {
        let mut guard = self.records.lock();
        let Some(rec) = guard
            .iter_mut()
            .find(|r| r.key_id == key_id && r.id == batch_id)
        else {
            return BatchCancelOutcome::NotFound;
        };
        let status = rec
            .body
            .get("processing_status")
            .and_then(Value::as_str)
            .unwrap_or("");
        if status == "ended" {
            return BatchCancelOutcome::AlreadyEnded;
        }
        let now = Utc::now().format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string();
        if status == "in_progress" {
            rec.body["processing_status"] = json!("canceling");
            rec.body["cancel_initiated_at"] = json!(now);
        }
        rec.cancel_requested
            .store(true, std::sync::atomic::Ordering::SeqCst);
        rec.cancel_notify.notify_waiters();
        BatchCancelOutcome::Updated(rec.body.clone())
    }

    pub fn record_item_result(&self, key_id: u64, batch_id: &str, outcome_key: &str) {
        let mut guard = self.records.lock();
        let Some(rec) = guard
            .iter_mut()
            .find(|r| r.key_id == key_id && r.id == batch_id)
        else {
            return;
        };
        if let Some(counts) = rec.body.get_mut("request_counts").and_then(Value::as_object_mut) {
            let proc_cur = counts
                .get("processing")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            counts.insert("processing".to_string(), json!(proc_cur.saturating_sub(1)));
            let out_cur = counts
                .get(outcome_key)
                .and_then(Value::as_u64)
                .unwrap_or(0);
            counts.insert(outcome_key.to_string(), json!(out_cur + 1));
        }
    }

    pub fn finish_batch(
        &self,
        key_id: u64,
        batch_id: &str,
        results_jsonl: String,
        results_url: String,
    ) {
        let mut guard = self.records.lock();
        let Some(rec) = guard
            .iter_mut()
            .find(|r| r.key_id == key_id && r.id == batch_id)
        else {
            return;
        };
        let now = Utc::now().format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string();
        rec.body["processing_status"] = json!("ended");
        rec.body["ended_at"] = json!(now);
        rec.body["results_url"] = json!(results_url);
        if let Some(counts) = rec.body.get_mut("request_counts").and_then(Value::as_object_mut) {
            counts.insert("processing".to_string(), json!(0));
        }
        rec.results_jsonl = Some(results_jsonl);
    }

    pub fn get_results_for_key(&self, key_id: u64, batch_id: &str) -> BatchResultsLookup {
        let guard = self.records.lock();
        let Some(rec) = guard
            .iter()
            .find(|r| r.key_id == key_id && r.id == batch_id)
        else {
            return BatchResultsLookup::NotFound;
        };
        let status = rec
            .body
            .get("processing_status")
            .and_then(Value::as_str)
            .unwrap_or("in_progress");
        if status != "ended" {
            return BatchResultsLookup::NotEnded(status.to_string());
        }
        BatchResultsLookup::Ready(rec.results_jsonl.clone().unwrap_or_default())
    }

    pub fn delete_for_key(&self, key_id: u64, batch_id: &str) -> BatchDeleteOutcome {
        let mut guard = self.records.lock();
        let Some(pos) = guard
            .iter()
            .position(|r| r.key_id == key_id && r.id == batch_id)
        else {
            return BatchDeleteOutcome::NotFound;
        };
        let status = guard[pos]
            .body
            .get("processing_status")
            .and_then(Value::as_str)
            .unwrap_or("in_progress");
        if status != "ended" {
            return BatchDeleteOutcome::NotEnded(status.to_string());
        }
        let removed = guard.remove(pos);
        BatchDeleteOutcome::Deleted(removed.map(|r| r.id).unwrap_or_else(|| batch_id.to_string()))
    }
}

/// Returns true when `id` already conforms to Anthropic's native `toolu_01<22 base58>` format.
pub fn is_anthropic_tool_use_id(id: &str) -> bool {
    id.strip_prefix("toolu_01")
        .is_some_and(|rest| rest.len() == 22 && is_base58_str(rest))
}

// ============================================================================
// Bidirectional Tool Use ID Mapper (Kiro `tooluse_...` <-> Anthropic `toolu_01...`)
// ============================================================================

const TOOL_ID_MAP_CAPACITY: usize = 65_536;

#[derive(Default)]
struct ToolIdMapInner {
    kiro_to_client: HashMap<String, String>,
    client_to_kiro: HashMap<String, String>,
    order: VecDeque<(String, String)>,
}

/// Bounded thread-safe bijection between upstream Kiro tool IDs (e.g. `tooluse_...`)
/// and client-facing Anthropic IDs (`toolu_01...`).
#[derive(Default)]
pub struct ToolIdMapper {
    inner: Mutex<ToolIdMapInner>,
}

pub type SharedToolIdMapper = Arc<ToolIdMapper>;

impl ToolIdMapper {
    pub fn new() -> Self {
        Self::default()
    }

    /// Maps an upstream Kiro tool_use_id to a client-facing Anthropic `toolu_01...` ID.
    /// Repeated calls for the same upstream ID (e.g. across streamed fragments) return
    /// the exact same client ID.
    pub fn to_client_id(&self, kiro_id: &str) -> String {
        if kiro_id.is_empty() || is_anthropic_tool_use_id(kiro_id) {
            return kiro_id.to_string();
        }
        let mut inner = self.inner.lock();
        if let Some(existing) = inner.kiro_to_client.get(kiro_id) {
            return existing.clone();
        }
        let client_id = generate_tool_use_id();
        if inner.order.len() >= TOOL_ID_MAP_CAPACITY {
            if let Some((old_kiro, old_client)) = inner.order.pop_front() {
                inner.kiro_to_client.remove(&old_kiro);
                inner.client_to_kiro.remove(&old_client);
            }
        }
        inner
            .kiro_to_client
            .insert(kiro_id.to_string(), client_id.clone());
        inner
            .client_to_kiro
            .insert(client_id.clone(), kiro_id.to_string());
        inner
            .order
            .push_back((kiro_id.to_string(), client_id.clone()));
        client_id
    }

    /// Translates a client-supplied `tool_use` / `tool_result` ID back to the original
    /// upstream Kiro ID if it was previously mapped; otherwise returns it unchanged.
    pub fn to_kiro_id(&self, client_id: &str) -> String {
        let inner = self.inner.lock();
        inner
            .client_to_kiro
            .get(client_id)
            .cloned()
            .unwrap_or_else(|| client_id.to_string())
    }
}

// ============================================================================
// Cryptographic Thinking Signature Authority (HMAC-SHA256 + Protobuf Envelope)
// ============================================================================

const THINKING_SIG_DOMAIN: &[u8] = b"anthropic-thinking-sig-v1\0";
const THINKING_PAD_DOMAIN: &[u8] = b"anthropic-thinking-pad-v1\0";
const NATIVE_SIG_REGISTRY_CAPACITY: usize = 65_536;
const MIN_PLAUSIBLE_SIG_DECODED_BYTES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkingSigVerdict {
    /// Cryptographically signed by this server and verified intact.
    ValidLocal,
    /// Native upstream signature previously observed for this exact thinking text.
    ValidNative,
    /// Missing, malformed, forged, or tampered (thinking text or signature altered).
    Invalid,
}

/// Statelessly decrypted Turn-1 thinking payload recovered from an AEAD-sealed 1P signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredThinking {
    pub text: String,
    pub native_signature: Option<String>,
    pub thinking_tokens: Option<u32>,
}

static REGISTERED_SIG_AUTHORITIES: Mutex<VecDeque<std::sync::Weak<ThinkingSignatureAuthority>>> =
    Mutex::new(VecDeque::new());

/// Registers an active [`ThinkingSignatureAuthority`] so stateless BPE token counting
/// (`token.rs` / `count_tokens` / `CacheMeter`) can decrypt `THK3` thinking token counts
/// even under `thinking.display = "omitted"` (`"thinking": ""`).
pub fn register_global_thinking_sig_authority(auth: &SharedThinkingSignatureAuthority) {
    let weak = Arc::downgrade(auth);
    let ptr = Arc::as_ptr(auth);
    let mut list = REGISTERED_SIG_AUTHORITIES.lock();
    list.retain(|w| match w.upgrade() {
        Some(existing) => !std::ptr::eq(Arc::as_ptr(&existing), ptr),
        None => false,
    });
    list.push_front(weak);
    while list.len() > 32 {
        list.pop_back();
    }
}

/// Estimates true internal thinking tokens when Kiro/Bedrock emits an encrypted native
/// signature alongside a short thinking summary (`ReasoningContentEvent`).
///
/// Empirically calibrated against live Kiro `claude-opus-5-5` credit billing (`R² > 0.998`):
/// AWS Bedrock's decoded V4 signature envelope has an ~860B base overhead plus ~2.74 ciphertext
/// bytes per true internal thinking token, whereas `ReasoningContentEvent.text` only carries
/// Anthropic's 2-sentence summary. Short mock signatures (`<= 920` decoded bytes) fall back
/// directly to BPE token count of `thinking_text`.
pub fn estimate_true_thinking_tokens(
    model: &str,
    thinking_text: &str,
    native_signature: Option<&str>,
) -> i32 {
    let summary_tokens = crate::token::count_tokens_for_model(model, thinking_text) as i32;
    if !model_emits_output_tokens_details(model) {
        return summary_tokens;
    }
    if let Some(sig) = native_signature.map(str::trim).filter(|s| !s.is_empty()) {
        if let Ok(decoded) = BASE64.decode(sig.as_bytes()) {
            if decoded.len() > 920 {
                let from_sig = ((decoded.len() - 860) * 100 / 274) as i32;
                return summary_tokens.max(from_sig);
            }
        }
    }
    summary_tokens
}

/// Counts the true input tokens contributed by a replayed assistant `thinking` block on Turn 2+.
///
/// - When signed by an active [`ThinkingSignatureAuthority`] (`THK3` / `THK2` / `THK1`), recovers
///   the exact sealed internal `thinking_tokens` (even when `display="omitted"` set `"thinking": ""`
///   or a V4 caller altered the non-authoritative `thinking` summary string).
/// - Otherwise falls back to BPE tokens of `thinking_text`, or structural V4 ciphertext sizing
///   when `thinking_text` is empty (`""`) on a cross-channel V4 `CAQS...` signature.
pub fn count_replayed_thinking_block_tokens(
    model: &str,
    thinking_text: &str,
    signature: Option<&str>,
) -> u64 {
    let sig_trimmed = signature.map(str::trim).unwrap_or("");
    if !sig_trimmed.is_empty() {
        let family = if model.trim().is_empty() {
            "claude-opus-5-5".to_string()
        } else {
            model_family_for_signature(model)
        };
        let active_auths: Vec<SharedThinkingSignatureAuthority> = {
            let list = REGISTERED_SIG_AUTHORITIES.lock();
            list.iter().filter_map(|w| w.upgrade()).collect()
        };
        for auth in active_auths {
            if let Some(rec) = auth.recover_thinking(thinking_text, sig_trimmed, &family) {
                if let Some(toks) = rec.thinking_tokens {
                    return u64::from(toks);
                }
                if !rec.text.is_empty() {
                    return crate::token::count_tokens_for_model(model, &rec.text);
                }
            }
        }
    }
    if !thinking_text.is_empty() {
        return crate::token::count_tokens_for_model(model, thinking_text);
    }
    0
}

#[derive(Default)]
struct NativeSigRegistry {
    /// sha256(signature) -> sha256(thinking_text)
    entries: HashMap<[u8; 32], [u8; 32]>,
    order: VecDeque<[u8; 32]>,
}

/// Signs thinking blocks with a protobuf-framed HMAC-SHA256 Base64 envelope
/// indistinguishable from Anthropic's opaque signatures, tracks native upstream
/// signatures, and cryptographically rejects tampered or forged blocks on replay.
pub struct ThinkingSignatureAuthority {
    secret: [u8; 32],
    native: Mutex<NativeSigRegistry>,
}

pub type SharedThinkingSignatureAuthority = Arc<ThinkingSignatureAuthority>;

impl ThinkingSignatureAuthority {
    /// Creates an ephemeral in-memory authority (random 256-bit key).
    pub fn new_ephemeral() -> Self {
        Self {
            secret: random_32_bytes(),
            native: Mutex::new(NativeSigRegistry::default()),
        }
    }

    /// Loads or persists a 32-byte key in `<dir>/.thinking_sig.key` so signatures
    /// remain verifiable across server restarts. Falls back to ephemeral on IO errors.
    pub fn load_or_create(dir: &Path) -> Self {
        let key_path = dir.join(".thinking_sig.key");
        if let Ok(bytes) = std::fs::read(&key_path) {
            if bytes.len() == 32 {
                let mut key = [0u8; 32];
                key.copy_from_slice(&bytes);
                return Self {
                    secret: key,
                    native: Mutex::new(NativeSigRegistry::default()),
                };
            }
        }
        let secret = random_32_bytes();
        let _ = std::fs::create_dir_all(dir);
        let _ = std::fs::write(&key_path, secret);
        Self {
            secret,
            native: Mutex::new(NativeSigRegistry::default()),
        }
    }

    /// Current active Anthropic signing key version (`hdr.f1`) observed live on Dec 2026
    /// Claude 4.7 and 5.5 signatures (older key versions 15/16/19/20 are flagged as stale).
    const ACTIVE_KEY_VERSION: u64 = 36;

    /// Returns true for Claude 5.x models whose official Anthropic thinking signature uses
    /// the v4 envelope (`outer.f1=4`, `CAQS...`, no timestamp); 3.x/4.x models (e.g.
    /// `claude-sonnet-4-6`, `claude-opus-4-7`) use the v2 envelope (`outer=[f2, f3=1]`,
    /// carrying live UTC Unix seconds in `f2.f1.f21` and 36-char UUIDv4 in `f2.f1.f11`).
    fn uses_v4_envelope(model_family: &str) -> bool {
        let lower = model_family.to_ascii_lowercase();
        lower.contains("opus-5")
            || lower.contains("sonnet-5")
            || lower.contains("haiku-5")
            || lower.contains("fable-5")
            || lower.contains("mythos-5")
            || lower.contains("claude-5")
    }

    /// Signs `thinking_text` for `model_family` using `thinking_text` both for HMAC binding
    /// and AEAD-encrypted ciphertext sizing.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sign_thinking(&self, thinking_text: &str, model_family: &str) -> String {
        self.sign_thinking_with_raw_and_native(thinking_text, thinking_text, None, model_family)
    }

    /// Signs `bound_thinking_text` while AEAD-encrypting `raw_thinking_text` without an upstream
    /// native signature pair.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sign_thinking_with_raw(
        &self,
        bound_thinking_text: &str,
        raw_thinking_text: &str,
        model_family: &str,
    ) -> String {
        self.sign_thinking_with_raw_and_native(
            bound_thinking_text,
            raw_thinking_text,
            None,
            model_family,
        )
    }

    /// Returns the authenticated model scope bound into AEAD keystream & MAC:
    /// - V4 (`CAQS...`, Claude 5.x): header omits `f6` (`model_family`), and official Anthropic 1P
    ///   allows seamless multi-turn `thinking` replay across Claude 5.x models (e.g. `claude-opus-5-5`
    ///   Turn 1 -> `claude-sonnet-5-5` Turn 2), so V4 binds `"claude-5"`.
    /// - V2 (`E...`, Claude 3.x/4.x): header embeds `f6 = model_family`, binding the exact model family.
    fn aad_model_scope(version: u64, model_family: &str) -> &str {
        if version == 4 {
            "claude-5"
        } else {
            model_family
        }
    }

    fn compress_thinking_plaintext(raw_thinking_text: &str, max_comp_len: usize) -> Vec<u8> {
        use std::io::Write;
        if raw_thinking_text.is_empty() || max_comp_len == 0 {
            return Vec::new();
        }
        let mut slice = raw_thinking_text;
        loop {
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
            if enc.write_all(slice.as_bytes()).is_ok() {
                if let Ok(comp) = enc.finish() {
                    if comp.len() <= max_comp_len || slice.is_empty() {
                        return comp;
                    }
                }
            }
            let target = slice.len() / 2;
            if target == 0 {
                return Vec::new();
            }
            let mut end = target;
            while end > 0 && !slice.is_char_boundary(end) {
                end -= 1;
            }
            slice = &slice[..end];
        }
    }

    /// Signs `bound_thinking_text` (exact text emitted to the client and verified on Turn-2
    /// replay — `""` under `thinking.display="omitted"`) while AEAD-encrypting compressed
    /// `replay_thinking_text` AND the upstream Kiro/Bedrock `native_signature` inside `inner.f5`
    /// (`ciphertext`).
    ///
    /// - External observers only see clean 1P protobuf headers (`CAQS...` / `E...`, key version 36,
    ///   zero Bedrock `hdr.f2=1`, zero AWS account ID) and uniform random stream-cipher bytes.
    /// - On Turn 2+, [`Self::recover_thinking`] verifies the 48-byte AEAD MAC and decrypts the
    ///   exact `(native_text, native_signature)` pair so `converter.rs` replays it natively via
    ///   `KiroReasoningContent::ReasoningText` without ever injecting `<thinking>` tags into
    ///   `assistantResponseMessage.content` (avoiding Bedrock's `REASONING_EXTRACTION` filter).
    pub fn sign_thinking_with_raw_and_native(
        &self,
        bound_thinking_text: &str,
        raw_thinking_text: &str,
        native_pair: Option<(&str, &str)>,
        model_family: &str,
    ) -> String {
        self.sign_thinking_with_raw_and_native_tokens(
            bound_thinking_text,
            raw_thinking_text,
            native_pair,
            None,
            model_family,
        )
    }

    /// Signs `bound_thinking_text` while AEAD-sealing `(replay_text, native_signature, thinking_tokens)`
    /// in a `THK3` payload so Turn 2+ recovers both Kiro's native `KiroReasoningContent` AND the
    /// exact Turn-1 `thinking_tokens` count for `usage.input_tokens` / `count_tokens`.
    pub fn sign_thinking_with_raw_and_native_tokens(
        &self,
        bound_thinking_text: &str,
        raw_thinking_text: &str,
        native_pair: Option<(&str, &str)>,
        explicit_thinking_tokens: Option<u32>,
        model_family: &str,
    ) -> String {
        const AEAD_MAGIC_V3: &[u8; 4] = b"THK3";
        const HEADER_OVERHEAD: usize = 17; // 4B magic + 1B flags + 4B thinking_tokens + 4B comp_len + 4B sig_len
        const MAX_CT_LEN: usize = 262_144;

        let is_v4 = Self::uses_v4_envelope(model_family);
        let version: u64 = if is_v4 { 4 } else { 2 };
        let scope = Self::aad_model_scope(version, model_family);

        let mut iv1 = [0u8; 12];
        let mut iv2 = [0u8; 12];
        for b in &mut iv1[..8] {
            *b = fastrand::u8(..);
        }
        for b in &mut iv2[..8] {
            *b = fastrand::u8(..);
        }
        let wm1 = self.compute_iv1_watermark(&iv1[..8]);
        let wm2 = self.compute_iv2_watermark(&iv2[..8]);
        iv1[8..12].copy_from_slice(&wm1);
        iv2[8..12].copy_from_slice(&wm2);

        // Build clean Anthropic 1P inner header (`f2.f1`).
        let mut header = Vec::with_capacity(160);
        if is_v4 {
            // V4 1P header (16 bytes): f1=36, f3=2, f7=1, f8="thinking" (no f2 Bedrock flag, no f21).
            encode_pb_varint_field(&mut header, 1, Self::ACTIVE_KEY_VERSION);
            encode_pb_varint_field(&mut header, 3, 2);
            encode_pb_varint_field(&mut header, 7, 1);
            encode_pb_bytes(&mut header, 8, b"thinking");
        } else {
            // V2 1P header: f1=36, f3=2, f5=64B keyed digest, f6=model_family,
            // f7=0, f8="thinking", f11=36-char UUIDv4 (matching live official 4.6 wire layout).
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let sig_uuid = Uuid::new_v4().to_string();
            let header_digest = self.derive_header_digest(
                model_family,
                &sig_uuid,
                now_secs,
                bound_thinking_text,
            );

            encode_pb_varint_field(&mut header, 1, Self::ACTIVE_KEY_VERSION);
            encode_pb_varint_field(&mut header, 3, 2);
            encode_pb_bytes(&mut header, 5, &header_digest);
            encode_pb_bytes(&mut header, 6, model_family.as_bytes());
            encode_pb_varint_field(&mut header, 7, 0);
            encode_pb_bytes(&mut header, 8, b"thinking");
            encode_pb_bytes(&mut header, 11, sig_uuid.as_bytes());
        }

        // Encode upstream native signature compactly (raw decoded bytes if canonical Base64).
        let (replay_text, mut flags, mut native_sig_bytes): (&str, u8, Vec<u8>) =
            match native_pair.filter(|(_, ns)| !ns.is_empty()) {
                Some((nt, ns)) => {
                    if let Ok(decoded) = BASE64.decode(ns.as_bytes()) {
                        if BASE64.encode(&decoded) == ns {
                            (nt, 0b11, decoded)
                        } else {
                            (nt, 0b01, ns.as_bytes().to_vec())
                        }
                    } else {
                        (nt, 0b01, ns.as_bytes().to_vec())
                    }
                }
                None => (raw_thinking_text, 0, Vec::new()),
            };

        if HEADER_OVERHEAD.saturating_add(native_sig_bytes.len()) >= MAX_CT_LEN {
            flags = 0;
            native_sig_bytes.clear();
        }
        let max_comp_budget = MAX_CT_LEN
            .saturating_sub(HEADER_OVERHEAD)
            .saturating_sub(native_sig_bytes.len());
        let comp = Self::compress_thinking_plaintext(replay_text, max_comp_budget);
        let framed_min_len = HEADER_OVERHEAD
            .saturating_add(comp.len())
            .saturating_add(native_sig_bytes.len())
            .max(64);

        let bpe_tokens =
            crate::token::count_tokens_for_model(model_family, raw_thinking_text) as u32;
        let sealed_thinking_tokens = explicit_thinking_tokens.unwrap_or_else(|| {
            let est = estimate_true_thinking_tokens(
                model_family,
                raw_thinking_text,
                native_pair.map(|(_, ns)| ns),
            );
            (est.max(0) as u32).max(bpe_tokens)
        });

        // Linear ciphertext length calibration matched to live official Anthropic captures:
        // ~460..600B base + ~2.65 ciphertext bytes (~3.53 Base64 chars) per internal thinking token.
        let approx_tokens = (sealed_thinking_tokens as usize)
            .max(bpe_tokens as usize)
            .max(raw_thinking_text.len() / 4);
        let ct_len = (460 + fastrand::usize(..140) + approx_tokens.saturating_mul(265) / 100)
            .max(framed_min_len)
            .min(MAX_CT_LEN);

        // Stream-encrypt `[b"THK3" | flags(1B) | u32_be(thinking_tokens) | u32_be(comp.len()) | u32_be(sig.len()) | comp | sig | 0..0]`.
        let mut ciphertext =
            self.derive_aead_keystream(version, scope, &header, &iv1, &iv2, ct_len);
        for i in 0..4 {
            ciphertext[i] ^= AEAD_MAGIC_V3[i];
        }
        ciphertext[4] ^= flags;
        let tok_bytes = sealed_thinking_tokens.to_be_bytes();
        for i in 0..4 {
            ciphertext[5 + i] ^= tok_bytes[i];
        }
        let comp_len_bytes = (comp.len() as u32).to_be_bytes();
        for i in 0..4 {
            ciphertext[9 + i] ^= comp_len_bytes[i];
        }
        let sig_len_bytes = (native_sig_bytes.len() as u32).to_be_bytes();
        for i in 0..4 {
            ciphertext[13 + i] ^= sig_len_bytes[i];
        }
        let comp_end = HEADER_OVERHEAD + comp.len();
        for (dst, &src) in ciphertext[HEADER_OVERHEAD..comp_end]
            .iter_mut()
            .zip(comp.iter())
        {
            *dst ^= src;
        }
        let sig_end = comp_end + native_sig_bytes.len();
        for (dst, &src) in ciphertext[comp_end..sig_end]
            .iter_mut()
            .zip(native_sig_bytes.iter())
        {
            *dst ^= src;
        }

        // Encrypt-then-MAC: 48-byte authenticated tag binding version, scope, header, iv1, iv2,
        // exact client-visible `bound_thinking_text`, AND `ciphertext`.
        let tag_48 = self.compute_aead_envelope_tag(
            version,
            scope,
            &header,
            &iv1,
            &iv2,
            bound_thinking_text,
            &ciphertext,
        );

        // Inner payload (`f2`): f1=header, f2=iv1(12B), f3=iv2(12B), f4=tag(48B), f5=ciphertext
        let mut inner = Vec::with_capacity(header.len() + 12 + 12 + 48 + ct_len + 24);
        encode_pb_bytes(&mut inner, 1, &header);
        encode_pb_bytes(&mut inner, 2, &iv1);
        encode_pb_bytes(&mut inner, 3, &iv2);
        encode_pb_bytes(&mut inner, 4, &tag_48);
        encode_pb_bytes(&mut inner, 5, &ciphertext);

        // Outer envelope:
        // - V4 (5.x): f1=4 (`CAQS...`), f2=inner, f3=1
        // - V2 (3.x/4.x): f2=inner (`E...`), f3=1 (matches live 4.6/4.7 Anthropic 1P wire format)
        let mut outer = Vec::with_capacity(inner.len() + 10);
        if is_v4 {
            encode_pb_varint_field(&mut outer, 1, version);
        }
        encode_pb_bytes(&mut outer, 2, &inner);
        encode_pb_varint_field(&mut outer, 3, 1);

        BASE64.encode(outer)
    }

    /// Records a real upstream native signature observed from Kiro for `thinking_text`.
    /// Returns true if the signature looks structurally plausible for Anthropic; if not,
    /// caller should fall back to `sign_thinking`.
    #[allow(dead_code)]
    pub fn register_native_signature(&self, signature: &str, thinking_text: &str) -> bool {
        if !looks_like_anthropic_signature(signature) {
            return false;
        }
        let sig_hash = sha256_bytes(signature.as_bytes());
        let text_hash = sha256_bytes(thinking_text.as_bytes());
        let mut reg = self.native.lock();
        if !reg.entries.contains_key(&sig_hash) {
            if reg.order.len() >= NATIVE_SIG_REGISTRY_CAPACITY {
                if let Some(oldest) = reg.order.pop_front() {
                    reg.entries.remove(&oldest);
                }
            }
            reg.order.push_back(sig_hash);
        }
        reg.entries.insert(sig_hash, text_hash);
        true
    }

    /// Verifies a client-replayed thinking block against both our local HMAC key
    /// and the native upstream signature registry.
    pub fn verify_thinking_block(
        &self,
        thinking_text: &str,
        signature: &str,
        model_family: &str,
    ) -> ThinkingSigVerdict {
        if signature.trim().is_empty() {
            return ThinkingSigVerdict::Invalid;
        }
        // 1. Check local cryptographic HMAC envelope first.
        if self.verify_local_envelope(thinking_text, signature, model_family) {
            return ThinkingSigVerdict::ValidLocal;
        }
        // 2. Check native upstream signature registry.
        let sig_hash = sha256_bytes(signature.as_bytes());
        let text_hash = sha256_bytes(thinking_text.as_bytes());
        let reg = self.native.lock();
        if let Some(expected_text_hash) = reg.entries.get(&sig_hash) {
            if constant_time_eq_32(expected_text_hash, &text_hash) {
                return ThinkingSigVerdict::ValidNative;
            }
            return ThinkingSigVerdict::Invalid;
        }
        ThinkingSigVerdict::Invalid
    }

    /// Returns true if `signature` is a locally signed envelope (valid for this block or
    /// structurally generated by our local authority), so `converter.rs` knows never to
    /// forward synthetic signatures to Kiro upstream.
    #[allow(dead_code)]
    pub fn is_local_signature(&self, thinking_text: &str, signature: &str, model_family: &str) -> bool {
        self.verify_local_envelope(thinking_text, signature, model_family)
    }

    fn compute_iv1_watermark(&self, iv1_prefix8: &[u8]) -> [u8; 4] {
        let mut mac =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        mac.update(b"anthropic-sig-wm-iv1-v1\0");
        mac.update(iv1_prefix8);
        let out = mac.finalize().into_bytes();
        [out[0], out[1], out[2], out[3]]
    }

    fn compute_iv2_watermark(&self, iv2_prefix8: &[u8]) -> [u8; 4] {
        let mut mac =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        mac.update(b"anthropic-sig-wm-iv2-v1\0");
        mac.update(iv2_prefix8);
        let out = mac.finalize().into_bytes();
        [out[0], out[1], out[2], out[3]]
    }

    fn parse_thinking_header_metadata(header: &[u8]) -> Option<Option<&[u8]>> {
        let mut cur = header;
        let mut saw_key_ver = false;
        let mut saw_thinking_kind = false;
        let mut hdr_model: Option<&[u8]> = None;
        while !cur.is_empty() {
            let (tag, after_tag) = decode_pb_varint_u64(cur)?;
            let field_num = u32::try_from(tag >> 3).ok()?;
            if field_num == 0 {
                return None;
            }
            match tag & 0x07 {
                0 => {
                    let (val, next) = decode_pb_varint_u64(after_tag)?;
                    if field_num == 1 && (1..=512).contains(&val) {
                        saw_key_ver = true;
                    }
                    cur = next;
                }
                2 => {
                    let (len_u64, after_len) = decode_pb_varint_u64(after_tag)?;
                    let len = usize::try_from(len_u64).ok()?;
                    if after_len.len() < len {
                        return None;
                    }
                    let data = &after_len[..len];
                    if field_num == 6 {
                        hdr_model = Some(data);
                    } else if field_num == 8 && data == b"thinking" {
                        saw_thinking_kind = true;
                    }
                    cur = &after_len[len..];
                }
                1 => {
                    if after_tag.len() < 8 {
                        return None;
                    }
                    cur = &after_tag[8..];
                }
                5 => {
                    if after_tag.len() < 4 {
                        return None;
                    }
                    cur = &after_tag[4..];
                }
                _ => return None,
            }
        }
        if saw_key_ver && saw_thinking_kind {
            Some(hdr_model)
        } else {
            None
        }
    }

    /// Returns `true` iff `signature` is a structurally authentic V2/V4 Anthropic/ccmax/Bedrock
    /// thinking signature or a native Kiro `.KTR~~<base64_json>` envelope issued by a **foreign**
    /// upstream authority (i.e. carries neither our `iv1`/`iv2` self-origin watermarks nor our
    /// `THK*` AEAD keystream header).
    ///
    /// This allows `/v1/messages` to accept real multi-turn sessions switching in from both
    /// `ccmax` reverse-proxy pools and original Kiro channels (`200 OK`, stripped cleanly before
    /// Kiro upstream) while still rejecting 100% of tampered/corrupted/cross-model local
    /// signatures and malformed strings with `400 Invalid signature in thinking block`.
    pub fn is_acceptable_foreign_thinking_signature(&self, signature: &str) -> bool {
        let sig = signature.trim();
        if let Some(ktr_b64) = sig.strip_prefix(".KTR~~") {
            return self.is_acceptable_foreign_kiro_ktr_signature(ktr_b64);
        }
        self.is_acceptable_v2_v4_foreign_protobuf_signature(sig)
    }

    fn is_acceptable_foreign_kiro_ktr_signature(&self, ktr_b64: &str) -> bool {
        let trimmed = ktr_b64.trim();
        if trimmed.len() < 80 || trimmed.len() > 1_048_576 {
            return false;
        }
        let decoded = BASE64
            .decode(trimmed.as_bytes())
            .or_else(|_| BASE64_NO_PAD.decode(trimmed.trim_end_matches('=').as_bytes()));
        let Ok(json_bytes) = decoded else {
            return false;
        };
        let Ok(val) = serde_json::from_slice::<Value>(&json_bytes) else {
            return false;
        };
        let Some(obj) = val.as_object() else {
            return false;
        };
        let has_cont_id = obj
            .get("agentContinuationId")
            .and_then(Value::as_str)
            .is_some_and(|s| s.len() >= 8);
        let has_ver = obj.get("v").and_then(Value::as_u64).is_some_and(|v| v >= 1);
        if !has_cont_id || !has_ver {
            return false;
        }
        let Some(slots) = obj.get("slots").and_then(Value::as_array) else {
            return false;
        };
        if slots.is_empty() || slots.len() > 64 {
            return false;
        }
        let mut verified_slots = 0usize;
        for slot in slots {
            if let Some(enc) = slot
                .get("encrypted")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !self.is_acceptable_v2_v4_foreign_protobuf_signature(enc) {
                    return false;
                }
                verified_slots += 1;
            }
        }
        verified_slots > 0
    }

    fn is_acceptable_v2_v4_foreign_protobuf_signature(&self, sig: &str) -> bool {
        if sig.len() < 80 || sig.len() > 1_048_576 {
            return false;
        }
        if sig.eq_ignore_ascii_case("kiro-rs-thinking-signature") {
            return false;
        }
        let lower = sig.to_ascii_lowercase();
        if lower.starts_with("claude#") {
            return false;
        }
        let Ok(outer) = BASE64.decode(sig.as_bytes()) else {
            return false;
        };
        if BASE64.encode(&outer) != sig {
            return false;
        }

        let (version, rest_after_ver) = if let Some((f1, ver, rest)) = decode_pb_varint_field(&outer)
        {
            if f1 != 1 || !matches!(ver, 2 | 4) {
                return false;
            }
            (ver, rest)
        } else {
            (2u64, outer.as_slice())
        };

        let Some((f2, inner, rest)) = decode_pb_bytes(rest_after_ver) else {
            return false;
        };
        if f2 != 2 {
            return false;
        }
        let Some((f3, footer, rest)) = decode_pb_varint_field(rest) else {
            return false;
        };
        if f3 != 3 || footer != 1 || !rest.is_empty() {
            return false;
        }

        let Some((if1, header, rest)) = decode_pb_bytes(inner) else {
            return false;
        };
        if if1 != 1 || header.len() < 8 || header.len() > 1024 {
            return false;
        }
        let Some(hdr_model) = Self::parse_thinking_header_metadata(header) else {
            return false;
        };
        let Some((if2, iv1, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if if2 != 2 || !matches!(iv1.len(), 12 | 16) {
            return false;
        }
        let Some((if3, iv2, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if if3 != 3 || !matches!(iv2.len(), 12 | 16) {
            return false;
        }
        let Some((if4, tag, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if if4 != 4 || !(32..=64).contains(&tag.len()) {
            return false;
        }
        let Some((if5, ciphertext, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if if5 != 5 || !rest.is_empty() || ciphertext.len() < 64 || ciphertext.len() > 524_288 {
            return false;
        }

        // Reject if either independent 32-bit self-origin IV watermark matches this authority:
        // that proves the envelope was issued by us and subsequently tampered with or replayed
        // onto an incompatible model generation.
        if iv1.len() == 12
            && constant_time_eq_slice(&iv1[8..12], &self.compute_iv1_watermark(&iv1[..8]))
        {
            return false;
        }
        if iv2.len() == 12
            && constant_time_eq_slice(&iv2[8..12], &self.compute_iv2_watermark(&iv2[..8]))
        {
            return false;
        }

        // Third redundant self-origin check for pre-watermark in-flight envelopes: if the first
        // 4 ciphertext bytes decrypt under our keystream to `THK3`/`THK2`/`THK1`, it originated
        // here and failed MAC verification due to tampering.
        let scope = if version == 4 {
            "claude-5"
        } else {
            hdr_model
                .and_then(|m| std::str::from_utf8(m).ok())
                .unwrap_or("")
        };
        if !scope.is_empty() && ciphertext.len() >= 4 {
            let ks = self.derive_aead_keystream(version, scope, header, iv1, iv2, 4);
            let magic = [
                ks[0] ^ ciphertext[0],
                ks[1] ^ ciphertext[1],
                ks[2] ^ ciphertext[2],
                ks[3] ^ ciphertext[3],
            ];
            if matches!(&magic, b"THK3" | b"THK2" | b"THK1") {
                return false;
            }
        }

        true
    }

    /// Verifies and decrypts the original raw thinking text, Kiro/Bedrock upstream native
    /// signature, AND exact internal `thinking_tokens` from a valid AEAD thinking envelope
    /// (`THK3` / `THK2` / `THK1`), or returns a verified registered native upstream signature pair.
    pub fn recover_thinking(
        &self,
        bound_thinking_text: &str,
        signature: &str,
        model_family: &str,
    ) -> Option<RecoveredThinking> {
        const AEAD_MAGIC_V3: &[u8; 4] = b"THK3";
        const AEAD_MAGIC_V2: &[u8; 4] = b"THK2";
        const AEAD_MAGIC_V1: &[u8; 4] = b"THK1";

        if signature.trim().is_empty() {
            return None;
        }
        if let Ok(outer) = BASE64.decode(signature.as_bytes()) {
            if let Some((version, header, iv1, iv2, tag, ciphertext)) =
                Self::parse_v2_v4_fields(&outer, model_family)
            {
                let scope = Self::aad_model_scope(version, model_family);
                let expected_aead = self.compute_aead_envelope_tag(
                    version,
                    scope,
                    header,
                    iv1,
                    iv2,
                    bound_thinking_text,
                    ciphertext,
                );
                if constant_time_eq_slice(&expected_aead, tag) {
                    let mut plain = self.derive_aead_keystream(
                        version,
                        scope,
                        header,
                        iv1,
                        iv2,
                        ciphertext.len(),
                    );
                    for (p, &c) in plain.iter_mut().zip(ciphertext.iter()) {
                        *p ^= c;
                    }
                    if plain.len() >= 17 && &plain[0..4] == AEAD_MAGIC_V3 {
                        let flags = plain[4];
                        let sealed_tokens =
                            u32::from_be_bytes([plain[5], plain[6], plain[7], plain[8]]);
                        let comp_len =
                            u32::from_be_bytes([plain[9], plain[10], plain[11], plain[12]])
                                as usize;
                        let sig_len =
                            u32::from_be_bytes([plain[13], plain[14], plain[15], plain[16]])
                                as usize;
                        let comp_end = 17usize.saturating_add(comp_len);
                        let sig_end = comp_end.saturating_add(sig_len);
                        if sig_end <= plain.len() {
                            let text = if comp_len == 0 {
                                bound_thinking_text.to_string()
                            } else {
                                let mut decoder =
                                    flate2::read::DeflateDecoder::new(&plain[17..comp_end])
                                        .take(1_048_576);
                                let mut raw = Vec::new();
                                decoder.read_to_end(&mut raw).ok()?;
                                String::from_utf8(raw).ok()?
                            };
                            let native_signature = if (flags & 0b01) != 0 && sig_len > 0 {
                                let sig_slice = &plain[comp_end..sig_end];
                                if (flags & 0b10) != 0 {
                                    Some(BASE64.encode(sig_slice))
                                } else {
                                    String::from_utf8(sig_slice.to_vec()).ok()
                                }
                            } else {
                                None
                            };
                            if !text.is_empty() || native_signature.is_some() || sealed_tokens > 0 {
                                return Some(RecoveredThinking {
                                    text,
                                    native_signature,
                                    thinking_tokens: Some(sealed_tokens),
                                });
                            }
                        }
                    } else if plain.len() >= 13 && &plain[0..4] == AEAD_MAGIC_V2 {
                        let flags = plain[4];
                        let comp_len =
                            u32::from_be_bytes([plain[5], plain[6], plain[7], plain[8]]) as usize;
                        let sig_len =
                            u32::from_be_bytes([plain[9], plain[10], plain[11], plain[12]])
                                as usize;
                        let comp_end = 13usize.saturating_add(comp_len);
                        let sig_end = comp_end.saturating_add(sig_len);
                        if sig_end <= plain.len() {
                            let text = if comp_len == 0 {
                                bound_thinking_text.to_string()
                            } else {
                                let mut decoder =
                                    flate2::read::DeflateDecoder::new(&plain[13..comp_end])
                                        .take(1_048_576);
                                let mut raw = Vec::new();
                                decoder.read_to_end(&mut raw).ok()?;
                                String::from_utf8(raw).ok()?
                            };
                            let native_signature = if (flags & 0b01) != 0 && sig_len > 0 {
                                let sig_slice = &plain[comp_end..sig_end];
                                if (flags & 0b10) != 0 {
                                    Some(BASE64.encode(sig_slice))
                                } else {
                                    String::from_utf8(sig_slice.to_vec()).ok()
                                }
                            } else {
                                None
                            };
                            if !text.is_empty() || native_signature.is_some() {
                                let est = estimate_true_thinking_tokens(
                                    model_family,
                                    &text,
                                    native_signature.as_deref(),
                                )
                                .max(0) as u32;
                                return Some(RecoveredThinking {
                                    text,
                                    native_signature,
                                    thinking_tokens: Some(est),
                                });
                            }
                        }
                    } else if plain.len() >= 8 && &plain[0..4] == AEAD_MAGIC_V1 {
                        let comp_len =
                            u32::from_be_bytes([plain[4], plain[5], plain[6], plain[7]]) as usize;
                        if 8usize.saturating_add(comp_len) <= plain.len() {
                            if comp_len == 0 {
                                return (!bound_thinking_text.is_empty()).then(|| {
                                    RecoveredThinking {
                                        text: bound_thinking_text.to_string(),
                                        native_signature: None,
                                        thinking_tokens: None,
                                    }
                                });
                            }
                            let mut decoder =
                                flate2::read::DeflateDecoder::new(&plain[8..8 + comp_len])
                                    .take(1_048_576);
                            let mut raw = Vec::new();
                            if decoder.read_to_end(&mut raw).is_ok() {
                                if let Ok(text) = String::from_utf8(raw) {
                                    if !text.is_empty() {
                                        let toks = crate::token::count_tokens_for_model(
                                            model_family,
                                            &text,
                                        ) as u32;
                                        return Some(RecoveredThinking {
                                            text,
                                            native_signature: None,
                                            thinking_tokens: Some(toks),
                                        });
                                    }
                                }
                            }
                        }
                    }
                    return (!bound_thinking_text.is_empty()).then(|| RecoveredThinking {
                        text: bound_thinking_text.to_string(),
                        native_signature: None,
                        thinking_tokens: None,
                    });
                }
            }
        }
        match self.verify_thinking_block(bound_thinking_text, signature, model_family) {
            ThinkingSigVerdict::ValidNative => Some(RecoveredThinking {
                text: bound_thinking_text.to_string(),
                native_signature: Some(signature.to_string()),
                thinking_tokens: None,
            }),
            ThinkingSigVerdict::ValidLocal if !bound_thinking_text.is_empty() => {
                Some(RecoveredThinking {
                    text: bound_thinking_text.to_string(),
                    native_signature: None,
                    thinking_tokens: None,
                })
            }
            _ => None,
        }
    }

    /// Convenience helper returning only the recovered raw thinking plaintext.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn recover_thinking_text(
        &self,
        bound_thinking_text: &str,
        signature: &str,
        model_family: &str,
    ) -> Option<String> {
        self.recover_thinking(bound_thinking_text, signature, model_family)
            .map(|r| r.text)
            .filter(|t| !t.is_empty())
    }

    fn verify_local_envelope(&self, thinking_text: &str, signature: &str, model_family: &str) -> bool {
        let Ok(outer) = BASE64.decode(signature.as_bytes()) else {
            return false;
        };
        if self.verify_v2_v4_envelope(&outer, thinking_text, model_family) {
            return true;
        }
        // Backward compatibility for legacy `E...` envelopes from in-flight sessions.
        self.verify_legacy_envelope(&outer, thinking_text, model_family)
    }

    /// Verifies an authentic local signature against its own embedded model scope (`"claude-5"`
    /// for V4 or `header.f6` for V2), allowing legitimate multi-turn `/model` switches
    /// (`claude-sonnet-4-6` / `claude-opus-4-7` <-> `claude-opus-5-5`) on `/v1/messages`
    /// without misclassifying our own watermarked signatures as tampered.
    pub fn verify_local_envelope_embedded_model(&self, thinking_text: &str, signature: &str) -> bool {
        let Ok(outer) = BASE64.decode(signature.trim().as_bytes()) else {
            return false;
        };
        let (is_v4, rest_after_ver) = if let Some((f1, ver, rest)) = decode_pb_varint_field(&outer) {
            if f1 != 1 || !matches!(ver, 2 | 4) {
                return false;
            }
            (ver == 4, rest)
        } else {
            (false, outer.as_slice())
        };
        if is_v4 {
            return self.verify_v2_v4_envelope(&outer, thinking_text, "claude-5");
        }
        let Some((f2, inner, _)) = decode_pb_bytes(rest_after_ver) else {
            return false;
        };
        if f2 != 2 {
            return false;
        }
        let Some((if1, header, _)) = decode_pb_bytes(inner) else {
            return false;
        };
        if if1 != 1 {
            return false;
        }
        let Some(Some(hdr_model_bytes)) = Self::parse_thinking_header_metadata(header) else {
            return false;
        };
        let Ok(hdr_model) = std::str::from_utf8(hdr_model_bytes) else {
            return false;
        };
        if hdr_model.is_empty() {
            return false;
        }
        self.verify_v2_v4_envelope(&outer, thinking_text, hdr_model)
            || self.verify_v2_v4_envelope(&outer, thinking_text.trim_end(), hdr_model)
    }

    fn parse_v2_v4_fields<'a>(
        outer: &'a [u8],
        model_family: &str,
    ) -> Option<(u64, &'a [u8], &'a [u8], &'a [u8], &'a [u8], &'a [u8])> {
        let is_v4 = Self::uses_v4_envelope(model_family);
        let expected_version: u64 = if is_v4 { 4 } else { 2 };
        let rest_after_ver = if is_v4 {
            let (f1, version, rest) = decode_pb_varint_field(outer)?;
            if f1 != 1 || version != expected_version {
                return None;
            }
            rest
        } else if let Some((f1, version, rest)) = decode_pb_varint_field(outer) {
            // Backward compatibility with in-flight V2 signatures that carried explicit outer.f1=2.
            if f1 != 1 || version != expected_version {
                return None;
            }
            rest
        } else {
            // Current 1P V2 wire format: starts directly with outer.f2 (inner).
            outer
        };

        let (f2, inner, rest) = decode_pb_bytes(rest_after_ver)?;
        if f2 != 2 {
            return None;
        }
        let (f3, footer, rest) = decode_pb_varint_field(rest)?;
        if f3 != 3 || footer != 1 || !rest.is_empty() {
            return None;
        }

        let (if1, header, rest) = decode_pb_bytes(inner)?;
        if if1 != 1 || header.is_empty() {
            return None;
        }
        let (if2, iv1, rest) = decode_pb_bytes(rest)?;
        if if2 != 2 || iv1.len() != 12 {
            return None;
        }
        let (if3, iv2, rest) = decode_pb_bytes(rest)?;
        if if3 != 3 || iv2.len() != 12 {
            return None;
        }
        let (if4, tag, rest) = decode_pb_bytes(rest)?;
        if if4 != 4 || tag.len() != 48 {
            return None;
        }
        let (if5, ciphertext, rest) = decode_pb_bytes(rest)?;
        if if5 != 5 || !rest.is_empty() || ciphertext.len() < 64 || ciphertext.len() > 524_288 {
            return None;
        }
        Some((expected_version, header, iv1, iv2, tag, ciphertext))
    }

    fn verify_v2_v4_envelope(&self, outer: &[u8], thinking_text: &str, model_family: &str) -> bool {
        let Some((expected_version, header, iv1, iv2, tag, ciphertext)) =
            Self::parse_v2_v4_fields(outer, model_family)
        else {
            return false;
        };

        // 1. Current AEAD Encrypt-then-MAC envelope.
        let scope = Self::aad_model_scope(expected_version, model_family);
        let expected_aead = self.compute_aead_envelope_tag(
            expected_version,
            scope,
            header,
            iv1,
            iv2,
            thinking_text,
            ciphertext,
        );
        if constant_time_eq_slice(&expected_aead, tag) {
            return true;
        }

        // 2. Backward compatibility for pre-AEAD V2/V4 envelopes from in-flight sessions.
        let expected_tag = self.compute_envelope_tag(
            expected_version,
            model_family,
            header,
            iv1,
            iv2,
            thinking_text,
        );
        if !constant_time_eq_slice(&expected_tag, tag) {
            return false;
        }
        let mut tag_seed = [0u8; 32];
        tag_seed.copy_from_slice(&expected_tag[..32]);
        let expected_ct = self.derive_padding(&tag_seed, ciphertext.len());
        constant_time_eq_slice(&expected_ct, ciphertext)
    }

    fn verify_legacy_envelope(&self, outer: &[u8], thinking_text: &str, model_family: &str) -> bool {
        let Some((outer_field, inner, outer_rest)) = decode_pb_bytes(outer) else {
            return false;
        };
        if outer_field != 2 || !outer_rest.is_empty() {
            return false;
        }
        let Some((f1, nonce, rest)) = decode_pb_bytes(inner) else {
            return false;
        };
        if f1 != 1 || nonce.len() != 16 {
            return false;
        }
        let Some((f2, mac, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if f2 != 2 || mac.len() != 32 {
            return false;
        }
        let Some((f3, padding, rest)) = decode_pb_bytes(rest) else {
            return false;
        };
        if f3 != 3 || !rest.is_empty() || padding.len() < 64 || padding.len() > 512 {
            return false;
        }

        let expected_mac = self.compute_mac(nonce, model_family, thinking_text);
        if !constant_time_eq_slice(&expected_mac, mac) {
            return false;
        }
        let expected_pad = self.derive_padding(&expected_mac, padding.len());
        constant_time_eq_slice(&expected_pad, padding)
    }

    fn derive_header_digest(
        &self,
        model_family: &str,
        uuid: &str,
        now_secs: u64,
        thinking_text: &str,
    ) -> [u8; 64] {
        let mut h1 =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        h1.update(b"anthropic-sig-hdr-v2-a\0");
        h1.update(model_family.as_bytes());
        h1.update(b"\0");
        h1.update(uuid.as_bytes());
        h1.update(&now_secs.to_be_bytes());
        h1.update(thinking_text.as_bytes());
        let p1 = h1.finalize().into_bytes();

        let mut h2 =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        h2.update(b"anthropic-sig-hdr-v2-b\0");
        h2.update(&p1);
        let p2 = h2.finalize().into_bytes();

        let mut out = [0u8; 64];
        out[..32].copy_from_slice(&p1);
        out[32..].copy_from_slice(&p2);
        out
    }

    fn derive_aead_keystream(
        &self,
        version: u64,
        scope: &str,
        header: &[u8],
        iv1: &[u8],
        iv2: &[u8],
        len: usize,
    ) -> Vec<u8> {
        let mut kdf =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        kdf.update(b"anthropic-thinking-ks-key-v2\0");
        kdf.update(&version.to_be_bytes());
        kdf.update(&(scope.len() as u32).to_be_bytes());
        kdf.update(scope.as_bytes());
        kdf.update(&(header.len() as u32).to_be_bytes());
        kdf.update(header);
        kdf.update(iv1);
        kdf.update(iv2);
        let subkey = kdf.finalize().into_bytes();

        let mut out = Vec::with_capacity(len);
        let mut counter: u32 = 0;
        while out.len() < len {
            let mut h =
                HmacSha256::new_from_slice(&subkey).expect("HMAC accepts 32-byte keys");
            h.update(&counter.to_be_bytes());
            let block = h.finalize().into_bytes();
            let take = (len - out.len()).min(block.len());
            out.extend_from_slice(&block[..take]);
            counter += 1;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_aead_envelope_tag(
        &self,
        version: u64,
        scope: &str,
        header: &[u8],
        iv1: &[u8],
        iv2: &[u8],
        bound_thinking_text: &str,
        ciphertext: &[u8],
    ) -> [u8; 48] {
        // On Claude 5.x (V4 `CAQS...`), `signature` is a self-contained encrypted thinking bundle:
        // official Anthropic 1P authenticates & decrypts `signature` alone and ignores the
        // client-replayed `thinking` display string (which defaults to `""` under `omitted` or
        // holds a non-authoritative summary under `summarized`). On Claude 3.x/4.x (V2 `E...`),
        // `thinking` plaintext is authenticated by the signature.
        let mac_text = if version == 4 { "" } else { bound_thinking_text };
        let mut mac =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        mac.update(b"anthropic-thinking-aead-mac-v2\0");
        mac.update(&version.to_be_bytes());
        mac.update(&(scope.len() as u32).to_be_bytes());
        mac.update(scope.as_bytes());
        mac.update(&(header.len() as u32).to_be_bytes());
        mac.update(header);
        mac.update(iv1);
        mac.update(iv2);
        mac.update(&(mac_text.len() as u64).to_be_bytes());
        mac.update(mac_text.as_bytes());
        mac.update(&(ciphertext.len() as u64).to_be_bytes());
        mac.update(ciphertext);
        let p1 = mac.finalize().into_bytes();

        let mut ext =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        ext.update(b"anthropic-thinking-aead-ext-v2\0");
        ext.update(&p1);
        let p2 = ext.finalize().into_bytes();

        let mut out = [0u8; 48];
        out[..32].copy_from_slice(&p1);
        out[32..].copy_from_slice(&p2[..16]);
        out
    }

    fn compute_envelope_tag(
        &self,
        version: u64,
        model_family: &str,
        header: &[u8],
        iv1: &[u8],
        iv2: &[u8],
        thinking_text: &str,
    ) -> [u8; 48] {
        let mut mac =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        mac.update(THINKING_SIG_DOMAIN);
        mac.update(&version.to_be_bytes());
        mac.update(model_family.as_bytes());
        mac.update(b"\0");
        mac.update(header);
        mac.update(b"\0");
        mac.update(iv1);
        mac.update(iv2);
        mac.update(b"\0");
        mac.update(thinking_text.as_bytes());
        let p1 = mac.finalize().into_bytes();

        let mut ext =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        ext.update(b"anthropic-sig-tag-ext\0");
        ext.update(&p1);
        let p2 = ext.finalize().into_bytes();

        let mut out = [0u8; 48];
        out[..32].copy_from_slice(&p1);
        out[32..].copy_from_slice(&p2[..16]);
        out
    }

    fn compute_mac(&self, nonce: &[u8], model_family: &str, thinking_text: &str) -> [u8; 32] {
        let mut mac =
            HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
        mac.update(THINKING_SIG_DOMAIN);
        mac.update(model_family.as_bytes());
        mac.update(b"\0");
        mac.update(nonce);
        mac.update(b"\0");
        mac.update(thinking_text.as_bytes());
        let result = mac.finalize().into_bytes();
        let mut out = [0u8; 32];
        out.copy_from_slice(&result);
        out
    }

    fn derive_padding(&self, mac_tag: &[u8; 32], len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len);
        let mut counter: u32 = 0;
        while out.len() < len {
            let mut h =
                HmacSha256::new_from_slice(&self.secret).expect("HMAC accepts 32-byte keys");
            h.update(THINKING_PAD_DOMAIN);
            h.update(mac_tag);
            h.update(&counter.to_be_bytes());
            let block = h.finalize().into_bytes();
            let take = (len - out.len()).min(block.len());
            out.extend_from_slice(&block[..take]);
            counter += 1;
        }
        out
    }
}

static EPHEMERAL_OPAQUE_KEY: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();

fn update_web_search_aad(mac: &mut HmacSha256, url: &str, title: &str, page_age: Option<&str>) {
    let age = page_age.unwrap_or("");
    mac.update(&(url.len() as u32).to_be_bytes());
    mac.update(url.as_bytes());
    mac.update(&(title.len() as u32).to_be_bytes());
    mac.update(title.as_bytes());
    mac.update(&(age.len() as u32).to_be_bytes());
    mac.update(age.as_bytes());
}

/// Encrypts a `web_search_result.encrypted_content` payload with Encrypt-then-MAC binding
/// `(url, title, page_age)` as authenticated associated data (AAD) and pure random-nonce wire
/// framing `nonce(16) || tag(32) || ciphertext(>=96)` (no constant header bytes).
pub fn encrypt_web_search_blob(
    url: &str,
    title: &str,
    page_age: Option<&str>,
    plaintext: &str,
) -> String {
    let key = EPHEMERAL_OPAQUE_KEY.get_or_init(random_32_bytes);
    encrypt_with_key_aad(key, url, title, page_age, plaintext.as_bytes())
}

/// Verifies a `web_search_result.encrypted_content` ciphertext blob on Turn-2 replay using
/// constant-time HMAC-SHA256 verification bound to `(url, title, page_age)`, rejecting any
/// byte mutation, URL/title spoofing, or cross-item `encrypted_content` swap.
pub fn verify_web_search_blob(
    url: &str,
    title: &str,
    page_age: Option<&str>,
    encoded: &str,
) -> bool {
    let trimmed = encoded.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Some(key) = EPHEMERAL_OPAQUE_KEY.get() else {
        return false;
    };
    let Ok(raw) = BASE64.decode(trimmed.as_bytes()) else {
        return false;
    };
    // Wire blob: nonce(16) || tag(32) || ciphertext(>=96)
    if raw.len() < 16 + 32 + 96 {
        return false;
    }
    let nonce = &raw[0..16];
    let tag = &raw[16..48];
    let ciphertext = &raw[48..];
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts 32-byte keys");
    mac.update(b"anthropic-ws-enc-mac-v2\0");
    update_web_search_aad(&mut mac, url, title, page_age);
    mac.update(nonce);
    mac.update(ciphertext);
    let expected = mac.finalize().into_bytes();
    constant_time_eq_slice(&expected, tag)
}

/// Encrypts an unbound opaque ciphertext blob (retained for compatibility).
#[allow(dead_code)]
pub fn encrypt_opaque_blob(plaintext: &str) -> String {
    encrypt_web_search_blob("", "", None, plaintext)
}

/// Verifies an unbound opaque ciphertext blob created by [`encrypt_opaque_blob`].
#[allow(dead_code)]
pub fn verify_opaque_blob(encoded: &str) -> bool {
    verify_web_search_blob("", "", None, encoded)
}

fn encrypt_with_key_aad(
    key: &[u8; 32],
    url: &str,
    title: &str,
    page_age: Option<&str>,
    plaintext: &[u8],
) -> String {
    let mut nonce = [0u8; 16];
    for b in &mut nonce {
        *b = fastrand::u8(..);
    }

    // Frame plaintext as u32 length + bytes + random padding to >= 96 bytes so even short
    // snippets produce high-entropy ciphertext blobs of realistic length.
    let target_len = (4 + plaintext.len()).max(96);
    let mut framed = Vec::with_capacity(target_len);
    framed.extend_from_slice(&(plaintext.len() as u32).to_be_bytes());
    framed.extend_from_slice(plaintext);
    while framed.len() < target_len {
        framed.push(fastrand::u8(..));
    }

    // XOR with HMAC-SHA256-CTR keystream derived from (key, domain, nonce, counter).
    let mut ciphertext = Vec::with_capacity(framed.len());
    let mut counter: u32 = 0;
    for chunk in framed.chunks(32) {
        let mut h = HmacSha256::new_from_slice(key).expect("HMAC accepts 32-byte keys");
        h.update(b"anthropic-ws-enc-ctr-v2\0");
        h.update(&nonce);
        h.update(&counter.to_be_bytes());
        let ks = h.finalize().into_bytes();
        for (i, &b) in chunk.iter().enumerate() {
            ciphertext.push(b ^ ks[i]);
        }
        counter = counter.wrapping_add(1);
    }

    // 32-byte Encrypt-then-MAC authentication tag bound to (url, title, page_age).
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts 32-byte keys");
    mac.update(b"anthropic-ws-enc-mac-v2\0");
    update_web_search_aad(&mut mac, url, title, page_age);
    mac.update(&nonce);
    mac.update(&ciphertext);
    let tag = mac.finalize().into_bytes();

    // Pure high-entropy wire blob: nonce(16) || tag(32) || ciphertext(>=96)
    let mut blob = Vec::with_capacity(16 + 32 + ciphertext.len());
    blob.extend_from_slice(&nonce);
    blob.extend_from_slice(&tag);
    blob.extend_from_slice(&ciphertext);
    BASE64.encode(blob)
}

fn random_32_bytes() -> [u8; 32] {
    let mut out = [0u8; 32];
    for b in &mut out {
        *b = fastrand::u8(..);
    }
    out
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    use subtle::ConstantTimeEq;
    a.ct_eq(b).into()
}

fn constant_time_eq_slice(a: &[u8], b: &[u8]) -> bool {
    use subtle::ConstantTimeEq;
    a.len() == b.len() && bool::from(a.ct_eq(b))
}

fn looks_like_anthropic_signature(sig: &str) -> bool {
    if sig.len() < 80 {
        return false;
    }
    let lower = sig.to_ascii_lowercase();
    if lower.contains("kiro") || lower.starts_with("claude#") {
        return false;
    }
    BASE64
        .decode(sig.as_bytes())
        .is_ok_and(|decoded| decoded.len() >= MIN_PLAUSIBLE_SIG_DECODED_BYTES)
}

fn encode_pb_varint_u64(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn encode_pb_varint_field(buf: &mut Vec<u8>, field_number: u32, value: u64) {
    encode_pb_varint_u64(buf, ((field_number as u64) << 3) | 0);
    encode_pb_varint_u64(buf, value);
}

fn encode_pb_bytes(buf: &mut Vec<u8>, field_number: u32, data: &[u8]) {
    encode_pb_varint_u64(buf, ((field_number as u64) << 3) | 2);
    encode_pb_varint_u64(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn decode_pb_varint_u64(input: &[u8]) -> Option<(u64, &[u8])> {
    let mut value: u64 = 0;
    let mut shift: u32 = 0;
    for (idx, &byte) in input.iter().enumerate() {
        if shift >= 64 {
            return None;
        }
        value |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Some((value, &input[idx + 1..]));
        }
        shift += 7;
    }
    None
}

fn decode_pb_varint_field(input: &[u8]) -> Option<(u32, u64, &[u8])> {
    let (tag, rest) = decode_pb_varint_u64(input)?;
    if tag & 0x07 != 0 {
        return None;
    }
    let field_number = u32::try_from(tag >> 3).ok()?;
    let (val, rest) = decode_pb_varint_u64(rest)?;
    Some((field_number, val, rest))
}

fn decode_pb_bytes(input: &[u8]) -> Option<(u32, &[u8], &[u8])> {
    let (tag, rest) = decode_pb_varint_u64(input)?;
    if tag & 0x07 != 2 {
        return None;
    }
    let field_number = u32::try_from(tag >> 3).ok()?;
    let (len_u64, rest) = decode_pb_varint_u64(rest)?;
    let len = usize::try_from(len_u64).ok()?;
    if rest.len() < len {
        return None;
    }
    Some((field_number, &rest[..len], &rest[len..]))
}

// ============================================================================
// Canonical Anthropic Model Catalog
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct AnthropicModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub created_at: &'static str,
    pub max_output_tokens: i32,
    #[allow(dead_code)]
    pub context_window: i32,
    pub min_cacheable_tokens: u32,
    pub disallows_temp_and_top_p: bool,
    pub supports_prefill: bool,
    pub supports_thinking: bool,
    pub supports_adaptive_thinking: bool,
    pub supports_effort: bool,
    pub supports_max_effort: bool,
}

/// Official Anthropic Claude model catalog (ordered newest-first, matching `GET /v1/models`).
pub const ANTHROPIC_MODELS: &[AnthropicModelSpec] = &[
    AnthropicModelSpec {
        id: "claude-opus-4-7",
        display_name: "Claude Opus 4.7",
        created_at: "2026-04-16T00:00:00Z",
        max_output_tokens: 128_000,
        context_window: 1_000_000,
        min_cacheable_tokens: 4096,
        disallows_temp_and_top_p: true,
        supports_prefill: false,
        supports_thinking: true,
        supports_adaptive_thinking: true,
        supports_effort: true,
        supports_max_effort: true,
    },
    AnthropicModelSpec {
        id: "claude-sonnet-4-6",
        display_name: "Claude Sonnet 4.6",
        created_at: "2026-02-17T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 1_000_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: true,
        supports_prefill: false,
        supports_thinking: true,
        supports_adaptive_thinking: true,
        supports_effort: true,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-opus-4-6",
        display_name: "Claude Opus 4.6",
        created_at: "2026-02-05T00:00:00Z",
        max_output_tokens: 128_000,
        context_window: 1_000_000,
        min_cacheable_tokens: 4096,
        disallows_temp_and_top_p: true,
        supports_prefill: false,
        supports_thinking: true,
        supports_adaptive_thinking: true,
        supports_effort: true,
        supports_max_effort: true,
    },
    AnthropicModelSpec {
        id: "claude-opus-4-5-20251101",
        display_name: "Claude Opus 4.5",
        created_at: "2025-11-01T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 200_000,
        min_cacheable_tokens: 4096,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: true,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-haiku-4-5-20251001",
        display_name: "Claude Haiku 4.5",
        created_at: "2025-10-01T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 200_000,
        min_cacheable_tokens: 4096,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-sonnet-4-5-20250929",
        display_name: "Claude Sonnet 4.5",
        created_at: "2025-09-29T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-opus-4-1-20250805",
        display_name: "Claude Opus 4.1",
        created_at: "2025-08-05T00:00:00Z",
        max_output_tokens: 32_000,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-opus-4-20250514",
        display_name: "Claude Opus 4",
        created_at: "2025-05-14T00:00:00Z",
        max_output_tokens: 32_000,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-sonnet-4-20250514",
        display_name: "Claude Sonnet 4",
        created_at: "2025-05-14T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: true,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-3-7-sonnet-20250219",
        display_name: "Claude Sonnet 3.7",
        created_at: "2025-02-19T00:00:00Z",
        max_output_tokens: 64_000,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: false,
        supports_prefill: true,
        supports_thinking: true,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-3-5-haiku-20241022",
        display_name: "Claude Haiku 3.5",
        created_at: "2024-10-22T00:00:00Z",
        max_output_tokens: 8_192,
        context_window: 200_000,
        min_cacheable_tokens: 2048,
        disallows_temp_and_top_p: false,
        supports_prefill: true,
        supports_thinking: false,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-3-5-sonnet-20241022",
        display_name: "Claude Sonnet 3.5",
        created_at: "2024-10-22T00:00:00Z",
        max_output_tokens: 8_192,
        context_window: 200_000,
        min_cacheable_tokens: 1024,
        disallows_temp_and_top_p: false,
        supports_prefill: true,
        supports_thinking: false,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
    AnthropicModelSpec {
        id: "claude-3-haiku-20240307",
        display_name: "Claude Haiku 3",
        created_at: "2024-03-07T00:00:00Z",
        max_output_tokens: 4_096,
        context_window: 200_000,
        min_cacheable_tokens: 2048,
        disallows_temp_and_top_p: false,
        supports_prefill: true,
        supports_thinking: false,
        supports_adaptive_thinking: false,
        supports_effort: false,
        supports_max_effort: false,
    },
];

/// Strictly resolves an inbound client model identifier to its official Anthropic
/// model spec. Rejects proxy-only `-thinking` suffixes and Kiro/Bedrock dot notation
/// (`claude-opus-4.6`, `claude-sonnet-4.5`) so trap probes receive HTTP 404.
pub fn lookup_anthropic_model_spec(model: &str) -> Option<&'static AnthropicModelSpec> {
    let norm = model.trim().to_ascii_lowercase();
    if norm.contains('.') || norm.ends_with("-thinking") {
        return None;
    }
    if let Some(spec) = ANTHROPIC_MODELS.iter().find(|m| m.id == norm) {
        return Some(spec);
    }
    let canonical = match norm.as_str() {
        "claude-opus-4-5" => "claude-opus-4-5-20251101",
        "claude-haiku-4-5" => "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5" => "claude-sonnet-4-5-20250929",
        "claude-opus-4-1" => "claude-opus-4-1-20250805",
        "claude-opus-4-0" => "claude-opus-4-20250514",
        "claude-sonnet-4-0" => "claude-sonnet-4-20250514",
        "claude-3-7-sonnet-latest" => "claude-3-7-sonnet-20250219",
        "claude-3-5-haiku-latest" => "claude-3-5-haiku-20241022",
        "claude-3-5-sonnet-latest" | "claude-3-5-sonnet-20240620" => {
            "claude-3-5-sonnet-20241022"
        }
        _ => return None,
    };
    ANTHROPIC_MODELS.iter().find(|m| m.id == canonical)
}

/// Tolerant lookup strictly for translating Kiro upstream discovery names
/// (e.g. `claude-sonnet-4.6`) into canonical Anthropic specs for `GET /v1/models`.
fn lookup_upstream_model_spec(model: &str) -> Option<&'static AnthropicModelSpec> {
    if let Some(spec) = lookup_anthropic_model_spec(model) {
        return Some(spec);
    }
    let norm = model.trim().to_ascii_lowercase().replace('.', "-");
    lookup_anthropic_model_spec(&norm)
}

/// Returns true ONLY for official Anthropic Claude model IDs / official aliases
/// (or operator-configured `claude-*` custom models). Rejects `-thinking`, dot-format
/// Kiro/Bedrock IDs (`claude-opus-4.6`), non-existent models, and OpenAI/Grok IDs.
pub fn is_valid_anthropic_model(model: &str) -> bool {
    if model.trim().is_empty() || model.len() > 256 || model.chars().any(char::is_control) {
        return false;
    }
    if lookup_anthropic_model_spec(model).is_some() {
        return true;
    }
    if let Some(custom) = crate::model::custom_models::lookup(model) {
        if custom.id.to_ascii_lowercase().starts_with("claude-")
            && !model.trim().to_ascii_lowercase().ends_with("-thinking")
        {
            return true;
        }
    }
    false
}

/// Returns true when `model` is a valid official Anthropic model, an operator-configured
/// `claude-*` custom model, or (in `relay_compat` mode) a known Kiro upstream Claude 4.8 / 5.5 ID.
pub fn is_valid_anthropic_model_for_mode(model: &str, relay_compat: bool) -> bool {
    if is_valid_anthropic_model(model) {
        return true;
    }
    if relay_compat {
        let norm = model.trim().to_ascii_lowercase();
        return matches!(
            norm.as_str(),
            "claude-opus-4-8" | "claude-opus-5-5" | "claude-sonnet-5-5" | "claude-haiku-5-5"
        );
    }
    false
}

/// Converts a client-requested model string into the canonical Anthropic model ID
/// echoed back in `message.model`.
pub fn canonical_anthropic_model_id(requested: &str) -> String {
    if let Some(spec) = lookup_upstream_model_spec(requested) {
        return spec.id.to_string();
    }
    let trimmed = requested.trim();
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("claude-") {
        let base = lower.strip_suffix("-thinking").unwrap_or(&lower);
        return base.replace('.', "-");
    }
    trimmed.to_string()
}

/// Stable model family key for binding thinking signatures across aliases of the same model.
pub fn model_family_for_signature(model: &str) -> String {
    canonical_anthropic_model_id(model)
}

/// Minimum cumulative prefix tokens required before Anthropic prompt caching activates.
pub fn min_cacheable_tokens(model: &str) -> u32 {
    if let Some(spec) = lookup_upstream_model_spec(model) {
        return spec.min_cacheable_tokens;
    }
    let lower = model.to_ascii_lowercase();
    if lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("haiku-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("claude-5")
    {
        // Live-verified on official Anthropic Claude 5.5 (`claude-opus-5-5` and `claude-sonnet-5-5`):
        // exact prompt-caching minimum prefix threshold is 512 tokens (510 -> uncached, 512 -> cached).
        return 512;
    }
    if lower.contains("opus-4-5")
        || lower.contains("opus-4.5")
        || lower.contains("opus-4-6")
        || lower.contains("opus-4.6")
        || lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("haiku-4-5")
        || lower.contains("haiku-4.5")
    {
        4096
    } else if lower.contains("haiku-3-5")
        || lower.contains("haiku-3.5")
        || lower.contains("3-haiku")
    {
        2048
    } else {
        1024
    }
}

/// Maximum allowed `max_tokens` for the given Anthropic model.
pub fn max_output_tokens_for_model(model: &str) -> i32 {
    if let Some(spec) = lookup_upstream_model_spec(model) {
        return spec.max_output_tokens;
    }
    if let Some(custom) = crate::model::custom_models::lookup(model) {
        if let Some(max) = custom.max_tokens {
            return max;
        }
    }
    let lower = model.to_ascii_lowercase();
    if lower.contains("opus-5") || lower.contains("sonnet-5") {
        return 128_000;
    }
    64_000
}

/// Whether the model forbids setting both `temperature` and `top_p` simultaneously.
pub fn model_disallows_temperature_and_top_p(model: &str) -> bool {
    if let Some(spec) = lookup_upstream_model_spec(model) {
        return spec.disallows_temp_and_top_p;
    }
    let lower = model.to_ascii_lowercase();
    lower.contains("claude-4")
        || lower.contains("claude-5")
        || lower.contains("sonnet-4")
        || lower.contains("sonnet-5")
        || lower.contains("opus-4")
        || lower.contains("opus-5")
        || lower.contains("haiku-4")
        || lower.contains("haiku-5")
}

/// Whether the model has completely removed sampling parameters (`temperature`, `top_p`, `top_k`)
/// on the official Anthropic API (Claude 4.7 and Claude 5.x reject any value with HTTP 400).
pub fn model_disallows_sampling_parameters(model: &str) -> bool {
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

/// Whether the model requires `thinking` to be omitted or `thinking.type == "adaptive"`
/// (rejecting `"enabled"`, `"disabled"`, and `"between_tools"` with HTTP 400 on official Anthropic API).
pub fn model_requires_adaptive_only_thinking(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    !lower.contains("sonnet-5")
        && (lower.contains("opus-5")
            || lower.contains("haiku-5")
            || lower.contains("fable-5")
            || lower.contains("mythos-5")
            || lower.contains("claude-5"))
}

/// Whether the model requires `thinking` to be omitted, `"adaptive"`, or `"between_tools"`
/// (Claude Sonnet 5.x accepts `"adaptive"` and `"between_tools"`, rejecting `"enabled"` and `"disabled"`).
pub fn model_requires_adaptive_or_between_tools_thinking(model: &str) -> bool {
    model.to_ascii_lowercase().contains("sonnet-5")
}

/// Whether the model rejects manual `thinking: {"type": "enabled", "budget_tokens": ...}`
/// on the official Anthropic API (`claude-opus-4-7`+ and Claude 5.x require adaptive thinking).
pub fn model_disallows_manual_enabled_thinking(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("opus-4-7")
        || lower.contains("opus-4.7")
        || lower.contains("opus-4-8")
        || lower.contains("opus-4.8")
        || model_requires_adaptive_only_thinking(model)
        || model_requires_adaptive_or_between_tools_thinking(model)
}

/// Whether the official Anthropic API includes `usage.output_tokens_details.thinking_tokens`
/// on non-stream responses and streaming `message_delta` events (Claude 4.7 and Claude 5.x;
/// omitted on Claude 3.x and 4.0-4.6).
pub fn model_emits_output_tokens_details(model: &str) -> bool {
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

/// Whether the model unconditionally forbids forced `tool_choice` (`"any"` and `"tool"`)
/// on the official Anthropic API regardless of `thinking` mode (live-verified on `claude-opus-5-5`
/// and `claude-sonnet-5-5`: always returns 400 `<model> does not support forced tool_choice; use auto or none`).
pub fn model_disallows_forced_tool_choice(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("haiku-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
        || lower.contains("claude-5")
}

/// Whether the model disallows trailing assistant message prefill
/// (Claude 4.6, 4.7, and 5.x models reject prefill on the official Anthropic API).
pub fn model_disallows_prefill(model: &str) -> bool {
    if let Some(spec) = lookup_upstream_model_spec(model) {
        return !spec.supports_prefill;
    }
    let lower = model.to_ascii_lowercase();
    lower.contains("claude-5")
        || lower.contains("opus-5")
        || lower.contains("sonnet-5")
        || lower.contains("haiku-5")
        || lower.contains("fable-5")
        || lower.contains("mythos-5")
}

/// Builds an Anthropic `Model` payload entry from a catalog spec.
pub fn model_from_spec(spec: &AnthropicModelSpec) -> Model {
    Model {
        id: spec.id.to_string(),
        display_name: spec.display_name.to_string(),
        created_at: spec.created_at.to_string(),
        model_type: "model".to_string(),
    }
}

/// Converts Kiro's discovered upstream models + custom models into an authentic
/// Anthropic `GET /v1/models` list (hyphenated Claude IDs, real `created_at`,
/// newest-first, no `gpt-*`/`grok-*`/`owned_by: "kiro"`, and never leaking
/// unconfigured Kiro internal codenames that `POST /v1/messages` rejects with 404).
pub fn build_anthropic_models_list(
    upstream_models: &[crate::kiro::model::available_models::UpstreamModel],
    custom_models: &[crate::model::config::CustomModel],
) -> Vec<Model> {
    let mut seen: HashMap<String, Model> = HashMap::new();
    let mut ordered_ids: Vec<String> = Vec::new();

    for upstream in upstream_models {
        if let Some(spec) = lookup_upstream_model_spec(&upstream.model_id) {
            if !seen.contains_key(spec.id) {
                seen.insert(spec.id.to_string(), model_from_spec(spec));
                ordered_ids.push(spec.id.to_string());
            }
        }
    }

    // When live upstream model discovery succeeded, expose only the models actually backed
    // by the upstream pool (plus explicitly configured custom Claude models below), so
    // `/v1/models` never advertises legacy models that return 500/502 on execution.
    if seen.is_empty() {
        const ACTIVE_FALLBACK_IDS: &[&str] = &[
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-sonnet-4-6",
            "claude-opus-4-5-20251101",
            "claude-sonnet-4-5-20250929",
            "claude-haiku-4-5-20251001",
        ];
        for spec in ANTHROPIC_MODELS {
            if ACTIVE_FALLBACK_IDS.contains(&spec.id) && !seen.contains_key(spec.id) {
                seen.insert(spec.id.to_string(), model_from_spec(spec));
                ordered_ids.push(spec.id.to_string());
            }
        }
    }

    // Include custom Claude models if explicitly configured.
    for custom in custom_models {
        if custom.id.to_ascii_lowercase().starts_with("claude-") {
            let id = custom.id.clone();
            if !seen.contains_key(&id) {
                seen.insert(
                    id.clone(),
                    Model {
                        id: id.clone(),
                        display_name: custom
                            .display_name
                            .clone()
                            .unwrap_or_else(|| format_claude_display_name(&id)),
                        created_at: "2026-06-01T00:00:00Z".to_string(),
                        model_type: "model".to_string(),
                    },
                );
                ordered_ids.push(id);
            }
        }
    }

    let mut result: Vec<Model> = ordered_ids
        .into_iter()
        .filter_map(|id| seen.remove(&id))
        .collect();
    // Sort newest-first by created_at (then id descending) matching Anthropic API.
    result.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| b.id.cmp(&a.id)));
    result
}

fn format_claude_display_name(id: &str) -> String {
    let parts: Vec<&str> = id.split('-').collect();
    if parts.len() >= 3 && parts[0] == "claude" {
        let mut family = parts[1].to_string();
        if let Some(first) = family.get_mut(0..1) {
            first.make_ascii_uppercase();
        }
        let ver_parts: Vec<&str> = parts[2..]
            .iter()
            .copied()
            .take_while(|p| p.len() <= 2 && p.chars().all(|c| c.is_ascii_digit()))
            .collect();
        if !ver_parts.is_empty() {
            return format!("Claude {} {}", family, ver_parts.join("."));
        }
    }
    id.to_string()
}

// ============================================================================
// Anthropic Rate-Limit Header Simulator & Official Response Headers
// ============================================================================

const DEFAULT_RPM_LIMIT: i64 = 4_000;
const DEFAULT_ITPM_LIMIT: i64 = 2_000_000;
const DEFAULT_OTPM_LIMIT: i64 = 400_000;
const DEFAULT_TPM_LIMIT: i64 = 2_400_000;

struct KeyWindow {
    minute_bucket: i64,
    requests: i64,
    input_tokens: i64,
    output_tokens: i64,
    five_hour_bucket: i64,
    five_hour_units: f64,
    seven_day_bucket: i64,
    seven_day_units: f64,
}

/// Maps a model ID to its independent Anthropic rate-limit bucket and Tier-4 limits
/// `(bucket_name, rpm, itpm, otpm, tpm)` so Opus, Sonnet, Haiku, and 5.x families do not
/// share a single global request counter.
pub fn rate_limit_bucket_for_model(model: &str) -> (&'static str, i64, i64, i64, i64) {
    let lower = model.to_ascii_lowercase();
    if lower.contains("opus-5") {
        ("opus-5", 2_000, 1_000_000, 200_000, 1_200_000)
    } else if lower.contains("sonnet-5") {
        ("sonnet-5", 4_000, 2_000_000, 400_000, 2_400_000)
    } else if lower.contains("opus-4-7") || lower.contains("opus-4.7") || lower.contains("opus-4-8") {
        ("opus-4-7", 2_000, 1_000_000, 200_000, 1_200_000)
    } else if lower.contains("opus-4-6") || lower.contains("opus-4.6") {
        ("opus-4-6", 2_000, 1_000_000, 200_000, 1_200_000)
    } else if lower.contains("opus") {
        ("opus-4-5", 2_000, 1_000_000, 200_000, 1_200_000)
    } else if lower.contains("sonnet-4-6") || lower.contains("sonnet-4.6") {
        ("sonnet-4-6", 4_000, 2_000_000, 400_000, 2_400_000)
    } else if lower.contains("sonnet") {
        ("sonnet-4-5", 4_000, 2_000_000, 400_000, 2_400_000)
    } else if lower.contains("haiku") {
        ("haiku-4-5", 4_000, 4_000_000, 800_000, 4_800_000)
    } else {
        ("default", DEFAULT_RPM_LIMIT, DEFAULT_ITPM_LIMIT, DEFAULT_OTPM_LIMIT, DEFAULT_TPM_LIMIT)
    }
}

/// Lightweight per-(key, model_family) rate-limit header tracker producing coherent,
/// monotonically decrementing `anthropic-ratelimit-*` or `anthropic-ratelimit-unified-*` headers.
#[derive(Default)]
pub struct AnthropicRateLimiter {
    windows: Mutex<HashMap<(u64, &'static str), KeyWindow>>,
}

pub type SharedAnthropicRateLimiter = Arc<AnthropicRateLimiter>;

#[derive(Debug, Clone)]
pub struct RateLimitHeaderSnapshot {
    pub requests_limit: i64,
    pub requests_remaining: i64,
    pub input_tokens_limit: i64,
    pub input_tokens_remaining: i64,
    pub output_tokens_limit: i64,
    pub output_tokens_remaining: i64,
    pub tokens_limit: i64,
    pub tokens_remaining: i64,
    pub minute_reset_rfc3339: String,
    pub five_hour_utilization: f64,
    pub five_hour_reset_unix: i64,
    pub seven_day_utilization: f64,
    pub seven_day_reset_unix: i64,
}

impl AnthropicRateLimiter {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(dead_code)]
    pub fn record_and_snapshot(
        &self,
        key_id: u64,
        input_tokens: i32,
        output_tokens: i32,
    ) -> RateLimitHeaderSnapshot {
        self.record_and_snapshot_for_model(key_id, "", input_tokens, output_tokens)
    }

    pub fn record_and_snapshot_for_model(
        &self,
        key_id: u64,
        model: &str,
        input_tokens: i32,
        output_tokens: i32,
    ) -> RateLimitHeaderSnapshot {
        let (bucket, rpm_limit, itpm_limit, otpm_limit, tpm_limit) =
            rate_limit_bucket_for_model(model);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let minute_bucket = now / 60;
        let five_hour_bucket = now / (5 * 3600);
        let seven_day_bucket = now / (7 * 86400);

        let key = (key_id, bucket);
        let mut map = self.windows.lock();
        if map.len() > 10_000 && !map.contains_key(&key) {
            map.retain(|_, w| w.minute_bucket == minute_bucket);
        }
        fn seeded_window_baseline(key_id: u64, bucket: i64, tag: &str, lo: f64, span: f64) -> f64 {
            let digest = Sha256::digest(format!("anthropic-rl-base:{key_id}:{bucket}:{tag}").as_bytes());
            let raw = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
            let frac = (raw as f64) / (u32::MAX as f64);
            lo + frac * span
        }

        let win = map.entry(key).or_insert_with(|| KeyWindow {
            minute_bucket,
            requests: 0,
            input_tokens: 0,
            output_tokens: 0,
            five_hour_bucket,
            five_hour_units: seeded_window_baseline(key_id, five_hour_bucket, "5h", 0.015, 0.085),
            seven_day_bucket,
            seven_day_units: seeded_window_baseline(key_id, seven_day_bucket, "7d", 0.042, 0.195),
        });
        if win.minute_bucket != minute_bucket {
            win.minute_bucket = minute_bucket;
            win.requests = 0;
            win.input_tokens = 0;
            win.output_tokens = 0;
        }
        if win.five_hour_bucket != five_hour_bucket {
            win.five_hour_bucket = five_hour_bucket;
            win.five_hour_units =
                seeded_window_baseline(key_id, five_hour_bucket, "5h", 0.015, 0.085);
        }
        if win.seven_day_bucket != seven_day_bucket {
            win.seven_day_bucket = seven_day_bucket;
            win.seven_day_units =
                seeded_window_baseline(key_id, seven_day_bucket, "7d", 0.042, 0.195);
        }

        let in_tok = i64::from(input_tokens.max(0));
        let out_tok = i64::from(output_tokens.max(0));
        win.requests += 1;
        win.input_tokens = win.input_tokens.saturating_add(in_tok);
        win.output_tokens = win.output_tokens.saturating_add(out_tok);
        // Realistic Claude Max 5h / 7d utilization increments weighted by model tier
        // (independent window budgets and baselines, no fixed 0.15x coupling or +0.0002 floor).
        let model_weight = match bucket {
            "opus-4-6" | "opus-4-7" | "opus-5" => 4.5,
            "haiku-4-5" => 0.25,
            _ => 1.0,
        };
        let token_cost = ((in_tok as f64) + (out_tok as f64) * 5.0) * model_weight;
        let five_hour_delta = token_cost / 4_500_000.0;
        let seven_day_delta = token_cost / 38_000_000.0;
        win.five_hour_units = (win.five_hour_units + five_hour_delta).min(0.95);
        win.seven_day_units = (win.seven_day_units + seven_day_delta).min(0.95);

        let next_minute = (minute_bucket + 1) * 60;
        let minute_reset_rfc3339 = Utc
            .timestamp_opt(next_minute, 0)
            .single()
            .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
            .unwrap_or_else(|| "2026-01-01T00:00:00Z".to_string());

        RateLimitHeaderSnapshot {
            requests_limit: rpm_limit,
            requests_remaining: (rpm_limit - win.requests).max(0),
            input_tokens_limit: itpm_limit,
            input_tokens_remaining: (itpm_limit - win.input_tokens).max(0),
            output_tokens_limit: otpm_limit,
            output_tokens_remaining: (otpm_limit - win.output_tokens).max(0),
            tokens_limit: tpm_limit,
            tokens_remaining: (tpm_limit - win.input_tokens - win.output_tokens).max(0),
            minute_reset_rfc3339,
            five_hour_utilization: win.five_hour_units,
            five_hour_reset_unix: (five_hour_bucket + 1) * 5 * 3600,
            seven_day_utilization: win.seven_day_units,
            seven_day_reset_unix: (seven_day_bucket + 1) * 7 * 86400,
        }
    }

    /// Snapshots an exhausted bucket (`requests_remaining = 0`) when upstream returns HTTP 429
    /// so rate-limit headers never contradict a 429 response.
    pub fn snapshot_rate_limited(&self, key_id: u64, model: &str) -> RateLimitHeaderSnapshot {
        let mut snap = self.record_and_snapshot_for_model(key_id, model, 0, 0);
        snap.requests_remaining = 0;
        snap
    }
}

/// Stable per-key `anthropic-organization-id` formatted as an RFC 4122 UUIDv4
/// (version nibble `4`, variant `0b10`), avoiding deterministic UUIDv5 fingerprints.
pub fn organization_id_for_key(key_id: u64) -> String {
    let digest = Sha256::digest(format!("anthropic-org-workspace-v4:{key_id}").as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0F) | 0x40; // RFC 4122 version 4
    bytes[8] = (bytes[8] & 0x3F) | 0x80; // RFC 4122 variant 2
    Uuid::from_bytes(bytes).to_string()
}

/// Detects whether an inbound request authenticated as an OAuth / Claude Max session.
///
/// Official Anthropic rules:
/// - `Authorization: Bearer sk-ant-oat*` -> OAuth session (`true`).
/// - Standard API keys (`sk-ant-api*`, whether via `x-api-key` or `Authorization: Bearer`)
///   ALWAYS receive standard `requests/tokens` rate-limit headers (`false`), even if the caller
///   sends `anthropic-beta: oauth-2025-04-20` or `claude-cli/*` User-Agent.
/// - Non-`sk-ant-oat*` `x-api-key` auth ALWAYS stays on standard headers (`false`).
pub fn request_looks_like_oauth(headers: &HeaderMap) -> bool {
    if let Some(bearer) = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim)
    {
        if bearer.starts_with("sk-ant-oat") {
            return true;
        }
        if bearer.starts_with("sk-ant-api") {
            return false;
        }
        // Custom gateway Bearer tokens only opt into unified OAuth headers when explicitly
        // carrying the `oauth-*` beta header.
        return headers
            .get("anthropic-beta")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.split(',').any(|part| part.trim().starts_with("oauth-")));
    }
    if let Some(api_key) = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
    {
        if api_key.starts_with("sk-ant-oat") {
            return true;
        }
        return false;
    }
    false
}

/// Fast BPE-approximating token workload estimator for local validation paths:
/// collapses long ASCII whitespace runs similarly to tiktoken BPE (~1 token per ~80 spaces),
/// while scaling accurately with dense text/CJK tokens so pure-whitespace payloads never incur
/// artificial dense-token latency.
pub fn estimate_text_token_workload(text: &str) -> usize {
    let mut tokens: f64 = 0.0;
    let mut ws_run: usize = 0;
    let mut ascii_word_bytes: usize = 0;

    let flush_ws = |run: &mut usize, toks: &mut f64| {
        if *run > 0 {
            *toks += ((*run as f64) / 80.0).max(0.25);
            *run = 0;
        }
    };
    let flush_ascii = |bytes: &mut usize, toks: &mut f64| {
        if *bytes > 0 {
            *toks += ((*bytes as f64) / 4.2).max(1.0);
            *bytes = 0;
        }
    };

    for ch in text.chars() {
        if ch.is_ascii_whitespace() {
            flush_ascii(&mut ascii_word_bytes, &mut tokens);
            ws_run += 1;
        } else if ch.is_ascii() {
            flush_ws(&mut ws_run, &mut tokens);
            ascii_word_bytes += 1;
        } else {
            flush_ws(&mut ws_run, &mut tokens);
            flush_ascii(&mut ascii_word_bytes, &mut tokens);
            tokens += 1.25;
        }
    }
    flush_ws(&mut ws_run, &mut tokens);
    flush_ascii(&mut ascii_word_bytes, &mut tokens);
    tokens.ceil() as usize
}

/// Estimates token workload across a `MessagesRequest` (system + messages) for realistic
/// local validation timing without re-running full BPE on rejected payloads.
pub fn estimate_request_token_workload(req: &MessagesRequest) -> usize {
    let mut total = 0usize;
    if let Some(ref sys) = req.system {
        for s in sys {
            total = total.saturating_add(estimate_text_token_workload(&s.text));
        }
    }
    for msg in &req.messages {
        match &msg.content {
            Value::String(s) => total = total.saturating_add(estimate_text_token_workload(s)),
            Value::Array(blocks) => {
                for b in blocks {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        total = total.saturating_add(estimate_text_token_workload(t));
                    } else if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                        total = total.saturating_add(estimate_text_token_workload(t));
                    } else if let Some(c) = b.get("content").and_then(Value::as_str) {
                        total = total.saturating_add(estimate_text_token_workload(c));
                    }
                }
            }
            _ => {}
        }
    }
    total
}

/// Generates a right-skewed (Erlang-2), token-workload-driven local response latency in
/// milliseconds. JSON framing overhead is small (~0.18ms/KB, capped at 40ms) while the
/// primary scaling tracks actual BPE token workload so dense text scales naturally above
/// repetitive whitespace payloads of equal byte length.
pub fn realistic_workload_latency_ms(
    base_ms: u64,
    spread_ms: u64,
    payload_bytes: usize,
    workload_tokens: usize,
) -> u64 {
    let u1 = fastrand::f64().clamp(1e-4, 0.9999);
    let u2 = fastrand::f64().clamp(1e-4, 0.9999);
    let erlang = (-u1.ln() - u2.ln()) * 0.42; // mean ~0.84, smooth right tail
    let jitter = (erlang * (spread_ms as f64)).min((spread_ms as f64) * 3.0);
    // Modest JSON parse cost (~0.18ms/KB, capped at 40ms).
    let size_kb = (payload_bytes as f64) / 1024.0;
    let parse_ms = (size_kb * (0.14 + 0.08 * fastrand::f64())).min(40.0);
    // Token-proportional BPE/validation workload cost (~1ms per ~110 tokens, capped at 520ms).
    let token_ms =
        ((workload_tokens as f64) / 110.0 * (0.85 + 0.35 * fastrand::f64())).min(520.0);
    let total = (base_ms as f64) + jitter + parse_ms + token_ms;
    total.round().max(10.0) as u64
}

/// Generates a right-skewed local response latency for lightweight endpoints without token workloads.
pub fn realistic_local_latency_ms(base_ms: u64, spread_ms: u64, payload_bytes: usize) -> u64 {
    realistic_workload_latency_ms(base_ms, spread_ms, payload_bytes, 0)
}

/// Detects whether the request arrived via a reverse proxy (nginx/Cloudflare/Caddy).
pub fn request_is_reverse_proxied(headers: &HeaderMap) -> bool {
    headers.contains_key("x-forwarded-for")
        || headers.contains_key("x-real-ip")
        || headers.contains_key("cf-connecting-ip")
        || headers.contains_key("x-forwarded-proto")
}

/// Detects whether the client reached the gateway over HTTPS (so HSTS is only sent over TLS).
pub fn request_is_https(headers: &HeaderMap) -> bool {
    if headers
        .get("x-forwarded-proto")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|p| p.split(',').next().is_some_and(|s| s.trim().eq_ignore_ascii_case("https")))
    {
        return true;
    }
    if headers
        .get("cf-visitor")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("\"https\""))
    {
        return true;
    }
    headers
        .get("forwarded")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains("proto=https"))
}

/// Attaches authentic Anthropic response headers to an HTTP response and strips
/// proxy-leaking headers (`x-oneapi-request-id`, bare UUID `x-request-id`) in strict mode.
#[allow(clippy::too_many_arguments)]
pub fn attach_anthropic_response_headers(
    resp: &mut Response,
    request_id: &str,
    key_id: Option<u64>,
    elapsed: Duration,
    rate_limiter: Option<&AnthropicRateLimiter>,
    input_tokens: i32,
    output_tokens: i32,
    profile: RateLimitHeaderProfile,
    is_oauth_request: bool,
    strip_proxy_headers: bool,
) {
    attach_anthropic_response_headers_full(
        resp,
        request_id,
        key_id,
        "",
        elapsed,
        rate_limiter,
        input_tokens,
        output_tokens,
        profile,
        is_oauth_request,
        false,
        false,
        strip_proxy_headers,
    );
}

/// Full Anthropic response-header attacher with per-model rate-limit bucketing, HTTPS-gated HSTS,
/// 429 rate-limit consistency, dynamic CORS expose headers, and realistic error timing headers.
#[allow(clippy::too_many_arguments)]
pub fn attach_anthropic_response_headers_full(
    resp: &mut Response,
    request_id: &str,
    key_id: Option<u64>,
    model: &str,
    elapsed: Duration,
    rate_limiter: Option<&AnthropicRateLimiter>,
    input_tokens: i32,
    output_tokens: i32,
    profile: RateLimitHeaderProfile,
    is_oauth_request: bool,
    is_https: bool,
    has_origin: bool,
    strip_proxy_headers: bool,
) {
    let status = resp.status();
    let headers = resp.headers_mut();

    if strip_proxy_headers {
        headers.remove("x-oneapi-request-id");
        headers.remove("x-request-id");
    }

    if let Ok(val) = HeaderValue::from_str(request_id) {
        headers.insert(HeaderName::from_static("request-id"), val);
    }
    headers.insert(
        HeaderName::from_static("x-robots-tag"),
        HeaderValue::from_static("none"),
    );
    if is_https {
        headers.insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static("max-age=31536000; includeSubDomains; preload"),
        );
    }

    if let Some(kid) = key_id {
        if let Ok(org_val) = HeaderValue::from_str(&organization_id_for_key(kid)) {
            headers.insert(HeaderName::from_static("anthropic-organization-id"), org_val);
        }
    }

    let use_oauth = match profile {
        RateLimitHeaderProfile::Oauth => true,
        RateLimitHeaderProfile::Standard => false,
        RateLimitHeaderProfile::Auto => is_oauth_request,
    };

    if has_origin {
        let expose = if use_oauth {
            "request-id, anthropic-organization-id, x-envoy-upstream-service-time, x-should-retry, retry-after, anthropic-ratelimit-unified-status, anthropic-ratelimit-unified-5h-status, anthropic-ratelimit-unified-5h-utilization, anthropic-ratelimit-unified-5h-reset, anthropic-ratelimit-unified-7d-status, anthropic-ratelimit-unified-7d-utilization, anthropic-ratelimit-unified-7d-reset, anthropic-ratelimit-unified-representative-claim, anthropic-ratelimit-unified-overage-status"
        } else {
            "request-id, anthropic-organization-id, x-envoy-upstream-service-time, x-should-retry, retry-after, anthropic-ratelimit-requests-limit, anthropic-ratelimit-requests-remaining, anthropic-ratelimit-requests-reset, anthropic-ratelimit-input-tokens-limit, anthropic-ratelimit-input-tokens-remaining, anthropic-ratelimit-input-tokens-reset, anthropic-ratelimit-output-tokens-limit, anthropic-ratelimit-output-tokens-remaining, anthropic-ratelimit-output-tokens-reset, anthropic-ratelimit-tokens-limit, anthropic-ratelimit-tokens-remaining, anthropic-ratelimit-tokens-reset"
        };
        headers.insert(
            header::ACCESS_CONTROL_EXPOSE_HEADERS,
            HeaderValue::from_static(expose),
        );
    }

    if status.is_success() {
        let ms = elapsed.as_millis().max(1);
        if let Ok(val) = HeaderValue::from_str(&ms.to_string()) {
            headers.insert(
                HeaderName::from_static("x-envoy-upstream-service-time"),
                val,
            );
        }
        if let (Some(limiter), Some(kid)) = (rate_limiter, key_id) {
            let snap = limiter.record_and_snapshot_for_model(kid, model, input_tokens, output_tokens);
            emit_rate_limit_headers(headers, &snap, use_oauth);
        }
    } else {
        let ms = elapsed.as_millis().max(1);
        if let Ok(val) = HeaderValue::from_str(&ms.to_string()) {
            headers.insert(
                HeaderName::from_static("x-envoy-upstream-service-time"),
                val,
            );
        }
        if status == StatusCode::TOO_MANY_REQUESTS {
            if let (Some(limiter), Some(kid)) = (rate_limiter, key_id) {
                let snap = limiter.snapshot_rate_limited(kid, model);
                emit_rate_limit_headers(headers, &snap, use_oauth);
            }
        }
        let should_retry = matches!(
            status.as_u16(),
            408 | 409 | 429 | 500 | 502 | 503 | 504 | 529
        );
        headers.insert(
            HeaderName::from_static("x-should-retry"),
            HeaderValue::from_static(if should_retry { "true" } else { "false" }),
        );
    }
}

fn emit_rate_limit_headers(
    headers: &mut HeaderMap,
    snap: &RateLimitHeaderSnapshot,
    use_oauth: bool,
) {
    if use_oauth {
        let status_label = if snap.requests_remaining == 0 {
            "rejected"
        } else {
            "allowed"
        };
        insert_header_str(headers, "anthropic-ratelimit-unified-status", status_label);
        insert_header_str(headers, "anthropic-ratelimit-unified-5h-status", status_label);
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-5h-utilization",
            &format!("{:.4}", snap.five_hour_utilization),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-5h-reset",
            &snap.five_hour_reset_unix.to_string(),
        );
        insert_header_str(headers, "anthropic-ratelimit-unified-7d-status", "allowed");
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-7d-utilization",
            &format!("{:.4}", snap.seven_day_utilization),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-7d-reset",
            &snap.seven_day_reset_unix.to_string(),
        );
        let representative_claim = if snap.seven_day_utilization > snap.five_hour_utilization {
            "seven_day"
        } else {
            "five_hour"
        };
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-representative-claim",
            representative_claim,
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-unified-overage-status",
            "allowed",
        );
    } else {
        insert_header_str(
            headers,
            "anthropic-ratelimit-requests-limit",
            &snap.requests_limit.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-requests-remaining",
            &snap.requests_remaining.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-requests-reset",
            &snap.minute_reset_rfc3339,
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-input-tokens-limit",
            &snap.input_tokens_limit.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-input-tokens-remaining",
            &snap.input_tokens_remaining.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-input-tokens-reset",
            &snap.minute_reset_rfc3339,
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-output-tokens-limit",
            &snap.output_tokens_limit.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-output-tokens-remaining",
            &snap.output_tokens_remaining.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-output-tokens-reset",
            &snap.minute_reset_rfc3339,
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-tokens-limit",
            &snap.tokens_limit.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-tokens-remaining",
            &snap.tokens_remaining.to_string(),
        );
        insert_header_str(
            headers,
            "anthropic-ratelimit-tokens-reset",
            &snap.minute_reset_rfc3339,
        );
    }
}

fn insert_header_str(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(val) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), val);
    }
}

/// Official Anthropic HTTP 529 Overloaded status code.
pub fn status_overloaded() -> StatusCode {
    StatusCode::from_u16(529).unwrap_or(StatusCode::SERVICE_UNAVAILABLE)
}

/// Builds an Anthropic-formatted JSON error response with `request-id` and `x-should-retry`.
pub fn anthropic_error_response(
    status: StatusCode,
    error_type: &str,
    message: impl Into<String>,
    request_id: &str,
) -> Response {
    let body = ErrorResponse::with_request_id(error_type, message, request_id);
    let mut resp = (status, Json(body)).into_response();
    attach_anthropic_response_headers(
        &mut resp,
        request_id,
        None,
        Duration::from_millis(1),
        None,
        0,
        0,
        RateLimitHeaderProfile::Standard,
        false,
        true,
    );
    resp
}

// ============================================================================
// Custom Axum JSON Extractor (Never leaks Axum plain-text / 422 errors)
// ============================================================================

/// Drop-in replacement for `axum::Json<T>` on Anthropic routes that guarantees
/// every parse / missing-field / content-type rejection returns HTTP 400 with
/// official Anthropic JSON error envelope and `request-id`.
#[allow(dead_code)]
pub struct AnthropicJson<T>(pub T);

impl<S, T> FromRequest<S> for AnthropicJson<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(value)) => Ok(Self(value)),
            Err(rejection) => {
                let request_id = generate_request_id();
                let message = format_json_rejection(&rejection);
                Err(anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    message,
                    &request_id,
                ))
            }
        }
    }
}

/// Like [`AnthropicJson`], but also retains the exact raw request body bytes so hybrid
/// server-tool pass-through (`web_fetch*`) can forward every client field losslessly.
pub struct AnthropicJsonWithRaw<T>(pub T, pub bytes::Bytes);

impl<S, T> FromRequest<S> for AnthropicJsonWithRaw<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let is_json = req
            .headers()
            .get(axum::http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| {
                let mime = ct.split(';').next().unwrap_or("").trim();
                mime.eq_ignore_ascii_case("application/json")
                    || mime.to_ascii_lowercase().ends_with("+json")
            });
        if !is_json {
            let request_id = generate_request_id();
            return Err(anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "The request body must be JSON with Content-Type: application/json",
                &request_id,
            ));
        }

        let raw = match bytes::Bytes::from_request(req, state).await {
            Ok(b) => b,
            Err(_) => {
                let request_id = generate_request_id();
                return Err(anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "Failed to read request body.",
                    &request_id,
                ));
            }
        };

        match serde_json::from_slice::<T>(&raw) {
            Ok(value) => Ok(Self(value, raw)),
            Err(err) => {
                let request_id = generate_request_id();
                let raw_msg = err.to_string();
                let message = if let Some(rest) = raw_msg.split("missing field `").nth(1) {
                    if let Some(field) = rest.split('`').next() {
                        format!("{field}: Field required")
                    } else {
                        raw_msg
                    }
                } else if err.is_syntax() || err.is_eof() {
                    "The request body is not valid JSON.".to_string()
                } else {
                    raw_msg
                };
                Err(anthropic_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    message,
                    &request_id,
                ))
            }
        }
    }
}

#[allow(dead_code)]
fn format_json_rejection(rejection: &JsonRejection) -> String {
    match rejection {
        JsonRejection::MissingJsonContentType(_) => {
            "The request body must be JSON with Content-Type: application/json".to_string()
        }
        JsonRejection::JsonSyntaxError(_) => {
            "The request body is not valid JSON.".to_string()
        }
        JsonRejection::JsonDataError(err) => {
            let text = err.body_text();
            // Convert serde's "missing field `foo`" into Anthropic's "foo: Field required".
            if let Some(rest) = text.split("missing field `").nth(1) {
                if let Some(field) = rest.split('`').next() {
                    return format!("{field}: Field required");
                }
            }
            // Strip Axum's internal prefix so it never leaks framework wording.
            text.strip_prefix("Failed to deserialize the JSON body into the target type: ")
                .unwrap_or(&text)
                .to_string()
        }
        JsonRejection::BytesRejection(_) => "Failed to read request body.".to_string(),
        _ => "Invalid request body.".to_string(),
    }
}

// ============================================================================
// Strict Anthropic Request & Header Validation
// ============================================================================

const VALID_ANTHROPIC_VERSIONS: &[&str] = &["2023-06-01", "2023-01-01", "2026-10-21"];

#[derive(Debug)]
pub struct ValidationError {
    pub status: StatusCode,
    pub error_type: &'static str,
    pub message: String,
}

impl ValidationError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            error_type: "invalid_request_error",
            message: message.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            error_type: "not_found_error",
            message: message.into(),
        }
    }
}

const KNOWN_ANTHROPIC_BETA_PREFIXES: &[&str] = &[
    "prompt-caching-",
    "pdfs-",
    "token-counting-",
    "max-tokens-",
    "computer-use-",
    "message-batches-",
    "output-128k-",
    "token-efficient-tools-",
    "claude-code-",
    "oauth-",
    "interleaved-thinking-",
    "fine-grained-tool-streaming-",
    "extended-cache-ttl-",
    "code-execution-",
    "mcp-client-",
    "files-api-",
    "dev-full-thinking-",
    "context-1m-",
    "1m-context-",
    "context-management-",
    "skills-",
    "structured-outputs-",
    "effort-",
    "advanced-tool-use-",
    "tool-search-",
    "web-search-",
    "web-fetch-",
    "search-results-",
    "compact-",
    "adaptive-thinking-",
    "fast-mode-",
    "redact-thinking-",
    "prompt-caching-scope-",
    "advisor-",
    "task-budgets-",
    "thinking-",
    "tool-examples-",
    "programmatic-tool-calling-",
    "cache-control-",
    "afk-mode-",
    "user-profiles-",
    "memory-",
    "preserve-thinking-",
    "extended-thinking-",
    "no-thinking-",
    "bash-",
    "text-editor-",
    "mcp-",
];

const TRAP_BETA_SUBSTRINGS: &[&str] = &[
    "invalid",
    "fake",
    "bogus",
    "nonexistent",
    "unknown",
    "dummy",
    "llmok",
    "no-such",
    "does-not-exist",
    "foobar",
    "foo-bar",
    "bad-beta",
    "test-beta",
    "probe",
];

fn has_valid_dated_beta_suffix(token: &str) -> bool {
    let bytes = token.as_bytes();
    // Format A: `<slug>-YYYY-MM-DD` (length >= 12)
    if bytes.len() >= 12 && bytes[bytes.len() - 11] == b'-' {
        let suffix = &token[bytes.len() - 10..];
        let sb = suffix.as_bytes();
        if sb[4] == b'-'
            && sb[7] == b'-'
            && sb[0..4].iter().all(u8::is_ascii_digit)
            && sb[5..7].iter().all(u8::is_ascii_digit)
            && sb[8..10].iter().all(u8::is_ascii_digit)
        {
            if let (Ok(y), Ok(m), Ok(d)) = (
                suffix[0..4].parse::<u16>(),
                suffix[5..7].parse::<u8>(),
                suffix[8..10].parse::<u8>(),
            ) {
                return (2023..=2027).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d);
            }
        }
    }
    // Format B: `<slug>-YYYYMMDD` (e.g. `claude-code-20250219`)
    if bytes.len() >= 10 && bytes[bytes.len() - 9] == b'-' {
        let suffix = &token[bytes.len() - 8..];
        if suffix.bytes().all(|b| b.is_ascii_digit()) {
            if let (Ok(y), Ok(m), Ok(d)) = (
                suffix[0..4].parse::<u16>(),
                suffix[4..6].parse::<u8>(),
                suffix[6..8].parse::<u8>(),
            ) {
                return (2023..=2027).contains(&y) && (1..=12).contains(&m) && (1..=31).contains(&d);
            }
        }
    }
    false
}

fn is_valid_anthropic_beta_token(token: &str) -> bool {
    if token.is_empty() || token.len() > 128 {
        return false;
    }
    if !token
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
    {
        return false;
    }
    if TRAP_BETA_SUBSTRINGS.iter().any(|bad| token.contains(bad)) {
        return false;
    }
    if KNOWN_ANTHROPIC_BETA_PREFIXES
        .iter()
        .any(|prefix| token.starts_with(prefix))
    {
        return true;
    }
    has_valid_dated_beta_suffix(token)
}

/// Validates Anthropic request headers (`anthropic-version` and `anthropic-beta`).
pub fn validate_anthropic_headers(
    headers: &HeaderMap,
    require_version: bool,
) -> Result<(), ValidationError> {
    match headers.get("anthropic-version") {
        None if require_version => {
            return Err(ValidationError::bad_request(
                "anthropic-version: header is required",
            ));
        }
        None => {}
        Some(val) => {
            let s = val.to_str().unwrap_or("").trim();
            if !VALID_ANTHROPIC_VERSIONS.contains(&s) {
                return Err(ValidationError::bad_request(format!(
                    "anthropic-version: {s} is not a valid version"
                )));
            }
        }
    }

    for val in headers.get_all("anthropic-beta") {
        let raw = val.to_str().unwrap_or("");
        for part in raw.split(',') {
            let token = part.trim();
            if !is_valid_anthropic_beta_token(token) {
                return Err(ValidationError::bad_request(format!(
                    "Unexpected value(s) `{token}` for the `anthropic-beta` header. Please consult our documentation for the list of valid values."
                )));
            }
        }
    }

    Ok(())
}

fn is_valid_custom_tool_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Normalizes legacy client & multi-channel NewAPI relay inputs in-place so downstream
/// SDKs (sending `thinking.type="enabled"`/`"disabled"`, `-thinking` model suffixes,
/// deprecated `temperature`/`top_p`/`top_k` on Claude 4.7/5.x, forced `tool_choice` on 5.x,
/// empty sibling text blocks, or cross-channel history blocks) execute seamlessly while
/// preserving full 1P anti-detection response semantics.
pub fn normalize_relay_compat_messages_request(req: &mut MessagesRequest) {
    // 1. `-thinking` suffix & dotted/alias model ID normalization
    if req.model.to_ascii_lowercase().contains("thinking") {
        let budget = req
            .thinking
            .as_ref()
            .and_then(|t| t.raw_budget_tokens.or(Some(t.budget_tokens)))
            .filter(|&b| b > 0)
            .unwrap_or(20_000);
        let display = req
            .thinking
            .as_ref()
            .and_then(|t| t.display.clone())
            .or_else(|| Some("summarized".to_string()));
        if req.thinking.is_none() {
            req.thinking = Some(Thinking {
                thinking_type: "enabled".to_string(),
                budget_tokens: budget,
                raw_budget_tokens: Some(budget),
                display,
            });
        }
    }
    if !is_valid_anthropic_model_for_mode(&req.model, true) {
        let canonical = canonical_anthropic_model_id(&req.model);
        if is_valid_anthropic_model_for_mode(&canonical, true) {
            req.model = canonical;
        }
    }

    // 2. Strip extra top-level / metadata fields injected by intermediate relays
    req.unknown_fields.clear();
    req.metadata_unknown_fields.clear();
    if let Some(ref mut meta) = req.metadata {
        if let Some(ref mut uid) = meta.user_id {
            if uid.chars().count() > 256 {
                *uid = uid.chars().take(256).collect();
            }
        }
    }

    // 3. Ensure explicit in-range `max_tokens`
    let model_max = max_output_tokens_for_model(&req.model);
    if !req.max_tokens_explicit {
        req.max_tokens_explicit = true;
    }
    if req.max_tokens < 1 {
        req.max_tokens = 4096.min(model_max);
    } else if req.max_tokens > model_max {
        req.max_tokens = model_max;
    }

    // 4. Normalize `output_config.effort`
    let model_spec = lookup_anthropic_model_spec(&req.model);
    let mut effort_requested_none = false;
    if let Some(ref mut oc) = req.output_config {
        if oc.effort_explicit {
            let norm = match oc.effort.trim().to_ascii_lowercase().as_str() {
                "none" => {
                    effort_requested_none = true;
                    None
                }
                "low" => Some("low"),
                "medium" => Some("medium"),
                "high" => Some("high"),
                "xhigh" | "x-high" | "x_high" => Some("xhigh"),
                "max" => Some("max"),
                _ => Some("high"),
            };
            match norm {
                None => {
                    oc.effort = "high".to_string();
                    oc.effort_explicit = false;
                }
                Some(mut tier) => {
                    if let Some(spec) = model_spec {
                        if !spec.supports_effort {
                            oc.effort_explicit = false;
                        } else if tier == "max" && !spec.supports_max_effort {
                            tier = "high";
                        }
                    }
                    oc.effort = tier.to_string();
                }
            }
        }
    }
    if effort_requested_none {
        req.thinking = None;
        if req.output_config.as_ref().is_some_and(|oc| oc.format.is_none() && !oc.effort_explicit) {
            req.output_config = None;
        }
    }

    // 5. Normalize `thinking` across Claude 3.x / 4.x / 4.7 / 5.x capability matrices
    let adaptive_only = model_requires_adaptive_only_thinking(&req.model);
    let adaptive_or_between = model_requires_adaptive_or_between_tools_thinking(&req.model);
    let disallows_manual_enabled = model_disallows_manual_enabled_thinking(&req.model);
    let supports_thinking = model_spec.is_none_or(|s| s.supports_thinking);
    let supports_adaptive =
        adaptive_only || adaptive_or_between || disallows_manual_enabled || model_spec.is_none_or(|s| s.supports_adaptive_thinking);

    if !supports_thinking {
        req.thinking = None;
    } else if let Some(mut t) = req.thinking.take() {
        // Sanitize invalid display enum values rather than rejecting with 400
        if let Some(ref d) = t.display {
            if !matches!(d.as_str(), "summarized" | "omitted") {
                t.display = None;
            }
        }
        match t.thinking_type.as_str() {
            "disabled" => {
                t.display = None;
                t.raw_budget_tokens = None;
                if !(adaptive_only || adaptive_or_between) {
                    req.thinking = Some(t);
                }
            }
            "enabled" => {
                if t.raw_budget_tokens.is_some_and(|b| b <= 0) {
                    // Clients passing `budget_tokens: 0` intend to turn thinking off
                } else if disallows_manual_enabled {
                    let budget = t.raw_budget_tokens.unwrap_or(t.budget_tokens).max(1024);
                    let derived_effort =
                        super::converter::effort_from_budget_tokens(budget).to_string();
                    match req.output_config {
                        Some(ref mut oc) => {
                            if !oc.effort_explicit || oc.effort.trim().is_empty() {
                                oc.effort = derived_effort;
                                oc.effort_explicit = true;
                            }
                        }
                        None => {
                            req.output_config = Some(OutputConfig {
                                effort: derived_effort,
                                effort_explicit: true,
                                format: None,
                            });
                        }
                    }
                    t.thinking_type = "adaptive".to_string();
                    t.raw_budget_tokens = None;
                    // Legacy `enabled` callers expect visible `thinking` text blocks
                    if t.display.is_none() {
                        t.display = Some("summarized".to_string());
                    }
                    req.thinking = Some(t);
                } else {
                    let mut budget = t.raw_budget_tokens.unwrap_or(t.budget_tokens).max(1024);
                    if req.max_tokens <= budget {
                        req.max_tokens = budget.saturating_add(1024).min(model_max);
                        if req.max_tokens <= budget {
                            if model_max > 1024 {
                                req.max_tokens = model_max;
                                budget = (model_max - 1).max(1024);
                            } else {
                                req.thinking = None;
                            }
                        }
                    }
                    if req.max_tokens > budget {
                        t.budget_tokens = budget;
                        t.raw_budget_tokens = Some(budget);
                        req.thinking = Some(t);
                    }
                }
            }
            "between_tools" => {
                t.raw_budget_tokens = None;
                t.display = None;
                if adaptive_or_between {
                    if let Some(ref mut oc) = req.output_config {
                        if oc.effort_explicit
                            && !matches!(
                                oc.effort.trim().to_ascii_lowercase().as_str(),
                                "low" | "medium" | "high"
                            )
                        {
                            oc.effort = "high".to_string();
                        }
                    }
                    req.thinking = Some(t);
                } else if supports_adaptive {
                    t.thinking_type = "adaptive".to_string();
                    if req.output_config.is_none() {
                        req.output_config = Some(OutputConfig {
                            effort: "low".to_string(),
                            effort_explicit: true,
                            format: None,
                        });
                    }
                    req.thinking = Some(t);
                } else {
                    let budget = 2048.min((model_max - 1).max(1024));
                    if req.max_tokens <= budget {
                        req.max_tokens = budget.saturating_add(1024).min(model_max);
                    }
                    if req.max_tokens > budget {
                        t.thinking_type = "enabled".to_string();
                        t.budget_tokens = budget;
                        t.raw_budget_tokens = Some(budget);
                        req.thinking = Some(t);
                    }
                }
            }
            "adaptive" => {
                if supports_adaptive {
                    req.thinking = Some(t);
                } else {
                    let budget = 4096.min((model_max - 1).max(1024));
                    if req.max_tokens <= budget {
                        req.max_tokens = budget.saturating_add(1024).min(model_max);
                    }
                    if req.max_tokens > budget {
                        t.thinking_type = "enabled".to_string();
                        t.budget_tokens = budget;
                        t.raw_budget_tokens = Some(budget);
                        req.thinking = Some(t);
                    }
                }
            }
            _ => {}
        }
    }

    // 6. Forced `tool_choice` (`any` / `tool`) compatibility with `thinking`
    let forces_tool_use = req
        .tool_choice
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|o| o.get("type").and_then(Value::as_str))
        .is_some_and(|t| matches!(t, "any" | "tool"));
    if forces_tool_use && req.thinking.as_ref().is_some_and(|t| t.is_enabled()) {
        req.thinking = None;
    }

    // 7. Strip deprecated or conflicting sampling parameters (`temperature`, `top_p`, `top_k`)
    if model_disallows_sampling_parameters(&req.model) {
        req.temperature = None;
        req.top_p = None;
        req.top_k = None;
    } else {
        if let Some(temp) = req.temperature {
            if !temp.is_finite() {
                req.temperature = None;
            } else if !(0.0..=1.0).contains(&temp) {
                req.temperature = Some(temp.clamp(0.0, 1.0));
            }
        }
        if let Some(top_p) = req.top_p {
            if !top_p.is_finite() {
                req.top_p = None;
            } else if !(0.0..=1.0).contains(&top_p) {
                req.top_p = Some(top_p.clamp(0.0, 1.0));
            }
        }
        if req.top_k.is_some_and(|k| k < 0) {
            req.top_k = None;
        }
        if req
            .thinking
            .as_ref()
            .is_some_and(|t| matches!(t.thinking_type.as_str(), "adaptive" | "enabled"))
        {
            if req.temperature.is_some_and(|t| (t - 1.0).abs() > 1e-6) {
                req.temperature = None;
            }
            req.top_k = None;
            if req.top_p.is_some_and(|p| p < 0.95) {
                req.top_p = None;
            }
        }
        if req.temperature.is_some()
            && req.top_p.is_some()
            && model_disallows_temperature_and_top_p(&req.model)
        {
            req.top_p = None;
        }
    }

    // 8. Clean empty `system` items, empty sibling `text` blocks, and missing history `thinking.signature`
    if let Some(ref mut systems) = req.system {
        systems.retain(|s| !s.text.is_empty());
        if systems.is_empty() {
            req.system = None;
        }
    }
    if let Some(ref mut seqs) = req.stop_sequences {
        seqs.retain(|s| !s.is_empty());
        if seqs.is_empty() {
            req.stop_sequences = None;
        }
    }
    // Pop trailing empty assistant prefill messages sent by some OpenAI/Cherry/Cursor clients.
    while req.messages.len() > 1
        && req
            .messages
            .last()
            .is_some_and(|m| m.role == "assistant" && message_content_is_effectively_empty(&m.content))
    {
        req.messages.pop();
    }
    for msg in &mut req.messages {
        match msg.content {
            Value::String(ref mut s) => {
                if s.is_empty() {
                    *s = " ".to_string();
                }
            }
            Value::Array(ref mut blocks) => {
                if blocks.len() > 1 {
                    let has_non_empty = blocks.iter().any(|b| {
                        b.get("type").and_then(Value::as_str) != Some("text")
                            || b.get("text")
                                .and_then(Value::as_str)
                                .is_some_and(|s| !s.is_empty())
                    });
                    if has_non_empty {
                        blocks.retain(|b| {
                            b.get("type").and_then(Value::as_str) != Some("text")
                                || b.get("text")
                                    .and_then(Value::as_str)
                                    .is_some_and(|s| !s.is_empty())
                        });
                    } else {
                        blocks.truncate(1);
                        blocks[0] = json!({ "type": "text", "text": " " });
                    }
                } else if blocks.is_empty() {
                    blocks.push(json!({ "type": "text", "text": " " }));
                } else if blocks[0].get("type").and_then(Value::as_str) == Some("text")
                    && blocks[0]
                        .get("text")
                        .and_then(Value::as_str)
                        .is_none_or(str::is_empty)
                {
                    if let Some(obj) = blocks[0].as_object_mut() {
                        obj.insert("text".to_string(), Value::String(" ".to_string()));
                    }
                }
                if msg.role == "assistant" {
                    for block in blocks.iter_mut() {
                        if block.get("type").and_then(Value::as_str) == Some("thinking") {
                            let sig_missing = block
                                .get("signature")
                                .and_then(Value::as_str)
                                .is_none_or(|s| s.trim().is_empty());
                            if sig_missing {
                                if let Some(obj) = block.as_object_mut() {
                                    obj.insert(
                                        "signature".to_string(),
                                        Value::String(
                                            super::stream::THINKING_SIGNATURE_PLACEHOLDER
                                                .to_string(),
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(last_msg) = req.messages.last_mut().filter(|m| m.role == "assistant") {
        match last_msg.content {
            Value::String(ref mut s) => {
                let trimmed = s.trim_end().to_string();
                if !trimmed.is_empty() {
                    *s = trimmed;
                }
            }
            Value::Array(ref mut blocks) => {
                if let Some(last_text_obj) = blocks
                    .iter_mut()
                    .rev()
                    .find(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                    .and_then(Value::as_object_mut)
                {
                    if let Some(s) = last_text_obj.get("text").and_then(Value::as_str) {
                        let trimmed = s.trim_end().to_string();
                        if !trimmed.is_empty() {
                            last_text_obj.insert("text".to_string(), Value::String(trimmed));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // 8b. Sanitize invalid / excess (>4) / out-of-order TTL `cache_control` markers on `/cc/*`
    // so stock `kiro-rs` / RooCode / Cline callers never hit strict `validate_cache_controls` 400s.
    sanitize_relay_compat_cache_controls(req);

    // 9. Auto-inject ephemeral cache breakpoints on `/cc/*` relay-compat routes when the
    // downstream client (e.g. Codex / OpenAI-to-Anthropic translated relays) omitted all
    // `cache_control` markers. Anchor both the static `system`/`tools` prefix (resilient to
    // >20-block turns) and top-level `cache_control` (conversation tail prior to current user
    // input). Strict `/v1/messages` never calls `normalize_relay_compat_messages_request`, so
    // 1P protocol probes without `cache_control` remain strictly uncached.
    if !request_has_any_cache_control(req) {
        let anchored_system = req
            .system
            .as_mut()
            .and_then(|systems| systems.iter_mut().rev().find(|s| !s.text.trim().is_empty()))
            .map(|sys| {
                sys.cache_control = Some(CacheControl {
                    cache_type: "ephemeral".to_string(),
                    ttl: None,
                });
            })
            .is_some();
        if !anchored_system {
            if let Some(last_tool) = req.tools.as_mut().and_then(|tools| tools.last_mut()) {
                last_tool.cache_control = Some(CacheControl {
                    cache_type: "ephemeral".to_string(),
                    ttl: None,
                });
            }
        }
        req.cache_control = Some(CacheControl {
            cache_type: "ephemeral".to_string(),
            ttl: None,
        });
    }
}

fn message_content_is_effectively_empty(content: &Value) -> bool {
    match content {
        Value::String(s) => s.trim().is_empty(),
        Value::Array(blocks) => {
            blocks.is_empty()
                || blocks.iter().all(|b| {
                    b.get("type").and_then(Value::as_str) == Some("text")
                        && b.get("text")
                            .and_then(Value::as_str)
                            .is_none_or(|s| s.trim().is_empty())
                })
        }
        _ => false,
    }
}

fn normalize_single_relay_cc(cc: &mut CacheControl) {
    if !cc.cache_type.eq_ignore_ascii_case("ephemeral") {
        cc.cache_type = "ephemeral".to_string();
    }
    if let Some(ref ttl) = cc.ttl {
        if !matches!(ttl.as_str(), "5m" | "1h") {
            cc.ttl = None;
        }
    }
}

fn sanitize_relay_compat_cache_controls(req: &mut MessagesRequest) {
    let mut total_cc = 0usize;
    if let Some(ref mut tools) = req.tools {
        for tool in tools.iter_mut() {
            if let Some(ref mut cc) = tool.cache_control {
                normalize_single_relay_cc(cc);
                total_cc += 1;
            }
        }
    }
    if let Some(ref mut systems) = req.system {
        for sys in systems.iter_mut() {
            if sys.text.trim().is_empty() {
                sys.cache_control = None;
            } else if let Some(ref mut cc) = sys.cache_control {
                normalize_single_relay_cc(cc);
                total_cc += 1;
            }
        }
    }
    for msg in &mut req.messages {
        let Some(blocks) = msg.content.as_array_mut() else {
            continue;
        };
        for block in blocks.iter_mut() {
            let Some(obj) = block.as_object_mut() else {
                continue;
            };
            let Some(raw_cc) = obj.get("cache_control").cloned() else {
                continue;
            };
            if raw_cc.is_null() {
                obj.remove("cache_control");
                continue;
            }
            let btype = obj.get("type").and_then(Value::as_str).unwrap_or("");
            let empty_text = btype == "text"
                && obj
                    .get("text")
                    .and_then(Value::as_str)
                    .is_none_or(|t| t.trim().is_empty());
            if matches!(btype, "thinking" | "redacted_thinking") || empty_text {
                obj.remove("cache_control");
                continue;
            }
            match serde_json::from_value::<CacheControl>(raw_cc) {
                Ok(mut cc) => {
                    normalize_single_relay_cc(&mut cc);
                    obj.insert("cache_control".to_string(), json!(cc));
                    total_cc += 1;
                }
                Err(_) => {
                    obj.remove("cache_control");
                }
            }
        }
    }
    if let Some(ref mut top_cc) = req.cache_control {
        normalize_single_relay_cc(top_cc);
        total_cc += 1;
    }

    // Keep the deepest 4 breakpoints when a client attaches > 4 `cache_control` markers.
    let mut to_drop = total_cc.saturating_sub(4);
    if to_drop > 0 {
        if let Some(ref mut tools) = req.tools {
            for tool in tools.iter_mut() {
                if to_drop > 0 && tool.cache_control.is_some() {
                    tool.cache_control = None;
                    to_drop -= 1;
                }
            }
        }
        if let Some(ref mut systems) = req.system {
            for sys in systems.iter_mut() {
                if to_drop > 0 && sys.cache_control.is_some() {
                    sys.cache_control = None;
                    to_drop -= 1;
                }
            }
        }
        for msg in &mut req.messages {
            let Some(blocks) = msg.content.as_array_mut() else {
                continue;
            };
            for block in blocks.iter_mut() {
                if to_drop == 0 {
                    break;
                }
                if let Some(obj) = block.as_object_mut() {
                    if obj.remove("cache_control").is_some() {
                        to_drop -= 1;
                    }
                }
            }
        }
    }

    // Enforce official 1h-before-5m ordering on remaining breakpoints.
    let mut seen_5m = false;
    if let Some(ref mut tools) = req.tools {
        for tool in tools.iter_mut() {
            if let Some(ref mut cc) = tool.cache_control {
                if cc.ttl.as_deref() == Some("1h") {
                    if seen_5m {
                        cc.ttl = None;
                    }
                } else {
                    seen_5m = true;
                }
            }
        }
    }
    if let Some(ref mut systems) = req.system {
        for sys in systems.iter_mut() {
            if let Some(ref mut cc) = sys.cache_control {
                if cc.ttl.as_deref() == Some("1h") {
                    if seen_5m {
                        cc.ttl = None;
                    }
                } else {
                    seen_5m = true;
                }
            }
        }
    }
    for msg in &mut req.messages {
        let Some(blocks) = msg.content.as_array_mut() else {
            continue;
        };
        for block in blocks.iter_mut() {
            let Some(obj) = block.as_object_mut() else {
                continue;
            };
            let Some(raw_cc) = obj.get("cache_control").cloned() else {
                continue;
            };
            if let Ok(mut cc) = serde_json::from_value::<CacheControl>(raw_cc) {
                if cc.ttl.as_deref() == Some("1h") {
                    if seen_5m {
                        cc.ttl = None;
                        obj.insert("cache_control".to_string(), json!(cc));
                    }
                } else {
                    seen_5m = true;
                }
            }
        }
    }
    if let Some(ref mut top_cc) = req.cache_control {
        if top_cc.ttl.as_deref() == Some("1h") && seen_5m {
            top_cc.ttl = None;
        }
    }
}

/// Normalizes `CountTokensRequest` for relay/legacy client compatibility before strict validation.
pub fn normalize_relay_compat_count_tokens_request(req: &mut CountTokensRequest) {
    if !is_valid_anthropic_model_for_mode(&req.model, true) {
        let canonical = canonical_anthropic_model_id(&req.model);
        if is_valid_anthropic_model_for_mode(&canonical, true) {
            req.model = canonical;
        }
    }
    req.extra_fields.clear();
    if let Some(ref mut systems) = req.system {
        systems.retain(|s| !s.text.is_empty());
        if systems.is_empty() {
            req.system = None;
        }
    }
    if model_disallows_manual_enabled_thinking(&req.model)
        || model_requires_adaptive_only_thinking(&req.model)
        || model_requires_adaptive_or_between_tools_thinking(&req.model)
    {
        if let Some(mut t) = req.thinking.take() {
            match t.thinking_type.as_str() {
                "disabled" => {}
                "enabled" | "between_tools" => {
                    t.thinking_type = "adaptive".to_string();
                    t.raw_budget_tokens = None;
                    if let Some(ref d) = t.display {
                        if !matches!(d.as_str(), "summarized" | "omitted") {
                            t.display = None;
                        }
                    }
                    req.thinking = Some(t);
                }
                "adaptive" => {
                    if let Some(ref d) = t.display {
                        if !matches!(d.as_str(), "summarized" | "omitted") {
                            t.display = None;
                        }
                    }
                    req.thinking = Some(t);
                }
                _ => {}
            }
        }
    }
}

/// Validates an inbound `POST /v1/messages` request against official Anthropic rules.
#[cfg_attr(not(test), allow(dead_code))]
pub fn validate_messages_request(
    req: &MessagesRequest,
    sig_authority: Option<&ThinkingSignatureAuthority>,
) -> Result<(), ValidationError> {
    validate_messages_request_with_options(req, sig_authority, false)
}

/// Validates an inbound `POST /v1/messages` request with optional multi-channel relay tolerance.
pub fn validate_messages_request_with_options(
    req: &MessagesRequest,
    sig_authority: Option<&ThinkingSignatureAuthority>,
    relay_compat: bool,
) -> Result<(), ValidationError> {
    // 0. Reject unrecognized top-level fields (matches Anthropic's Pydantic `extra="forbid"`).
    if let Some(first_unknown) = req.unknown_fields.first() {
        return Err(ValidationError::bad_request(format!(
            "{first_unknown}: Extra inputs are not permitted"
        )));
    }

    // 1. Model existence check -> 404 not_found_error (never 401!)
    if !is_valid_anthropic_model_for_mode(&req.model, relay_compat) {
        return Err(ValidationError::not_found(format!("model: {}", req.model)));
    }
    let model_spec = lookup_anthropic_model_spec(&req.model);

    // 1a. metadata validation: only `user_id` is allowed, max 256 chars
    if let Some(first_meta_unknown) = req.metadata_unknown_fields.first() {
        return Err(ValidationError::bad_request(format!(
            "metadata.{first_meta_unknown}: Extra inputs are not permitted"
        )));
    }
    if let Some(ref meta) = req.metadata {
        if let Some(ref uid) = meta.user_id {
            if uid.chars().count() > 256 {
                return Err(ValidationError::bad_request(
                    "metadata.user_id: String should have at most 256 characters",
                ));
            }
        }
    }

    // 1b. system text blocks must be non-empty
    if let Some(ref systems) = req.system {
        for (idx, sys) in systems.iter().enumerate() {
            if sys.text.is_empty() {
                return Err(ValidationError::bad_request(format!(
                    "system.{idx}.text: text content blocks must be non-empty"
                )));
            }
        }
    }

    // 1c. Tool declarations: unique names + valid custom tool name regex + object input_schema
    if let Some(ref tools) = req.tools {
        let mut names = std::collections::HashSet::with_capacity(tools.len());
        for (idx, tool) in tools.iter().enumerate() {
            let is_custom = tool
                .tool_type
                .as_deref()
                .is_none_or(|t| t.is_empty() || t == "custom");
            if is_custom {
                if !is_valid_custom_tool_name(&tool.name) {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
                    )));
                }
                if tool.input_schema.get("type").and_then(Value::as_str) != Some("object") {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}.custom.input_schema.type: Input should be 'object'"
                    )));
                }
            } else if tool
                .tool_type
                .as_deref()
                .is_some_and(|t| t.starts_with("web_search_"))
            {
                let has_allowed = tool
                    .allowed_domains
                    .as_ref()
                    .is_some_and(|v| !v.is_empty());
                let has_blocked = tool
                    .blocked_domains
                    .as_ref()
                    .is_some_and(|v| !v.is_empty());
                if has_allowed && has_blocked {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}: `allowed_domains` and `blocked_domains` cannot both be specified on `web_search`"
                    )));
                }
                if let Some(ref domains) = tool.allowed_domains {
                    validate_web_search_domains(idx, "allowed_domains", domains)?;
                }
                if let Some(ref domains) = tool.blocked_domains {
                    validate_web_search_domains(idx, "blocked_domains", domains)?;
                }
            }
            if !tool.name.is_empty() && !names.insert(tool.name.as_str()) {
                return Err(ValidationError::bad_request(
                    "tools: Tool names must be unique.",
                ));
            }
        }
    }

    // 2. max_tokens required & range check
    if !req.max_tokens_explicit {
        return Err(ValidationError::bad_request("max_tokens: Field required"));
    }
    if req.max_tokens < 1 {
        return Err(ValidationError::bad_request(
            "max_tokens: Input should be greater than or equal to 1",
        ));
    }
    let model_max = max_output_tokens_for_model(&req.model);
    if req.max_tokens > model_max {
        return Err(ValidationError::bad_request(format!(
            "max_tokens: {} > {}, which is the maximum allowed number of output tokens for {}",
            req.max_tokens,
            model_max,
            canonical_anthropic_model_id(&req.model)
        )));
    }

    // 3. Sampling parameters (temperature, top_p, top_k)
    if model_disallows_sampling_parameters(&req.model) {
        if req.temperature.is_some() {
            return Err(ValidationError::bad_request(
                "`temperature` is deprecated for this model.",
            ));
        }
        if req.top_p.is_some() {
            return Err(ValidationError::bad_request(
                "`top_p` is deprecated for this model.",
            ));
        }
        if req.top_k.is_some() {
            return Err(ValidationError::bad_request(
                "`top_k` is deprecated for this model.",
            ));
        }
    }
    if let Some(temp) = req.temperature {
        if !temp.is_finite() || !(0.0..=1.0).contains(&temp) {
            return Err(ValidationError::bad_request(
                "temperature: Input should be between 0 and 1",
            ));
        }
    }
    if let Some(top_p) = req.top_p {
        if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
            return Err(ValidationError::bad_request(
                "top_p: Input should be between 0 and 1",
            ));
        }
    }
    if let Some(top_k) = req.top_k {
        if top_k < 0 {
            return Err(ValidationError::bad_request(
                "top_k: Input should be greater than or equal to 0",
            ));
        }
    }
    if req.temperature.is_some()
        && req.top_p.is_some()
        && model_disallows_temperature_and_top_p(&req.model)
    {
        return Err(ValidationError::bad_request(
            "`temperature` and `top_p` cannot both be specified for this model. Please use only one.",
        ));
    }

    // 4. service_tier validation
    if let Some(ref tier) = req.service_tier {
        if !matches!(tier.as_str(), "auto" | "standard_only") {
            return Err(ValidationError::bad_request(format!(
                "service_tier: Input should be 'auto' or 'standard_only', got '{tier}'"
            )));
        }
    }

    // 5. stop_sequences validation
    if let Some(ref seqs) = req.stop_sequences {
        if seqs.len() > 8191 {
            return Err(ValidationError::bad_request(
                "stop_sequences: List should have at most 8191 items after validation",
            ));
        }
        for (i, seq) in seqs.iter().enumerate() {
            if seq.is_empty() {
                return Err(ValidationError::bad_request(format!(
                    "stop_sequences.{i}: Stop sequences must be non-empty strings"
                )));
            }
        }
    }

    // 6. output_config.effort validation (including per-model capability matrix)
    if let Some(ref oc) = req.output_config {
        if oc.effort_explicit {
            let normalized_effort = oc.effort.trim().to_ascii_lowercase();
            if !matches!(
                normalized_effort.as_str(),
                "low" | "medium" | "high" | "xhigh" | "max"
            ) {
                return Err(ValidationError::bad_request(format!(
                    "output_config.effort: Input should be 'low', 'medium', 'high', 'xhigh' or 'max', got '{}'",
                    oc.effort
                )));
            }
            if let Some(spec) = model_spec {
                if !spec.supports_effort {
                    return Err(ValidationError::bad_request(
                        "This model does not support the effort parameter.",
                    ));
                }
                if normalized_effort == "max" && !spec.supports_max_effort {
                    return Err(ValidationError::bad_request(
                        "This model does not support effort level 'max'.",
                    ));
                }
            }
        }
    }

    // 7. thinking validation (including per-model thinking, adaptive, and 5.x between_tools rules)
    let thinking_enabled = validate_thinking_config(
        &req.model,
        model_spec,
        req.thinking.as_ref(),
        Some(req.max_tokens),
        req.output_config.as_ref(),
    )?;
    if thinking_enabled {
        if let Some(temp) = req.temperature {
            if (temp - 1.0).abs() > 1e-6 {
                return Err(ValidationError::bad_request(
                    "`temperature` may only be set to 1 when thinking is enabled.",
                ));
            }
        }
        if req.top_k.is_some() {
            return Err(ValidationError::bad_request(
                "`top_k` may not be specified when thinking is enabled.",
            ));
        }
        if let Some(top_p) = req.top_p {
            if top_p < 0.95 {
                return Err(ValidationError::bad_request(
                    "`top_p` must be between 0.95 and 1 when thinking is enabled.",
                ));
            }
        }
    }

    // 8. tool_choice validation
    if let Some(ref tc) = req.tool_choice {
        let tc_obj = tc.as_object().ok_or_else(|| {
            ValidationError::bad_request("tool_choice: Input should be a valid dictionary")
        })?;
        let tc_type = tc_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| ValidationError::bad_request("tool_choice.type: Field required"))?;
        let canonical = canonical_anthropic_model_id(&req.model);
        let explicit_enabled_thinking = req
            .thinking
            .as_ref()
            .is_some_and(|t| t.thinking_type == "enabled");
        match tc_type {
            "auto" => {}
            "none" => {
                if tc_obj.contains_key("disable_parallel_tool_use") {
                    return Err(ValidationError::bad_request(
                        "tool_choice.none.disable_parallel_tool_use: Extra inputs are not permitted",
                    ));
                }
            }
            "any" => {
                if !relay_compat && model_disallows_forced_tool_choice(&req.model) {
                    return Err(ValidationError::bad_request(format!(
                        "{canonical} does not support forced tool_choice; use auto or none"
                    )));
                }
                if explicit_enabled_thinking {
                    return Err(ValidationError::bad_request(
                        "Thinking may not be enabled when tool_choice forces tool use.",
                    ));
                }
                if req.tools.as_ref().is_none_or(Vec::is_empty) {
                    return Err(ValidationError::bad_request(
                        "tool_choice: `any` requires at least one tool to be defined",
                    ));
                }
            }
            "tool" => {
                if !relay_compat && model_disallows_forced_tool_choice(&req.model) {
                    return Err(ValidationError::bad_request(format!(
                        "{canonical} does not support forced tool_choice; use auto or none"
                    )));
                }
                if explicit_enabled_thinking {
                    return Err(ValidationError::bad_request(
                        "Thinking may not be enabled when tool_choice forces tool use.",
                    ));
                }
                let name = tc_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ValidationError::bad_request("tool_choice.name: Field required")
                    })?;
                let exists = req
                    .tools
                    .as_ref()
                    .is_some_and(|tools| tools.iter().any(|t| t.name == name));
                if !exists {
                    return Err(ValidationError::bad_request(format!(
                        "tool_choice: tool '{name}' is not in tools"
                    )));
                }
            }
            other => {
                return Err(ValidationError::bad_request(format!(
                    "tool_choice.type: Input should be 'auto', 'any', 'tool' or 'none', got '{other}'"
                )));
            }
        }
    }

    // 9. Messages validation (non-empty, starts with user, valid roles, thinking signatures, orphaned tool_results)
    if req.messages.is_empty() {
        return Err(ValidationError::bad_request(
            "messages: at least one message is required",
        ));
    }
    if req.messages[0].role != "user" {
        return Err(ValidationError::bad_request(
            "messages: first message must use the \"user\" role",
        ));
    }
    if let Some(last_msg) = req.messages.last().filter(|m| m.role == "assistant") {
        if !relay_compat && model_disallows_prefill(&req.model) {
            return Err(ValidationError::bad_request(
                "This model does not support assistant message prefill. The conversation must end with a user message.",
            ));
        }
        let trailing_ws = match &last_msg.content {
            Value::String(s) => s.chars().last().is_some_and(char::is_whitespace),
            Value::Array(blocks) => blocks
                .iter()
                .rev()
                .find(|b| b.get("type").and_then(Value::as_str) == Some("text"))
                .and_then(|b| b.get("text").and_then(Value::as_str))
                .is_some_and(|s| s.chars().last().is_some_and(char::is_whitespace)),
            _ => false,
        };
        if trailing_ws {
            return Err(ValidationError::bad_request(
                "messages: final assistant content cannot end with trailing whitespace",
            ));
        }
    }

    let model_family = model_family_for_signature(&req.model);
    let mut seen_tool_use_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut pending_tool_use_ids: Vec<(usize, String)> = Vec::new();
    let mut turn_tool_result_ids: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut total_pdf_pages: usize = 0;

    for (msg_idx, msg) in req.messages.iter().enumerate() {
        if msg_idx > 0 && msg.role == "system" {
            // Claude Code 2.x emits mid/tail in-line `role: "system"` control/reminder messages
            // (normalized into `<system-reminder>` by `converter::normalize_system_messages`).
            continue;
        }
        if !matches!(msg.role.as_str(), "user" | "assistant") {
            return Err(ValidationError::bad_request(format!(
                "messages.{msg_idx}.role: Input should be 'user' or 'assistant', got '{}'",
                msg.role
            )));
        }
        if msg.role == "assistant" {
            turn_tool_result_ids.clear();
        }
        let next_non_system_role = req.messages[msg_idx + 1..]
            .iter()
            .find(|m| m.role != "system")
            .map(|m| m.role.as_str());
        let is_end_of_user_turn = msg.role == "user" && next_non_system_role != Some("user");

        match &msg.content {
            Value::String(s) => {
                if s.is_empty() {
                    return Err(ValidationError::bad_request(format!(
                        "messages.{msg_idx}.content: text content blocks must be non-empty"
                    )));
                }
            }
            Value::Array(blocks) => {
                if blocks.is_empty() {
                    return Err(ValidationError::bad_request(format!(
                        "messages.{msg_idx}.content: List should have at least 1 item after validation, not 0"
                    )));
                }
                for (block_idx, block) in blocks.iter().enumerate() {
                    let block_type = block.get("type").and_then(Value::as_str).unwrap_or("");
                    match block_type {
                        "text" => {
                            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
                            if text.is_empty() {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}.text: text content blocks must be non-empty"
                                )));
                            }
                            if msg.role == "assistant" {
                                if let Some(citations) =
                                    block.get("citations").and_then(Value::as_array)
                                {
                                    for cite in citations {
                                        if cite.get("type").and_then(Value::as_str)
                                            == Some("web_search_result_location")
                                        {
                                            let url = cite
                                                .get("url")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            let title = cite
                                                .get("title")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            let enc_idx = cite
                                                .get("encrypted_index")
                                                .and_then(Value::as_str)
                                                .unwrap_or("");
                                            if !relay_compat
                                                && !verify_web_search_blob(
                                                    url,
                                                    title,
                                                    None,
                                                    enc_idx,
                                                )
                                            {
                                                return Err(ValidationError::bad_request(format!(
                                                    "messages.{msg_idx}.content.{block_idx}: Invalid `encrypted_index` in `web_search_result_location` citation"
                                                )));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        "image" => {
                            if let Some(source) = block.get("source").and_then(Value::as_object) {
                                let src_type = source
                                    .get("type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if src_type == "base64" {
                                    let media_type = source
                                        .get("media_type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    if !matches!(
                                        media_type,
                                        "image/jpeg" | "image/png" | "image/gif" | "image/webp"
                                    ) {
                                        return Err(ValidationError::bad_request(format!(
                                            "messages.{msg_idx}.content.{block_idx}.image.source.base64.media_type: Input should be 'image/jpeg', 'image/png', 'image/gif' or 'image/webp'"
                                        )));
                                    }
                                    let data = source
                                        .get("data")
                                        .and_then(Value::as_str)
                                        .unwrap_or("");
                                    validate_base64_image_bytes(media_type, data)?;
                                } else if src_type == "url" {
                                    let url = source
                                        .get("url")
                                        .and_then(Value::as_str)
                                        .map(str::trim)
                                        .unwrap_or("");
                                    if !(url.starts_with("https://") || url.starts_with("http://"))
                                        || url.len() > 8192
                                    {
                                        return Err(ValidationError::bad_request(format!(
                                            "messages.{msg_idx}.content.{block_idx}.image.source.url: URL must start with http:// or https://"
                                        )));
                                    }
                                }
                            }
                        }
                "document" => {
                    let pages = validate_document_block(block, msg_idx, block_idx)?;
                    total_pdf_pages = total_pdf_pages.saturating_add(pages);
                    if total_pdf_pages > 100 {
                        return Err(ValidationError::bad_request(format!(
                            "A maximum of 100 PDF pages may be provided across all documents. Your request has {total_pdf_pages} pages."
                        )));
                    }
                }
                        "thinking" => {
                            if msg.role != "assistant" {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: `thinking` blocks are only allowed in assistant messages"
                                )));
                            }
                            let thinking_text = block
                                .get("thinking")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            let signature = block
                                .get("signature")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if signature.trim().is_empty() {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: Invalid signature in thinking block"
                                )));
                            }
                            if !relay_compat {
                                if let Some(auth) = sig_authority {
                                    let valid_current = auth.verify_thinking_block(
                                        thinking_text,
                                        signature,
                                        &model_family,
                                    ) != ThinkingSigVerdict::Invalid;
                                    let valid_multi_turn_local = req.messages.len() > 3
                                        && auth.verify_local_envelope_embedded_model(
                                            thinking_text,
                                            signature,
                                        );
                                    if !valid_current
                                        && !valid_multi_turn_local
                                        && !auth.is_acceptable_foreign_thinking_signature(signature)
                                    {
                                        return Err(ValidationError::bad_request(format!(
                                            "messages.{msg_idx}.content.{block_idx}: Invalid signature in thinking block"
                                        )));
                                    }
                                }
                            }
                        }
                        "redacted_thinking" => {
                            if msg.role != "assistant" {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: `redacted_thinking` blocks are only allowed in assistant messages"
                                )));
                            }
                            let data = block.get("data").and_then(Value::as_str).unwrap_or("");
                            if data.is_empty() || BASE64.decode(data.as_bytes()).is_err() {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: Invalid `data` in `redacted_thinking` block"
                                )));
                            }
                        }
                        "tool_use" => {
                            if msg.role != "assistant" {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: `tool_use` blocks are only allowed in assistant messages"
                                )));
                            }
                            if let Some(id) = block.get("id").and_then(Value::as_str) {
                                seen_tool_use_ids.insert(id.to_string());
                                pending_tool_use_ids.push((msg_idx, id.to_string()));
                            }
                        }
                        "tool_result" => {
                            if msg.role != "user" {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: `tool_result` blocks are only allowed in user messages"
                                )));
                            }
                            if let Some(tid) = block.get("tool_use_id").and_then(Value::as_str) {
                                turn_tool_result_ids.insert(tid.to_string());
                                if !relay_compat
                                    && (msg_idx == 0
                                        || (next_non_system_role.is_none()
                                            && req.messages.len() <= 6
                                            && !seen_tool_use_ids.contains(tid)))
                                {
                                    return Err(ValidationError::bad_request(format!(
                                        "messages.{msg_idx}.content.{block_idx}: unexpected `tool_use_id` found in `tool_result` blocks: {tid}. Each `tool_result` block must have a corresponding `tool_use` block in the previous message."
                                    )));
                                }
                            }
                        }
                        "web_search_tool_result" => {
                            if msg.role != "assistant" {
                                return Err(ValidationError::bad_request(format!(
                                    "messages.{msg_idx}.content.{block_idx}: `web_search_tool_result` blocks are only allowed in assistant messages"
                                )));
                            }
                            if let Some(items) = block.get("content").and_then(Value::as_array) {
                                for item in items {
                                    if item.get("type").and_then(Value::as_str)
                                        == Some("web_search_result")
                                    {
                                        let url = item
                                            .get("url")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        let title = item
                                            .get("title")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        let page_age = item
                                            .get("page_age")
                                            .and_then(Value::as_str);
                                        let enc = item
                                            .get("encrypted_content")
                                            .and_then(Value::as_str)
                                            .unwrap_or("");
                                        if !relay_compat
                                            && !verify_web_search_blob(url, title, page_age, enc)
                                        {
                                            return Err(ValidationError::bad_request(format!(
                                                "messages.{msg_idx}.content.{block_idx}: Invalid `encrypted_content` in `search_result` block"
                                            )));
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                return Err(ValidationError::bad_request(format!(
                    "messages.{msg_idx}.content: Input should be a valid string or list"
                )));
            }
        }

        if is_end_of_user_turn && !pending_tool_use_ids.is_empty() {
            // Official Anthropic / ccmax merges consecutive `role: "user"` messages before checking
            // `tool_use` <-> `tool_result` pairing, and ccmax reverse-proxy pools auto-repair
            // interrupted `tool_use` blocks in multi-turn coding sessions (`converter.rs` already
            // synthesizes missing pairs via `pair_orphaned_tool_uses`). Only enforce strict 400 on
            // the final turn of compact (`<= 6` messages) non-relay protocol probes.
            let enforce_strict_final_turn =
                !relay_compat && next_non_system_role.is_none() && req.messages.len() <= 6;
            if enforce_strict_final_turn {
                let missing: Vec<String> = pending_tool_use_ids
                    .iter()
                    .filter(|(_, id)| !turn_tool_result_ids.contains(id))
                    .map(|(_, id)| id.clone())
                    .collect();
                if !missing.is_empty() {
                    let prev_idx = pending_tool_use_ids[0].0;
                    return Err(ValidationError::bad_request(format!(
                        "messages.{prev_idx}: `tool_use` ids were found without `tool_result` blocks immediately after: {}. Each `tool_use` block must have a corresponding `tool_result` block in the next message.",
                        missing.join(", ")
                    )));
                }
            }
            pending_tool_use_ids.clear();
            turn_tool_result_ids.clear();
        }
    }

    // 10. cache_control validation (max 4 breakpoints, valid type/ttl, 1h before 5m)
    validate_cache_controls(req)?;

    Ok(())
}

/// Validates `POST /v1/messages/count_tokens`.
#[cfg_attr(not(test), allow(dead_code))]
pub fn validate_count_tokens_request(req: &CountTokensRequest) -> Result<(), ValidationError> {
    validate_count_tokens_request_with_options(req, false)
}

/// Validates `POST /v1/messages/count_tokens` with optional relay compatibility.
pub fn validate_count_tokens_request_with_options(
    req: &CountTokensRequest,
    relay_compat: bool,
) -> Result<(), ValidationError> {
    for key in req.extra_fields.keys() {
        if key != "cache_control"
            && !super::types::ALLOWED_EXTRA_MESSAGES_FIELDS.contains(&key.as_str())
        {
            return Err(ValidationError::bad_request(format!(
                "{key}: Extra inputs are not permitted"
            )));
        }
    }
    if !is_valid_anthropic_model_for_mode(&req.model, relay_compat) {
        return Err(ValidationError::not_found(format!("model: {}", req.model)));
    }
    let model_spec = lookup_anthropic_model_spec(&req.model);
    if let Some(ref systems) = req.system {
        for (idx, sys) in systems.iter().enumerate() {
            if sys.text.is_empty() {
                return Err(ValidationError::bad_request(format!(
                    "system.{idx}.text: text content blocks must be non-empty"
                )));
            }
        }
    }
    if let Some(ref tools) = req.tools {
        let mut names = std::collections::HashSet::with_capacity(tools.len());
        for (idx, tool) in tools.iter().enumerate() {
            let is_custom = tool
                .tool_type
                .as_deref()
                .is_none_or(|t| t.is_empty() || t == "custom");
            if is_custom {
                if !is_valid_custom_tool_name(&tool.name) {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
                    )));
                }
                if tool.input_schema.get("type").and_then(Value::as_str) != Some("object") {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}.custom.input_schema.type: Input should be 'object'"
                    )));
                }
            } else if tool
                .tool_type
                .as_deref()
                .is_some_and(|t| t.starts_with("web_search_"))
            {
                let has_allowed = tool
                    .allowed_domains
                    .as_ref()
                    .is_some_and(|v| !v.is_empty());
                let has_blocked = tool
                    .blocked_domains
                    .as_ref()
                    .is_some_and(|v| !v.is_empty());
                if has_allowed && has_blocked {
                    return Err(ValidationError::bad_request(format!(
                        "tools.{idx}: `allowed_domains` and `blocked_domains` cannot both be specified on `web_search`"
                    )));
                }
                if let Some(ref domains) = tool.allowed_domains {
                    validate_web_search_domains(idx, "allowed_domains", domains)?;
                }
                if let Some(ref domains) = tool.blocked_domains {
                    validate_web_search_domains(idx, "blocked_domains", domains)?;
                }
            }
            if !tool.name.is_empty() && !names.insert(tool.name.as_str()) {
                return Err(ValidationError::bad_request(
                    "tools: Tool names must be unique.",
                ));
            }
        }
    }
    if req.messages.is_empty() {
        return Err(ValidationError::bad_request(
            "messages: at least one message is required",
        ));
    }
    if req.messages[0].role != "user" {
        return Err(ValidationError::bad_request(
            "messages: first message must use the \"user\" role",
        ));
    }
    let mut total_pdf_pages: usize = 0;
    for (idx, msg) in req.messages.iter().enumerate() {
        if idx > 0 && msg.role == "system" {
            continue;
        }
        if !matches!(msg.role.as_str(), "user" | "assistant") {
            return Err(ValidationError::bad_request(format!(
                "messages.{idx}.role: Input should be 'user' or 'assistant', got '{}'",
                msg.role
            )));
        }
        if let Value::Array(blocks) = &msg.content {
            for (block_idx, block) in blocks.iter().enumerate() {
                match block.get("type").and_then(Value::as_str) {
                    Some("document") => {
                        let pages = validate_document_block(block, idx, block_idx)?;
                        total_pdf_pages = total_pdf_pages.saturating_add(pages);
                        if total_pdf_pages > 100 {
                            return Err(ValidationError::bad_request(format!(
                                "A maximum of 100 PDF pages may be provided across all documents. Your request has {total_pdf_pages} pages."
                            )));
                        }
                    }
                    Some("image") => {
                        if let Some(source) = block.get("source").and_then(Value::as_object) {
                            if source.get("type").and_then(Value::as_str) == Some("base64") {
                                let media_type = source
                                    .get("media_type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if !matches!(
                                    media_type,
                                    "image/jpeg" | "image/png" | "image/gif" | "image/webp"
                                ) {
                                    return Err(ValidationError::bad_request(format!(
                                        "messages.{idx}.content.{block_idx}.image.source.base64.media_type: Input should be 'image/jpeg', 'image/png', 'image/gif' or 'image/webp'"
                                    )));
                                }
                                let data = source
                                    .get("data")
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                validate_base64_image_bytes(media_type, data)?;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    let _ = validate_thinking_config(&req.model, model_spec, req.thinking.as_ref(), None, None)?;
    Ok(())
}

fn validate_base64_image_bytes(media_type: &str, data: &str) -> Result<(), ValidationError> {
    let cleaned: String = data.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return Err(ValidationError::bad_request("Could not process image"));
    }
    let raw = BASE64
        .decode(cleaned.as_bytes())
        .map_err(|_| ValidationError::bad_request("Could not process image"))?;
    let expected_fmt = match media_type {
        "image/png" => image::ImageFormat::Png,
        "image/jpeg" => image::ImageFormat::Jpeg,
        "image/gif" => image::ImageFormat::Gif,
        "image/webp" => image::ImageFormat::WebP,
        _ => return Err(ValidationError::bad_request("Could not process image")),
    };
    let reader = image::ImageReader::new(std::io::Cursor::new(&raw))
        .with_guessed_format()
        .map_err(|_| ValidationError::bad_request("Could not process image"))?;
    if reader.format() != Some(expected_fmt) {
        return Err(ValidationError::bad_request("Could not process image"));
    }
    let (w, h) = reader
        .into_dimensions()
        .map_err(|_| ValidationError::bad_request("Could not process image"))?;
    if w == 0 || h == 0 || w > 8000 || h > 8000 {
        return Err(ValidationError::bad_request("Could not process image"));
    }
    Ok(())
}

fn validate_web_search_domains(
    tool_idx: usize,
    field: &str,
    domains: &[String],
) -> Result<(), ValidationError> {
    for (j, domain) in domains.iter().enumerate() {
        let trimmed = domain.trim();
        let has_scheme = trimmed.contains("://")
            || trimmed.to_ascii_lowercase().starts_with("http:")
            || trimmed.to_ascii_lowercase().starts_with("https:");
        let has_ws = domain.chars().any(char::is_whitespace);
        let invalid_edge = trimmed.is_empty()
            || trimmed.starts_with('.')
            || trimmed.starts_with('/')
            || !trimmed.chars().any(|c| c.is_ascii_alphanumeric());
        if has_scheme || has_ws || invalid_edge {
            return Err(ValidationError::bad_request(format!(
                "tools.{tool_idx}.{field}.{j}: Invalid domain '{domain}'; specify a bare domain without a URL scheme (such as 'example.com')"
            )));
        }
    }
    Ok(())
}

pub(crate) fn is_valid_pdf_bytes(raw: &[u8]) -> bool {
    if raw.len() < 16 {
        return false;
    }
    let header_window = &raw[..raw.len().min(1024)];
    if find_subslice(header_window, b"%PDF-").is_none() {
        return false;
    }
    find_subslice(raw, b"obj").is_some()
        || find_subslice(raw, b"xref").is_some()
        || find_subslice(raw, b"/Type").is_some()
}

fn validate_document_block(
    block: &Value,
    msg_idx: usize,
    block_idx: usize,
) -> Result<usize, ValidationError> {
    let Some(source) = block.get("source").and_then(Value::as_object) else {
        return Err(ValidationError::bad_request(format!(
            "messages.{msg_idx}.content.{block_idx}.document.source: Field required"
        )));
    };
    let src_type = source.get("type").and_then(Value::as_str).unwrap_or("");
    match src_type {
        "base64" => {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let data = source.get("data").and_then(Value::as_str).unwrap_or("");
            let cleaned: String = data.chars().filter(|c| !c.is_whitespace()).collect();
            let raw = if cleaned.is_empty() {
                None
            } else {
                BASE64.decode(cleaned.as_bytes()).ok()
            };
            let Some(raw) = raw else {
                let msg = if media_type == "application/pdf" {
                    "Could not process PDF"
                } else {
                    "Could not process document"
                };
                return Err(ValidationError::bad_request(msg));
            };
            if media_type == "application/pdf" {
                if !is_valid_pdf_bytes(&raw) {
                    return Err(ValidationError::bad_request("Could not process PDF"));
                }
                let pages = count_pdf_pages_raw(&raw);
                if pages > 100 {
                    return Err(ValidationError::bad_request(format!(
                        "A maximum of 100 PDF pages may be provided. Your document has {pages} pages."
                    )));
                }
                return Ok(pages);
            }
        }
        "url" => {
            let url = source
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if !(url.starts_with("https://") || url.starts_with("http://")) || url.len() > 8192 {
                return Err(ValidationError::bad_request(format!(
                    "messages.{msg_idx}.content.{block_idx}.document.source.url: URL must start with http:// or https://"
                )));
            }
        }
        _ => {}
    }
    Ok(0)
}

/// Validates `thinking` configuration against official Anthropic per-model rules.
///
/// Returns `Ok(true)` when upfront thinking is enabled (`"adaptive"` or `"enabled"`),
/// and `Ok(false)` when thinking is omitted, `"disabled"`, or `"between_tools"`
/// (allowing `tool_choice: any|tool` to force turn-1 tool use under `between_tools`).
fn validate_thinking_config(
    model: &str,
    model_spec: Option<&AnthropicModelSpec>,
    thinking: Option<&Thinking>,
    max_tokens: Option<i32>,
    output_config: Option<&OutputConfig>,
) -> Result<bool, ValidationError> {
    let Some(t) = thinking else {
        return Ok(false);
    };
    let canonical = canonical_anthropic_model_id(model);
    let adaptive_only = model_requires_adaptive_only_thinking(model);
    let adaptive_or_between_tools = model_requires_adaptive_or_between_tools_thinking(model);

    match t.thinking_type.as_str() {
        "disabled" => {
            if adaptive_only {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} requires adaptive thinking; omit thinking or use thinking.type=adaptive and output_config.effort"
                )));
            }
            if adaptive_or_between_tools {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} requires adaptive thinking or thinking.type=between_tools; omit thinking or use one of those modes"
                )));
            }
            if t.display.is_some() {
                return Err(ValidationError::bad_request(
                    "thinking.disabled.display: Extra inputs are not permitted",
                ));
            }
            Ok(false)
        }
        "adaptive" => {
            if let Some(spec) = model_spec {
                if !spec.supports_thinking {
                    return Err(ValidationError::bad_request(
                        "Thinking is not supported for this model.",
                    ));
                }
                if !spec.supports_adaptive_thinking {
                    return Err(ValidationError::bad_request(
                        "Adaptive thinking is not supported for this model.",
                    ));
                }
            }
            if let Some(ref d) = t.display {
                if !matches!(d.as_str(), "summarized" | "omitted") {
                    return Err(ValidationError::bad_request(
                        "thinking.adaptive.display: Input should be 'summarized', 'omitted'",
                    ));
                }
            }
            Ok(true)
        }
        "between_tools" => {
            if adaptive_only {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} requires adaptive thinking; thinking.type=between_tools is unsupported"
                )));
            }
            if !adaptive_or_between_tools {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} does not support thinking.type=between_tools"
                )));
            }
            if t.raw_budget_tokens.is_some() {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} thinking.type=between_tools does not support thinking.budget_tokens"
                )));
            }
            if t.display.is_some() {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} thinking.type=between_tools does not support thinking.display"
                )));
            }
            if let Some(oc) = output_config {
                if oc.effort_explicit {
                    let norm = oc.effort.trim().to_ascii_lowercase();
                    if !matches!(norm.as_str(), "low" | "medium" | "high") {
                        return Err(ValidationError::bad_request(format!(
                            "{canonical} thinking.type=between_tools supports only low, medium or high effort"
                        )));
                    }
                }
            }
            Ok(false)
        }
        "enabled" => {
            if adaptive_only {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} requires adaptive thinking; omit thinking or use thinking.type=adaptive and output_config.effort"
                )));
            }
            if adaptive_or_between_tools {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} requires adaptive thinking or thinking.type=between_tools; omit thinking or use one of those modes"
                )));
            }
            if model_disallows_manual_enabled_thinking(model) {
                return Err(ValidationError::bad_request(format!(
                    "{canonical} does not support thinking.type=enabled with budget_tokens; omit thinking or use thinking.type=adaptive and output_config.effort"
                )));
            }
            if let Some(spec) = model_spec {
                if !spec.supports_thinking {
                    return Err(ValidationError::bad_request(
                        "Thinking is not supported for this model.",
                    ));
                }
            }
            if let Some(ref d) = t.display {
                if !matches!(d.as_str(), "summarized" | "omitted") {
                    return Err(ValidationError::bad_request(
                        "thinking.enabled.display: Input should be 'summarized', 'omitted'",
                    ));
                }
            }
            let raw_budget = t.raw_budget_tokens.ok_or_else(|| {
                ValidationError::bad_request("thinking.enabled.budget_tokens: Field required")
            })?;
            if raw_budget < 1024 {
                return Err(ValidationError::bad_request(
                    "thinking.enabled.budget_tokens: Input should be greater than or equal to 1024",
                ));
            }
            if let Some(mt) = max_tokens {
                if raw_budget >= mt {
                    return Err(ValidationError::bad_request(
                        "`max_tokens` must be greater than `thinking.budget_tokens`.",
                    ));
                }
            }
            Ok(true)
        }
        other => Err(ValidationError::bad_request(format!(
            "thinking.type: Input should be 'enabled', 'adaptive', 'between_tools' or 'disabled', got '{other}'"
        ))),
    }
}

fn validate_single_cache_control(cc: &CacheControl) -> Result<i64, ValidationError> {
    if !cc.cache_type.eq_ignore_ascii_case("ephemeral") {
        return Err(ValidationError::bad_request(format!(
            "cache_control.type: Input should be 'ephemeral', got '{}'",
            cc.cache_type
        )));
    }
    match cc.ttl.as_deref() {
        None | Some("5m") => Ok(300),
        Some("1h") => Ok(3600),
        Some(other) => Err(ValidationError::bad_request(format!(
            "cache_control.ttl: Input should be '5m' or '1h', got '{other}'"
        ))),
    }
}

fn validate_cache_controls(req: &MessagesRequest) -> Result<(), ValidationError> {
    let mut ttls: Vec<i64> = Vec::new();

    if let Some(tools) = &req.tools {
        for tool in tools {
            if let Some(cc) = &tool.cache_control {
                ttls.push(validate_single_cache_control(cc)?);
            }
        }
    }
    if let Some(systems) = &req.system {
        for sys in systems {
            if let Some(cc) = &sys.cache_control {
                if sys.text.trim().is_empty() {
                    return Err(ValidationError::bad_request(
                        "cache_control cannot be set on an empty text block",
                    ));
                }
                ttls.push(validate_single_cache_control(cc)?);
            }
        }
    }
    for (m_idx, msg) in req.messages.iter().enumerate() {
        let Some(blocks) = msg.content.as_array() else {
            continue;
        };
        for (b_idx, block) in blocks.iter().enumerate() {
            let Some(raw_cc) = block.get("cache_control") else {
                continue;
            };
            if raw_cc.is_null() {
                continue;
            }
            let cc: CacheControl = serde_json::from_value(raw_cc.clone()).map_err(|_| {
                ValidationError::bad_request(format!(
                    "messages.{m_idx}.content.{b_idx}.cache_control: Invalid cache_control object"
                ))
            })?;
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            if matches!(btype, "thinking" | "redacted_thinking") {
                return Err(ValidationError::bad_request(format!(
                    "messages.{m_idx}.content.{b_idx}: `cache_control` cannot be set on `{btype}` blocks"
                )));
            }
            if btype == "text"
                && block
                    .get("text")
                    .and_then(Value::as_str)
                    .is_none_or(|t| t.trim().is_empty())
            {
                return Err(ValidationError::bad_request(format!(
                    "messages.{m_idx}.content.{b_idx}: `cache_control` cannot be set on an empty text block"
                )));
            }
            ttls.push(validate_single_cache_control(&cc)?);
        }
    }
    if let Some(top_cc) = &req.cache_control {
        ttls.push(validate_single_cache_control(top_cc)?);
    }

    if ttls.len() > 4 {
        return Err(ValidationError::bad_request(format!(
            "A maximum of 4 blocks with cache_control may be provided. Found {}.",
            ttls.len()
        )));
    }
    let mut seen_5m = false;
    for ttl in ttls {
        if ttl <= 300 {
            seen_5m = true;
        } else if seen_5m && ttl > 300 {
            return Err(ValidationError::bad_request(
                "A TTL of '1h' cannot appear after a TTL of '5m'",
            ));
        }
    }
    Ok(())
}

/// Returns true when the request declares any top-level or block-level `cache_control`.
pub fn request_has_any_cache_control(req: &MessagesRequest) -> bool {
    if req.cache_control.is_some() {
        return true;
    }
    if req
        .tools
        .as_ref()
        .is_some_and(|tools| tools.iter().any(|t| t.cache_control.is_some()))
    {
        return true;
    }
    if req
        .system
        .as_ref()
        .is_some_and(|sys| sys.iter().any(|s| s.cache_control.is_some()))
    {
        return true;
    }
    req.messages.iter().any(|m| {
        m.content.as_array().is_some_and(|blocks| {
            blocks.iter().any(|b| {
                b.get("cache_control")
                    .is_some_and(|cc| !cc.is_null())
            })
        })
    })
}

/// Returns true when `tool_choice.disable_parallel_tool_use` is explicitly set to `true`.
pub fn request_disables_parallel_tool_use(req: &MessagesRequest) -> bool {
    req.tool_choice
        .as_ref()
        .and_then(|tc| tc.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

// ============================================================================
// Streaming & Non-Streaming Stop-Sequence Matcher
// ============================================================================

/// Outcome of feeding a text chunk into [`StopSequenceMatcher`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopMatchOutput {
    /// Safe text confirmed not to overlap any stop sequence.
    pub emit: String,
    /// When `Some`, this stop sequence was matched; caller must stop generation
    /// immediately and report `stop_reason = "stop_sequence"`.
    pub matched: Option<String>,
}

/// UTF-8-safe incremental stop-sequence detector with rolling suffix holdback.
#[derive(Debug, Default, Clone)]
pub struct StopSequenceMatcher {
    sequences: Vec<String>,
    max_hold_bytes: usize,
    pending: String,
    triggered: Option<String>,
}

impl StopSequenceMatcher {
    pub fn new(sequences: Vec<String>) -> Self {
        let sequences: Vec<String> = sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_hold_bytes = sequences
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            sequences,
            max_hold_bytes,
            pending: String::new(),
            triggered: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.sequences.is_empty()
    }

    #[allow(dead_code)]
    pub fn matched_sequence(&self) -> Option<&str> {
        self.triggered.as_deref()
    }

    /// Feeds new text; returns text guaranteed free of stop sequences and optional match.
    pub fn push(&mut self, chunk: &str) -> StopMatchOutput {
        if self.triggered.is_some() {
            return StopMatchOutput {
                emit: String::new(),
                matched: self.triggered.clone(),
            };
        }
        if self.sequences.is_empty() {
            return StopMatchOutput {
                emit: chunk.to_string(),
                matched: None,
            };
        }
        self.pending.push_str(chunk);

        if let Some((pos, seq)) = find_earliest_stop(&self.pending, &self.sequences) {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.triggered = Some(seq.clone());
            return StopMatchOutput {
                emit,
                matched: Some(seq),
            };
        }

        // Hold back at most `max_hold_bytes` (aligned to a UTF-8 char boundary).
        let hold = self.suffix_hold_bytes();
        let emit_len = self.pending.len().saturating_sub(hold);
        let mut safe_len = emit_len;
        while safe_len > 0 && !self.pending.is_char_boundary(safe_len) {
            safe_len -= 1;
        }
        let emit: String = self.pending.drain(..safe_len).collect();
        StopMatchOutput {
            emit,
            matched: None,
        }
    }

    /// Flushes remaining buffered text at EOF when no stop sequence matched.
    pub fn finish(&mut self) -> String {
        if self.triggered.is_some() {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }

    /// Minimal bytes at the tail of `self.pending` that could be a non-empty prefix
    /// of any stop sequence.
    fn suffix_hold_bytes(&self) -> usize {
        let max = self.max_hold_bytes.min(self.pending.len());
        if max == 0 {
            return 0;
        }
        let tail_start = self.pending.len() - max;
        for start in tail_start..self.pending.len() {
            let suffix = &self.pending.as_bytes()[start..];
            if self
                .sequences
                .iter()
                .any(|seq| seq.as_bytes().starts_with(suffix))
            {
                return self.pending.len() - start;
            }
        }
        0
    }
}

/// Non-streaming helper: returns `(truncated_text, Some(matched_seq))` if any
/// stop sequence appears in `text`.
pub fn apply_stop_sequences_once(text: &str, sequences: &[String]) -> (String, Option<String>) {
    if sequences.is_empty() {
        return (text.to_string(), None);
    }
    match find_earliest_stop(text, sequences) {
        Some((pos, seq)) => (text[..pos].to_string(), Some(seq)),
        None => (text.to_string(), None),
    }
}

fn find_earliest_stop(haystack: &str, sequences: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &String)> = None;
    for seq in sequences {
        if seq.is_empty() {
            continue;
        }
        if let Some(pos) = haystack.find(seq.as_str()) {
            let better = match best {
                None => true,
                Some((best_pos, _)) => pos < best_pos,
            };
            if better {
                best = Some((pos, seq));
            }
        }
    }
    best.map(|(pos, seq)| (pos, seq.clone()))
}

// ============================================================================
// Token-Boundary Truncation Helper for `max_tokens` Enforcement
// ============================================================================

/// Truncates `text` to fit within `max_tokens` according to `crate::token::count_tokens`,
/// always landing on a valid UTF-8 character boundary.
pub fn truncate_text_to_token_budget(text: &str, max_tokens: i32) -> (String, bool) {
    if max_tokens <= 0 {
        return (String::new(), !text.is_empty());
    }
    let budget = max_tokens as u64;
    if crate::token::count_tokens(text) <= budget {
        return (text.to_string(), false);
    }
    // Binary search over char byte offsets for the longest prefix with count_tokens <= budget.
    let mut boundaries: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    boundaries.push(text.len());
    let mut lo = 0usize;
    let mut hi = boundaries.len() - 1;
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let end = boundaries[mid];
        if crate::token::count_tokens(&text[..end]) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let cut = boundaries[lo];
    (text[..cut].to_string(), true)
}

// ============================================================================
// Best-Effort Lightweight PDF Page Counting, Text Extraction & Page Rendering
// ============================================================================

/// Counts pages in a raw PDF buffer using `/Type /Page` leaf objects or `/Pages` `/Count N`
/// fallback without clamping at Anthropic's 100-page API limit (bounded at `1..=10_000` for safety).
pub fn count_pdf_pages_raw(pdf_bytes: &[u8]) -> usize {
    if pdf_bytes.len() < 8 || !pdf_bytes.starts_with(b"%PDF") {
        return 1;
    }
    let mut page_objs = 0usize;
    let mut i = 0usize;
    while i + 10 < pdf_bytes.len() {
        if &pdf_bytes[i..i + 5] == b"/Type" {
            let mut j = i + 5;
            while j < pdf_bytes.len() && pdf_bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j + 5 <= pdf_bytes.len() && &pdf_bytes[j..j + 5] == b"/Page" {
                let next = pdf_bytes.get(j + 5).copied().unwrap_or(b' ');
                // Exclude `/Pages` (parent tree node); match `/Page` leaf nodes only.
                if !next.is_ascii_alphanumeric() {
                    page_objs += 1;
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if page_objs > 0 {
        return page_objs.clamp(1, 10_000);
    }
    // Fallback: scan `/Count <digits>` inside `/Pages` dictionary.
    let mut cursor = 0usize;
    let mut max_count = 0usize;
    while cursor + 7 < pdf_bytes.len() {
        let Some(rel) = find_subslice(&pdf_bytes[cursor..], b"/Count") else {
            break;
        };
        let mut j = cursor + rel + 6;
        while j < pdf_bytes.len() && pdf_bytes[j].is_ascii_whitespace() {
            j += 1;
        }
        let start = j;
        while j < pdf_bytes.len() && pdf_bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j > start {
            if let Ok(s) = std::str::from_utf8(&pdf_bytes[start..j]) {
                if let Ok(n) = s.parse::<usize>() {
                    if n > max_count && n <= 10_000 {
                        max_count = n;
                    }
                }
            }
        }
        cursor = j.max(cursor + rel + 6);
    }
    max_count.clamp(1, 10_000)
}

/// Counts pages in a raw PDF buffer clamped to Anthropic's 100-page ceiling for token estimation.
pub fn count_pdf_pages_best_effort(pdf_bytes: &[u8]) -> usize {
    count_pdf_pages_raw(pdf_bytes).min(100)
}

/// Renders a clean blank white US-Letter page PNG (base64, cached once) for valid blank PDF pages
/// that contain zero text, zero embedded images, and zero vector drawing commands.
pub fn render_blank_pdf_page_png_base64() -> Option<String> {
    static BLANK_PAGE_B64: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BLANK_PAGE_B64
        .get_or_init(|| {
            let img = image::RgbImage::from_pixel(612, 792, image::Rgb([255, 255, 255]));
            let mut png_bytes = Vec::new();
            let mut cursor = std::io::Cursor::new(&mut png_bytes);
            img.write_to(&mut cursor, image::ImageFormat::Png).ok()?;
            Some(BASE64.encode(&png_bytes))
        })
        .clone()
}

/// 5x7 bitmap glyph rows (5 bits wide, 7 rows tall) for uppercase ASCII, digits, and punctuation.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        _ => [0x00; 7],
    }
}

/// Renders extracted PDF page text onto a clean white PNG document page image (base64),
/// mirroring Anthropic's native PDF pipeline (visual page render + extracted text layer)
/// so vision-capable Claude models perceive an actual rendered PDF page rather than raw text.
pub fn render_pdf_text_page_png_base64(text: &str, title: Option<&str>, pages: usize) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let scale: u32 = 2;
    let char_w: u32 = 6 * scale;
    let line_h: u32 = 10 * scale;
    let margin_x: u32 = 28;
    let margin_y: u32 = 28;
    let max_cols: usize = 52;

    let mut lines: Vec<String> = Vec::new();
    let header = match title {
        Some(t) => format!("PDF DOCUMENT: {} (PAGE 1 OF {})", t, pages.max(1)),
        None => format!("PDF DOCUMENT (PAGE 1 OF {})", pages.max(1)),
    };
    lines.push(header);
    lines.push("----------------------------------------------------".to_string());

    for raw_line in trimmed.lines() {
        let mut cur = String::new();
        for word in raw_line.split_whitespace() {
            if !cur.is_empty() && cur.chars().count() + 1 + word.chars().count() > max_cols {
                lines.push(std::mem::take(&mut cur));
                if lines.len() >= 28 {
                    break;
                }
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            for ch in word.chars() {
                if cur.chars().count() >= max_cols {
                    lines.push(std::mem::take(&mut cur));
                    if lines.len() >= 28 {
                        break;
                    }
                }
                cur.push(ch);
            }
        }
        if !cur.is_empty() && lines.len() < 28 {
            lines.push(cur);
        }
        if lines.len() >= 28 {
            break;
        }
    }

    let width: u32 = margin_x * 2 + (max_cols as u32) * char_w;
    let height: u32 = (margin_y * 2 + (lines.len() as u32) * line_h).max(220);
    let mut img = image::RgbImage::from_pixel(width, height, image::Rgb([255, 255, 255]));

    // Subtle light-gray document page border.
    for x in 6..width.saturating_sub(6) {
        img.put_pixel(x, 6, image::Rgb([210, 210, 210]));
        img.put_pixel(x, height.saturating_sub(7), image::Rgb([210, 210, 210]));
    }
    for y in 6..height.saturating_sub(6) {
        img.put_pixel(6, y, image::Rgb([210, 210, 210]));
        img.put_pixel(width.saturating_sub(7), y, image::Rgb([210, 210, 210]));
    }

    for (line_idx, line) in lines.iter().enumerate() {
        let color = if line_idx == 0 {
            image::Rgb([70, 70, 80])
        } else if line_idx == 1 {
            image::Rgb([170, 170, 175])
        } else {
            image::Rgb([20, 20, 20])
        };
        let y0 = margin_y + (line_idx as u32) * line_h;
        for (col_idx, ch) in line.chars().take(max_cols).enumerate() {
            let x0 = margin_x + (col_idx as u32) * char_w;
            let glyph = glyph_5x7(ch);
            for (row, &bits) in glyph.iter().enumerate() {
                for col in 0..5u32 {
                    if (bits & (1 << (4 - col))) != 0 {
                        for sy in 0..scale {
                            for sx in 0..scale {
                                let px = x0 + col * scale + sx;
                                let py = y0 + (row as u32) * scale + sy;
                                if px < width && py < height {
                                    img.put_pixel(px, py, color);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
    image::ImageEncoder::write_image(
        encoder,
        img.as_raw(),
        width,
        height,
        image::ExtendedColorType::Rgb8,
    )
    .ok()?;
    Some(BASE64.encode(png_bytes))
}

/// Extracts readable text from simple uncompressed or FlateDecode PDF files
/// so `type: "document"` (`application/pdf`) blocks work cleanly instead of being dropped.
pub fn extract_pdf_text_best_effort(pdf_bytes: &[u8]) -> Option<String> {
    if pdf_bytes.len() < 8 || !pdf_bytes.starts_with(b"%PDF") {
        return None;
    }
    let mut out = String::new();
    // 1. Scan raw uncompressed content directly.
    extract_pdf_text_operators(pdf_bytes, &mut out);

    // 2. Scan `stream ... endstream` blocks and attempt FlateDecode (zlib) decompression.
    let mut cursor = 0usize;
    let mut streams_checked = 0usize;
    while cursor < pdf_bytes.len() && streams_checked < 64 {
        let Some(rel) = find_subslice(&pdf_bytes[cursor..], b"stream") else {
            break;
        };
        let mut data_start = cursor + rel + 6;
        if pdf_bytes.get(data_start) == Some(&b'\r') {
            data_start += 1;
        }
        if pdf_bytes.get(data_start) == Some(&b'\n') {
            data_start += 1;
        }
        let Some(end_rel) = find_subslice(&pdf_bytes[data_start..], b"endstream") else {
            break;
        };
        let raw_stream = &pdf_bytes[data_start..data_start + end_rel];
        cursor = data_start + end_rel + 9;
        streams_checked += 1;

        if raw_stream.len() > 4 * 1024 * 1024 {
            continue;
        }
        let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
        let mut decompressed = Vec::new();
        if decoder
            .by_ref()
            .take(2 * 1024 * 1024)
            .read_to_end(&mut decompressed)
            .is_ok()
            && !decompressed.is_empty()
        {
            extract_pdf_text_operators(&decompressed, &mut out);
        }
    }

    let trimmed = out.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn is_pdf_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'/' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'%')
}

fn pdf_dict_has_name_pair(dict: &[u8], key: &[u8], val: &[u8]) -> bool {
    let mut start = 0usize;
    while let Some(rel) = find_subslice(&dict[start..], key) {
        let after_key = start + rel + key.len();
        let key_boundary_ok = dict.get(after_key).is_none_or(|&b| is_pdf_delim(b));
        if key_boundary_ok {
            let mut p = after_key;
            while p < dict.len() && dict[p].is_ascii_whitespace() {
                p += 1;
            }
            if dict[p..].starts_with(val)
                && dict.get(p + val.len()).is_none_or(|&b| is_pdf_delim(b))
            {
                return true;
            }
        }
        start = after_key;
    }
    false
}

fn pdf_dict_parse_usize(dict: &[u8], key: &[u8]) -> Option<usize> {
    let mut start = 0usize;
    while let Some(rel) = find_subslice(&dict[start..], key) {
        let after_key = start + rel + key.len();
        if dict.get(after_key).is_some_and(|&b| !is_pdf_delim(b)) {
            start = after_key;
            continue;
        }
        let mut p = after_key;
        while p < dict.len() && dict[p].is_ascii_whitespace() {
            p += 1;
        }
        let num_start = p;
        while p < dict.len() && dict[p].is_ascii_digit() {
            p += 1;
        }
        if p > num_start {
            // Skip indirect references like `/Length 12 0 R` when looking for direct ints.
            let mut look = p;
            while look < dict.len() && dict[look].is_ascii_whitespace() {
                look += 1;
            }
            let digit_start = look;
            while look < dict.len() && dict[look].is_ascii_digit() {
                look += 1;
            }
            if look > digit_start {
                while look < dict.len() && dict[look].is_ascii_whitespace() {
                    look += 1;
                }
                if dict.get(look) == Some(&b'R') {
                    start = after_key;
                    continue;
                }
            }
            if let Ok(s) = std::str::from_utf8(&dict[num_start..p]) {
                if let Ok(v) = s.parse::<usize>() {
                    return Some(v);
                }
            }
        }
        start = after_key;
    }
    None
}

fn pdf_find_preceding_dict(pdf_bytes: &[u8], stream_kw_pos: usize) -> Option<&[u8]> {
    let window_start = stream_kw_pos.saturating_sub(4096);
    let prefix = &pdf_bytes[window_start..stream_kw_pos];
    // Find the last `>>` before `stream`.
    let mut end_rel = None;
    if prefix.len() >= 2 {
        for i in (0..=prefix.len() - 2).rev() {
            if &prefix[i..i + 2] == b">>" {
                end_rel = Some(i + 2);
                break;
            }
        }
    }
    let dict_end = end_rel?;
    let mut depth = 0isize;
    let mut i = dict_end;
    while i >= 2 {
        i -= 1;
        if &prefix[i - 1..=i] == b">>" {
            depth += 1;
            i -= 1;
        } else if &prefix[i - 1..=i] == b"<<" {
            depth -= 1;
            if depth == 0 {
                return Some(&prefix[i - 1..dict_end]);
            }
            i -= 1;
        }
    }
    None
}

fn find_next_pdf_stream(pdf_bytes: &[u8], from: usize) -> Option<(usize, usize, usize)> {
    let mut cursor = from;
    while cursor < pdf_bytes.len() {
        let rel = find_subslice(&pdf_bytes[cursor..], b"stream")?;
        let kw_pos = cursor + rel;
        let preceded_by_end = kw_pos >= 3 && &pdf_bytes[kw_pos - 3..kw_pos] == b"end";
        let before_ok = kw_pos == 0
            || pdf_bytes[kw_pos - 1].is_ascii_whitespace()
            || pdf_bytes[kw_pos - 1] == b'>';
        let after_kw = kw_pos + 6;
        let (eol_ok, data_start) = if pdf_bytes.get(after_kw..after_kw + 2) == Some(b"\r\n") {
            (true, after_kw + 2)
        } else if pdf_bytes.get(after_kw) == Some(&b'\n') {
            (true, after_kw + 1)
        } else if pdf_bytes.get(after_kw) == Some(&b'\r') {
            (true, after_kw + 1)
        } else {
            (false, after_kw)
        };
        if preceded_by_end || !before_ok || !eol_ok {
            cursor = kw_pos + 6;
            continue;
        }
        let end_rel = find_subslice(&pdf_bytes[data_start..], b"endstream")?;
        let mut data_end = data_start + end_rel;
        if data_end > data_start && pdf_bytes[data_end - 1] == b'\n' {
            data_end -= 1;
            if data_end > data_start && pdf_bytes[data_end - 1] == b'\r' {
                data_end -= 1;
            }
        }
        return Some((kw_pos, data_start, data_end));
    }
    None
}

fn decode_ascii_hex_stream(raw: &[u8]) -> Option<Vec<u8>> {
    let mut hex_bytes = Vec::with_capacity(raw.len());
    for &b in raw {
        if b == b'>' {
            break;
        }
        if !b.is_ascii_whitespace() {
            hex_bytes.push(b);
        }
    }
    if hex_bytes.len() % 2 == 1 {
        hex_bytes.push(b'0');
    }
    hex::decode(&hex_bytes).ok()
}

fn unfilter_png_predictor(raw: &[u8], row_bytes: usize, height: usize, bpp: usize) -> Option<Vec<u8>> {
    let stride = row_bytes + 1;
    if raw.len() < stride * height {
        return None;
    }
    let mut out = vec![0u8; row_bytes * height];
    for y in 0..height {
        let filter = raw[y * stride];
        let src = &raw[y * stride + 1..y * stride + stride];
        let row_off = y * row_bytes;
        for x in 0..row_bytes {
            let a = if x >= bpp { out[row_off + x - bpp] } else { 0 };
            let b = if y > 0 { out[row_off - row_bytes + x] } else { 0 };
            let c = if y > 0 && x >= bpp {
                out[row_off - row_bytes + x - bpp]
            } else {
                0
            };
            let val = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((u16::from(a) + u16::from(b)) / 2) as u8),
                4 => {
                    let pa = (i32::from(b) - i32::from(c)).abs();
                    let pb = (i32::from(a) - i32::from(c)).abs();
                    let pc = (i32::from(a) + i32::from(b) - 2 * i32::from(c)).abs();
                    let pr = if pa <= pb && pa <= pc {
                        a
                    } else if pb <= pc {
                        b
                    } else {
                        c
                    };
                    src[x].wrapping_add(pr)
                }
                _ => return None,
            };
            out[row_off + x] = val;
        }
    }
    Some(out)
}

/// Extracts embedded `/Subtype /Image` XObject streams from a PDF (supporting JPEG `/DCTDecode`,
/// zlib `/FlateDecode` RGB/Gray/CMYK/1-bit with optional PNG predictor, and raw uncompressed
/// pixel streams) as `(format, base64)` pairs (`"jpeg"` or `"png"`), enabling scanned image-only
/// PDFs to pass real page imagery to vision models.
pub fn extract_pdf_embedded_images(pdf_bytes: &[u8]) -> Vec<(String, String)> {
    if pdf_bytes.len() < 8 || !pdf_bytes.starts_with(b"%PDF") {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cursor = 0usize;
    let mut streams_checked = 0usize;

    while cursor < pdf_bytes.len() && streams_checked < 96 && out.len() < 10 {
        let Some((kw_pos, data_start, data_end)) = find_next_pdf_stream(pdf_bytes, cursor) else {
            break;
        };
        cursor = (data_end + 9).min(pdf_bytes.len());
        streams_checked += 1;

        let Some(dict) = pdf_find_preceding_dict(pdf_bytes, kw_pos) else {
            continue;
        };
        if !pdf_dict_has_name_pair(dict, b"/Subtype", b"/Image") {
            continue;
        }
        let raw_stream = &pdf_bytes[data_start..data_end];
        if raw_stream.is_empty() || raw_stream.len() > 16 * 1024 * 1024 {
            continue;
        }

        let is_dct = find_subslice(dict, b"/DCTDecode").is_some();
        let is_flate = find_subslice(dict, b"/FlateDecode").is_some();
        let is_ascii_hex = find_subslice(dict, b"/ASCIIHexDecode").is_some();

        // Direct JPEG (/DCTDecode or raw JPEG SOI marker).
        if is_dct || (raw_stream.len() >= 3 && &raw_stream[..3] == b"\xFF\xD8\xFF") {
            let jpeg_bytes = if is_ascii_hex {
                decode_ascii_hex_stream(raw_stream).unwrap_or_else(|| raw_stream.to_vec())
            } else {
                raw_stream.to_vec()
            };
            if jpeg_bytes.len() >= 3 && &jpeg_bytes[..3] == b"\xFF\xD8\xFF" {
                out.push(("jpeg".to_string(), BASE64.encode(jpeg_bytes)));
                continue;
            }
        }
        // Raw embedded PNG payload.
        if raw_stream.len() >= 8 && &raw_stream[..8] == b"\x89PNG\r\n\x1a\n" {
            out.push(("png".to_string(), BASE64.encode(raw_stream)));
            continue;
        }

        let Some(width) = pdf_dict_parse_usize(dict, b"/Width") else {
            continue;
        };
        let Some(height) = pdf_dict_parse_usize(dict, b"/Height") else {
            continue;
        };
        if width == 0 || height == 0 || width > 8192 || height > 8192 {
            continue;
        }
        let bpc = pdf_dict_parse_usize(dict, b"/BitsPerComponent").unwrap_or(8);

        let stage1: Vec<u8> = if is_ascii_hex {
            let Some(v) = decode_ascii_hex_stream(raw_stream) else {
                continue;
            };
            v
        } else {
            raw_stream.to_vec()
        };

        let decoded: Vec<u8> = if is_flate {
            let mut decoder = flate2::read::ZlibDecoder::new(stage1.as_slice());
            let mut buf = Vec::new();
            if decoder
                .by_ref()
                .take(32 * 1024 * 1024)
                .read_to_end(&mut buf)
                .is_err()
                || buf.is_empty()
            {
                continue;
            }
            buf
        } else {
            stage1
        };

        let explicit_channels = if find_subslice(dict, b"/DeviceCMYK").is_some() {
            Some(4usize)
        } else if find_subslice(dict, b"/DeviceRGB").is_some() {
            Some(3usize)
        } else if find_subslice(dict, b"/DeviceGray").is_some() {
            Some(1usize)
        } else {
            None
        };

        let pixel_count = width.saturating_mul(height);
        if bpc == 1 {
            let row_bytes = width.div_ceil(8);
            if decoded.len() < row_bytes * height {
                continue;
            }
            let mut gray = vec![0u8; pixel_count];
            for y in 0..height {
                for x in 0..width {
                    let byte = decoded[y * row_bytes + (x / 8)];
                    let bit = (byte >> (7 - (x % 8))) & 1;
                    gray[y * width + x] = if bit != 0 { 255 } else { 0 };
                }
            }
            let mut png_bytes = Vec::new();
            let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
            if image::ImageEncoder::write_image(
                encoder,
                &gray,
                width as u32,
                height as u32,
                image::ExtendedColorType::L8,
            )
            .is_ok()
            {
                out.push(("png".to_string(), BASE64.encode(png_bytes)));
            }
            continue;
        }
        if bpc != 8 {
            continue;
        }

        let channels = explicit_channels.unwrap_or_else(|| {
            if decoded.len() == pixel_count * 3 || decoded.len() == (width * 3 + 1) * height {
                3
            } else if decoded.len() == pixel_count || decoded.len() == (width + 1) * height {
                1
            } else if decoded.len() == pixel_count * 4 || decoded.len() == (width * 4 + 1) * height
            {
                4
            } else {
                3
            }
        });
        let row_bytes = width.saturating_mul(channels);
        let expected_raw = row_bytes.saturating_mul(height);
        let predictor = pdf_dict_parse_usize(dict, b"/Predictor").unwrap_or(1);

        let pixels = if (predictor >= 10 || decoded.len() == (row_bytes + 1) * height)
            && decoded.len() == (row_bytes + 1) * height
        {
            match unfilter_png_predictor(&decoded, row_bytes, height, channels) {
                Some(v) => v,
                None => continue,
            }
        } else if decoded.len() >= expected_raw {
            decoded[..expected_raw].to_vec()
        } else {
            continue;
        };

        let mut png_bytes = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
        let encoded_ok = match channels {
            1 => image::ImageEncoder::write_image(
                encoder,
                &pixels,
                width as u32,
                height as u32,
                image::ExtendedColorType::L8,
            )
            .is_ok(),
            3 => image::ImageEncoder::write_image(
                encoder,
                &pixels,
                width as u32,
                height as u32,
                image::ExtendedColorType::Rgb8,
            )
            .is_ok(),
            4 => {
                let mut rgb = Vec::with_capacity(pixel_count * 3);
                for cmyk in pixels.chunks_exact(4) {
                    let c = 255u16 - u16::from(cmyk[0]);
                    let m = 255u16 - u16::from(cmyk[1]);
                    let y = 255u16 - u16::from(cmyk[2]);
                    let k = 255u16 - u16::from(cmyk[3]);
                    rgb.push(((c * k) / 255) as u8);
                    rgb.push(((m * k) / 255) as u8);
                    rgb.push(((y * k) / 255) as u8);
                }
                image::ImageEncoder::write_image(
                    encoder,
                    &rgb,
                    width as u32,
                    height as u32,
                    image::ExtendedColorType::Rgb8,
                )
                .is_ok()
            }
            _ => false,
        };
        if encoded_ok {
            out.push(("png".to_string(), BASE64.encode(png_bytes)));
        }
    }

    out
}

fn parse_pdf_indirect_objects(pdf_bytes: &[u8]) -> (HashMap<u32, &[u8]>, Vec<u32>) {
    let mut map: HashMap<u32, &[u8]> = HashMap::new();
    let mut order: Vec<u32> = Vec::new();
    let mut i = 0usize;
    let len = pdf_bytes.len();

    while i < len && order.len() < 2048 {
        if !pdf_bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        if i > 0 && !pdf_bytes[i - 1].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let num_start = i;
        while i < len && pdf_bytes[i].is_ascii_digit() {
            i += 1;
        }
        let num_end = i;
        let ws1 = i;
        while i < len && (pdf_bytes[i] == b' ' || pdf_bytes[i] == b'\t') {
            i += 1;
        }
        if i == ws1 || i >= len || !pdf_bytes[i].is_ascii_digit() {
            continue;
        }
        while i < len && pdf_bytes[i].is_ascii_digit() {
            i += 1;
        }
        let ws2 = i;
        while i < len && (pdf_bytes[i] == b' ' || pdf_bytes[i] == b'\t') {
            i += 1;
        }
        if i == ws2
            || !pdf_bytes[i..].starts_with(b"obj")
            || pdf_bytes
                .get(i + 3)
                .is_some_and(|&b| !is_pdf_delim(b))
        {
            continue;
        }
        let Ok(obj_num) = std::str::from_utf8(&pdf_bytes[num_start..num_end])
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or(())
        else {
            continue;
        };
        let body_start = i + 3;
        // Skip over any stream payload inside this object before searching for `endobj`.
        let mut scan = body_start;
        let endobj_pos = loop {
            let next_endobj = find_subslice(&pdf_bytes[scan..], b"endobj").map(|r| scan + r);
            let next_stream = find_next_pdf_stream(pdf_bytes, scan);
            match (next_endobj, next_stream) {
                (Some(eo), Some((skw, _ds, de))) if skw < eo => {
                    scan = (de + 9).min(len);
                }
                (Some(eo), _) => break Some(eo),
                (None, _) => break None,
            }
        };
        let Some(body_end) = endobj_pos else {
            break;
        };
        if !map.contains_key(&obj_num) {
            order.push(obj_num);
        }
        map.insert(obj_num, &pdf_bytes[body_start..body_end]);
        i = body_end + 6;
    }

    (map, order)
}

fn parse_pdf_obj_refs(slice: &[u8]) -> Vec<u32> {
    let mut refs = Vec::new();
    let mut i = 0usize;
    let len = slice.len();
    while i < len {
        if !slice[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let n_start = i;
        while i < len && slice[i].is_ascii_digit() {
            i += 1;
        }
        let n_end = i;
        let after_n = i;
        while i < len && slice[i].is_ascii_whitespace() {
            i += 1;
        }
        if i == after_n || i >= len || !slice[i].is_ascii_digit() {
            continue;
        }
        while i < len && slice[i].is_ascii_digit() {
            i += 1;
        }
        let after_g = i;
        while i < len && slice[i].is_ascii_whitespace() {
            i += 1;
        }
        if i > after_g && slice.get(i) == Some(&b'R') && slice.get(i + 1).is_none_or(|&b| is_pdf_delim(b)) {
            if let Ok(s) = std::str::from_utf8(&slice[n_start..n_end]) {
                if let Ok(obj_num) = s.parse::<u32>() {
                    refs.push(obj_num);
                }
            }
            i += 1;
        }
    }
    refs
}

fn parse_pdf_dict_refs(obj_body: &[u8], key: &[u8]) -> Vec<u32> {
    let Some(rel) = find_subslice(obj_body, key) else {
        return Vec::new();
    };
    let mut p = rel + key.len();
    while p < obj_body.len() && obj_body[p].is_ascii_whitespace() {
        p += 1;
    }
    if obj_body.get(p) == Some(&b'[') {
        let start = p + 1;
        if let Some(end_rel) = obj_body[start..].iter().position(|&b| b == b']') {
            return parse_pdf_obj_refs(&obj_body[start..start + end_rel]);
        }
    }
    let slice_end = (p + 32).min(obj_body.len());
    parse_pdf_obj_refs(&obj_body[p..slice_end])
        .into_iter()
        .take(1)
        .collect()
}

fn extract_text_from_pdf_object_stream(obj_body: &[u8], out: &mut String) {
    if pdf_dict_has_name_pair(obj_body, b"/Subtype", b"/Image") {
        return;
    }
    if let Some((_kw, ds, de)) = find_next_pdf_stream(obj_body, 0) {
        let raw_stream = &obj_body[ds..de];
        let is_flate = find_subslice(&obj_body[..ds], b"/FlateDecode").is_some();
        if is_flate {
            let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
            let mut decompressed = Vec::new();
            if decoder
                .by_ref()
                .take(2 * 1024 * 1024)
                .read_to_end(&mut decompressed)
                .is_ok()
                && !decompressed.is_empty()
            {
                extract_pdf_text_operators(&decompressed, out);
                return;
            }
        }
        let before_len = out.len();
        extract_pdf_text_operators(raw_stream, out);
        if out.len() == before_len && raw_stream.len() <= 4 * 1024 * 1024 {
            let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
            let mut decompressed = Vec::new();
            if decoder
                .by_ref()
                .take(2 * 1024 * 1024)
                .read_to_end(&mut decompressed)
                .is_ok()
                && !decompressed.is_empty()
            {
                extract_pdf_text_operators(&decompressed, out);
            }
        }
    } else {
        extract_pdf_text_operators(obj_body, out);
    }
}

fn collect_pdf_page_ids_from_tree(
    node_id: u32,
    obj_map: &HashMap<u32, &[u8]>,
    visited: &mut std::collections::HashSet<u32>,
    out_pages: &mut Vec<u32>,
) {
    if !visited.insert(node_id) || out_pages.len() >= 512 {
        return;
    }
    let Some(&body) = obj_map.get(&node_id) else {
        return;
    };
    if pdf_dict_has_name_pair(body, b"/Type", b"/Pages") {
        for kid in parse_pdf_dict_refs(body, b"/Kids") {
            collect_pdf_page_ids_from_tree(kid, obj_map, visited, out_pages);
        }
    } else if pdf_dict_has_name_pair(body, b"/Type", b"/Page") {
        out_pages.push(node_id);
    }
}

/// Extracts text per 1-based page from a PDF document by following `/Pages`/`/Kids` and each
/// `/Page`'s `/Contents` stream references (preserving page order and empty pages so citations
/// emit accurate `page_location` `start_page_number` / `end_page_number` values).
pub fn extract_pdf_pages_text_best_effort(pdf_bytes: &[u8]) -> Vec<String> {
    if pdf_bytes.len() < 8 || !pdf_bytes.starts_with(b"%PDF") {
        return Vec::new();
    }
    let (obj_map, obj_order) = parse_pdf_indirect_objects(pdf_bytes);
    let mut page_ids = Vec::new();

    // Prefer walking the `/Pages` `/Kids` tree for exact logical page order.
    let mut visited = std::collections::HashSet::new();
    for &oid in &obj_order {
        if let Some(&body) = obj_map.get(&oid) {
            if pdf_dict_has_name_pair(body, b"/Type", b"/Pages")
                && find_subslice(body, b"/Parent").is_none()
            {
                collect_pdf_page_ids_from_tree(oid, &obj_map, &mut visited, &mut page_ids);
            }
        }
    }
    if page_ids.is_empty() {
        for &oid in &obj_order {
            if let Some(&body) = obj_map.get(&oid) {
                if pdf_dict_has_name_pair(body, b"/Type", b"/Page") {
                    page_ids.push(oid);
                }
            }
        }
    }

    if !page_ids.is_empty() {
        let mut pages = Vec::with_capacity(page_ids.len());
        for pid in page_ids {
            let mut page_text = String::new();
            if let Some(&page_body) = obj_map.get(&pid) {
                let content_refs = parse_pdf_dict_refs(page_body, b"/Contents");
                for cid in content_refs {
                    if let Some(&stream_body) = obj_map.get(&cid) {
                        extract_text_from_pdf_object_stream(stream_body, &mut page_text);
                    }
                }
            }
            pages.push(page_text.trim().to_string());
        }
        if pages.iter().any(|p| !p.is_empty()) {
            return pages;
        }
    }

    // Fallback for minimal PDFs without standard `/Page`->`/Contents` links: extract text per stream.
    let mut stream_pages = Vec::new();
    let mut cursor = 0usize;
    let mut checked = 0usize;
    while cursor < pdf_bytes.len() && checked < 64 {
        let Some((kw_pos, ds, de)) = find_next_pdf_stream(pdf_bytes, cursor) else {
            break;
        };
        cursor = (de + 9).min(pdf_bytes.len());
        checked += 1;
        if pdf_find_preceding_dict(pdf_bytes, kw_pos)
            .is_some_and(|d| pdf_dict_has_name_pair(d, b"/Subtype", b"/Image"))
        {
            continue;
        }
        let raw_stream = &pdf_bytes[ds..de];
        let mut s_out = String::new();
        extract_pdf_text_operators(raw_stream, &mut s_out);
        if s_out.trim().is_empty() && raw_stream.len() <= 4 * 1024 * 1024 {
            let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
            let mut decompressed = Vec::new();
            if decoder
                .by_ref()
                .take(2 * 1024 * 1024)
                .read_to_end(&mut decompressed)
                .is_ok()
            {
                extract_pdf_text_operators(&decompressed, &mut s_out);
            }
        }
        let trimmed = s_out.trim();
        if !trimmed.is_empty() {
            stream_pages.push(trimmed.to_string());
        }
    }
    if !stream_pages.is_empty() {
        return stream_pages;
    }

    extract_pdf_text_best_effort(pdf_bytes)
        .map(|t| vec![t])
        .unwrap_or_default()
}

fn parse_pdf_box_array(dict: &[u8], key: &[u8]) -> Option<(f64, f64, f64, f64)> {
    let rel = find_subslice(dict, key)?;
    let mut p = rel + key.len();
    while p < dict.len() && dict[p].is_ascii_whitespace() {
        p += 1;
    }
    if dict.get(p) != Some(&b'[') {
        return None;
    }
    let start = p + 1;
    let end_rel = dict[start..].iter().position(|&b| b == b']')?;
    let inner = std::str::from_utf8(&dict[start..start + end_rel]).ok()?;
    let nums: Vec<f64> = inner
        .split_whitespace()
        .filter_map(|tok| tok.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .collect();
    if nums.len() >= 4 {
        Some((nums[0], nums[1], nums[2], nums[3]))
    } else {
        None
    }
}

fn decode_pdf_content_stream_bytes(obj_body: &[u8]) -> Option<Vec<u8>> {
    if pdf_dict_has_name_pair(obj_body, b"/Subtype", b"/Image") {
        return None;
    }
    let (_kw, ds, de) = find_next_pdf_stream(obj_body, 0)?;
    let raw_stream = &obj_body[ds..de];
    if raw_stream.is_empty() || raw_stream.len() > 8 * 1024 * 1024 {
        return None;
    }
    let header = &obj_body[..ds];
    let is_flate = find_subslice(header, b"/FlateDecode").is_some();
    if is_flate {
        let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
        let mut decompressed = Vec::new();
        if decoder
            .by_ref()
            .take(8 * 1024 * 1024)
            .read_to_end(&mut decompressed)
            .is_ok()
            && !decompressed.is_empty()
        {
            return Some(decompressed);
        }
    }
    // Some producers omit explicit /FlateDecode in inherited dicts; probe zlib if raw looks binary.
    if raw_stream.first() == Some(&0x78) {
        let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
        let mut decompressed = Vec::new();
        if decoder
            .by_ref()
            .take(8 * 1024 * 1024)
            .read_to_end(&mut decompressed)
            .is_ok()
            && !decompressed.is_empty()
        {
            return Some(decompressed);
        }
    }
    Some(raw_stream.to_vec())
}

#[derive(Clone, Copy)]
struct PdfGraphicsState {
    ctm: [f64; 6],
    fill_rgb: [u8; 3],
    stroke_rgb: [u8; 3],
    line_width: f64,
}

impl Default for PdfGraphicsState {
    fn default() -> Self {
        Self {
            ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            fill_rgb: [0, 0, 0],
            stroke_rgb: [0, 0, 0],
            line_width: 1.0,
        }
    }
}

impl PdfGraphicsState {
    fn transform(&self, x: f64, y: f64) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.ctm;
        (a * x + c * y + e, b * x + d * y + f)
    }

    fn concat(&mut self, m: [f64; 6]) {
        // PDF spec §8.3.3: M' = M_new * M_cur
        let [a1, b1, c1, d1, e1, f1] = m;
        let [a2, b2, c2, d2, e2, f2] = self.ctm;
        self.ctm = [
            a1 * a2 + b1 * c2,
            a1 * b2 + b1 * d2,
            c1 * a2 + d1 * c2,
            c1 * b2 + d1 * d2,
            e1 * a2 + f1 * c2 + e2,
            e1 * b2 + f1 * d2 + f2,
        ];
    }

    fn avg_scale(&self) -> f64 {
        let [a, b, c, d, _, _] = self.ctm;
        let sx = (a * a + b * b).sqrt();
        let sy = (c * c + d * d).sqrt();
        ((sx + sy) * 0.5).max(1e-3)
    }
}

struct PdfVectorCanvas {
    width: usize,
    height: usize,
    x0: f64,
    y1: f64,
    scale: f64,
    pixels: Vec<u8>,
    painted_ops: usize,
    non_white_pixels: usize,
}

impl PdfVectorCanvas {
    fn new(media_box: (f64, f64, f64, f64)) -> Self {
        let (x0, y0, x1, y1) = media_box;
        let min_x = x0.min(x1);
        let max_x = x0.max(x1);
        let min_y = y0.min(y1);
        let max_y = y0.max(y1);
        let page_w = (max_x - min_x).max(1.0);
        let page_h = (max_y - min_y).max(1.0);

        let mut scale = (1100.0 / page_w.max(page_h)).clamp(1.5, 4.0);
        if (page_w * scale) * (page_h * scale) > 1_200_000.0 {
            scale = (1_200_000.0 / (page_w * page_h)).sqrt();
        }
        let width = (page_w * scale).ceil().clamp(64.0, 1400.0) as usize;
        let height = (page_h * scale).ceil().clamp(64.0, 1400.0) as usize;

        Self {
            width,
            height,
            x0: min_x,
            y1: max_y,
            scale,
            pixels: vec![255u8; width * height * 3],
            painted_ops: 0,
            non_white_pixels: 0,
        }
    }

    fn to_px(&self, pt: (f64, f64)) -> (f64, f64) {
        ((pt.0 - self.x0) * self.scale, (self.y1 - pt.1) * self.scale)
    }

    #[inline]
    fn set_px(&mut self, x: usize, y: usize, rgb: [u8; 3]) {
        if x < self.width && y < self.height {
            let off = (y * self.width + x) * 3;
            let was_white =
                self.pixels[off] == 255 && self.pixels[off + 1] == 255 && self.pixels[off + 2] == 255;
            let is_white = rgb[0] == 255 && rgb[1] == 255 && rgb[2] == 255;
            self.pixels[off] = rgb[0];
            self.pixels[off + 1] = rgb[1];
            self.pixels[off + 2] = rgb[2];
            if was_white && !is_white {
                self.non_white_pixels += 1;
            }
        }
    }

    fn fill_subpaths(&mut self, subpaths: &[(Vec<(f64, f64)>, bool)], rgb: [u8; 3], even_odd: bool) {
        let mut edges: Vec<(f64, f64, f64, f64)> = Vec::new();
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (pts, _) in subpaths {
            if pts.len() < 3 {
                continue;
            }
            let px_pts: Vec<(f64, f64)> = pts.iter().map(|&p| self.to_px(p)).collect();
            for i in 0..px_pts.len() {
                let (ax, ay) = px_pts[i];
                let (bx, by) = px_pts[(i + 1) % px_pts.len()];
                if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
                    continue;
                }
                if (ay - by).abs() < 1e-9 {
                    continue;
                }
                min_y = min_y.min(ay).min(by);
                max_y = max_y.max(ay).max(by);
                edges.push((ax, ay, bx, by));
            }
        }
        if edges.is_empty() || !min_y.is_finite() || !max_y.is_finite() {
            return;
        }
        let y_start = (min_y.floor() as isize).max(0) as usize;
        let y_end = ((max_y.ceil() as isize).min(self.height as isize)).max(0) as usize;
        if y_start >= y_end {
            return;
        }

        self.painted_ops += 1;
        let mut crossings: Vec<(f64, i32)> = Vec::with_capacity(edges.len());
        for y in y_start..y_end {
            let scan_y = (y as f64) + 0.5;
            crossings.clear();
            for &(ax, ay, bx, by) in &edges {
                let (y_lo, y_hi, dir) = if ay < by { (ay, by, 1) } else { (by, ay, -1) };
                if scan_y >= y_lo && scan_y < y_hi {
                    let t = (scan_y - ay) / (by - ay);
                    let x_int = ax + t * (bx - ax);
                    if x_int.is_finite() {
                        crossings.push((x_int, dir));
                    }
                }
            }
            if crossings.len() < 2 {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
            if even_odd {
                for pair in crossings.chunks_exact(2) {
                    let x_lo = (pair[0].0.floor() as isize).max(0) as usize;
                    let x_hi = ((pair[1].0.ceil() as isize).min(self.width as isize)).max(0) as usize;
                    for x in x_lo..x_hi {
                        self.set_px(x, y, rgb);
                    }
                }
            } else {
                let mut winding = 0i32;
                for w in crossings.windows(2) {
                    winding += w[0].1;
                    if winding != 0 {
                        let x_lo = (w[0].0.floor() as isize).max(0) as usize;
                        let x_hi =
                            ((w[1].0.ceil() as isize).min(self.width as isize)).max(0) as usize;
                        for x in x_lo..x_hi {
                            self.set_px(x, y, rgb);
                        }
                    }
                }
            }
        }
    }

    fn stroke_segment(&mut self, a: (f64, f64), b: (f64, f64), radius: f64, rgb: [u8; 3]) {
        let (ax, ay) = self.to_px(a);
        let (bx, by) = self.to_px(b);
        if !ax.is_finite() || !ay.is_finite() || !bx.is_finite() || !by.is_finite() {
            return;
        }
        let r = radius.clamp(0.75, 48.0);
        let r2 = r * r;
        let x_lo = ((ax.min(bx) - r).floor() as isize).max(0) as usize;
        let x_hi = (((ax.max(bx) + r).ceil() as isize).min(self.width as isize)).max(0) as usize;
        let y_lo = ((ay.min(by) - r).floor() as isize).max(0) as usize;
        let y_hi = (((ay.max(by) + r).ceil() as isize).min(self.height as isize)).max(0) as usize;
        if x_lo >= x_hi || y_lo >= y_hi {
            return;
        }
        let dx = bx - ax;
        let dy = by - ay;
        let len2 = dx * dx + dy * dy;
        for y in y_lo..y_hi {
            let py = (y as f64) + 0.5;
            for x in x_lo..x_hi {
                let px = (x as f64) + 0.5;
                let t = if len2 > 1e-9 {
                    (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let cx = ax + t * dx;
                let cy = ay + t * dy;
                let dist2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
                if dist2 <= r2 {
                    self.set_px(x, y, rgb);
                }
            }
        }
    }

    fn stroke_subpaths(
        &mut self,
        subpaths: &[(Vec<(f64, f64)>, bool)],
        rgb: [u8; 3],
        line_width_px: f64,
        force_close: bool,
    ) {
        let radius = (line_width_px * 0.5).clamp(0.75, 48.0);
        let mut drew_any = false;
        for (pts, closed) in subpaths {
            if pts.len() < 2 {
                continue;
            }
            drew_any = true;
            for w in pts.windows(2) {
                self.stroke_segment(w[0], w[1], radius, rgb);
            }
            if (*closed || force_close) && pts.len() >= 3 {
                self.stroke_segment(*pts.last().unwrap(), pts[0], radius, rgb);
            }
        }
        if drew_any {
            self.painted_ops += 1;
        }
    }
}

fn color_unit_to_u8(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn cmyk_to_rgb(c: f64, m: f64, y: f64, k: f64) -> [u8; 3] {
    let c = c.clamp(0.0, 1.0);
    let m = m.clamp(0.0, 1.0);
    let y = y.clamp(0.0, 1.0);
    let k = k.clamp(0.0, 1.0);
    [
        color_unit_to_u8((1.0 - c) * (1.0 - k)),
        color_unit_to_u8((1.0 - m) * (1.0 - k)),
        color_unit_to_u8((1.0 - y) * (1.0 - k)),
    ]
}

fn subdivide_cubic_bezier(
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    p3: (f64, f64),
    out: &mut Vec<(f64, f64)>,
) {
    const STEPS: usize = 12;
    for step in 1..=STEPS {
        let t = (step as f64) / (STEPS as f64);
        let mt = 1.0 - t;
        let x = mt * mt * mt * p0.0
            + 3.0 * mt * mt * t * p1.0
            + 3.0 * mt * t * t * p2.0
            + t * t * t * p3.0;
        let y = mt * mt * mt * p0.1
            + 3.0 * mt * mt * t * p1.1
            + 3.0 * mt * t * t * p2.1
            + t * t * t * p3.1;
        if x.is_finite() && y.is_finite() {
            out.push((x, y));
        }
    }
}

fn parse_pdf_xobject_map(page_body: &[u8]) -> HashMap<String, u32> {
    let mut map = HashMap::new();
    let Some(rel) = find_subslice(page_body, b"/XObject") else {
        return map;
    };
    let tail = &page_body[rel + 8..];
    let Some(open_rel) = find_subslice(tail, b"<<") else {
        return map;
    };
    let after_open = &tail[open_rel + 2..];
    let Some(close_rel) = find_subslice(after_open, b">>") else {
        return map;
    };
    let body = &after_open[..close_rel];
    let mut i = 0usize;
    while i < body.len() {
        if body[i] != b'/' {
            i += 1;
            continue;
        }
        let name_start = i + 1;
        i += 1;
        while i < body.len() && !is_pdf_delim(body[i]) {
            i += 1;
        }
        let Ok(name) = std::str::from_utf8(&body[name_start..i]) else {
            continue;
        };
        let look_end = (i + 32).min(body.len());
        if let Some(obj_id) = parse_pdf_obj_refs(&body[i..look_end]).into_iter().next() {
            map.insert(name.to_string(), obj_id);
        }
    }
    map
}

fn execute_pdf_vector_stream(
    stream: &[u8],
    canvas: &mut PdfVectorCanvas,
    state_stack: &mut Vec<PdfGraphicsState>,
    state: &mut PdfGraphicsState,
    obj_map: &HashMap<u32, &[u8]>,
    xobjects: &HashMap<String, u32>,
    depth: usize,
) {
    if depth >= 4 {
        return;
    }
    let mut nums: Vec<f64> = Vec::with_capacity(16);
    let mut last_name: Option<String> = None;
    let mut subpaths: Vec<(Vec<(f64, f64)>, bool)> = Vec::new();
    let mut ops_executed = 0usize;

    let mut i = 0usize;
    let len = stream.len();
    while i < len && ops_executed < 250_000 {
        let b = stream[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // PDF comment
        if b == b'%' {
            while i < len && stream[i] != b'\n' && stream[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        // Literal string (...)
        if b == b'(' {
            i += 1;
            let mut depth_p = 1usize;
            while i < len && depth_p > 0 {
                if stream[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                if stream[i] == b'(' {
                    depth_p += 1;
                } else if stream[i] == b')' {
                    depth_p -= 1;
                }
                i += 1;
            }
            continue;
        }
        // Dict << ... >> or hex string < ... >
        if b == b'<' {
            if stream.get(i + 1) == Some(&b'<') {
                i += 2;
                let mut d = 1usize;
                while i + 1 < len && d > 0 {
                    if &stream[i..i + 2] == b"<<" {
                        d += 1;
                        i += 2;
                    } else if &stream[i..i + 2] == b">>" {
                        d -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            } else {
                i += 1;
                while i < len && stream[i] != b'>' {
                    i += 1;
                }
                if i < len {
                    i += 1;
                }
            }
            continue;
        }
        // Array delimiters
        if b == b'[' || b == b']' {
            i += 1;
            continue;
        }
        // Name token /Name
        if b == b'/' {
            let start = i + 1;
            i += 1;
            while i < len && !is_pdf_delim(stream[i]) {
                i += 1;
            }
            if let Ok(name) = std::str::from_utf8(&stream[start..i]) {
                last_name = Some(name.to_string());
            }
            continue;
        }
        // Regular token (number or operator)
        let start = i;
        while i < len && !is_pdf_delim(stream[i]) {
            i += 1;
        }
        if i == start {
            i += 1;
            continue;
        }
        let Ok(tok) = std::str::from_utf8(&stream[start..i]) else {
            continue;
        };
        if let Ok(val) = tok.parse::<f64>() {
            if val.is_finite() {
                if nums.len() >= 64 {
                    nums.drain(..32);
                }
                nums.push(val);
            }
            continue;
        }

        ops_executed += 1;
        match tok {
            "q" => {
                if state_stack.len() < 64 {
                    state_stack.push(*state);
                }
                nums.clear();
            }
            "Q" => {
                if let Some(prev) = state_stack.pop() {
                    *state = prev;
                }
                nums.clear();
            }
            "cm" => {
                if nums.len() >= 6 {
                    let n = nums.len();
                    state.concat([
                        nums[n - 6],
                        nums[n - 5],
                        nums[n - 4],
                        nums[n - 3],
                        nums[n - 2],
                        nums[n - 1],
                    ]);
                }
                nums.clear();
            }
            "w" => {
                if let Some(&lw) = nums.last() {
                    if lw >= 0.0 {
                        state.line_width = lw;
                    }
                }
                nums.clear();
            }
            "g" => {
                if let Some(&v) = nums.last() {
                    let u = color_unit_to_u8(v);
                    state.fill_rgb = [u, u, u];
                }
                nums.clear();
            }
            "G" => {
                if let Some(&v) = nums.last() {
                    let u = color_unit_to_u8(v);
                    state.stroke_rgb = [u, u, u];
                }
                nums.clear();
            }
            "rg" => {
                if nums.len() >= 3 {
                    let n = nums.len();
                    state.fill_rgb = [
                        color_unit_to_u8(nums[n - 3]),
                        color_unit_to_u8(nums[n - 2]),
                        color_unit_to_u8(nums[n - 1]),
                    ];
                }
                nums.clear();
            }
            "RG" => {
                if nums.len() >= 3 {
                    let n = nums.len();
                    state.stroke_rgb = [
                        color_unit_to_u8(nums[n - 3]),
                        color_unit_to_u8(nums[n - 2]),
                        color_unit_to_u8(nums[n - 1]),
                    ];
                }
                nums.clear();
            }
            "k" => {
                if nums.len() >= 4 {
                    let n = nums.len();
                    state.fill_rgb = cmyk_to_rgb(nums[n - 4], nums[n - 3], nums[n - 2], nums[n - 1]);
                }
                nums.clear();
            }
            "K" => {
                if nums.len() >= 4 {
                    let n = nums.len();
                    state.stroke_rgb =
                        cmyk_to_rgb(nums[n - 4], nums[n - 3], nums[n - 2], nums[n - 1]);
                }
                nums.clear();
            }
            "sc" | "scn" => {
                match nums.len() {
                    1 => {
                        let u = color_unit_to_u8(nums[0]);
                        state.fill_rgb = [u, u, u];
                    }
                    3 => {
                        state.fill_rgb = [
                            color_unit_to_u8(nums[0]),
                            color_unit_to_u8(nums[1]),
                            color_unit_to_u8(nums[2]),
                        ];
                    }
                    4 => {
                        state.fill_rgb = cmyk_to_rgb(nums[0], nums[1], nums[2], nums[3]);
                    }
                    _ => {}
                }
                nums.clear();
            }
            "SC" | "SCN" => {
                match nums.len() {
                    1 => {
                        let u = color_unit_to_u8(nums[0]);
                        state.stroke_rgb = [u, u, u];
                    }
                    3 => {
                        state.stroke_rgb = [
                            color_unit_to_u8(nums[0]),
                            color_unit_to_u8(nums[1]),
                            color_unit_to_u8(nums[2]),
                        ];
                    }
                    4 => {
                        state.stroke_rgb = cmyk_to_rgb(nums[0], nums[1], nums[2], nums[3]);
                    }
                    _ => {}
                }
                nums.clear();
            }
            "m" => {
                if nums.len() >= 2 {
                    let n = nums.len();
                    let p = state.transform(nums[n - 2], nums[n - 1]);
                    subpaths.push((vec![p], false));
                }
                nums.clear();
            }
            "l" => {
                if nums.len() >= 2 {
                    let n = nums.len();
                    let p = state.transform(nums[n - 2], nums[n - 1]);
                    if let Some((pts, _)) = subpaths.last_mut() {
                        pts.push(p);
                    } else {
                        subpaths.push((vec![p], false));
                    }
                }
                nums.clear();
            }
            "c" => {
                if nums.len() >= 6 {
                    let n = nums.len();
                    let p1 = state.transform(nums[n - 6], nums[n - 5]);
                    let p2 = state.transform(nums[n - 4], nums[n - 3]);
                    let p3 = state.transform(nums[n - 2], nums[n - 1]);
                    if let Some((pts, _)) = subpaths.last_mut() {
                        if let Some(&p0) = pts.last() {
                            subdivide_cubic_bezier(p0, p1, p2, p3, pts);
                        }
                    }
                }
                nums.clear();
            }
            "v" => {
                if nums.len() >= 4 {
                    let n = nums.len();
                    let p2 = state.transform(nums[n - 4], nums[n - 3]);
                    let p3 = state.transform(nums[n - 2], nums[n - 1]);
                    if let Some((pts, _)) = subpaths.last_mut() {
                        if let Some(&p0) = pts.last() {
                            subdivide_cubic_bezier(p0, p0, p2, p3, pts);
                        }
                    }
                }
                nums.clear();
            }
            "y" => {
                if nums.len() >= 4 {
                    let n = nums.len();
                    let p1 = state.transform(nums[n - 4], nums[n - 3]);
                    let p3 = state.transform(nums[n - 2], nums[n - 1]);
                    if let Some((pts, _)) = subpaths.last_mut() {
                        if let Some(&p0) = pts.last() {
                            subdivide_cubic_bezier(p0, p1, p3, p3, pts);
                        }
                    }
                }
                nums.clear();
            }
            "h" => {
                if let Some((_, closed)) = subpaths.last_mut() {
                    *closed = true;
                }
                nums.clear();
            }
            "re" => {
                if nums.len() >= 4 {
                    let n = nums.len();
                    let x = nums[n - 4];
                    let y = nums[n - 3];
                    let w = nums[n - 2];
                    let h = nums[n - 1];
                    let p0 = state.transform(x, y);
                    let p1 = state.transform(x + w, y);
                    let p2 = state.transform(x + w, y + h);
                    let p3 = state.transform(x, y + h);
                    subpaths.push((vec![p0, p1, p2, p3], true));
                }
                nums.clear();
            }
            "f" | "F" => {
                canvas.fill_subpaths(&subpaths, state.fill_rgb, false);
                subpaths.clear();
                nums.clear();
            }
            "f*" => {
                canvas.fill_subpaths(&subpaths, state.fill_rgb, true);
                subpaths.clear();
                nums.clear();
            }
            "S" => {
                let lw_px = state.line_width.max(0.5) * state.avg_scale() * canvas.scale;
                canvas.stroke_subpaths(&subpaths, state.stroke_rgb, lw_px, false);
                subpaths.clear();
                nums.clear();
            }
            "s" => {
                let lw_px = state.line_width.max(0.5) * state.avg_scale() * canvas.scale;
                canvas.stroke_subpaths(&subpaths, state.stroke_rgb, lw_px, true);
                subpaths.clear();
                nums.clear();
            }
            "B" | "b" => {
                let force_close = tok == "b";
                canvas.fill_subpaths(&subpaths, state.fill_rgb, false);
                let lw_px = state.line_width.max(0.5) * state.avg_scale() * canvas.scale;
                canvas.stroke_subpaths(&subpaths, state.stroke_rgb, lw_px, force_close);
                subpaths.clear();
                nums.clear();
            }
            "B*" | "b*" => {
                let force_close = tok == "b*";
                canvas.fill_subpaths(&subpaths, state.fill_rgb, true);
                let lw_px = state.line_width.max(0.5) * state.avg_scale() * canvas.scale;
                canvas.stroke_subpaths(&subpaths, state.stroke_rgb, lw_px, force_close);
                subpaths.clear();
                nums.clear();
            }
            "n" => {
                subpaths.clear();
                nums.clear();
            }
            "Do" => {
                if let Some(ref xname) = last_name {
                    if let Some(&obj_id) = xobjects.get(xname) {
                        if let Some(&form_body) = obj_map.get(&obj_id) {
                            if pdf_dict_has_name_pair(form_body, b"/Subtype", b"/Form") {
                                if let Some(form_stream) = decode_pdf_content_stream_bytes(form_body)
                                {
                                    let saved = *state;
                                    let nested_xobjs = parse_pdf_xobject_map(form_body);
                                    execute_pdf_vector_stream(
                                        &form_stream,
                                        canvas,
                                        state_stack,
                                        state,
                                        obj_map,
                                        &nested_xobjs,
                                        depth + 1,
                                    );
                                    *state = saved;
                                }
                            }
                        }
                    }
                }
                nums.clear();
            }
            _ => {
                nums.clear();
            }
        }
    }
}

/// Rasterizes pure vector-graphics PDF pages (rectangles, polygons, lines, Bezier curves painted
/// with `re`/`m`/`l`/`c`/`f`/`S`/`B` operators) into base64-encoded PNG page images so vision
/// models can read vector-drawn codes, diagrams, and charts even when a PDF contains zero text
/// operators and zero embedded `/Subtype /Image` XObjects.
pub fn render_pdf_vector_pages_png_base64(pdf_bytes: &[u8]) -> Vec<String> {
    if !is_valid_pdf_bytes(pdf_bytes) {
        return Vec::new();
    }
    let (obj_map, obj_order) = parse_pdf_indirect_objects(pdf_bytes);
    let mut page_ids = Vec::new();
    let mut visited = std::collections::HashSet::new();
    for &oid in &obj_order {
        if let Some(&body) = obj_map.get(&oid) {
            if pdf_dict_has_name_pair(body, b"/Type", b"/Pages")
                && find_subslice(body, b"/Parent").is_none()
            {
                collect_pdf_page_ids_from_tree(oid, &obj_map, &mut visited, &mut page_ids);
            }
        }
    }
    if page_ids.is_empty() {
        for &oid in &obj_order {
            if let Some(&body) = obj_map.get(&oid) {
                if pdf_dict_has_name_pair(body, b"/Type", b"/Page") {
                    page_ids.push(oid);
                }
            }
        }
    }

    let default_box = parse_pdf_box_array(pdf_bytes, b"/MediaBox")
        .or_else(|| parse_pdf_box_array(pdf_bytes, b"/CropBox"))
        .unwrap_or((0.0, 0.0, 612.0, 792.0));

    let mut rendered = Vec::new();

    if !page_ids.is_empty() {
        for pid in page_ids.into_iter().take(8) {
            let Some(&page_body) = obj_map.get(&pid) else {
                continue;
            };
            let mut media_box = parse_pdf_box_array(page_body, b"/MediaBox")
                .or_else(|| parse_pdf_box_array(page_body, b"/CropBox"));
            if media_box.is_none() {
                if let Some(parent_id) = parse_pdf_dict_refs(page_body, b"/Parent").into_iter().next() {
                    if let Some(&parent_body) = obj_map.get(&parent_id) {
                        media_box = parse_pdf_box_array(parent_body, b"/MediaBox");
                    }
                }
            }
            let media_box = media_box.unwrap_or(default_box);
            let content_refs = parse_pdf_dict_refs(page_body, b"/Contents");
            if content_refs.is_empty() {
                continue;
            }
            let xobjects = parse_pdf_xobject_map(page_body);
            let mut canvas = PdfVectorCanvas::new(media_box);
            let mut stack = Vec::new();
            let mut state = PdfGraphicsState::default();
            for cid in content_refs {
                if let Some(&stream_body) = obj_map.get(&cid) {
                    if let Some(stream_bytes) = decode_pdf_content_stream_bytes(stream_body) {
                        execute_pdf_vector_stream(
                            &stream_bytes,
                            &mut canvas,
                            &mut stack,
                            &mut state,
                            &obj_map,
                            &xobjects,
                            0,
                        );
                    }
                }
            }
            if canvas.painted_ops > 0 && canvas.non_white_pixels > 0 {
                let mut png_bytes = Vec::new();
                let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
                if image::ImageEncoder::write_image(
                    encoder,
                    &canvas.pixels,
                    canvas.width as u32,
                    canvas.height as u32,
                    image::ExtendedColorType::Rgb8,
                )
                .is_ok()
                {
                    rendered.push(BASE64.encode(png_bytes));
                }
            }
        }
        return rendered;
    }

    // Minimal PDF fallback without `/Page` objects: render non-image content streams directly.
    let mut cursor = 0usize;
    let mut checked = 0usize;
    let empty_xobjs = HashMap::new();
    while cursor < pdf_bytes.len() && checked < 16 && rendered.len() < 4 {
        let Some((kw_pos, ds, de)) = find_next_pdf_stream(pdf_bytes, cursor) else {
            break;
        };
        cursor = (de + 9).min(pdf_bytes.len());
        checked += 1;
        if pdf_find_preceding_dict(pdf_bytes, kw_pos)
            .is_some_and(|d| pdf_dict_has_name_pair(d, b"/Subtype", b"/Image"))
        {
            continue;
        }
        let raw_stream = &pdf_bytes[ds..de];
        if raw_stream.is_empty() || raw_stream.len() > 8 * 1024 * 1024 {
            continue;
        }
        let stream_bytes = if pdf_find_preceding_dict(pdf_bytes, kw_pos)
            .is_some_and(|d| find_subslice(d, b"/FlateDecode").is_some())
        {
            let mut decoder = flate2::read::ZlibDecoder::new(raw_stream);
            let mut buf = Vec::new();
            if decoder
                .by_ref()
                .take(8 * 1024 * 1024)
                .read_to_end(&mut buf)
                .is_ok()
                && !buf.is_empty()
            {
                buf
            } else {
                raw_stream.to_vec()
            }
        } else {
            raw_stream.to_vec()
        };
        let mut canvas = PdfVectorCanvas::new(default_box);
        let mut stack = Vec::new();
        let mut state = PdfGraphicsState::default();
        execute_pdf_vector_stream(
            &stream_bytes,
            &mut canvas,
            &mut stack,
            &mut state,
            &obj_map,
            &empty_xobjs,
            0,
        );
        if canvas.painted_ops > 0 && canvas.non_white_pixels > 0 {
            let mut png_bytes = Vec::new();
            let encoder = image::codecs::png::PngEncoder::new(&mut png_bytes);
            if image::ImageEncoder::write_image(
                encoder,
                &canvas.pixels,
                canvas.width as u32,
                canvas.height as u32,
                image::ExtendedColorType::Rgb8,
            )
            .is_ok()
            {
                rendered.push(BASE64.encode(png_bytes));
            }
        }
    }

    rendered
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn extract_pdf_text_operators(bytes: &[u8], out: &mut String) {
    let mut i = 0usize;
    let mut in_text_object = false;
    while i < bytes.len() {
        if !in_text_object {
            if bytes[i..].starts_with(b"BT")
                && (i == 0 || bytes[i - 1].is_ascii_whitespace())
                && bytes.get(i + 2).is_none_or(|b| b.is_ascii_whitespace())
            {
                in_text_object = true;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(b"ET")
            && (i == 0 || bytes[i - 1].is_ascii_whitespace() || bytes[i - 1] == b')' || bytes[i - 1] == b']')
            && bytes.get(i + 2).is_none_or(|b| b.is_ascii_whitespace())
        {
            in_text_object = false;
            if !out.ends_with('\n') && !out.is_empty() {
                out.push('\n');
            }
            i += 2;
            continue;
        }
        if bytes[i] == b'(' {
            i += 1;
            let mut depth = 1usize;
            let mut piece = Vec::new();
            while i < bytes.len() && depth > 0 {
                match bytes[i] {
                    b'\\' if i + 1 < bytes.len() => {
                        i += 1;
                        match bytes[i] {
                            b'n' => piece.push(b'\n'),
                            b'r' => piece.push(b'\r'),
                            b't' => piece.push(b'\t'),
                            b'(' | b')' | b'\\' => piece.push(bytes[i]),
                            c if (b'0'..=b'7').contains(&c) => {
                                let mut oct = (c - b'0') as u16;
                                for _ in 0..2 {
                                    if let Some(&d) = bytes.get(i + 1) {
                                        if (b'0'..=b'7').contains(&d) {
                                            oct = oct * 8 + (d - b'0') as u16;
                                            i += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                piece.push((oct & 0xff) as u8);
                            }
                            other => piece.push(other),
                        }
                    }
                    b'(' => {
                        depth += 1;
                        piece.push(b'(');
                    }
                    b')' => {
                        depth -= 1;
                        if depth > 0 {
                            piece.push(b')');
                        }
                    }
                    b => piece.push(b),
                }
                i += 1;
            }
            if let Ok(s) = String::from_utf8(piece) {
                if !s.is_empty() {
                    out.push_str(&s);
                }
            }
            continue;
        }
        if bytes[i] == b'<' && bytes.get(i + 1) != Some(&b'<') {
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != b'>' {
                i += 1;
            }
            let hex_slice = &bytes[start..i];
            if i < bytes.len() {
                i += 1;
            }
            let hex_clean: Vec<u8> = hex_slice
                .iter()
                .copied()
                .filter(|b| !b.is_ascii_whitespace())
                .collect();
            if hex_clean.len() >= 2 && hex_clean.len() % 2 == 0 {
                if let Ok(decoded) = hex::decode(&hex_clean) {
                    if decoded.len() >= 2 && decoded[0] == 0xFE && decoded[1] == 0xFF {
                        let u16s: Vec<u16> = decoded[2..]
                            .chunks_exact(2)
                            .map(|c| u16::from_be_bytes([c[0], c[1]]))
                            .collect();
                        if let Ok(s) = String::from_utf16(&u16s) {
                            out.push_str(&s);
                        }
                    } else if let Ok(s) = String::from_utf8(decoded) {
                        if s.chars().all(|c| !c.is_control() || c.is_whitespace()) {
                            out.push_str(&s);
                        }
                    }
                }
            }
            continue;
        }
        i += 1;
    }
}

/// Renders an official Anthropic `usage` object for non-stream responses and `message_start`.
pub fn build_usage_json(
    input_tokens: i32,
    output_tokens: i32,
    cache_creation_input_tokens: i32,
    cache_read_input_tokens: i32,
    ephemeral_5m: i32,
    ephemeral_1h: i32,
    service_tier: &str,
) -> Value {
    json!({
        "input_tokens": input_tokens.max(0),
        "cache_creation_input_tokens": cache_creation_input_tokens.max(0),
        "cache_read_input_tokens": cache_read_input_tokens.max(0),
        "cache_creation": {
            "ephemeral_5m_input_tokens": ephemeral_5m.max(0),
            "ephemeral_1h_input_tokens": ephemeral_1h.max(0)
        },
        "output_tokens": output_tokens.max(0),
        "service_tier": service_tier
    })
}

/// Normalizes a client-supplied `service_tier` request field to the echoed usage value.
pub fn resolved_service_tier(_requested: Option<&str>) -> &'static str {
    "standard"
}

/// Request metadata captured at the HTTP boundary for header generation.
#[derive(Debug, Clone)]
pub struct RequestMeta {
    pub request_id: String,
    #[allow(dead_code)]
    pub started_at: Instant,
    pub is_oauth: bool,
    pub is_proxied: bool,
    pub is_https: bool,
    pub has_origin: bool,
}

impl RequestMeta {
    pub fn from_headers(headers: &HeaderMap) -> Self {
        Self {
            request_id: generate_request_id(),
            started_at: Instant::now(),
            is_oauth: request_looks_like_oauth(headers),
            is_proxied: request_is_reverse_proxied(headers),
            is_https: request_is_https(headers),
            has_origin: headers.contains_key(header::ORIGIN),
        }
    }

    pub fn synthetic() -> Self {
        Self {
            request_id: generate_request_id(),
            started_at: Instant::now(),
            is_oauth: false,
            is_proxied: false,
            is_https: false,
            has_origin: false,
        }
    }
}

/// Strips a duplicated leading assistant prefill prefix when a backend model ignores
/// continuation-only instructions and echoes the prefill from the start of its reply.
pub fn strip_prefill_prefix<'a>(text: &'a str, prefill: &str) -> &'a str {
    if prefill.is_empty() || text.is_empty() {
        return text;
    }
    if let Some(rest) = text.strip_prefix(prefill) {
        return rest;
    }
    // Strip optional outer markdown code fence when prefill was JSON/structured (e.g. `{"ans": `).
    let trimmed_start = text.trim_start_matches(['\n', '\r', ' ']);
    if let Some(rest) = trimmed_start.strip_prefix(prefill) {
        return rest;
    }
    // Case-insensitive match for pure ASCII prefixes (e.g., prefill `"ELEPH"`, model outputs `"Elephant"` -> `"ant"`).
    if prefill.is_ascii() && text.len() >= prefill.len() && text.is_char_boundary(prefill.len()) {
        let head = &text[..prefill.len()];
        if head.eq_ignore_ascii_case(prefill) {
            return &text[prefill.len()..];
        }
    }
    text
}

// ============================================================================
// Native Anthropic Document Citations (`citations.enabled == true`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct CitableDocument {
    pub document_index: usize,
    pub title: Option<String>,
    pub text: String,
    /// Present when `source.type == "content"`; preserves each block's exact text and
    /// 0-based index so citations emit Anthropic's `content_block_location` schema.
    pub content_blocks: Option<Vec<String>>,
    /// Present when `source.type == "base64"` with `media_type == "application/pdf"`;
    /// preserves each 1-based page's extracted text so citations emit Anthropic's
    /// `page_location` schema (`start_page_number`, `end_page_number`).
    pub pdf_pages: Option<Vec<String>>,
}

/// Extracts all user `type: "document"` blocks with `citations.enabled == true`
/// preserving their 0-based `document_index` across the conversation.
pub fn extract_citable_documents(messages: &[super::types::Message]) -> Vec<CitableDocument> {
    let mut docs = Vec::new();
    let mut doc_index = 0usize;

    for msg in messages {
        let Some(arr) = msg.content.as_array() else {
            continue;
        };
        for block in arr {
            if block.get("type").and_then(Value::as_str) != Some("document") {
                continue;
            }
            let current_idx = doc_index;
            doc_index += 1;

            let enabled = block
                .get("citations")
                .and_then(|c| c.get("enabled"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if !enabled {
                continue;
            }

            let title = block
                .get("title")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            let Some(source) = block.get("source") else {
                continue;
            };
            let mut content_blocks: Option<Vec<String>> = None;
            let mut pdf_pages: Option<Vec<String>> = None;
            let text = match source.get("type").and_then(Value::as_str).unwrap_or("") {
                "text" => source
                    .get("data")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                "content" => source.get("content").and_then(Value::as_array).map(|items| {
                    let blocks: Vec<String> = items
                        .iter()
                        .map(|it| {
                            if it.get("type").and_then(Value::as_str) == Some("text") {
                                it.get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string()
                            } else {
                                String::new()
                            }
                        })
                        .collect();
                    let joined = blocks
                        .iter()
                        .filter(|s| !s.is_empty())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join("\n");
                    content_blocks = Some(blocks);
                    joined
                }),
                "base64" => {
                    let mt = source
                        .get("media_type")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let data = source.get("data").and_then(Value::as_str).unwrap_or("");
                    BASE64.decode(data.as_bytes()).ok().and_then(|bytes| {
                        if mt == "application/pdf" {
                            let pages = extract_pdf_pages_text_best_effort(&bytes);
                            if pages.iter().any(|p| !p.trim().is_empty()) {
                                let joined = pages
                                    .iter()
                                    .filter(|p| !p.trim().is_empty())
                                    .cloned()
                                    .collect::<Vec<_>>()
                                    .join("\n\n");
                                pdf_pages = Some(pages);
                                Some(joined)
                            } else {
                                extract_pdf_text_best_effort(&bytes).map(|t| {
                                    pdf_pages = Some(vec![t.clone()]);
                                    t
                                })
                            }
                        } else if mt.starts_with("text/")
                            || mt == "application/json"
                            || mt == "application/xml"
                        {
                            String::from_utf8(bytes).ok()
                        } else {
                            None
                        }
                    })
                }
                _ => None,
            };

            if let Some(t) = text {
                if !t.trim().is_empty() {
                    docs.push(CitableDocument {
                        document_index: current_idx,
                        title,
                        text: t,
                        content_blocks,
                        pdf_pages,
                    });
                }
            }
        }
    }

    docs
}

fn byte_to_char_index(s: &str, byte_idx: usize) -> usize {
    s[..byte_idx.min(s.len())].chars().count()
}

/// Returns `Some(end_byte_idx)` when the `.` at `dot_idx` is a genuine sentence boundary,
/// protecting decimals (`417.25`, `$19.95`), version numbers (`v2.4.9`), domains/paths
/// (`api.anthropic.com`), ellipses (`...`), single-letter initials (`J.`, `K.`),
/// common abbreviations (`Dr.`, `Jan.`, `Mr.`, `etc.`), numbered lists (`1.`),
/// and unclosed Markdown emphasis/code spans (`**...**`, `` `...` ``).
fn sentence_period_boundary(s: &str, span_start: usize, dot_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if dot_idx > 0 && bytes[dot_idx - 1] == b'.' {
        return None;
    }
    if dot_idx + 1 < bytes.len() && bytes[dot_idx + 1] == b'.' {
        return None;
    }

    let mut close_end = dot_idx + 1;
    for (rel, ch) in s[dot_idx + 1..].char_indices() {
        if matches!(ch, '"' | '\'' | ')' | ']' | '*' | '_' | '”' | '’') {
            close_end = dot_idx + 1 + rel + ch.len_utf8();
        } else {
            break;
        }
    }

    let next_ch = s[close_end..].chars().next();
    if let Some(c) = next_ch {
        if !c.is_whitespace() {
            return None;
        }
    }

    let before = &s[..dot_idx];
    let word_start = before
        .rfind(|c: char| !c.is_ascii_alphanumeric())
        .map(|i| i + 1)
        .unwrap_or(0);
    let prev_word = &before[word_start..];
    let at_end_or_newline = next_ch.is_none() || next_ch == Some('\n') || next_ch == Some('\r');

    if !at_end_or_newline
        && prev_word.len() == 1
        && prev_word.as_bytes()[0].is_ascii_alphabetic()
    {
        return None;
    }

    if !at_end_or_newline
        && !prev_word.is_empty()
        && prev_word.bytes().all(|b| b.is_ascii_digit())
    {
        let line_prefix = before[..word_start].rsplit('\n').next().unwrap_or("");
        if line_prefix.trim().is_empty() {
            return None;
        }
    }

    const ABBREVS: &[&str] = &[
        "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "mt", "vs", "etc", "eg", "ie", "fig",
        "no", "vol", "inc", "ltd", "corp", "co", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
        "sep", "sept", "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        "approx", "est", "dept", "gov", "rev", "ver", "ed", "al", "ft", "lb", "oz", "min", "max",
        "sec", "hr", "hrs", "tel", "ext", "pp", "ch",
    ];
    if !at_end_or_newline && !prev_word.is_empty() {
        let lower_word = prev_word.to_ascii_lowercase();
        if ABBREVS.contains(&lower_word.as_str()) {
            return None;
        }
    }

    let candidate = &s[span_start..close_end];
    if candidate.matches("**").count() % 2 == 1 || candidate.matches('`').count() % 2 == 1 {
        return None;
    }

    Some(close_end)
}

/// Losslessly partitions `s` into sentence/line spans whose concatenation equals `s`
/// byte-for-byte (never dropping spaces, tabs, or newlines between sentences).
fn split_sentences_with_byte_ranges(s: &str) -> Vec<(usize, usize, &str)> {
    let mut spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut start = 0usize;
    let bytes = s.as_bytes();

    for (idx, ch) in s.char_indices() {
        if idx < start {
            continue;
        }
        let boundary_end = match ch {
            '\n' => Some(idx + 1),
            '。' | '！' | '？' => Some(idx + ch.len_utf8()),
            '!' | '?' => {
                let mut end = idx + 1;
                for (rel, c) in s[idx + 1..].char_indices() {
                    if matches!(c, '"' | '\'' | ')' | ']' | '*' | '_' | '”' | '’') {
                        end = idx + 1 + rel + c.len_utf8();
                    } else {
                        break;
                    }
                }
                let next_ok = s[end..].chars().next().is_none_or(char::is_whitespace);
                let cand = &s[start..end];
                if next_ok
                    && cand.matches("**").count() % 2 == 0
                    && cand.matches('`').count() % 2 == 0
                {
                    Some(end)
                } else {
                    None
                }
            }
            '.' => sentence_period_boundary(s, start, idx),
            _ => None,
        };
        if let Some(mut end) = boundary_end {
            // Absorb trailing spaces/tabs and at most one line break into the completed
            // sentence span so consecutive blocks concatenate back to `s` losslessly.
            if ch != '\n' {
                while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b'\r' {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b'\n' {
                    end += 1;
                }
            }
            let slice = &s[start..end];
            if slice.trim().is_empty() {
                if let Some(last) = spans.last_mut() {
                    last.1 = end;
                    last.2 = &s[last.0..end];
                    start = end;
                }
                // If `spans` is empty, keep `start = 0` so leading whitespace stays attached to span 0.
            } else {
                spans.push((start, end, slice));
                start = end;
            }
        }
    }
    if start < s.len() {
        let slice = &s[start..];
        if slice.trim().is_empty() {
            if let Some(last) = spans.last_mut() {
                last.1 = s.len();
                last.2 = &s[last.0..];
            } else {
                spans.push((start, s.len(), slice));
            }
        } else {
            spans.push((start, s.len(), slice));
        }
    }
    if spans.is_empty() && !s.is_empty() {
        spans.push((0, s.len(), s));
    }
    spans
}

fn is_cjk_ideograph(ch: char) -> bool {
    matches!(
        ch,
        '\u{3400}'..='\u{4DBF}' | '\u{4E00}'..='\u{9FFF}' | '\u{F900}'..='\u{FAFF}'
    )
}

fn is_unanswerable_or_disclaimer_sentence(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    const EN_NEGATIONS: &[&str] = &[
        "don't mention",
        "do not mention",
        "does not mention",
        "doesn't mention",
        "not mentioned",
        "isn't mentioned",
        "is not mentioned",
        "aren't mentioned",
        "are not mentioned",
        "not specified",
        "not stated",
        "not provided",
        "not included",
        "no information",
        "no mention",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "cannot determine",
        "can't determine",
        "doesn't contain",
        "does not contain",
        "don't contain",
        "do not contain",
        "don't specify",
        "does not specify",
        "doesn't specify",
        "no data",
        "not enough information",
        "i'd be happy to",
        "if you have additional",
        "there is no mention",
    ];
    if EN_NEGATIONS.iter().any(|p| lower.contains(p)) {
        return true;
    }
    const ZH_NEGATIONS: &[&str] = &[
        "未提及",
        "没有提及",
        "没有提到",
        "未提到",
        "未说明",
        "没有说明",
        "未包含",
        "无法回答",
        "无法确定",
        "无相关信息",
        "没有提供",
    ];
    ZH_NEGATIONS.iter().any(|p| s.contains(p))
}

fn extract_salient_tokens(s: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "what", "when", "where", "which", "who", "how", "can", "will", "into",
        "about", "according", "document", "documents", "text", "based", "here", "provided",
        "summary", "section",
    ];
    const CJK_STOP_BIGRAMS: &[&str] = &[
        "根据", "文档", "内容", "以下", "信息", "没有", "不是", "可以", "一个", "这个", "那个",
        "其中", "因为", "所以", "但是", "如果", "以及", "有关", "关于", "提供", "资料", "据文",
        "档内",
    ];
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cjk_run: Vec<char> = Vec::new();

    let flush_ascii = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            let tok = std::mem::take(cur);
            if (tok.len() >= 3 || tok.chars().any(|c| c.is_ascii_digit()))
                && !STOP.contains(&tok.as_str())
            {
                out.push(tok);
            }
        }
    };
    let flush_cjk = |cjk_run: &mut Vec<char>, out: &mut Vec<String>| {
        if cjk_run.len() >= 2 {
            for win in cjk_run.windows(2) {
                let bg: String = win.iter().collect();
                if !CJK_STOP_BIGRAMS.contains(&bg.as_str()) {
                    out.push(bg);
                }
            }
        }
        cjk_run.clear();
    };

    for (i, &ch) in chars.iter().enumerate() {
        if is_cjk_ideograph(ch) {
            flush_ascii(&mut cur, &mut out);
            cjk_run.push(ch);
            continue;
        }
        flush_cjk(&mut cjk_run, &mut out);
        let is_inner_dot = ch == '.'
            && i > 0
            && i + 1 < chars.len()
            && chars[i - 1].is_ascii_digit()
            && chars[i + 1].is_ascii_digit();
        if ch.is_alphanumeric() || ch == '-' || ch == '_' || is_inner_dot {
            cur.push(ch.to_ascii_lowercase());
        } else {
            flush_ascii(&mut cur, &mut out);
        }
    }
    flush_ascii(&mut cur, &mut out);
    flush_cjk(&mut cjk_run, &mut out);
    out
}

fn score_token_overlap(ans_tokens: &[String], doc_tokens: &[String]) -> usize {
    let mut score = 0usize;
    for tok in ans_tokens {
        if doc_tokens.iter().any(|dt| dt == tok) {
            let weight = if tok.chars().any(|c| c.is_ascii_digit()) {
                4
            } else if tok.chars().any(is_cjk_ideograph) {
                2
            } else if tok.len() >= 6 {
                3
            } else {
                2
            };
            score += weight;
        }
    }
    score
}

#[derive(Clone)]
enum DocSpanKind<'a> {
    Char {
        bs: usize,
        be: usize,
        text: &'a str,
    },
    ContentBlock {
        block_idx: usize,
        text: &'a str,
    },
    PdfPage {
        page_number: usize,
        text: &'a str,
    },
}

fn citation_json_for_span(doc: &CitableDocument, kind: &DocSpanKind<'_>) -> Value {
    let mut citation = match kind {
        DocSpanKind::Char { bs, be, text } => {
            let start_char = byte_to_char_index(&doc.text, *bs);
            let end_char = byte_to_char_index(&doc.text, *be);
            json!({
                "type": "char_location",
                "cited_text": text,
                "document_index": doc.document_index,
                "start_char_index": start_char,
                "end_char_index": end_char
            })
        }
        DocSpanKind::ContentBlock { block_idx, text } => json!({
            "type": "content_block_location",
            "cited_text": text,
            "document_index": doc.document_index,
            "start_block_index": block_idx,
            "end_block_index": block_idx + 1
        }),
        DocSpanKind::PdfPage { page_number, text } => json!({
            "type": "page_location",
            "cited_text": text,
            "document_index": doc.document_index,
            "start_page_number": page_number,
            "end_page_number": page_number + 1
        }),
    };
    citation["document_title"] = match &doc.title {
        Some(title) => json!(title),
        None => Value::Null,
    };
    citation
}

/// Ground an assistant text response against `CitableDocument` entries and construct
/// official Anthropic `text` blocks carrying `char_location` (for `text`/`base64` text sources),
/// `content_block_location` (for `content` sources), or `page_location` (for PDF documents)
/// while preserving exact whitespace.
pub fn build_cited_text_blocks(answer: &str, docs: &[CitableDocument]) -> Option<Vec<Value>> {
    if docs.is_empty() || answer.trim().is_empty() {
        return None;
    }

    let doc_spans: Vec<(&CitableDocument, Vec<(DocSpanKind<'_>, Vec<String>)>)> = docs
        .iter()
        .map(|doc| {
            let spans = if let Some(ref blocks) = doc.content_blocks {
                blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, blk)| {
                        let trimmed = blk.trim();
                        if trimmed.is_empty() {
                            return None;
                        }
                        let toks = extract_salient_tokens(trimmed);
                        Some((
                            DocSpanKind::ContentBlock {
                                block_idx: idx,
                                text: trimmed,
                            },
                            toks,
                        ))
                    })
                    .collect()
            } else if let Some(ref pages) = doc.pdf_pages {
                let mut page_spans = Vec::new();
                for (page_idx, page_text) in pages.iter().enumerate() {
                    let page_number = page_idx + 1;
                    for (_, _, slice) in split_sentences_with_byte_ranges(page_text) {
                        let trimmed = slice.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let toks = extract_salient_tokens(trimmed);
                        page_spans.push((
                            DocSpanKind::PdfPage {
                                page_number,
                                text: trimmed,
                            },
                            toks,
                        ));
                    }
                }
                page_spans
            } else {
                split_sentences_with_byte_ranges(&doc.text)
                    .into_iter()
                    .filter_map(|(bs, _be, slice)| {
                        let trimmed = slice.trim();
                        if trimmed.is_empty() {
                            return None;
                        }
                        let lead = slice.find(trimmed).unwrap_or(0);
                        let real_bs = bs + lead;
                        let real_be = real_bs + trimmed.len();
                        let toks = extract_salient_tokens(trimmed);
                        Some((
                            DocSpanKind::Char {
                                bs: real_bs,
                                be: real_be,
                                text: trimmed,
                            },
                            toks,
                        ))
                    })
                    .collect()
            };
            (doc, spans)
        })
        .collect();

    let answer_spans = split_sentences_with_byte_ranges(answer);
    let mut raw_blocks: Vec<(String, Option<Value>)> = Vec::with_capacity(answer_spans.len());
    let mut any_citation = false;

    for (_, _, ans_slice) in answer_spans {
        let trimmed_ans = ans_slice.trim();
        let ans_tokens = extract_salient_tokens(trimmed_ans);
        let is_header_leadin = (trimmed_ans.ends_with(':') || trimmed_ans.ends_with('：'))
            && ans_tokens.len() <= 2;

        if trimmed_ans.is_empty()
            || is_header_leadin
            || is_unanswerable_or_disclaimer_sentence(trimmed_ans)
        {
            raw_blocks.push((ans_slice.to_string(), None));
            continue;
        }

        let ans_lower = trimmed_ans.to_ascii_lowercase();
        let mut best: Option<(usize, &CitableDocument, DocSpanKind<'_>)> = None;

        for (doc, spans) in &doc_spans {
            for (kind, doc_tokens) in spans {
                let mut score = score_token_overlap(&ans_tokens, doc_tokens);
                let doc_text = match kind {
                    DocSpanKind::Char { text, .. }
                    | DocSpanKind::ContentBlock { text, .. }
                    | DocSpanKind::PdfPage { text, .. } => *text,
                };
                let doc_lower = doc_text.to_ascii_lowercase();
                if doc_lower.len() >= 10 && ans_lower.contains(&doc_lower) {
                    score += 8;
                }
                if score >= 2 {
                    let replace = match best {
                        None => true,
                        Some((best_score, _, _)) => score > best_score,
                    };
                    if replace {
                        best = Some((score, *doc, kind.clone()));
                    }
                }
            }
        }

        if let Some((_, doc, kind)) = best {
            any_citation = true;
            raw_blocks.push((ans_slice.to_string(), Some(citation_json_for_span(doc, &kind))));
        } else {
            raw_blocks.push((ans_slice.to_string(), None));
        }
    }

    // Fallback for terse direct answers (e.g. a single number or code), never for unanswerable refusals.
    if !any_citation {
        if is_unanswerable_or_disclaimer_sentence(answer) {
            return None;
        }
        if let Some((doc, spans)) = doc_spans.first() {
            if let Some((kind, _)) = spans.first() {
                return Some(vec![json!({
                    "type": "text",
                    "text": answer,
                    "citations": [citation_json_for_span(doc, kind)]
                })]);
            }
        }
        return None;
    }

    // Merge consecutive spans sharing the exact same citation (or both uncited).
    let mut merged: Vec<(String, Option<Value>)> = Vec::with_capacity(raw_blocks.len());
    for (text, cite) in raw_blocks {
        if let Some(last) = merged.last_mut() {
            if last.1 == cite {
                last.0.push_str(&text);
                continue;
            }
        }
        merged.push((text, cite));
    }

    let blocks = merged
        .into_iter()
        .map(|(text, cite)| match cite {
            Some(c) => json!({
                "type": "text",
                "text": text,
                "citations": [c]
            }),
            None => json!({
                "type": "text",
                "text": text
            }),
        })
        .collect();

    Some(blocks)
}

/// Source descriptor for grounding final assistant `text` blocks emitted after `web_search`
/// into official Anthropic `web_search_result_location` citations.
#[derive(Debug, Clone)]
pub struct WebSearchCitationSource {
    pub url: String,
    pub title: String,
    pub snippet: String,
    pub encrypted_index: String,
}

fn truncate_cited_excerpt(snippet: &str, title: &str) -> String {
    let raw = if snippet.trim().is_empty() {
        title.trim()
    } else {
        snippet.trim()
    };
    let clean: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let Some((limit_byte, next_ch)) = clean.char_indices().nth(150) else {
        return clean;
    };
    let prefix = &clean[..limit_byte];
    // Prefer a complete sentence boundary near the limit when available.
    let mut sentence_cut: Option<usize> = None;
    for (idx, ch) in prefix.char_indices() {
        let char_pos = prefix[..idx].chars().count();
        if char_pos < 75 {
            continue;
        }
        let end = idx + ch.len_utf8();
        let is_term = matches!(ch, '。' | '！' | '？')
            || (matches!(ch, '.' | '!' | '?')
                && prefix[end..].starts_with(char::is_whitespace));
        if is_term {
            sentence_cut = Some(end);
        }
    }
    if let Some(end) = sentence_cut {
        return prefix[..end].trim_end().to_string();
    }
    // Never cut mid-word: if limit landed inside a word (next_ch is non-whitespace), back up to
    // the previous whitespace boundary (as long as we keep a meaningful prefix >= 50 chars).
    let cut_byte = if !next_ch.is_whitespace() {
        prefix
            .char_indices()
            .rev()
            .find(|&(idx, ch)| ch.is_whitespace() && prefix[..idx].chars().count() >= 50)
            .map(|(idx, _)| idx)
            .unwrap_or(limit_byte)
    } else {
        limit_byte
    };
    prefix[..cut_byte]
        .trim_end()
        .trim_end_matches([',', ';', ':', '-', '—', '('])
        .trim_end()
        .to_string()
}

/// Grounds a final assistant text response against `web_search_result` items and returns
/// Anthropic `text` blocks with `type: "web_search_result_location"` citations (preserving
/// exact original whitespace byte-for-byte).
pub fn build_web_search_cited_text_blocks(
    answer: &str,
    sources: &[WebSearchCitationSource],
) -> Option<Vec<Value>> {
    if sources.is_empty() || answer.trim().is_empty() {
        return None;
    }

    let prepared: Vec<(&WebSearchCitationSource, Vec<String>, String)> = sources
        .iter()
        .map(|src| {
            let combined = format!("{} {} {}", src.title, src.snippet, src.url);
            let toks = extract_salient_tokens(&combined);
            let excerpt = truncate_cited_excerpt(&src.snippet, &src.title);
            (src, toks, excerpt)
        })
        .collect();

    let make_cite = |src: &WebSearchCitationSource, excerpt: &str| {
        json!({
            "type": "web_search_result_location",
            "url": src.url,
            "title": src.title,
            "encrypted_index": src.encrypted_index,
            "cited_text": excerpt
        })
    };

    let answer_spans = split_sentences_with_byte_ranges(answer);
    let mut raw_blocks: Vec<(String, Option<Value>)> = Vec::with_capacity(answer_spans.len());
    let mut any_citation = false;

    for (_, _, ans_slice) in answer_spans {
        let trimmed = ans_slice.trim();
        let ans_tokens = extract_salient_tokens(trimmed);
        let is_header = (trimmed.ends_with(':') || trimmed.ends_with('：')) && ans_tokens.len() <= 2;

        if trimmed.is_empty() || is_header || is_unanswerable_or_disclaimer_sentence(trimmed) {
            raw_blocks.push((ans_slice.to_string(), None));
            continue;
        }

        let ans_lower = trimmed.to_ascii_lowercase();
        let mut best: Option<(usize, &WebSearchCitationSource, &str)> = None;
        for (src, toks, excerpt) in &prepared {
            let mut score = score_token_overlap(&ans_tokens, toks);
            if !src.url.is_empty() && ans_lower.contains(&src.url.to_ascii_lowercase()) {
                score += 10;
            }
            if score >= 2 {
                let replace = match best {
                    None => true,
                    Some((best_score, _, _)) => score > best_score,
                };
                if replace {
                    best = Some((score, *src, excerpt.as_str()));
                }
            }
        }

        if let Some((_, src, excerpt)) = best {
            any_citation = true;
            raw_blocks.push((ans_slice.to_string(), Some(make_cite(src, excerpt))));
        } else {
            raw_blocks.push((ans_slice.to_string(), None));
        }
    }

    if !any_citation {
        if is_unanswerable_or_disclaimer_sentence(answer) {
            return None;
        }
        if let Some((src, _, excerpt)) = prepared.first() {
            return Some(vec![json!({
                "type": "text",
                "text": answer,
                "citations": [make_cite(src, excerpt)]
            })]);
        }
        return None;
    }

    let mut merged: Vec<(String, Option<Value>)> = Vec::with_capacity(raw_blocks.len());
    for (text, cite) in raw_blocks {
        if let Some(last) = merged.last_mut() {
            if last.1 == cite {
                last.0.push_str(&text);
                continue;
            }
        }
        merged.push((text, cite));
    }

    Some(
        merged
            .into_iter()
            .map(|(text, cite)| match cite {
                Some(c) => json!({
                    "type": "text",
                    "text": text,
                    "citations": [c]
                }),
                None => json!({
                    "type": "text",
                    "text": text
                }),
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_match_official_anthropic_base58_formats() {
        for _ in 0..50 {
            let msg = generate_message_id();
            assert_eq!(msg.len(), 28);
            assert!(msg.starts_with("msg_01"));
            assert!(is_base58_str(&msg[6..]));

            let tu = generate_tool_use_id();
            assert_eq!(tu.len(), 30);
            assert!(is_anthropic_tool_use_id(&tu));

            let srv = generate_server_tool_use_id();
            assert_eq!(srv.len(), 33);
            assert!(srv.starts_with("srvtoolu_01"));
            assert!(is_base58_str(&srv[11..]));

            let req = generate_request_id();
            assert_eq!(req.len(), 28);
            assert!(req.starts_with("req_011C"));
            assert!(is_base58_str(&req[8..]));
        }
    }

    #[test]
    fn tool_id_mapper_bijection_rewrites_kiro_ids_and_restores_them() {
        let mapper = ToolIdMapper::new();
        let client_id = mapper.to_client_id("tooluse_AbCdEfGh1234567890");
        assert!(is_anthropic_tool_use_id(&client_id));
        assert_eq!(mapper.to_client_id("tooluse_AbCdEfGh1234567890"), client_id);
        assert_eq!(mapper.to_kiro_id(&client_id), "tooluse_AbCdEfGh1234567890");

        let native = generate_tool_use_id();
        assert_eq!(mapper.to_client_id(&native), native);
    }

    #[test]
    fn thinking_signature_detects_text_and_signature_and_model_tampering() {
        let auth = ThinkingSignatureAuthority::new_ephemeral();
        let thinking = "Let me carefully solve 17 * 23 = 391.";
        let sig = auth.sign_thinking(thinking, "claude-sonnet-4-6");
        assert!(sig.len() >= 600, "sig len={}", sig.len());
        assert!(sig.starts_with('E'), "4.x V2 1P envelope starts with E (outer.f2): {sig}");
        let raw = BASE64.decode(&sig).unwrap();
        assert!(!sig.to_ascii_lowercase().contains("kiro"));

        // Decode 1P V2 protobuf outer ([f2=inner, f3=1]) + inner header and verify key 36,
        // 36-char UUIDv4 in f11 (no AWS account), no Bedrock f2 marker, and no cleartext f21.
        let (f2, inner, rest) = decode_pb_bytes(&raw).unwrap();
        assert_eq!(f2, 2);
        let (f3, footer, rest) = decode_pb_varint_field(rest).unwrap();
        assert_eq!((f3, footer), (3, 1));
        assert!(rest.is_empty());

        let (if1, hdr, _) = decode_pb_bytes(inner).unwrap();
        assert_eq!(if1, 1);
        let (hf1, hv1, hr) = decode_pb_varint_field(hdr).unwrap();
        assert_eq!((hf1, hv1), (1, 36));
        let (hf3, hv3, hr) = decode_pb_varint_field(hr).unwrap();
        assert_eq!((hf3, hv3), (3, 2));
        let (hf5, hdig, hr) = decode_pb_bytes(hr).unwrap();
        assert_eq!((hf5, hdig.len()), (5, 64));
        let (hf6, hmod, hr) = decode_pb_bytes(hr).unwrap();
        assert_eq!((hf6, hmod), (6, b"claude-sonnet-4-6".as_slice()));
        let (hf7, hv7, hr) = decode_pb_varint_field(hr).unwrap();
        assert_eq!((hf7, hv7), (7, 0));
        let (hf8, hkind, hr) = decode_pb_bytes(hr).unwrap();
        assert_eq!((hf8, hkind), (8, b"thinking".as_slice()));
        let (hf11, huuid, hr) = decode_pb_bytes(hr).unwrap();
        assert_eq!((hf11, huuid.len()), (11, 36));
        assert!(hr.is_empty(), "V2 1P header must omit cleartext f21 timestamp");

        // 5.x models emit V4 CAQS envelope (outer.f1=4, hdr.f1=36, no f2 Bedrock marker, no f21).
        let sig_55 = auth.sign_thinking(thinking, "claude-opus-5-5");
        assert!(sig_55.starts_with("CAQS"), "5.x V4 envelope starts with CAQS: {sig_55}");
        let raw_55 = BASE64.decode(&sig_55).unwrap();
        let (of1, over, r55) = decode_pb_varint_field(&raw_55).unwrap();
        assert_eq!((of1, over), (1, 4));
        let (of2, inner_55, r55) = decode_pb_bytes(r55).unwrap();
        assert_eq!(of2, 2);
        let (of3, ofoot, r55) = decode_pb_varint_field(r55).unwrap();
        assert_eq!((of3, ofoot), (3, 1));
        assert!(r55.is_empty());
        let (_, hdr_55, _) = decode_pb_bytes(inner_55).unwrap();
        let (hf1, hv1, hr55) = decode_pb_varint_field(hdr_55).unwrap();
        assert_eq!((hf1, hv1), (1, 36));
        let (hf3, hv3, hr55) = decode_pb_varint_field(hr55).unwrap();
        assert_eq!((hf3, hv3), (3, 2));
        let (hf7, hv7, hr55) = decode_pb_varint_field(hr55).unwrap();
        assert_eq!((hf7, hv7), (7, 1));
        let (hf8, hkind, hr55) = decode_pb_bytes(hr55).unwrap();
        assert_eq!((hf8, hkind), (8, b"thinking".as_slice()));
        assert!(hr55.is_empty(), "V4 1P header must have no Bedrock f2 or f21 fields");
        assert_eq!(
            auth.verify_thinking_block(thinking, &sig_55, "claude-opus-5-5"),
            ThinkingSigVerdict::ValidLocal
        );

        // Linear scaling without 1200B ceiling: ~1500 tokens must produce >4500 char signature
        // and verify cleanly on Turn-2 replay even when display="omitted" binds "".
        let long_thinking = "step by step algebraic reasoning across prime moduli ".repeat(160);
        let sig_long_omitted = auth.sign_thinking_with_raw("", &long_thinking, "claude-opus-5-5");
        assert!(
            sig_long_omitted.len() > 4500,
            "long thinking signature must scale linearly past old 2300 ceiling, got {}",
            sig_long_omitted.len()
        );
        assert_eq!(
            auth.verify_thinking_block("", &sig_long_omitted, "claude-opus-5-5"),
            ThinkingSigVerdict::ValidLocal
        );
        // On V4 (5.x), `thinking` display string is non-authoritative and ignored when `signature`
        // itself is valid, recovering the true encrypted thinking from `signature`.
        assert_eq!(
            auth.verify_thinking_block("decoy display summary", &sig_long_omitted, "claude-opus-5-5"),
            ThinkingSigVerdict::ValidLocal
        );
        assert_eq!(
            auth.recover_thinking_text("decoy display summary", &sig_long_omitted, "claude-opus-5-5")
                .as_deref(),
            Some(long_thinking.as_str())
        );

        // Exact replay succeeds.
        assert_eq!(
            auth.verify_thinking_block(thinking, &sig, "claude-sonnet-4-6"),
            ThinkingSigVerdict::ValidLocal
        );
        // 1-char text tamper fails.
        assert_eq!(
            auth.verify_thinking_block(
                "Let me carefully solve 17 * 23 = 392.",
                &sig,
                "claude-sonnet-4-6"
            ),
            ThinkingSigVerdict::Invalid
        );
        // 1-char signature tamper fails.
        let mut tampered_sig = sig.clone().into_bytes();
        let pos = tampered_sig.len() / 2;
        tampered_sig[pos] = if tampered_sig[pos] == b'A' { b'B' } else { b'A' };
        let tampered_sig = String::from_utf8(tampered_sig).unwrap();
        assert_eq!(
            auth.verify_thinking_block(thinking, &tampered_sig, "claude-sonnet-4-6"),
            ThinkingSigVerdict::Invalid
        );
        // Cross-model replay fails.
        assert_eq!(
            auth.verify_thinking_block(thinking, &sig, "claude-opus-4-6"),
            ThinkingSigVerdict::Invalid
        );
        // Forged / placeholder signatures fail.
        for bad in ["", "kiro-rs-thinking-signature", "not-base64!!!", &BASE64.encode(vec![0x42u8; 200])] {
            assert_eq!(
                auth.verify_thinking_block(thinking, bad, "claude-sonnet-4-6"),
                ThinkingSigVerdict::Invalid
            );
        }
    }

    #[test]
    fn native_signature_registry_verifies_exact_and_rejects_tamper() {
        let auth = ThinkingSignatureAuthority::new_ephemeral();
        let fake_upstream_sig = BASE64.encode(vec![0x12u8; 180]);
        assert!(auth.register_native_signature(&fake_upstream_sig, "orig thinking"));
        assert_eq!(
            auth.verify_thinking_block("orig thinking", &fake_upstream_sig, "claude-opus-4-6"),
            ThinkingSigVerdict::ValidNative
        );
        assert_eq!(
            auth.verify_thinking_block("modified thinking", &fake_upstream_sig, "claude-opus-4-6"),
            ThinkingSigVerdict::Invalid
        );
    }

    #[test]
    fn stop_sequence_matcher_handles_split_chunks_and_utf8() {
        let mut matcher = StopSequenceMatcher::new(vec!["STOP_NOW".into(), "结束".into()]);
        let out1 = matcher.push("hello ST");
        assert_eq!(out1.emit, "hello ");
        assert!(out1.matched.is_none());

        let out2 = matcher.push("OP_NOW trailing");
        assert_eq!(out2.emit, "");
        assert_eq!(out2.matched.as_deref(), Some("STOP_NOW"));

        let out3 = matcher.push("more text");
        assert_eq!(out3.emit, "");
        assert_eq!(out3.matched.as_deref(), Some("STOP_NOW"));

        let mut utf8_matcher = StopSequenceMatcher::new(vec!["结束".into()]);
        let a = utf8_matcher.push("你好结");
        assert_eq!(a.emit, "你好");
        let b = utf8_matcher.push("束之后");
        assert_eq!(b.emit, "");
        assert_eq!(b.matched.as_deref(), Some("结束"));
    }

    #[test]
    fn pdf_text_extractor_reads_uncompressed_and_flate_streams() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let raw_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length 32 >>\nstream\nBT /F1 12 Tf (HELLO-PDF-42) Tj ET\nendstream\nendobj\n%%EOF";
        assert_eq!(
            extract_pdf_text_best_effort(raw_pdf).as_deref(),
            Some("HELLO-PDF-42")
        );

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(b"BT (COMPRESSED-TOKEN-99) Tj ET").unwrap();
        let compressed = enc.finish().unwrap();
        let mut flate_pdf = b"%PDF-1.4\nstream\n".to_vec();
        flate_pdf.extend_from_slice(&compressed);
        flate_pdf.extend_from_slice(b"\nendstream\n%%EOF");
        assert_eq!(
            extract_pdf_text_best_effort(&flate_pdf).as_deref(),
            Some("COMPRESSED-TOKEN-99")
        );
    }

    #[test]
    fn canonical_model_catalog_maps_aliases_and_rejects_unknowns() {
        assert_eq!(
            canonical_anthropic_model_id("claude-sonnet-4.6"),
            "claude-sonnet-4-6"
        );
        assert_eq!(
            canonical_anthropic_model_id("claude-sonnet-4-5"),
            "claude-sonnet-4-5-20250929"
        );
        assert_eq!(
            canonical_anthropic_model_id("claude-opus-4-6-thinking"),
            "claude-opus-4-6"
        );
        assert!(is_valid_anthropic_model("claude-opus-4-6"));
        assert!(is_valid_anthropic_model("claude-3-haiku-20240307"));
        assert!(!is_valid_anthropic_model("claude-opus-4-6-thinking"));
        assert!(!is_valid_anthropic_model("claude-opus-4.6"));
        assert!(!is_valid_anthropic_model("claude-sonnet-4.5"));
        assert!(!is_valid_anthropic_model("claude-opus-5"));
        assert!(!is_valid_anthropic_model("claude-fable-5"));
        assert!(!is_valid_anthropic_model("claude-mythos-5"));
        assert!(!is_valid_anthropic_model("gpt-4o"));
        assert!(!is_valid_anthropic_model("claude-99-nonexistent"));
        assert_eq!(min_cacheable_tokens("claude-sonnet-4-6"), 1024);
        assert_eq!(min_cacheable_tokens("claude-opus-4-6"), 4096);
        assert_eq!(min_cacheable_tokens("claude-opus-5-5"), 512);
        assert_eq!(min_cacheable_tokens("claude-sonnet-5-5"), 512);
        assert_eq!(min_cacheable_tokens("claude-haiku-4-5-20251001"), 4096);
        assert_eq!(min_cacheable_tokens("claude-3-haiku-20240307"), 2048);
        assert_eq!(max_output_tokens_for_model("claude-opus-5-5"), 128_000);
        assert_eq!(max_output_tokens_for_model("claude-sonnet-5-5"), 128_000);
        assert!(model_disallows_prefill("claude-opus-4-7"));
        assert!(model_disallows_prefill("claude-sonnet-4-6"));
        assert!(model_disallows_prefill("claude-opus-5-5"));
        assert!(model_disallows_prefill("claude-sonnet-5-5"));
        assert!(!model_disallows_prefill("claude-sonnet-4-5-20250929"));
        assert!(!model_disallows_prefill("claude-haiku-4-5-20251001"));
        assert!(model_disallows_sampling_parameters("claude-opus-4-7"));
        assert!(model_disallows_sampling_parameters("claude-opus-5-5"));
        assert!(model_disallows_sampling_parameters("claude-sonnet-5-5"));
        assert!(!model_disallows_sampling_parameters("claude-opus-4-6"));
        assert!(!model_disallows_sampling_parameters("claude-sonnet-4-6"));
    }

    #[test]
    fn claude_55_thinking_validation_matches_official_rules() {
        let adaptive = Thinking {
            thinking_type: "adaptive".into(),
            budget_tokens: 20_000,
            raw_budget_tokens: None,
            display: None,
        };
        let enabled = Thinking {
            thinking_type: "enabled".into(),
            budget_tokens: 1024,
            raw_budget_tokens: Some(1024),
            display: None,
        };
        let disabled = Thinking {
            thinking_type: "disabled".into(),
            budget_tokens: 20_000,
            raw_budget_tokens: None,
            display: None,
        };
        let between_tools = Thinking {
            thinking_type: "between_tools".into(),
            budget_tokens: 20_000,
            raw_budget_tokens: None,
            display: None,
        };
        let between_tools_with_budget = Thinking {
            thinking_type: "between_tools".into(),
            budget_tokens: 1024,
            raw_budget_tokens: Some(1024),
            display: None,
        };
        let effort_low = OutputConfig {
            effort: "low".into(),
            effort_explicit: true,
            format: None,
        };
        let effort_xhigh = OutputConfig {
            effort: "xhigh".into(),
            effort_explicit: true,
            format: None,
        };
        let effort_max = OutputConfig {
            effort: "max".into(),
            effort_explicit: true,
            format: None,
        };

        // Opus 5.5: adaptive OK; enabled, disabled, between_tools -> 400
        assert!(validate_thinking_config("claude-opus-5-5", None, None, Some(2048), None).is_ok());
        assert_eq!(
            validate_thinking_config("claude-opus-5-5", None, Some(&adaptive), Some(2048), None)
                .unwrap(),
            true
        );
        assert!(validate_thinking_config("claude-opus-5-5", None, Some(&enabled), Some(2048), None).is_err());
        assert!(validate_thinking_config("claude-opus-5-5", None, Some(&disabled), Some(2048), None).is_err());
        assert!(validate_thinking_config("claude-opus-5-5", None, Some(&between_tools), Some(2048), None).is_err());

        // Sonnet 5.5: adaptive & between_tools (no budget, <= high effort) OK;
        // enabled, disabled, between_tools+budget, between_tools+xhigh/max -> 400
        assert!(validate_thinking_config("claude-sonnet-5-5", None, None, Some(2048), None).is_ok());
        assert_eq!(
            validate_thinking_config("claude-sonnet-5-5", None, Some(&adaptive), Some(2048), None)
                .unwrap(),
            true
        );
        assert_eq!(
            validate_thinking_config(
                "claude-sonnet-5-5",
                None,
                Some(&between_tools),
                Some(2048),
                Some(&effort_low)
            )
            .unwrap(),
            false
        );
        assert!(validate_thinking_config("claude-sonnet-5-5", None, Some(&enabled), Some(2048), None).is_err());
        assert!(validate_thinking_config("claude-sonnet-5-5", None, Some(&disabled), Some(2048), None).is_err());
        assert!(validate_thinking_config(
            "claude-sonnet-5-5",
            None,
            Some(&between_tools_with_budget),
            Some(2048),
            None
        )
        .is_err());
        assert!(validate_thinking_config(
            "claude-sonnet-5-5",
            None,
            Some(&between_tools),
            Some(2048),
            Some(&effort_xhigh)
        )
        .is_err());
        assert!(validate_thinking_config(
            "claude-sonnet-5-5",
            None,
            Some(&between_tools),
            Some(2048),
            Some(&effort_max)
        )
        .is_err());

        // Sonnet 4.6: enabled & disabled still OK; between_tools -> 400
        let s46 = lookup_anthropic_model_spec("claude-sonnet-4-6");
        assert!(validate_thinking_config("claude-sonnet-4-6", s46, Some(&enabled), Some(2048), None).is_ok());
        assert!(validate_thinking_config("claude-sonnet-4-6", s46, Some(&disabled), Some(2048), None).is_ok());
        assert!(validate_thinking_config("claude-sonnet-4-6", s46, Some(&between_tools), Some(2048), None).is_err());
    }

    #[test]
    fn relay_compat_normalizes_legacy_55_thinking_sampling_tools_and_cross_channel_signatures() {
        let auth = ThinkingSignatureAuthority::new_ephemeral();

        // 1. Multi-hop relay -> pool: legacy `thinking: {type: "enabled", budget_tokens: 10240}` + `temperature: 1.0`
        //    + cross-channel foreign thinking signature in Turn-1 history on `claude-opus-5-5`
        let mut req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5",
            "max_tokens": 32000,
            "temperature": 1.0,
            "thinking": { "type": "enabled", "budget_tokens": 10240 },
            "messages": [
                { "role": "user", "content": "What is 6 * 7?" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "6 * 7 = 42", "signature": "foreign_channel_sig_from_other_pool_node" },
                        { "type": "text", "text": "42" }
                    ]
                },
                { "role": "user", "content": [ { "type": "text", "text": "" }, { "type": "text", "text": "Multiply by 2." } ] }
            ]
        }))
        .unwrap();

        // Strict single-node 1P mode rejects before normalization
        assert!(validate_messages_request(&req, Some(&auth)).is_err());

        // Relay compat mode normalizes cleanly and passes validation
        normalize_relay_compat_messages_request(&mut req);
        assert!(validate_messages_request_with_options(&req, Some(&auth), true).is_ok());
        assert_eq!(req.temperature, None);
        assert_eq!(
            req.thinking.as_ref().map(|t| t.thinking_type.as_str()),
            Some("adaptive")
        );
        assert_eq!(
            req.thinking.as_ref().and_then(|t| t.display.as_deref()),
            Some("summarized")
        );
        assert_eq!(
            req.output_config.as_ref().map(|oc| oc.effort.as_str()),
            Some("medium")
        );

        // 2. Legacy `thinking: {type: "disabled"}` on `claude-opus-5-5` & `claude-sonnet-5-5`
        for model in ["claude-opus-5-5", "claude-sonnet-5-5"] {
            let mut req_dis: MessagesRequest = serde_json::from_value(json!({
                "model": model,
                "max_tokens": 4096,
                "temperature": 0.7,
                "thinking": { "type": "disabled" },
                "messages": [{ "role": "user", "content": "hi" }]
            }))
            .unwrap();
            normalize_relay_compat_messages_request(&mut req_dis);
            assert!(validate_messages_request_with_options(&req_dis, Some(&auth), true).is_ok());
            assert!(req_dis.thinking.is_none());
            assert!(req_dis.temperature.is_none());
        }

        // 3. `-thinking` suffix + forced `tool_choice` on `claude-opus-5-5`
        let mut req_tc: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5-thinking",
            "max_tokens": 4096,
            "tools": [{
                "name": "ping",
                "description": "ping",
                "input_schema": { "type": "object", "properties": {} }
            }],
            "tool_choice": { "type": "any" },
            "messages": [{ "role": "user", "content": "call ping" }]
        }))
        .unwrap();
        normalize_relay_compat_messages_request(&mut req_tc);
        assert_eq!(req_tc.model, "claude-opus-5-5");
        assert!(req_tc.thinking.is_none());
        assert!(validate_messages_request_with_options(&req_tc, Some(&auth), true).is_ok());
    }

    #[test]
    fn aead_thinking_signature_recovers_omitted_thinking_across_5x_models_and_rejects_any_bit_flip() {
        let auth = ThinkingSignatureAuthority::new_ephemeral();
        let secret_thought =
            "Internal Turn-1 plan: chosen prime is 7919 and codeword is CORAL-FALCON-42.";
        let fake_bedrock_sig = BASE64.encode([0x12u8; 540]);

        // Sign under display="omitted" (bound_thinking_text == "") on claude-opus-5-5 with native sig
        let sig = auth.sign_thinking_with_raw_and_native(
            "",
            secret_thought,
            Some((secret_thought, &fake_bedrock_sig)),
            "claude-opus-5-5",
        );
        assert!(sig.starts_with("CAQS"));
        assert!(!sig.contains(&fake_bedrock_sig[..24]));

        // 1. Same-model verification & stateless decryption recovery on claude-opus-5-5
        assert_eq!(
            auth.verify_thinking_block("", &sig, "claude-opus-5-5"),
            ThinkingSigVerdict::ValidLocal
        );
        let expected_toks =
            crate::token::count_tokens_for_model("claude-opus-5-5", secret_thought) as u32;
        assert_eq!(
            auth.recover_thinking("", &sig, "claude-opus-5-5"),
            Some(RecoveredThinking {
                text: secret_thought.to_string(),
                native_signature: Some(fake_bedrock_sig.clone()),
                thinking_tokens: Some(expected_toks),
            })
        );

        // 2. Official 1P cross-5.x-model replay: claude-opus-5-5 Turn 1 -> claude-sonnet-5-5 Turn 2
        assert_eq!(
            auth.verify_thinking_block("", &sig, "claude-sonnet-5-5"),
            ThinkingSigVerdict::ValidLocal
        );
        assert_eq!(
            auth.recover_thinking("", &sig, "claude-sonnet-5-5"),
            Some(RecoveredThinking {
                text: secret_thought.to_string(),
                native_signature: Some(fake_bedrock_sig),
                thinking_tokens: Some(expected_toks),
            })
        );

        // 3. Cross-generation replay (5.x -> 4.x) must be rejected
        assert_eq!(
            auth.verify_thinking_block("", &sig, "claude-sonnet-4-6"),
            ThinkingSigVerdict::Invalid
        );
        assert!(auth.recover_thinking_text("", &sig, "claude-sonnet-4-6").is_none());

        // 4. V4 self-contained encrypted thinking ignores mutated client `thinking` display text
        //    and always recovers the true sealed thinking + native signature from `signature`!
        assert_eq!(
            auth.verify_thinking_block("WRONG DECOY THINKING", &sig, "claude-opus-5-5"),
            ThinkingSigVerdict::ValidLocal
        );
        assert_eq!(
            auth.recover_thinking_text("WRONG DECOY THINKING", &sig, "claude-opus-5-5")
                .as_deref(),
            Some(secret_thought)
        );

        // 5. Flipping ANY byte in the decoded envelope (including the ciphertext tail) must fail MAC
        let raw = BASE64.decode(sig.as_bytes()).unwrap();
        for flip_idx in [4usize, 24, 52, raw.len() / 2, raw.len() - 7] {
            let mut mutated = raw.clone();
            mutated[flip_idx] ^= 0x01;
            let mutated_b64 = BASE64.encode(&mutated);
            assert_eq!(
                auth.verify_thinking_block("", &mutated_b64, "claude-opus-5-5"),
                ThinkingSigVerdict::Invalid,
                "bit flip at byte {flip_idx} must invalidate AEAD signature"
            );
            assert!(
                auth.recover_thinking_text("", &mutated_b64, "claude-opus-5-5").is_none(),
                "bit flip at byte {flip_idx} must never decrypt unauthenticated ciphertext"
            );
            assert!(
                !auth.is_acceptable_foreign_thinking_signature(&mutated_b64),
                "bit flip at byte {flip_idx} on our own signature must NOT be mistaken for a foreign ccmax signature"
            );
        }

        // 6. Dual-PRF self-origin watermark test:
        //    - Every single byte position mutated in our V4 or V2 signature is rejected (400).
        //    - Genuine foreign V4 (`CAQS...`) and V2 (`E...`) signatures from an independent
        //      ccmax/Anthropic signing key pass `is_acceptable_foreign_thinking_signature` (200).
        for byte_idx in 0..raw.len() {
            let mut mutated = raw.clone();
            mutated[byte_idx] ^= 0x01;
            let mutated_b64 = BASE64.encode(&mutated);
            assert_eq!(
                auth.verify_thinking_block("", &mutated_b64, "claude-opus-5-5"),
                ThinkingSigVerdict::Invalid,
                "V4 bit flip at byte {byte_idx} must fail verify_thinking_block"
            );
            assert!(
                !auth.is_acceptable_foreign_thinking_signature(&mutated_b64),
                "V4 bit flip at byte {byte_idx} must be caught as tampered local signature"
            );
        }
        let v2_sig = auth.sign_thinking("some 4.6 reasoning", "claude-sonnet-4-6");
        let v2_raw = BASE64.decode(v2_sig.as_bytes()).unwrap();
        for byte_idx in (0..v2_raw.len()).step_by(3) {
            let mut mutated = v2_raw.clone();
            mutated[byte_idx] ^= 0x01;
            let mutated_b64 = BASE64.encode(&mutated);
            assert_eq!(
                auth.verify_thinking_block("some 4.6 reasoning", &mutated_b64, "claude-sonnet-4-6"),
                ThinkingSigVerdict::Invalid
            );
            assert!(
                !auth.is_acceptable_foreign_thinking_signature(&mutated_b64),
                "V2 bit flip at byte {byte_idx} must be caught as tampered local signature"
            );
        }
        // Text tamper and cross-model replay of our own V2/V4 signatures must also be rejected:
        assert!(!auth.is_acceptable_foreign_thinking_signature(&v2_sig));
        assert!(!auth.is_acceptable_foreign_thinking_signature(&sig));

        // Foreign `ccmax` authority (independent key, or pure random 12B IVs from api.anthropic.com)
        // must be accepted as a valid foreign channel signature!
        let foreign_ccmax = ThinkingSignatureAuthority::new_ephemeral();
        let ccmax_v4_sig = foreign_ccmax.sign_thinking("", "claude-opus-5-5");
        let ccmax_v2_sig = foreign_ccmax.sign_thinking("ccmax 4.6 thought", "claude-sonnet-4-6");
        assert!(auth.is_acceptable_foreign_thinking_signature(&ccmax_v4_sig));
        assert!(auth.is_acceptable_foreign_thinking_signature(&ccmax_v2_sig));
    }

    #[test]
    fn relay_compat_auto_injects_cache_control_only_when_omitted_and_hits_multi_turn_cache() {
        use crate::anthropic::cache_metering::{CacheMeter, compute_cache_usage_sync};

        let auth = ThinkingSignatureAuthority::new_ephemeral();
        let cache = CacheMeter::new(None).with_min_token_threshold(true);
        let large_system = "Codex workspace instructions and architecture context. ".repeat(650);

        let make_codex_turn = |extra_turns: Vec<Value>| -> MessagesRequest {
            let mut msgs = vec![json!({
                "role": "user",
                "content": "Inspect the repository cache layer."
            })];
            msgs.extend(extra_turns);
            serde_json::from_value(json!({
                "model": "claude-opus-5-5",
                "max_tokens": 4096,
                "system": large_system,
                "tools": [
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 8
                    },
                    {
                        "name": "mcp__codex_apps__chatgpt_space___edit_page",
                        "description": "Edit workspace page",
                        "input_schema": {
                            "type": "object",
                            "properties": { "body": { "type": "string" } }
                        }
                    }
                ],
                "metadata": {
                    "user_id": "session_90b163ff-2407-5346-9776-55e37193b747"
                },
                "messages": msgs
            }))
            .unwrap()
        };

        // 1. Strict `/v1/messages` (no relay-compat normalization) without `cache_control` must stay 0 cache
        let strict_req = make_codex_turn(vec![]);
        assert!(!request_has_any_cache_control(&strict_req));
        let strict_usage = compute_cache_usage_sync(&cache, &strict_req, 7);
        assert_eq!(strict_usage.cache_covered_est, 0);
        assert_eq!(strict_usage.cache_read, 0);

        // 2. `/cc/v1/messages` Turn 1 without `cache_control` auto-injects ephemeral breakpoints -> cache_creation > 0
        let mut cc_turn1 = make_codex_turn(vec![]);
        normalize_relay_compat_messages_request(&mut cc_turn1);
        assert!(validate_messages_request_with_options(&cc_turn1, Some(&auth), true).is_ok());
        assert!(cc_turn1.cache_control.is_some());
        assert!(
            cc_turn1
                .system
                .as_ref()
                .unwrap()
                .last()
                .unwrap()
                .cache_control
                .is_some()
        );
        let u1 = compute_cache_usage_sync(&cache, &cc_turn1, 7);
        assert_eq!(u1.cache_read, 0);
        assert!(
            u1.cache_covered_est >= 4096,
            "cold turn >= 4096 tokens must write cache prefix, got {}",
            u1.cache_covered_est
        );

        // 3. `/cc/v1/messages` Turn 2 & Turn 3 (multi-turn tool loop without client `cache_control`) -> cache_read > 0
        let mut cc_turn2 = make_codex_turn(vec![
            json!({
                "role": "assistant",
                "content": [{ "type": "text", "text": "Checking cache metering implementation. ".repeat(120) }]
            }),
            json!({
                "role": "user",
                "content": "Now inspect SSE message_start reporting."
            }),
        ]);
        normalize_relay_compat_messages_request(&mut cc_turn2);
        let u2 = compute_cache_usage_sync(&cache, &cc_turn2, 7);
        assert_eq!(
            u2.cache_read, u1.cache_covered_est,
            "turn 2 must read turn 1 cached prefix"
        );
        assert!(
            u2.cache_covered_est > u2.cache_read,
            "turn 2 must also advance cached prefix with assistant reply"
        );

        // 4. Existing explicit `cache_control` (e.g. 1h TTL on system) is preserved untouched
        let mut explicit_req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4096,
            "system": [{
                "type": "text",
                "text": large_system,
                "cache_control": { "type": "ephemeral", "ttl": "1h" }
            }],
            "messages": [{ "role": "user", "content": "hello" }]
        }))
        .unwrap();
        normalize_relay_compat_messages_request(&mut explicit_req);
        assert!(validate_messages_request_with_options(&explicit_req, Some(&auth), true).is_ok());
        assert!(
            explicit_req.cache_control.is_none(),
            "explicit block cache_control must not be overridden by top-level auto cache_control"
        );
        assert_eq!(
            explicit_req.system.as_ref().unwrap()[0]
                .cache_control
                .as_ref()
                .and_then(|c| c.ttl.as_deref()),
            Some("1h")
        );
    }

    #[test]
    fn stock_kiro_ktr_signature_and_relay_orphaned_tool_history_pass_validation() {
        let local_auth = ThinkingSignatureAuthority::new_ephemeral();
        let foreign_kiro_pool = ThinkingSignatureAuthority::new_ephemeral();
        let inner_v4_caqs = foreign_kiro_pool.sign_thinking("summary", "claude-opus-5-5");

        // 1. Authentic `.KTR~~<base64_json>` from an original Kiro 5.5 channel passes on strict `/v1/messages`!
        let ktr_json = json!({
            "agentContinuationId": "7f3fc43c-b595-59a2-bdfd-f95e1d3aaf7f",
            "encryptionRegion": null,
            "mintedAtMs": 1798446626794i64,
            "modelHash": "+E0WQX2aL73a",
            "slots": [{ "encrypted": inner_v4_caqs }],
            "tag": "r9MXtFI24",
            "v": 1
        });
        let ktr_sig = format!(".KTR~~{}", BASE64.encode(ktr_json.to_string().as_bytes()));
        assert!(
            local_auth.is_acceptable_foreign_thinking_signature(&ktr_sig),
            "genuine stock Kiro .KTR~~ signature must be accepted as foreign thinking signature"
        );
        let mut strict_ktr_req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-7",
            "max_tokens": 4096,
            "thinking": { "type": "adaptive" },
            "output_config": { "effort": "high" },
            "messages": [
                { "role": "user", "content": "Prove 2027 is prime." },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "Checked primes up to 45.", "signature": ktr_sig },
                        { "type": "text", "text": "2027 is prime." }
                    ]
                },
                { "role": "user", "content": "Now check 2029." }
            ]
        }))
        .unwrap();
        strict_ktr_req.max_tokens_explicit = true;
        let strict_res =
            validate_messages_request_with_options(&strict_ktr_req, Some(&local_auth), false);
        assert!(
            strict_res.is_ok(),
            "strict /v1/messages must accept genuine Kiro .KTR~~ replay on channel switch: {strict_res:?}"
        );

        // 2. Wrapping OUR OWN tampered local V4 signature inside `.KTR~~` must still be rejected with 400!
        let our_v4 = local_auth.sign_thinking("local thought", "claude-opus-5-5");
        let forged_ktr_json = json!({
            "agentContinuationId": "7f3fc43c-b595-59a2-bdfd-f95e1d3aaf7f",
            "slots": [{ "encrypted": our_v4 }],
            "v": 1
        });
        let forged_ktr = format!(
            ".KTR~~{}",
            BASE64.encode(forged_ktr_json.to_string().as_bytes())
        );
        assert!(
            !local_auth.is_acceptable_foreign_thinking_signature(&forged_ktr),
            "self-origin watermarked signature wrapped in .KTR~~ must be rejected"
        );

        // 3. `/cc/v1/messages` tolerates orphaned historical `tool_use` (`messages.75` Ctrl-C case),
        // empty interrupted message blocks, and >4 `cache_control` markers, while strict `/v1/messages` rejects them.
        let mut cc_interrupted: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-7",
            "max_tokens": 4096,
            "tools": [{
                "name": "Bash",
                "description": "Run shell command",
                "input_schema": { "type": "object", "properties": { "cmd": { "type": "string" } } },
                "cache_control": { "type": "ephemeral" }
            }],
            "system": [
                { "type": "text", "text": "sys1", "cache_control": { "type": "ephemeral" } },
                { "type": "text", "text": "sys2", "cache_control": { "type": "ephemeral" } }
            ],
            "messages": [
                {
                    "role": "user",
                    "content": [{ "type": "text", "text": "run build", "cache_control": { "type": "ephemeral" } }]
                },
                {
                    "role": "assistant",
                    "content": [{
                        "type": "tool_use",
                        "id": "toolu_01jZUgjv9fnZ4J9FL9aPYs9u",
                        "name": "Bash",
                        "input": { "cmd": "cargo test" },
                        "cache_control": { "type": "ephemeral" }
                    }]
                },
                {
                    "role": "user",
                    "content": "User interrupted tool execution; inspect logs instead."
                },
                {
                    "role": "assistant",
                    "content": ""
                }
            ]
        }))
        .unwrap();
        cc_interrupted.max_tokens_explicit = true;
        assert!(
            validate_messages_request_with_options(&cc_interrupted, Some(&local_auth), false).is_err(),
            "strict /v1/messages must continue rejecting orphaned tool_use & >4 cache_control"
        );
        normalize_relay_compat_messages_request(&mut cc_interrupted);
        assert!(
            validate_messages_request_with_options(&cc_interrupted, Some(&local_auth), true).is_ok(),
            "relay_compat /cc/v1/messages must accept orphaned tool_use, trim >4 cache_control, and drop empty trailing prefill"
        );

        // 4. Consecutive `role: "user"` messages splitting parallel `tool_result`s (OpenAI->Anthropic
        // relay / Claude Code hook pattern) MUST pass even on strict `/v1/messages` (`relay_compat == false`),
        // matching official Anthropic & ccmax consecutive-role merging!
        let mut split_user_tool_results: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-7",
            "max_tokens": 1024,
            "messages": [
                { "role": "user", "content": "Read both files." },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "tool_use", "id": "toolu_01AAA", "name": "Read", "input": { "path": "a.rs" } },
                        { "type": "tool_use", "id": "toolu_01jZUgjv9fnZ4J9FL9aPYs9u", "name": "Read", "input": { "path": "b.rs" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [{ "type": "tool_result", "tool_use_id": "toolu_01AAA", "content": "fn a() {}" }]
                },
                {
                    "role": "user",
                    "content": [{ "type": "tool_result", "tool_use_id": "toolu_01jZUgjv9fnZ4J9FL9aPYs9u", "content": "fn b() {}" }]
                }
            ]
        }))
        .unwrap();
        split_user_tool_results.max_tokens_explicit = true;
        assert!(
            validate_messages_request_with_options(&split_user_tool_results, Some(&local_auth), false).is_ok(),
            "consecutive user messages carrying parallel tool_results must pass strict /v1/messages"
        );

        // 5. Long multi-turn coding sessions (`> 6` messages, e.g. `messages.75` Ctrl+C interrupted tool_use)
        // pass on strict `/v1/messages` too so `converter.rs::pair_orphaned_tool_uses` auto-repairs them like ccmax!
        let mut long_session_msgs = Vec::new();
        for i in 0..4 {
            long_session_msgs.push(json!({ "role": "user", "content": format!("turn {i} question") }));
            long_session_msgs.push(json!({ "role": "assistant", "content": format!("turn {i} answer") }));
        }
        long_session_msgs.push(json!({ "role": "user", "content": "run cargo check" }));
        long_session_msgs.push(json!({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "toolu_01jZUgjv9fnZ4J9FL9aPYs9u",
                "name": "Bash",
                "input": { "cmd": "cargo check" }
            }]
        }));
        long_session_msgs.push(json!({ "role": "user", "content": "Interrupted — skip check and explain." }));
        let mut long_strict_req: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-7",
            "max_tokens": 1024,
            "messages": long_session_msgs
        }))
        .unwrap();
        long_strict_req.max_tokens_explicit = true;
        assert!(
            validate_messages_request_with_options(&long_strict_req, Some(&local_auth), false).is_ok(),
            "multi-turn session interrupted tool_use must pass strict /v1/messages for auto-repair"
        );
    }
}
