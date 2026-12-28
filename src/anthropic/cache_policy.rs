//! Optional fixed usage classification, calibrated against reference API samples.
//! This is local accounting, not a claim about upstream cache hits or credits.
use super::types::{CacheControl, MessagesRequest};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const DEFAULT_MEDIUM_CONTEXT_THRESHOLD: i32 = 12_000;
const DEFAULT_HIGH_CONTEXT_THRESHOLD: i32 = 120_000;
const DEFAULT_ULTRA_CONTEXT_THRESHOLD: i32 = 500_000;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CachePolicy {
    pub fixed: bool,
    /// Legacy single-band settings. Kept for config/API compatibility when tiered is off.
    pub read_percent: f64,
    pub creation_percent: f64,
    /// Select low/medium/high/ultra context bands based on the real input total.
    pub tiered: bool,
    pub medium_context_threshold: i32,
    pub high_context_threshold: i32,
    pub ultra_context_threshold: i32,
    pub low_read_percent: f64,
    pub low_creation_percent: f64,
    pub medium_read_percent: f64,
    pub medium_creation_percent: f64,
    pub high_read_percent: f64,
    pub high_creation_percent: f64,
    pub ultra_read_percent: f64,
    pub ultra_creation_percent: f64,
    /// Maximum random deviation in percentage points for read and creation.
    pub jitter_percent: f64,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            fixed: false,
            read_percent: 90.0,
            creation_percent: 8.4,
            tiered: false,
            medium_context_threshold: DEFAULT_MEDIUM_CONTEXT_THRESHOLD,
            high_context_threshold: DEFAULT_HIGH_CONTEXT_THRESHOLD,
            ultra_context_threshold: DEFAULT_ULTRA_CONTEXT_THRESHOLD,
            low_read_percent: 60.0,
            low_creation_percent: 20.0,
            medium_read_percent: 68.0,
            medium_creation_percent: 17.0,
            high_read_percent: 75.0,
            high_creation_percent: 15.0,
            ultra_read_percent: 80.0,
            ultra_creation_percent: 12.0,
            jitter_percent: 0.0,
        }
    }
}

impl CachePolicy {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.read_percent,
            self.creation_percent,
            self.low_read_percent,
            self.low_creation_percent,
            self.medium_read_percent,
            self.medium_creation_percent,
            self.high_read_percent,
            self.high_creation_percent,
            self.ultra_read_percent,
            self.ultra_creation_percent,
            self.jitter_percent,
        ];
        if values
            .iter()
            .any(|value| !value.is_finite() || !(0.0..=100.0).contains(value))
        {
            return Err("缓存比例和随机浮动必须为 0–100 的有限数字");
        }
        if self.medium_context_threshold < 1
            || self.high_context_threshold < 1
            || self.ultra_context_threshold < 1
            || (self.tiered
                && (self.high_context_threshold <= self.medium_context_threshold
                    || self.ultra_context_threshold <= self.high_context_threshold))
        {
            return Err("中上下文阈值必须大于 0；启用分档时高上下文阈值必须更大");
        }
        if self.read_percent + self.creation_percent > 100.0
            || self.low_read_percent + self.low_creation_percent > 100.0
            || self.medium_read_percent + self.medium_creation_percent > 100.0
            || self.high_read_percent + self.high_creation_percent > 100.0
            || self.ultra_read_percent + self.ultra_creation_percent > 100.0
        {
            return Err("缓存读取和写入比例合计不能超过 100%");
        }
        Ok(())
    }

    fn base_percentages(&self, total: i32) -> (f64, f64) {
        if self.tiered {
            if total >= self.ultra_context_threshold {
                (self.ultra_read_percent, self.ultra_creation_percent)
            } else if total >= self.high_context_threshold {
                (self.high_read_percent, self.high_creation_percent)
            } else if total >= self.medium_context_threshold {
                (self.medium_read_percent, self.medium_creation_percent)
            } else {
                (self.low_read_percent, self.low_creation_percent)
            }
        } else {
            (self.read_percent, self.creation_percent)
        }
    }

    /// Return a stable per-request random allocation. The seed is kept by CacheUsage so
    /// message_start and the final usage event report the same split.
    pub fn split_with_seed(&self, total: i32, seed: u64) -> (i32, i32, i32) {
        let total = total.max(0);
        let (base_read, base_creation) = self.base_percentages(total);
        let (mut read_percent, mut creation_percent) = (base_read, base_creation);
        if self.jitter_percent > 0.0 {
            read_percent += (unit_interval(seed, 0x9e37_79b9) * 2.0 - 1.0) * self.jitter_percent;
            creation_percent +=
                (unit_interval(seed, 0x243f_6a88) * 2.0 - 1.0) * self.jitter_percent;
        }
        read_percent = read_percent.clamp(0.0, 100.0);
        creation_percent = creation_percent.clamp(0.0, 100.0);
        if read_percent + creation_percent > 100.0 {
            let scale = 100.0 / (read_percent + creation_percent);
            read_percent *= scale;
            creation_percent *= scale;
        }
        let read = (f64::from(total) * read_percent / 100.0).round() as i32;
        let input = (f64::from(total) * (100.0 - read_percent - creation_percent).max(0.0) / 100.0)
            .round() as i32;
        let read = read.clamp(0, total);
        let input = input.clamp(0, total - read);
        (input, total - read - input, read)
    }

    /// Backward-compatible deterministic split for callers and tests that do not own a request seed.
    #[allow(dead_code)]
    pub fn split(&self, total: i32) -> (i32, i32, i32) {
        self.split_with_seed(total, 0)
    }
}

fn unit_interval(seed: u64, salt: u64) -> f64 {
    let mut x = seed.wrapping_add(salt).wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x >> 11) as f64 / ((1u64 << 53) as f64)
}

pub fn request_uses_one_hour(req: &MessagesRequest) -> bool {
    let one_hour = |c: &CacheControl| c.cache_type == "ephemeral" && c.ttl.as_deref() == Some("1h");
    req.cache_control.as_ref().is_some_and(one_hour)
        || req.system.as_ref().is_some_and(|blocks| {
            blocks
                .iter()
                .any(|b| b.cache_control.as_ref().is_some_and(one_hour))
        })
        || req.tools.as_ref().is_some_and(|tools| {
            tools
                .iter()
                .any(|t| t.cache_control.as_ref().is_some_and(one_hour))
        })
        || req.messages.iter().any(|m| {
            m.content.as_array().is_some_and(|blocks| {
                blocks.iter().any(|b| {
                    b.get("cache_control").is_some_and(|c| {
                        c.get("type").and_then(Value::as_str) == Some("ephemeral")
                            && c.get("ttl").and_then(Value::as_str) == Some("1h")
                    })
                })
            })
        })
}

#[allow(dead_code)]
pub fn creation_details(creation: i32, one_hour: bool) -> Value {
    let creation = creation.max(0);
    json!({
        "ephemeral_5m_input_tokens": if one_hour { 0 } else { creation },
        "ephemeral_1h_input_tokens": if one_hour { creation } else { 0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_samples_and_token_conservation() {
        let p = CachePolicy {
            fixed: true,
            ..Default::default()
        };
        for (total, input, creation, read) in [
            (4126, 66, 347, 3713),
            (7549, 121, 634, 6794),
            (7553, 121, 634, 6798),
            (7566, 121, 636, 6809),
            (23, 0, 2, 21),
            (4124, 66, 346, 3712),
        ] {
            assert_eq!(p.split(total), (input, creation, read));
        }
        for (read, creation) in [
            (90.0, 8.4),
            (0.0, 0.0),
            (100.0, 0.0),
            (0.0, 100.0),
            (40.25, 55.75),
        ] {
            let p = CachePolicy {
                fixed: true,
                read_percent: read,
                creation_percent: creation,
                ..Default::default()
            };
            assert!(p.validate().is_ok());
            for total in [0, 1, 2, 9, 99, 1001, 999999, i32::MAX] {
                let (i, c, r) = p.split(total);
                assert!(i >= 0 && c >= 0 && r >= 0);
                assert_eq!(i64::from(i) + i64::from(c) + i64::from(r), i64::from(total));
            }
        }
        for (r, c) in [
            (101.0, 0.0),
            (-1.0, 0.0),
            (90.0, 11.0),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
        ] {
            assert!(
                CachePolicy {
                    fixed: true,
                    read_percent: r,
                    creation_percent: c,
                    ..Default::default()
                }
                .validate()
                .is_err()
            );
        }
    }
    #[test]
    fn ttl_metadata_only_uses_cache_control_fields() {
        let mut req: MessagesRequest = serde_json::from_value(
            json!({"model":"claude-haiku-4-5","messages":[{"role":"user","content":"1h"}]}),
        )
        .unwrap();
        assert!(!request_uses_one_hour(&req));
        req.cache_control = Some(CacheControl {
            cache_type: "ephemeral".into(),
            ttl: Some("1h".into()),
        });
        assert!(request_uses_one_hour(&req));
        assert_eq!(
            creation_details(347, false),
            json!({"ephemeral_5m_input_tokens":347,"ephemeral_1h_input_tokens":0})
        );
        assert_eq!(
            creation_details(347, true),
            json!({"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":347})
        );
    }

    #[test]
    fn tiered_policy_switches_at_high_context_threshold() {
        let p = CachePolicy {
            fixed: true,
            tiered: true,
            ..Default::default()
        };
        assert_eq!(p.split(11_999), (2_400, 2_400, 7_199));
        assert_eq!(p.split(12_000), (1_800, 2_040, 8_160));
        assert_eq!(p.split(119_999), (18_000, 20_400, 81_599));
        assert_eq!(p.split(120_000), (12_000, 18_000, 90_000));
        assert_eq!(p.split(499_999), (50_000, 75_000, 374_999));
        assert_eq!(p.split(500_000), (40_000, 60_000, 400_000));
    }

    #[test]
    fn jitter_is_bounded_stable_and_token_conserving() {
        let p = CachePolicy {
            fixed: true,
            tiered: true,
            jitter_percent: 5.0,
            ..Default::default()
        };
        let first = p.split_with_seed(20_000, 123);
        assert_eq!(first, p.split_with_seed(20_000, 123));
        assert_eq!(first.0 + first.1 + first.2, 20_000);
        assert!(first.0 >= 0 && first.1 >= 0 && first.2 >= 0);
        assert!((first.2 as f64 / 20_000.0 * 100.0 - 68.0).abs() <= 5.1);
        assert!((first.1 as f64 / 20_000.0 * 100.0 - 17.0).abs() <= 5.1);
    }
}
