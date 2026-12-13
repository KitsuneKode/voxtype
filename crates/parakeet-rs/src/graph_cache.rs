//! Disk cache for ONNX Runtime optimized graphs.
//!
//! ONNX Runtime runs graph optimization passes (constant folding, CSE, node
//! fusions, layout transforms) every time a session is created. Serializing the
//! optimized graph with `SessionBuilder::with_optimized_model_path` and
//! reloading it with `GraphOptimizationLevel::Disable` skips those passes on
//! subsequent loads.
//!
//! Because EP-specific optimizations (Level2 / Level3 / All) embed provider-
//! specific fused ops and memory-copy nodes, cache entries are keyed by:
//! - source model file name, size, and mtime (plus companion external-data
//!   files such as `encoder.onnx.data` or `model.onnx_data`, when present)
//! - ONNX Runtime build/version string (`ort::info()`)
//! - execution provider and any EP options affecting graph optimization
//! - graph optimization level used when saving

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

const CACHE_SCHEMA_VERSION: &str = "ort-graph-cache-v1";

/// Metadata fingerprint of a source ONNX model and any sibling external-data
/// file it references.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SourceFingerprint {
    pub file_name: String,
    pub size: u64,
    pub mtime_nanos: u128,
    pub external_data: Vec<(String, u64, u128)>,
}

impl SourceFingerprint {
    pub(crate) fn from_path(model_path: &Path) -> std::io::Result<Self> {
        let meta = fs::metadata(model_path)?;
        let file_name = model_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mtime_nanos = mtime_as_nanos(&meta);

        let mut external_data = Vec::new();
        for companion in companion_data_paths(model_path) {
            if let Ok(cmeta) = fs::metadata(&companion) {
                if cmeta.is_file() {
                    let cname = companion
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    external_data.push((cname, cmeta.len(), mtime_as_nanos(&cmeta)));
                }
            }
        }
        external_data.sort();

        Ok(Self {
            file_name,
            size: meta.len(),
            mtime_nanos,
            external_data,
        })
    }
}

fn mtime_as_nanos(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

/// Candidate external-weight files stored next to an `.onnx` model.
/// Covers both PyTorch/NeMo (`encoder.onnx.data`) and HuggingFace
/// (`model.onnx_data`) naming conventions.
pub(crate) fn companion_data_paths(model_path: &Path) -> Vec<PathBuf> {
    let Some(name) = model_path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let parent = model_path.parent().unwrap_or_else(|| Path::new(""));
    vec![
        parent.join(format!("{name}.data")),
        parent.join(format!("{name}_data")),
    ]
}

/// Compute a deterministic cache key hex string for a model + ORT + EP + level.
pub(crate) fn cache_key(
    source: &SourceFingerprint,
    ort_version: &str,
    ep_tag: &str,
    opt_level_tag: &str,
) -> String {
    let mut h = Sha256::new();
    let mut push_field = |label: &str, value: &str| {
        h.update(label.as_bytes());
        h.update(b"=");
        h.update(&(value.len() as u64).to_le_bytes());
        h.update(value.as_bytes());
        h.update(b"\n");
    };

    push_field("schema", CACHE_SCHEMA_VERSION);
    push_field("file", &source.file_name);
    push_field("size", &source.size.to_string());
    push_field("mtime", &source.mtime_nanos.to_string());
    for (cname, csize, cmtime) in &source.external_data {
        push_field("ext_file", cname);
        push_field("ext_size", &csize.to_string());
        push_field("ext_mtime", &cmtime.to_string());
    }
    push_field("ort", ort_version);
    push_field("ep", ep_tag);
    push_field("opt", opt_level_tag);

    let digest = h.finalize();
    // 16 bytes (128 bits = 32 hex chars): collision-free and short filenames.
    let mut hex = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Path of the cached optimized `.onnx` file inside `cache_dir`.
pub(crate) fn cached_model_path(
    cache_dir: &Path,
    model_path: &Path,
    ort_version: &str,
    ep_tag: &str,
    opt_level_tag: &str,
) -> std::io::Result<PathBuf> {
    let source = SourceFingerprint::from_path(model_path)?;
    let key = cache_key(&source, ort_version, ep_tag, opt_level_tag);
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let safe_stem: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(cache_dir.join(format!("{safe_stem}-{key}.onnx")))
}

/// Remove stale cache files for the same model stem in `cache_dir` when a new
/// entry is written, keeping the cache bounded as models or ORT update.
pub(crate) fn prune_stale_entries(cache_dir: &Path, keep_onnx: &Path) {
    let Some(keep_name) = keep_onnx.file_name().and_then(|n| n.to_str()) else {
        return;
    };
    let Some((prefix, _)) = keep_name.rsplit_once('-') else {
        return;
    };
    let stem_prefix = format!("{prefix}-");

    let Ok(entries) = fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == keep_name {
            continue;
        }
        if name_str.starts_with(&stem_prefix) && name_str.ends_with(".onnx") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Minimal pure-Rust SHA-256 (FIPS 180-4) so `parakeet-rs` needs no extra crate
/// dependency for cache key hashing.
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (k, word) in Self::K.into_iter().zip(w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(word);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    fn unique_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "parakeet_graph_cache_test_{name}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_nist_abc_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        let digest = h.finalize();
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn cache_key_changes_when_model_ort_ep_or_level_changes() {
        let base = SourceFingerprint {
            file_name: "encoder.onnx".to_string(),
            size: 21_000_000,
            mtime_nanos: 1_700_000_000_000,
            external_data: vec![("encoder.onnx.data".to_string(), 1_200_000_000, 1_700_000_000_000)],
        };

        let k_base = cache_key(&base, "ort-1.24.4", "cuda", "level3");
        assert_eq!(k_base, cache_key(&base, "ort-1.24.4", "cuda", "level3"));

        // Changing ORT version invalidates the key.
        assert_ne!(k_base, cache_key(&base, "ort-1.25.0", "cuda", "level3"));
        // Changing EP invalidates the key.
        assert_ne!(k_base, cache_key(&base, "ort-1.24.4", "cpu", "level3"));
        // Changing optimization level invalidates the key.
        assert_ne!(k_base, cache_key(&base, "ort-1.24.4", "cuda", "level2"));

        // Changing source size invalidates the key.
        let mut diff_size = base.clone();
        diff_size.size += 1;
        assert_ne!(k_base, cache_key(&diff_size, "ort-1.24.4", "cuda", "level3"));

        // Changing source mtime invalidates the key.
        let mut diff_mtime = base.clone();
        diff_mtime.mtime_nanos += 1;
        assert_ne!(
            k_base,
            cache_key(&diff_mtime, "ort-1.24.4", "cuda", "level3")
        );

        // Changing companion external data size invalidates the key.
        let mut diff_ext = base.clone();
        diff_ext.external_data[0].1 += 4;
        assert_ne!(k_base, cache_key(&diff_ext, "ort-1.24.4", "cuda", "level3"));
    }

    #[test]
    fn cached_model_path_invalidates_when_source_or_external_data_changes() {
        let dir = unique_temp_dir("invalidate");
        let model_dir = dir.join("model");
        let cache_dir = dir.join("cache");
        fs::create_dir_all(&model_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();

        let onnx = model_dir.join("encoder.onnx");
        let data = model_dir.join("encoder.onnx.data");
        fs::write(&onnx, b"graph-v1").unwrap();
        fs::write(&data, b"weights-v1").unwrap();

        let p1 = cached_model_path(&cache_dir, &onnx, "1.24.4", "cuda", "level3").unwrap();
        let p2 = cached_model_path(&cache_dir, &onnx, "1.24.4", "cuda", "level3").unwrap();
        assert_eq!(p1, p2);

        // Modify external data file size -> cache path changes.
        fs::write(&data, b"weights-v2-longer").unwrap();
        let p3 = cached_model_path(&cache_dir, &onnx, "1.24.4", "cuda", "level3").unwrap();
        assert_ne!(p1, p3);

        // Modify main onnx file size -> cache path changes again.
        fs::write(&onnx, b"graph-v2-longer").unwrap();
        let p4 = cached_model_path(&cache_dir, &onnx, "1.24.4", "cuda", "level3").unwrap();
        assert_ne!(p3, p4);

        // Touch mtime without changing size (advance by 2s to beat coarse FS ticks).
        let file = fs::OpenOptions::new().write(true).open(&onnx).unwrap();
        file.set_modified(SystemTime::now() + Duration::from_secs(2))
            .unwrap();
        let p5 = cached_model_path(&cache_dir, &onnx, "1.24.4", "cuda", "level3").unwrap();
        assert_ne!(p4, p5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prune_stale_entries_removes_only_older_entries_for_same_stem() {
        let dir = unique_temp_dir("prune");
        let keep_onnx = dir.join("encoder-newkey.onnx");
        let old_onnx = dir.join("encoder-oldkey.onnx");
        let other_onnx = dir.join("decoder_joint-other.onnx");

        for p in [&keep_onnx, &old_onnx, &other_onnx] {
            fs::write(p, b"x").unwrap();
        }

        prune_stale_entries(&dir, &keep_onnx);

        assert!(keep_onnx.exists());
        assert!(!old_onnx.exists());
        assert!(other_onnx.exists());

        let _ = fs::remove_dir_all(&dir);
    }
}
