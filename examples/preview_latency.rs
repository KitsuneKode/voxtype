//! How soon the live preview shows each word, and how right it is, for
//! preview settings (`[parakeet] streaming_chunk_secs`,
//! `streaming_right_context_secs`; left context 5.6 s).
//!
//! The stream is fed 20 ms blocks as the capture pump does. Time is
//! simulated: a block arrives at its audio timestamp and is decoded once the
//! one before is done, so a setting the GPU cannot keep up with shows up as
//! lag. A word's lag is when the stream first shows it minus when it was
//! said: the encoder frame (80 ms) of its last token in an offline decode
//! of the same audio. Words are paired by aligning the two texts.
//!
//! One JSON line per take and setting (lags in ms, the stream's text, the
//! decode time). `PREVIEW=chunk:right,...` lists the settings.
//!
//! ```text
//! PREVIEW=0.32:0.32,0.16:0.16 cargo run --release \
//!   --features parakeet-cuda,parakeet-load-dynamic,onnx-load-dynamic \
//!   --example preview_latency -- MODEL_DIR takes.jsonl > preview.jsonl
//! ```

use parakeet_rs::UnifiedStreamingConfig;
use std::time::Instant;
use voxtype::config::ParakeetConfig;
use voxtype::transcribe::parakeet_streaming::ParakeetStreamingTranscriber;

const SR: usize = 16000;
const BLOCK: usize = 320;

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    r.samples::<i16>()
        .map(|s| s.expect("sample") as f32 / 32768.0)
        .collect()
}

fn norm(w: &str) -> String {
    w.chars()
        .filter(|c| c.is_alphanumeric() || *c == '\'')
        .flat_map(char::to_lowercase)
        .collect()
}

/// Pairs of equal words (index into `a`, index into `b`), by a longest
/// common subsequence.
fn pair(a: &[String], b: &[String]) -> Vec<(usize, usize)> {
    let (n, m) = (a.len(), b.len());
    let mut d = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            d[i][j] = if a[i] == b[j] {
                d[i + 1][j + 1] + 1
            } else {
                d[i + 1][j].max(d[i][j + 1])
            };
        }
    }
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < n && j < m {
        if a[i] == b[j] {
            out.push((i, j));
            i += 1;
            j += 1;
        } else if d[i + 1][j] >= d[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// With `BENCH_WAIT_IDLE=1`, wait until the dictation daemon is idle before
/// each take, so a benchmark never competes with a real dictation for the
/// GPU (`$XDG_RUNTIME_DIR/voxtype/state`).
fn wait_idle() {
    if std::env::var("BENCH_WAIT_IDLE").map_or(true, |v| v != "1") {
        return;
    }
    let Ok(rt) = std::env::var("XDG_RUNTIME_DIR") else { return };
    let path = std::path::Path::new(&rt).join("voxtype/state");
    let mut said = false;
    while std::fs::read_to_string(&path).is_ok_and(|s| s.trim() != "idle") {
        if !said {
            eprintln!("waiting for the daemon to be idle");
            said = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let config = ParakeetConfig {
        model: args[1].clone(),
        streaming: true,
        ..ParakeetConfig::default()
    };
    let model = ParakeetStreamingTranscriber::new(&config).unwrap_or_else(|e| panic!("load: {e}"));
    let settings: Vec<(f32, f32)> = std::env::var("PREVIEW")
        .unwrap_or_else(|_| "0.32:0.32,0.16:0.16".into())
        .split(',')
        .map(|s| {
            let (c, r) = s.split_once(':').expect("chunk:right");
            (c.parse().expect("chunk"), r.parse().expect("right"))
        })
        .collect();
    let manifest = std::fs::read_to_string(&args[2]).expect("manifest");
    let base = UnifiedStreamingConfig {
        chunk_secs: 0.32,
        left_context_secs: 5.6,
        right_context_secs: 0.32,
    };
    let mut offline = model.instance(base).expect("instance");
    // Warm every setting's kernels: the daemon's are warm.
    for &(chunk, right) in &settings {
        let cfg = UnifiedStreamingConfig {
            chunk_secs: chunk,
            right_context_secs: right,
            ..base
        }
        .validate()
        .expect("setting");
        let mut s = model.instance(cfg).expect("instance");
        for b in vec![0.0f32; SR * 2].chunks(BLOCK) {
            let _ = s.transcribe_chunk(b);
        }
    }
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        wait_idle();
        let take: serde_json::Value = serde_json::from_str(line).expect("take");
        let audio = read_wav(take["wav"].as_str().expect("wav"));
        let end = take["speech_end"].as_f64().expect("speech_end") + 0.8;
        let audio = &audio[..((end * SR as f64) as usize).min(audio.len())];

        // When each word was said.
        let decode = offline.decode_offline(audio.to_vec()).expect("offline");
        let mut said: Vec<(String, f64)> = Vec::new();
        for &(id, frame) in &decode.tokens {
            let piece = offline.vocab().piece(id).unwrap_or("").to_string();
            let t = (frame + 1) as f64 * 0.08;
            match piece.strip_prefix('▁') {
                Some(rest) => said.push((rest.to_string(), t)),
                None => match said.last_mut() {
                    Some(last) => {
                        last.0.push_str(&piece);
                        last.1 = t;
                    }
                    None => said.push((piece, t)),
                },
            }
        }
        let said_words: Vec<String> = said.iter().map(|(w, _)| norm(w)).collect();

        for &(chunk, right) in &settings {
            let cfg = UnifiedStreamingConfig {
                chunk_secs: chunk,
                right_context_secs: right,
                ..base
            };
            let mut stream = model.instance(cfg).expect("instance");
            let (mut clock, mut busy, mut worst) = (0.0f64, 0.0f64, 0.0f64);
            let mut shown: Vec<(String, f64)> = Vec::new();
            let mut text = String::new();
            for (i, block) in audio.chunks(BLOCK).enumerate() {
                let arrives = ((i + 1) * BLOCK) as f64 / SR as f64;
                clock = clock.max(arrives);
                let t = Instant::now();
                let delta = stream.transcribe_chunk(block).expect("chunk");
                let d = t.elapsed().as_secs_f64();
                busy += d;
                worst = worst.max(d);
                clock += d;
                for w in delta.split_whitespace() {
                    shown.push((norm(w), clock));
                }
                text.push_str(&delta);
            }
            let shown_words: Vec<String> = shown.iter().map(|(w, _)| w.clone()).collect();
            let lags: Vec<f64> = pair(&shown_words, &said_words)
                .into_iter()
                .map(|(s, o)| (shown[s].1 - said[o].1) * 1000.0)
                .collect();
            let secs = audio.len() as f64 / SR as f64;
            println!(
                "{}",
                serde_json::json!({
                    "take": take["id"],
                    "group": take["group"],
                    "chunk": chunk,
                    "right": right,
                    "secs": secs,
                    "busy_ms": busy * 1000.0,
                    "worst_call_ms": worst * 1000.0,
                    "behind_ms": ((clock - secs).max(0.0)) * 1000.0,
                    "lags_ms": lags,
                    "words": said_words.len(),
                    "text": text.trim(),
                })
            );
        }
        eprintln!("{} done", take["id"]);
    }
}
