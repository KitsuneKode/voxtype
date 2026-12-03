//! Replay the background final pass on synthetic takes: what each
//! `final_pass_pause_secs` / `final_pass_min_clause_secs` setting delivers
//! and how long the stop waits for it.
//!
//! For every take and stop it runs the worker's own decisions
//! (`transcribe::incremental::Clauses`) on the take's audio as it would
//! arrive, polling every `poll` ms, with every decode run for real on the
//! model (CUDA with `parakeet-cuda`, else the CPU) and timed: a decode
//! started while recording keeps the worker busy for as long as it took.
//! At the stop the release tail is the daemon's (`release_tail::TailDecider`,
//! 400 ms cap); then the stop waits for a decode still running, decodes
//! clauses whose vocabulary changed (none here), and the rest, unless it was
//! ready or silent. Each distinct stretch is decoded once and its text and
//! time reused.
//!
//! Input: a JSONL manifest, one take per line, `{"id", "group", "kind",
//! "wav", "ref", "stops": [secs...]}` (16 kHz mono WAV with audio after the
//! last stop for the tail). Output: one JSON line per take, setting and stop.
//!
//! ```text
//! CONFIGS=old:0:0:0:500,p45:0.45:0.25:3:100 BENCH_VOCABULARY=names.txt \
//!   cargo run --release --features parakeet-cuda,parakeet-load-dynamic,onnx-load-dynamic \
//!   --example pause_final_pass -- MODEL_DIR takes.jsonl > results.jsonl
//! ```
//!
//! A setting is `name:pause_secs:tail_pause_secs:min_clause_secs:poll_ms`;
//! pause and tail 0 is the
//! fork before pause cuts (pieces only every 20 s, polled every 500 ms).
//! An optional sixth field pads each background clause with that many ms of
//! silence. `BENCH_CPU=1` decodes on the CPU.

use std::collections::HashMap;
use std::time::{Duration, Instant};
use voxtype::audio::release_tail::TailDecider;
use voxtype::config::{ParakeetConfig, VadConfig};
use voxtype::transcribe::incremental::{Clauses, Kind, PauseRule, Rest, Span, Step};
use voxtype::transcribe::parakeet_streaming::ParakeetStreamingTranscriber;
use voxtype::transcribe::Transcriber;

const SR: usize = 16000;
const SEGMENT: f32 = 20.0;

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    assert_eq!(r.spec().sample_rate, SR as u32, "{path}: need 16 kHz");
    r.samples::<i16>()
        .map(|s| s.expect("sample") as f32 / 32768.0)
        .collect()
}

/// Every stretch decoded once: its text and how long the decode took.
struct Decoder {
    model: ParakeetStreamingTranscriber,
    cache: HashMap<(usize, usize, bool, usize), (String, f64)>,
}

impl Decoder {
    /// `whole`: the stop's decode of the rest (`transcribe`, padded when it
    /// ends in speech); else a background piece (`transcribe_piece`).
    /// `pad`: samples of silence after the stretch (an experiment).
    fn get(&mut self, audio: &[f32], start: usize, end: usize, whole: bool, pad: usize) -> (String, f64) {
        if let Some(hit) = self.cache.get(&(start, end, whole, pad)) {
            return hit.clone();
        }
        let t = Instant::now();
        let mut padded = audio[start..end].to_vec();
        padded.resize(padded.len() + pad, 0.0);
        let piece = &padded[..];
        let text = if whole {
            self.model.transcribe(piece)
        } else {
            self.model.transcribe_piece(piece)
        }
        .unwrap_or_else(|e| panic!("decode {start}..{end}: {e}"));
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let hit = (text.trim().to_string(), ms);
        self.cache.insert((start, end, whole, pad), hit.clone());
        hit
    }
}

/// Samples the daemon's release tail keeps after a stop at `stop`.
fn release_tail(audio: &[f32], stop: usize, vad: &VadConfig) -> usize {
    let before = &audio[stop.saturating_sub(3 * SR)..stop];
    let mut tail = TailDecider::new(before, Duration::from_millis(400), vad);
    let mut at = stop;
    while at < audio.len() && !tail.done() {
        let next = (at + SR / 100).min(audio.len());
        tail.push(&audio[at..next]);
        at = next;
    }
    at - stop
}

struct Setting {
    name: String,
    rule: PauseRule,
    poll: f64,
    /// Silence after each background clause, in samples (an experiment).
    pad: usize,
}

fn settings() -> Vec<Setting> {
    std::env::var("CONFIGS")
        .unwrap_or_else(|_| "old:0:0:0:500,p45:0.45:0.25:3:100".into())
        .split(',')
        .map(|s| {
            let f: Vec<&str> = s.split(':').collect();
            Setting {
                name: f[0].to_string(),
                rule: PauseRule {
                    pause_secs: f[1].parse().expect("pause"),
                    tail_secs: f[2].parse().expect("tail pause"),
                    min_clause_secs: f[3].parse().expect("min clause"),
                },
                poll: f[4].parse::<f64>().expect("poll") / 1000.0,
                pad: f.get(5).map_or(0, |ms| ms.parse::<usize>().expect("pad") * SR / 1000),
            }
        })
        .collect()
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
    let mut config = ParakeetConfig {
        model: args[1].clone(),
        streaming: true,
        final_pass_segment_secs: SEGMENT,
        vocabulary_file: std::env::var("BENCH_VOCABULARY").ok().map(Into::into),
        ..ParakeetConfig::default()
    };
    config.cpu.forced = std::env::var("BENCH_CPU").is_ok_and(|v| v == "1");
    let t = Instant::now();
    let model = ParakeetStreamingTranscriber::new(&config).unwrap_or_else(|e| panic!("load: {e}"));
    eprintln!("loaded in {}ms", t.elapsed().as_millis());
    let vad = VadConfig {
        threshold: 0.4,
        ..VadConfig::default()
    };
    let mut decoder = Decoder {
        model,
        cache: HashMap::new(),
    };
    // Warm the model's kernels: the daemon's is warm.
    let warm = vec![0.0f32; SR];
    let _ = decoder.model.transcribe(&warm);

    let settings = settings();
    let manifest = std::fs::read_to_string(&args[2]).expect("manifest");
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        wait_idle();
        let take: serde_json::Value = serde_json::from_str(line).expect("take");
        let audio = read_wav(take["wav"].as_str().expect("wav"));
        decoder.cache.clear();
        for stop_secs in take["stops"].as_array().expect("stops") {
            let stop_secs = stop_secs.as_f64().expect("stop");
            let stop = ((stop_secs * SR as f64) as usize).min(audio.len());
            let tail = release_tail(&audio, stop, &vad);
            let fin = stop + tail;
            for s in &settings {
                let out = replay(&audio, fin, s, &mut decoder);
                let mut line = serde_json::json!({
                    "take": take["id"],
                    "group": take["group"],
                    "kind": take["kind"],
                    "setting": s.name,
                    "release": stop_secs - take["speech_end"].as_f64().unwrap_or(stop_secs),
                    "tail_ms": tail as f64 * 1000.0 / SR as f64,
                });
                let obj = line.as_object_mut().unwrap();
                for (k, v) in out.as_object().unwrap() {
                    obj.insert(k.clone(), v.clone());
                }
                let ms = obj["tail_ms"].as_f64().unwrap()
                    + obj["wait_ms"].as_f64().unwrap()
                    + obj["decode_ms"].as_f64().unwrap();
                obj.insert("stop_ms".into(), ms.into());
                println!("{}", line);
            }
        }
        eprintln!("{} done", take["id"]);
    }
}

/// One take stopped (its release tail included) at `fin`, decoded the way
/// the worker and the stop would.
fn replay(audio: &[f32], fin: usize, s: &Setting, dec: &mut Decoder) -> serde_json::Value {
    let mut clauses = Clauses::new(SR as u32, SEGMENT, s.rule);
    let mut pending: Option<(Span, String, f64)> = None;
    let (mut t, mut background_ms, mut background) = (0.0f64, 0.0f64, 0usize);
    let fin_t = fin as f64 / SR as f64;
    loop {
        t += s.poll;
        if t >= fin_t {
            break;
        }
        if let Some((span, text, done)) = &pending {
            if *done > t {
                continue;
            }
            clauses.decoded(*span, text, Some(0));
            pending = None;
        }
        let now = ((t * SR as f64) as usize).min(fin);
        clauses.observe(&audio[..now]);
        loop {
            match clauses.next(&audio[..now]) {
                Some(Step::Promote) => {
                    clauses.promote();
                }
                Some(Step::Decode(span)) => {
                    let whole = span.kind == Kind::Tail;
                    let pad = if span.kind == Kind::Piece { 0 } else { s.pad };
                    let (text, ms) = dec.get(audio, span.start, span.end, whole, pad);
                    background_ms += ms;
                    background += 1;
                    pending = Some((span, text, t + ms / 1000.0));
                    break;
                }
                None => break,
            }
        }
    }
    let mut wait = 0.0;
    if let Some((span, text, done)) = pending {
        wait = ((done - fin_t) * 1000.0).max(0.0);
        clauses.decoded(span, &text, Some(0));
    }
    let captured = &audio[..fin];
    clauses.observe(captured);
    let (rest, decode_ms, kind) = match clauses.rest(captured, 0) {
        Rest::Ready { from, text } => {
            clauses.truncate_from(from);
            (text, 0.0, "ready")
        }
        Rest::Silent => (String::new(), 0.0, "silent"),
        Rest::Decode(from) => {
            let (text, ms) = dec.get(audio, from, fin, true, 0);
            (text, ms, "decoded")
        }
    };
    let parts: Vec<serde_json::Value> = clauses
        .parts
        .iter()
        .map(|p| {
            serde_json::json!({
                "start": p.start as f64 / SR as f64,
                "end": p.end as f64 / SR as f64,
                "text": p.text,
            })
        })
        .collect();
    let mut texts: Vec<String> = clauses.parts.iter().map(|p| p.text.clone()).collect();
    texts.push(rest.clone());
    let text = texts
        .into_iter()
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    serde_json::json!({
        "wait_ms": wait,
        "decode_ms": decode_ms,
        "rest_kind": kind,
        "rest_secs": (fin - clauses.committed()) as f64 / SR as f64,
        "background_decodes": background,
        "background_ms": background_ms,
        "parts": parts,
        "rest": rest,
        "text": text,
    })
}
