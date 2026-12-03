//! Compare `[parakeet] final_pass_segment_secs` values on long WAV takes:
//! what the stop waits for, and what the cuts cost in words.
//!
//! For each take and each segment length it replays the background final
//! pass (`transcribe::incremental`): a 0.5 s poll, a piece cut once the
//! uncommitted audio is the segment plus 1 s long, cut where
//! `segment::plan_segments` puts it, and at the stop the rest decoded (cut
//! again when longer than a segment). Segment 0 is the whole take in one
//! decode, the reference the cuts are compared with.
//!
//! - `"run"` lines: the take decoded that way, piece by piece, with each
//!   piece's span, decode time and text (for scoring against the take's
//!   reference text).
//! - `"stops"` lines: the take stopped at every whole second from 20 s on,
//!   with decode time modelled as `a + b * secs` (`GPU_MS=a,b` for the
//!   GPU, measured on the owner's journal; the CPU's own fit from this run):
//!   the wait after the stop (a piece mid-decode, then the rest), and the
//!   length of the rest (what one decode must fit in GPU memory).
//!
//! ```text
//! ORT_DYLIB_PATH=.../libonnxruntime.so SEGMENTS=0,15,20,30,45 GPU_MS=60,8.5 \
//!   cargo run --release --features parakeet,parakeet-load-dynamic,onnx-load-dynamic \
//!   --example final_pass_segments -- PARAKEET.toml TAKE.wav...
//! ```

use std::time::Instant;
use voxtype::config::ParakeetConfig;
use voxtype::transcribe::segment::plan_segments;
use voxtype::transcribe::Transcriber;

const SR: usize = 16000;
const POLL: f64 = 0.5;
const LOOKAHEAD: f64 = 1.0;

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    let spec = r.spec();
    assert_eq!(spec.sample_rate, SR as u32, "{path}: need 16 kHz");
    assert_eq!(spec.channels, 1, "{path}: need mono");
    match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.expect("sample")).collect(),
        hound::SampleFormat::Int => r
            .samples::<i16>()
            .map(|s| s.expect("sample") as f32 / 32768.0)
            .collect(),
    }
}

/// The first piece the worker cuts from `tail` (what is recorded and not
/// yet committed), as `incremental` does.
fn cut(tail: &[f32], segment: f32) -> usize {
    let max_len = (segment * SR as f32) as usize;
    plan_segments(tail, SR as u32, segment)[0]
        .1
        .min(max_len)
        .min(tail.len())
}

/// The worker's pieces for a take stopped after `stop` samples, decode
/// taking `decode(samples)` seconds: the pieces, and how long the stop
/// waits for one still decoding.
fn worker(
    audio: &[f32],
    stop: usize,
    segment: f32,
    decode: &dyn Fn(usize) -> f64,
) -> (Vec<(usize, usize)>, f64) {
    let trigger = ((segment as f64 + LOOKAHEAD) * SR as f64) as usize;
    let stop_t = stop as f64 / SR as f64;
    let (mut committed, mut t, mut pieces) = (0usize, 0.0f64, Vec::new());
    loop {
        t += POLL;
        if t >= stop_t {
            return (pieces, 0.0);
        }
        let recorded = ((t * SR as f64) as usize).min(stop);
        if recorded < committed + trigger {
            continue;
        }
        let end = cut(&audio[committed..recorded], segment);
        pieces.push((committed, committed + end));
        committed += end;
        t += decode(end);
        if t > stop_t {
            return (pieces, t - stop_t);
        }
    }
}

/// The rest decoded at the stop: cut again when longer than a segment, as
/// the transcriber's own decode does.
fn rest_pieces(audio: &[f32], from: usize, stop: usize, segment: f32) -> Vec<(usize, usize)> {
    if segment <= 0.0 {
        return vec![(from, stop)];
    }
    plan_segments(&audio[from..stop], SR as u32, segment)
        .into_iter()
        .map(|(a, b)| (from + a, from + b))
        .collect()
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let segments: Vec<f32> = std::env::var("SEGMENTS")
        .unwrap_or_else(|_| "0,15,20,30,45".into())
        .split(',')
        .map(|s| s.parse().expect("SEGMENTS"))
        .collect();
    let gpu: Vec<f64> = std::env::var("GPU_MS")
        .unwrap_or_else(|_| "60,8.5".into())
        .split(',')
        .map(|s| s.parse().expect("GPU_MS"))
        .collect();
    // STOPS_ONLY=a,b: no model, no decoding; the stop sweep only, with the
    // CPU's decode time modelled as a + b * secs.
    let stops_only: Option<Vec<f64>> = std::env::var("STOPS_ONLY").ok().map(|v| {
        v.split(',')
            .map(|s| s.parse().expect("STOPS_ONLY"))
            .collect()
    });
    let model = if stops_only.is_none() {
        let config: ParakeetConfig =
            toml::from_str(&std::fs::read_to_string(&args[1]).expect("config")).expect("parse");
        assert_eq!(
            config.final_pass_segment_secs, 0.0,
            "the bench cuts, not the model"
        );
        let t = Instant::now();
        let model =
            voxtype::transcribe::parakeet_streaming::ParakeetStreamingTranscriber::new(&config)
                .unwrap_or_else(|e| panic!("load: {e}"));
        eprintln!("loaded in {}ms", t.elapsed().as_millis());
        Some(model)
    } else {
        None
    };

    let mut cpu_fit: Vec<(f64, f64)> = Vec::new();
    let mut takes = Vec::new();
    for file in &args[2..] {
        let audio = read_wav(file);
        let len = audio.len();
        let Some(model) = model.as_ref() else {
            takes.push(audio);
            continue;
        };
        for &segment in &segments {
            let (pieces, _) = if segment > 0.0 {
                worker(&audio, len, segment, &|_| 0.0)
            } else {
                (Vec::new(), 0.0)
            };
            let from = pieces.last().map_or(0, |p| p.1);
            let rest = rest_pieces(&audio, from, len, segment);
            let mut out = Vec::new();
            for (i, &(a, b)) in pieces.iter().chain(rest.iter()).enumerate() {
                let last = i == pieces.len() + rest.len() - 1;
                let t = Instant::now();
                let text = if last {
                    model.transcribe(&audio[a..b])
                } else {
                    model.transcribe_piece(&audio[a..b])
                }
                .unwrap_or_else(|e| format!("<error: {e}>"));
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                cpu_fit.push(((b - a) as f64 / SR as f64, ms));
                out.push(serde_json::json!({
                    "start": a as f64 / SR as f64, "end": b as f64 / SR as f64,
                    "ms": ms.round(), "rest": i >= pieces.len(), "text": text.trim(),
                }));
            }
            println!(
                "{}",
                serde_json::json!({"kind": "run", "take": file, "segment": segment, "pieces": out})
            );
        }
        takes.push(audio);
    }

    // Least squares a + b * secs over the decodes this run made of at most
    // 50 s (what pieces and rests are; whole takes grow faster than that).
    let cpu = match &stops_only {
        Some(v) => [v[0], v[1]],
        None => {
            cpu_fit.retain(|p| p.0 <= 50.0);
            let n = cpu_fit.len() as f64;
            let (sx, sy) = cpu_fit
                .iter()
                .fold((0.0, 0.0), |(x, y), p| (x + p.0, y + p.1));
            let (mx, my) = (sx / n, sy / n);
            let sxx: f64 = cpu_fit.iter().map(|p| (p.0 - mx).powi(2)).sum();
            let sxy: f64 = cpu_fit.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
            [my - sxy / sxx * mx, sxy / sxx]
        }
    };
    eprintln!("cpu decode ms = {:.0} + {:.1} * secs", cpu[0], cpu[1]);

    for (name, model) in [("gpu", [gpu[0], gpu[1]]), ("cpu", cpu)] {
        let decode =
            move |samples: usize| (model[0] + model[1] * samples as f64 / SR as f64) / 1000.0;
        for &segment in segments.iter().filter(|s| **s > 0.0) {
            let (mut after, mut rests) = (Vec::new(), Vec::new());
            for (file, audio) in args[2..].iter().zip(&takes) {
                let _ = file;
                let mut stop = 20 * SR;
                while stop <= audio.len() {
                    let (pieces, wait) = worker(audio, stop, segment, &decode);
                    let from = pieces.last().map_or(0, |p| p.1);
                    let rest: f64 = rest_pieces(audio, from, stop, segment)
                        .iter()
                        .map(|&(a, b)| decode(b - a))
                        .sum();
                    after.push((wait + rest) * 1000.0);
                    rests.push((stop - from) as f64 / SR as f64);
                    stop += SR;
                }
            }
            println!(
                "{}",
                serde_json::json!({
                    "kind": "stops", "model": name, "segment": segment, "stops": after.len(),
                    "after_ms": {"median": pct(&mut after, 0.5).round(), "p90": pct(&mut after, 0.9).round(), "max": pct(&mut after, 1.0).round()},
                    "rest_secs": {"median": (pct(&mut rests, 0.5) * 10.0).round() / 10.0, "max": (pct(&mut rests, 1.0) * 10.0).round() / 10.0},
                })
            );
        }
    }
}
