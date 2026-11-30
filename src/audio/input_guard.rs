//! Detection for audio captures that open but never deliver sound.
//!
//! A source can fail in three ways that all record silence: it sends only
//! samples that are exactly zero, it sends no buffers at all (a PipeWire
//! source nothing drives), or nothing is linked to its input (a virtual
//! source such as EasyEffects' whose chain was unlinked). The detector
//! catches the first from the samples, a wall-clock deadline the second,
//! and [`UnlinkedReporter`] the third from the PipeWire graph.

use std::f32::consts::PI;
use std::time::Duration;

use tokio::sync::mpsc;

use crate::config::DeadInputConfig;

const CUTOFF_HZ: f32 = 150.0;
const FRAME_MS: u32 = 100;
const SETTLE_MS: u32 = 100;
const MIN_WINDOW_MS: u32 = 300;
/// Time a capture is given to open its device before its window starts,
/// for the wall-clock deadline that catches a source sending no buffers.
const OPEN_GRACE_MS: u32 = 1_000;

/// The result of observing the start of a capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// More samples are required before a decision can be made.
    Pending,
    /// The capture delivered a frame at or above the configured threshold.
    Live,
    /// The observation window ended without an audible frame.
    Dead,
}

/// Why a capture was judged dead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadInputCause {
    /// The window's samples arrived and every one was exactly zero.
    DigitalSilence,
    /// The deadline passed with fewer than half the window's samples
    /// delivered, none of them non-zero: the source sends no buffers.
    NoAudio,
    /// The source has inputs and nothing is linked to them.
    Unlinked,
}

/// A second-order Butterworth high-pass filter, primed to the first sample.
struct HighPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
    primed: bool,
}

impl HighPass {
    fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;

        Self {
            b0: ((1.0 + cos_w0) / 2.0) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: ((1.0 + cos_w0) / 2.0) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            primed: false,
        }
    }

    fn process(&mut self, input: f32) -> f32 {
        if !self.primed {
            self.x1 = input;
            self.x2 = input;
            self.primed = true;
            // A high-pass filter sees the initial transition to a DC offset
            // as sound unless its input history starts at that offset.
        }

        let output = self.b0 * input + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = input;
        self.y2 = self.y1;
        self.y1 = output;
        output
    }
}

/// Measures the first frames of a capture for audible input.
pub struct DeadInputDetector {
    filter: HighPass,
    threshold: f32,
    frame_len: usize,
    settle_left: usize,
    window_left: usize,
    frame_energy: f64,
    frame_filled: usize,
    peak_rms: f32,
    /// Whether any sample since the capture started was not exactly zero.
    /// Only a source that has never produced one is judged dead: a quiet
    /// or noise-gated microphone, or one with a DC offset, is left alone.
    saw_nonzero: bool,
    /// Samples observed, and how many the settle period and window hold.
    samples_seen: usize,
    expected: usize,
    cause: DeadInputCause,
    verdict: Verdict,
}

impl DeadInputDetector {
    /// Create a detector for a capture running at `sample_rate`.
    pub fn new(sample_rate: u32, config: &DeadInputConfig) -> Self {
        let sample_rate = sample_rate.max(1);
        let samples_per_ms = sample_rate as f32 / 1_000.0;
        let frame_len = ((FRAME_MS as f32 * samples_per_ms) as usize).max(1);
        let window_ms = effective_window_ms(config);
        let settle_left = (SETTLE_MS as f32 * samples_per_ms) as usize;
        let window_left = ((window_ms as f32 * samples_per_ms) as usize).max(frame_len);

        Self {
            filter: HighPass::new(CUTOFF_HZ, sample_rate as f32),
            threshold: dbfs_to_linear(config.threshold_dbfs),
            frame_len,
            settle_left,
            window_left,
            frame_energy: 0.0,
            frame_filled: 0,
            peak_rms: 0.0,
            saw_nonzero: false,
            samples_seen: 0,
            expected: settle_left + window_left,
            cause: DeadInputCause::DigitalSilence,
            verdict: Verdict::Pending,
        }
    }

    /// How long after the capture is armed [`Self::expire`] should decide:
    /// the settle period and window, plus time for the device to open.
    pub fn deadline_after(config: &DeadInputConfig) -> Duration {
        Duration::from_millis(u64::from(
            SETTLE_MS + effective_window_ms(config) + OPEN_GRACE_MS,
        ))
    }

    /// Decide at the wall-clock deadline, however few samples arrived: a
    /// source that never produced a non-zero sample is dead. Samples only
    /// count down the window, so without this a source sending no buffers
    /// stays pending for the whole take.
    pub fn expire(&mut self) -> Verdict {
        if self.verdict == Verdict::Pending {
            self.verdict = if self.saw_nonzero {
                Verdict::Live
            } else {
                if self.samples_seen * 2 < self.expected {
                    self.cause = DeadInputCause::NoAudio;
                }
                Verdict::Dead
            };
        }
        self.verdict
    }

    /// Why the capture was judged dead (meaningful once it is).
    pub fn cause(&self) -> DeadInputCause {
        self.cause
    }

    /// Observe a chunk and return the current verdict.
    pub fn push(&mut self, chunk: &[f32]) -> Verdict {
        if self.verdict != Verdict::Pending {
            return self.verdict;
        }

        self.samples_seen += chunk.len();
        for &sample in chunk {
            if sample != 0.0 {
                self.saw_nonzero = true;
            }
            let filtered = self.filter.process(sample);
            if self.settle_left > 0 {
                self.settle_left -= 1;
                continue;
            }

            self.frame_energy += f64::from(filtered) * f64::from(filtered);
            self.frame_filled += 1;
            self.window_left -= 1;

            if self.frame_filled == self.frame_len {
                let rms = (self.frame_energy / self.frame_filled as f64).sqrt() as f32;
                self.peak_rms = self.peak_rms.max(rms);
                self.frame_energy = 0.0;
                self.frame_filled = 0;
                if rms >= self.threshold {
                    self.verdict = Verdict::Live;
                    return self.verdict;
                }
            }

            if self.window_left == 0 {
                self.verdict = if self.saw_nonzero {
                    Verdict::Live
                } else {
                    Verdict::Dead
                };
                return self.verdict;
            }
        }

        self.verdict
    }

    /// The loudest observed frame in dBFS.
    pub fn peak_dbfs(&self) -> f32 {
        linear_to_dbfs(self.peak_rms)
    }
}

/// The information the daemon needs to report a dead input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeadInputReport {
    /// The loudest 100 ms frame observed, in dBFS.
    pub peak_dbfs: f32,
    /// The configured level required for a live input, in dBFS.
    pub threshold_dbfs: f32,
    /// The observation window the detector applied, in milliseconds: the
    /// configured window, raised to the shortest window the guard supports.
    pub window_ms: u32,
    /// What the source did wrong.
    pub cause: DeadInputCause,
}

/// A detector wired to the daemon's one-shot report channel.
pub struct DeadInputGuard {
    detector: DeadInputDetector,
    report_tx: mpsc::Sender<DeadInputReport>,
    threshold_dbfs: f32,
    window_ms: u32,
    deadline: tokio::time::Instant,
}

impl DeadInputGuard {
    /// Create a guard and the receiver for its single possible dead-input report.
    pub fn new(
        sample_rate: u32,
        config: &DeadInputConfig,
    ) -> (Self, mpsc::Receiver<DeadInputReport>) {
        let (report_tx, report_rx) = mpsc::channel(1);
        (
            Self {
                detector: DeadInputDetector::new(sample_rate, config),
                report_tx,
                threshold_dbfs: config.threshold_dbfs,
                window_ms: effective_window_ms(config),
                deadline: tokio::time::Instant::now() + DeadInputDetector::deadline_after(config),
            },
            report_rx,
        )
    }

    /// When the guard decides even if no buffer arrives (see
    /// [`DeadInputDetector::expire`]).
    pub fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }

    /// Observe a chunk. Returns `true` once no further observations are needed.
    pub fn observe(&mut self, chunk: &[f32]) -> bool {
        let verdict = self.detector.push(chunk);
        self.settle(verdict)
    }

    /// Decide at the deadline. Always returns `true`.
    pub fn expire(&mut self) -> bool {
        let verdict = self.detector.expire();
        self.settle(verdict)
    }

    /// The reporter for the PipeWire link check, sending on this guard's
    /// channel.
    pub fn unlinked_reporter(&self) -> UnlinkedReporter {
        UnlinkedReporter {
            report_tx: self.report_tx.clone(),
            report: DeadInputReport {
                peak_dbfs: f32::NEG_INFINITY,
                threshold_dbfs: self.threshold_dbfs,
                window_ms: self.window_ms,
                cause: DeadInputCause::Unlinked,
            },
        }
    }

    fn settle(&mut self, verdict: Verdict) -> bool {
        match verdict {
            Verdict::Pending => false,
            Verdict::Live => true,
            Verdict::Dead => {
                let report = DeadInputReport {
                    peak_dbfs: self.detector.peak_dbfs(),
                    threshold_dbfs: self.threshold_dbfs,
                    window_ms: self.window_ms,
                    cause: self.detector.cause(),
                };
                if let Err(error) = self.report_tx.try_send(report) {
                    tracing::debug!(%error, "dead-input report receiver dropped");
                }
                true
            }
        }
    }
}

/// When the link check looks at the graph after the capture starts: once
/// the capture's own links exist, and again before it reports, so a source
/// whose chain links only once something records from it is not flagged.
const LINK_CHECKS: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(1)];

/// How long one `pw-dump` may take. A wedged sound server never answers.
const PW_DUMP_TIMEOUT: Duration = Duration::from_secs(1);

/// Reports a source nothing is linked to, on a [`DeadInputGuard`]'s channel.
pub struct UnlinkedReporter {
    report_tx: mpsc::Sender<DeadInputReport>,
    report: DeadInputReport,
}

impl UnlinkedReporter {
    /// Check the source the capture of `configured_device` records from,
    /// and report it when it stays unlinked through every check.
    pub async fn run(self, configured_device: &str) {
        let Some(source) = recorded_source(configured_device).await else {
            return;
        };
        for wait in LINK_CHECKS {
            tokio::time::sleep(wait).await;
            if self.report_tx.is_closed() {
                return;
            }
            if source_links_now(&source).await != SourceLinks::Unlinked {
                return;
            }
        }
        tracing::warn!(source = %source, "the recorded source has nothing linked to its input");
        let _ = self.report_tx.try_send(self.report);
    }
}

/// Whether anything feeds the source a capture records from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceLinks {
    /// Something is linked to its input.
    Fed,
    /// It has inputs and nothing is linked to them.
    Unlinked,
    /// Not judged: a hardware source (no inputs), or not in the graph.
    Unknown,
}

/// Read the PipeWire graph now and judge `source` in it.
pub async fn source_links_now(source: &str) -> SourceLinks {
    let dump = tokio::process::Command::new("pw-dump")
        .arg("--no-colors")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(PW_DUMP_TIMEOUT, dump).await {
        Ok(Ok(output)) if output.status.success() => {
            match serde_json::from_slice::<serde_json::Value>(&output.stdout) {
                Ok(graph) => source_links(&graph, source),
                Err(_) => SourceLinks::Unknown,
            }
        }
        _ => SourceLinks::Unknown,
    }
}

/// Judge `source` (a node name or object serial) in `pw-dump`'s output.
///
/// A source with input ports is fed when a link reaches one of them. One
/// without (the playback half of a filter-chain or loopback, whose capture
/// half shares its `node.link-group`) is fed when a link reaches a partner's
/// input. A source with neither is a device and is not judged.
pub fn source_links(graph: &serde_json::Value, source: &str) -> SourceLinks {
    let Some(objects) = graph.as_array() else {
        return SourceLinks::Unknown;
    };
    let of_type = |kind: &'static str| {
        objects
            .iter()
            .filter(move |o| o.get("type").and_then(|t| t.as_str()) == Some(kind))
    };
    let id = |o: &serde_json::Value| o.get("id").and_then(|i| i.as_u64());
    let prop = |o: &serde_json::Value, key: &str| -> Option<String> {
        let value = o.get("info")?.get("props")?.get(key)?;
        value
            .as_str()
            .map(str::to_owned)
            .or_else(|| value.as_u64().map(|n| n.to_string()))
    };
    let nodes: Vec<&serde_json::Value> = of_type("PipeWire:Interface:Node").collect();
    let Some(node) = nodes.iter().find(|n| {
        prop(n, "node.name").as_deref() == Some(source)
            || prop(n, "object.serial").as_deref() == Some(source)
    }) else {
        return SourceLinks::Unknown;
    };
    let input_nodes = |node_id: u64| {
        of_type("PipeWire:Interface:Port").any(|p| {
            p.get("info")
                .and_then(|i| i.get("direction"))
                .and_then(|d| d.as_str())
                == Some("input")
                && prop(p, "node.id").and_then(|n| n.parse::<u64>().ok()) == Some(node_id)
        })
    };
    let Some(node_id) = id(node) else {
        return SourceLinks::Unknown;
    };
    let fed_through: Vec<u64> = if input_nodes(node_id) {
        vec![node_id]
    } else {
        let Some(group) = prop(node, "node.link-group") else {
            return SourceLinks::Unknown;
        };
        nodes
            .iter()
            .filter(|n| prop(n, "node.link-group").as_deref() == Some(group.as_str()))
            .filter_map(|n| id(n))
            .filter(|&n| n != node_id && input_nodes(n))
            .collect()
    };
    if fed_through.is_empty() {
        return SourceLinks::Unknown;
    }
    let linked = of_type("PipeWire:Interface:Link").any(|l| {
        l.get("info")
            .and_then(|i| i.get("input-node-id"))
            .and_then(|n| n.as_u64())
            .is_some_and(|n| fed_through.contains(&n))
    });
    if linked {
        SourceLinks::Fed
    } else {
        SourceLinks::Unlinked
    }
}

/// Convert a dBFS value to a linear RMS amplitude.
fn dbfs_to_linear(dbfs: f32) -> f32 {
    10.0_f32.powf(dbfs / 20.0)
}

/// Convert a linear RMS amplitude to dBFS.
fn linear_to_dbfs(linear: f32) -> f32 {
    if linear <= 0.0 {
        f32::NEG_INFINITY
    } else {
        20.0 * linear.log10()
    }
}

/// The observation window the detector applies: the configured window,
/// raised to the shortest window the guard supports.
fn effective_window_ms(config: &DeadInputConfig) -> u32 {
    config.window_ms.max(MIN_WINDOW_MS)
}

/// How long the alert waits for `pactl` to name the default source. A dead
/// input can be a wedged sound server, and then pactl never answers; the
/// alert must not hold the daemon's event loop while it waits.
const SOURCE_LABEL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// What the alert calls the source when it cannot learn its name.
const DEFAULT_SOURCE_LABEL: &str = "the default microphone";

/// The source a capture of `configured_device` records from, when it is
/// not the sound server's default: a named device, or for `"default"` the
/// node the PipeWire or PulseAudio ALSA plugin is pointed at
/// (`PIPEWIRE_NODE`, then `PULSE_SOURCE`, as a service drop-in sets them).
pub fn chosen_source(
    configured_device: &str,
    env: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    if configured_device != "default" {
        return Some(configured_device.to_owned());
    }
    ["PIPEWIRE_NODE", "PULSE_SOURCE"]
        .into_iter()
        .filter_map(&env)
        .map(|value| value.trim().to_owned())
        .find(|value| !value.is_empty())
}

/// The source a capture of `configured_device` records from: see
/// [`chosen_source`], else the sound server's default source.
pub async fn recorded_source(configured_device: &str) -> Option<String> {
    if let Some(source) = chosen_source(configured_device, |key| std::env::var(key).ok()) {
        return Some(source);
    }
    let query = tokio::process::Command::new("pactl")
        .arg("get-default-source")
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(SOURCE_LABEL_TIMEOUT, query).await {
        Ok(Ok(output)) if output.status.success() => {
            let source = String::from_utf8_lossy(&output.stdout).trim().to_owned();
            (!source.is_empty()).then_some(source)
        }
        _ => None,
    }
}

/// Resolve the source name to show in a dead-input alert.
pub async fn source_label(configured_device: &str) -> String {
    recorded_source(configured_device)
        .await
        .unwrap_or_else(|| DEFAULT_SOURCE_LABEL.to_owned())
}

/// The dead-input alert's title and body for `report`, naming `source`.
pub fn alert_text(report: &DeadInputReport, source: &str) -> (&'static str, String) {
    let seconds = report.window_ms as f32 / 1_000.0;
    match report.cause {
        DeadInputCause::DigitalSilence => (
            "Microphone silent",
            format!(
                "No sound from {source} in the first {seconds:.1} seconds. \
                 Check that the microphone is powered on and unmuted."
            ),
        ),
        DeadInputCause::NoAudio => (
            "Microphone sends no audio",
            format!(
                "{source} delivered no audio in the first {seconds:.1} seconds. \
                 Check that it exists and is connected to a microphone."
            ),
        ),
        DeadInputCause::Unlinked => (
            "Microphone not connected",
            format!(
                "Nothing is connected to the input of {source}, so it records \
                 only silence. Reconnect it, or restart what feeds it."
            ),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATE: u32 = 16_000;

    fn config() -> DeadInputConfig {
        DeadInputConfig::default()
    }

    fn verdict_of(samples: &[f32], config: &DeadInputConfig) -> Verdict {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, config);
        detector.push(samples)
    }

    fn samples_for(seconds: f32) -> usize {
        (SAMPLE_RATE as f32 * seconds) as usize
    }

    fn noise(length: usize, rms: f32) -> Vec<f32> {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 11) as f32 / (1_u64 << 53) as f32 * 2.0 - 1.0;
                unit * rms * 1.732
            })
            .collect()
    }

    fn tone(length: usize, frequency: f32, amplitude: f32, offset: f32) -> Vec<f32> {
        (0..length)
            .map(|index| {
                offset
                    + amplitude * (2.0 * PI * frequency * index as f32 / SAMPLE_RATE as f32).sin()
            })
            .collect()
    }

    #[test]
    fn digital_silence_is_dead() {
        assert_eq!(
            verdict_of(&vec![0.0; samples_for(6.0)], &config()),
            Verdict::Dead
        );
    }

    #[test]
    fn constant_dc_offset_is_left_alone() {
        // Not exact zeros, so not provably dead: some working microphones
        // sit on an offset between words.
        assert_eq!(
            verdict_of(&vec![-0.19; samples_for(6.0)], &config()),
            Verdict::Live
        );
    }

    #[test]
    fn room_noise_is_live() {
        assert_eq!(
            verdict_of(&noise(samples_for(2.0), 0.001), &config()),
            Verdict::Live
        );
    }

    #[test]
    fn room_noise_on_dc_offset_is_live() {
        let mut samples = noise(samples_for(2.0), 0.001);
        for sample in &mut samples {
            *sample -= 0.19;
        }
        assert_eq!(verdict_of(&samples, &config()), Verdict::Live);
    }

    #[test]
    fn speech_band_tone_is_live() {
        assert_eq!(
            verdict_of(&tone(samples_for(2.0), 440.0, 0.01, -0.19), &config()),
            Verdict::Live
        );
    }

    #[test]
    fn sub_audible_drift_is_left_alone() {
        assert_eq!(
            verdict_of(&tone(samples_for(6.0), 3.0, 0.01, -0.19), &config()),
            Verdict::Live
        );
    }

    #[test]
    fn a_noise_gate_that_opens_late_is_left_alone() {
        // A gated source outputs exact zeros until the user speaks. One
        // non-zero sample anywhere in the window is enough.
        let mut samples = vec![0.0; samples_for(4.5)];
        samples.push(1e-6);
        samples.extend(vec![0.0; samples_for(1.0)]);
        assert_eq!(verdict_of(&samples, &config()), Verdict::Live);
    }

    #[test]
    fn leading_silence_before_speech_is_live() {
        let mut samples = vec![0.0; samples_for(1.1)];
        samples.extend(noise(samples_for(1.5), 0.001));
        let config = DeadInputConfig {
            window_ms: 2_500,
            ..config()
        };
        assert_eq!(verdict_of(&samples, &config), Verdict::Live);
    }

    #[test]
    fn silence_remains_pending_until_the_window_closes() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        // 100 ms settle plus the 5 s default window.
        assert_eq!(detector.push(&vec![0.0; 81_599]), Verdict::Pending);
        assert_eq!(detector.push(&[0.0]), Verdict::Dead);
    }

    #[test]
    fn too_short_a_window_is_raised_to_the_minimum() {
        let config = DeadInputConfig {
            window_ms: 0,
            ..config()
        };
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config);
        assert_eq!(detector.push(&vec![0.0; 6_399]), Verdict::Pending);
        assert_eq!(detector.push(&[0.0]), Verdict::Dead);
    }

    #[test]
    fn chunked_samples_match_a_single_buffer() {
        let samples = noise(samples_for(2.0), 0.001);
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        let mut verdict = Verdict::Pending;
        for chunk in samples.chunks(137) {
            verdict = detector.push(chunk);
            if verdict != Verdict::Pending {
                break;
            }
        }
        assert_eq!(verdict, Verdict::Live);
        assert_eq!(verdict_of(&samples, &config()), Verdict::Live);
    }

    #[test]
    fn a_decided_verdict_never_changes() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        assert_eq!(detector.push(&vec![0.0; samples_for(6.0)]), Verdict::Dead);
        assert_eq!(detector.push(&noise(samples_for(2.0), 0.1)), Verdict::Dead);
    }

    #[test]
    fn a_startup_click_counts_as_input() {
        // Any sample that is not zero proves the source is delivering.
        let mut samples = noise(samples_for(0.01), 0.05);
        samples.extend(vec![0.0; samples_for(6.0)]);
        assert_eq!(verdict_of(&samples, &config()), Verdict::Live);
    }

    #[test]
    fn a_raised_threshold_cannot_kill_live_audio() {
        // The threshold only lets loud input end the check early; quiet
        // input is still live because its samples are not zero.
        let config = DeadInputConfig {
            threshold_dbfs: -40.0,
            ..config()
        };
        assert_eq!(
            verdict_of(&noise(samples_for(6.0), 0.001), &config),
            Verdict::Live
        );
    }

    #[test]
    fn peak_dbfs_reports_the_loudest_frame() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        detector.push(&vec![0.0; samples_for(6.0)]);
        assert_eq!(detector.peak_dbfs(), f32::NEG_INFINITY);

        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        detector.push(&noise(samples_for(2.0), 0.01));
        assert!((detector.peak_dbfs() + 40.0).abs() < 3.0);
    }

    #[test]
    fn a_source_that_sends_no_buffers_is_dead_at_the_deadline() {
        // 30 Nov: the dictation source was linked to nothing for hours and
        // delivered no buffers, so the per-sample window never closed.
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        assert_eq!(detector.push(&[]), Verdict::Pending);
        assert_eq!(detector.expire(), Verdict::Dead);
        assert_eq!(detector.cause(), DeadInputCause::NoAudio);
    }

    #[test]
    fn a_trickle_of_zeros_is_no_audio_too() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        detector.push(&vec![0.0; samples_for(0.5)]);
        assert_eq!(detector.expire(), Verdict::Dead);
        assert_eq!(detector.cause(), DeadInputCause::NoAudio);
    }

    #[test]
    fn zero_buffers_short_of_the_window_are_digital_silence_at_the_deadline() {
        // Buffers arrived, slower than real time, every sample zero.
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        assert_eq!(
            detector.push(&vec![0.0; samples_for(4.0)]),
            Verdict::Pending
        );
        assert_eq!(detector.expire(), Verdict::Dead);
        assert_eq!(detector.cause(), DeadInputCause::DigitalSilence);
    }

    #[test]
    fn a_full_window_of_zeros_is_digital_silence() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        assert_eq!(detector.push(&vec![0.0; samples_for(6.0)]), Verdict::Dead);
        assert_eq!(detector.cause(), DeadInputCause::DigitalSilence);
    }

    #[test]
    fn a_source_that_made_any_sound_is_live_at_the_deadline() {
        let mut detector = DeadInputDetector::new(SAMPLE_RATE, &config());
        let mut samples = vec![0.0; samples_for(0.2)];
        samples.push(1e-6);
        detector.push(&samples);
        assert_eq!(detector.expire(), Verdict::Live);
    }

    #[test]
    fn the_deadline_is_the_window_plus_settle_and_open_time() {
        assert_eq!(
            DeadInputDetector::deadline_after(&config()),
            Duration::from_millis(100 + 5_000 + 1_000)
        );
    }

    fn graph(json: &str) -> serde_json::Value {
        serde_json::from_str(json).unwrap()
    }

    fn node(id: u64, name: &str, group: Option<&str>) -> String {
        let group = group.map_or(String::new(), |g| format!(r#", "node.link-group": "{g}""#));
        format!(
            r#"{{"id": {id}, "type": "PipeWire:Interface:Node",
                "info": {{"props": {{"node.name": "{name}", "object.serial": {serial}{group}}}}}}}"#,
            serial = id + 1000
        )
    }

    fn port(id: u64, node: u64, direction: &str) -> String {
        format!(
            r#"{{"id": {id}, "type": "PipeWire:Interface:Port",
                "info": {{"direction": "{direction}", "props": {{"node.id": {node}}}}}}}"#
        )
    }

    fn link(id: u64, from: u64, to: u64) -> String {
        format!(
            r#"{{"id": {id}, "type": "PipeWire:Interface:Link",
                "info": {{"output-node-id": {from}, "input-node-id": {to}}}}}"#
        )
    }

    fn dump(objects: &[String]) -> serde_json::Value {
        graph(&format!("[{}]", objects.join(",")))
    }

    #[test]
    fn a_virtual_source_with_nothing_linked_to_its_input_is_unlinked() {
        // easyeffects_source on 30 Nov: a null-audio-sink with two input
        // ports and no link into them.
        let g = dump(&[
            node(96, "easyeffects_source", Some("ee_source_group")),
            port(200, 96, "input"),
            port(201, 96, "input"),
            port(202, 96, "output"),
        ]);
        assert_eq!(
            source_links(&g, "easyeffects_source"),
            SourceLinks::Unlinked
        );
    }

    #[test]
    fn a_virtual_source_something_links_into_is_fed() {
        let g = dump(&[
            node(96, "easyeffects_source", Some("ee_source_group")),
            node(105, "ee_sie_output_level", Some("ee_source_group")),
            port(200, 96, "input"),
            link(300, 105, 96),
        ]);
        assert_eq!(source_links(&g, "easyeffects_source"), SourceLinks::Fed);
    }

    #[test]
    fn a_filter_chain_source_is_judged_by_its_capture_half() {
        // kuwai_dictation_mic: the Audio/Source half has no inputs; its
        // capture half in the same link group reads the microphone.
        let mut objects = vec![
            node(39, "kuwai_dictation_mic.in", Some("filter-chain-1-29")),
            node(40, "kuwai_dictation_mic", Some("filter-chain-1-29")),
            node(65, "alsa_input.pci-0000_00_1f.3.analog-stereo", None),
            port(210, 39, "input"),
            port(211, 40, "output"),
        ];
        let unlinked = dump(&objects);
        assert_eq!(
            source_links(&unlinked, "kuwai_dictation_mic"),
            SourceLinks::Unlinked
        );

        objects.push(link(310, 65, 39));
        let fed = dump(&objects);
        assert_eq!(source_links(&fed, "kuwai_dictation_mic"), SourceLinks::Fed);
    }

    #[test]
    fn a_device_source_or_an_unknown_name_is_not_judged() {
        let g = dump(&[
            node(65, "alsa_input.pci-0000_00_1f.3.analog-stereo", None),
            port(220, 65, "output"),
        ]);
        assert_eq!(
            source_links(&g, "alsa_input.pci-0000_00_1f.3.analog-stereo"),
            SourceLinks::Unknown
        );
        assert_eq!(source_links(&g, "no_such_source"), SourceLinks::Unknown);
        assert_eq!(source_links(&graph("{}"), "x"), SourceLinks::Unknown);
    }

    #[test]
    fn a_source_named_by_its_serial_is_found() {
        let g = dump(&[node(96, "easyeffects_source", None), port(200, 96, "input")]);
        assert_eq!(source_links(&g, "1096"), SourceLinks::Unlinked);
    }

    #[test]
    fn the_recorded_source_is_the_one_the_alsa_plugin_is_pointed_at() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.to_string())
            }
        };
        let drop_in = &[
            ("PIPEWIRE_NODE", "kuwai_dictation_mic"),
            ("PULSE_SOURCE", "other"),
        ];
        assert_eq!(
            chosen_source("default", env(drop_in)).as_deref(),
            Some("kuwai_dictation_mic")
        );
        assert_eq!(
            chosen_source(
                "default",
                env(&[("PIPEWIRE_NODE", " "), ("PULSE_SOURCE", "mic")])
            )
            .as_deref(),
            Some("mic")
        );
        assert_eq!(chosen_source("default", env(&[])), None);
        assert_eq!(
            chosen_source("hw:1", env(drop_in)).as_deref(),
            Some("hw:1"),
            "a configured device wins over the environment"
        );
    }

    #[test]
    fn each_alert_names_the_source_and_what_went_wrong() {
        let report = |cause| DeadInputReport {
            peak_dbfs: f32::NEG_INFINITY,
            threshold_dbfs: -100.0,
            window_ms: 5_000,
            cause,
        };
        for (cause, title, says) in [
            (
                DeadInputCause::DigitalSilence,
                "Microphone silent",
                "No sound from kuwai_dictation_mic",
            ),
            (
                DeadInputCause::NoAudio,
                "Microphone sends no audio",
                "kuwai_dictation_mic delivered no audio",
            ),
            (
                DeadInputCause::Unlinked,
                "Microphone not connected",
                "input of kuwai_dictation_mic",
            ),
        ] {
            let (got_title, body) = alert_text(&report(cause), "kuwai_dictation_mic");
            assert_eq!(got_title, title);
            assert!(body.contains(says), "{body}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn the_unlinked_report_goes_on_the_guards_channel() {
        let (guard, mut reports) = DeadInputGuard::new(SAMPLE_RATE, &config());
        let reporter = guard.unlinked_reporter();
        let _ = reporter.report_tx.try_send(reporter.report);
        let report = reports.recv().await.unwrap();
        assert_eq!(report.cause, DeadInputCause::Unlinked);
        drop(guard);
    }

    #[test]
    fn dbfs_conversion_round_trips() {
        assert!((linear_to_dbfs(dbfs_to_linear(-90.0)) + 90.0).abs() < 1e-3);
        assert!((dbfs_to_linear(0.0) - 1.0).abs() < 1e-6);
    }
}
