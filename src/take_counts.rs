//! How each take ended, counts only: never a word of the take.
//!
//! Every take with an id ends with exactly one `take_outcome` line in its
//! timing record, `$XDG_RUNTIME_DIR/voxtype/takes/<id>/timing.jsonl`
//! (Shuush's `shuush_timing.py` appends its stage events to the same file;
//! it reads only the events it knows), whichever way it ended: delivered,
//! committed by Shuush's input method, recovered, copied, failed, cancelled
//! or empty. A report like "the result has half my words" is traced with it:
//!
//! - recognition: `live_chars` (what the take showed at the stop) against
//!   `final_pass_chars` (what the full-context pass made of the same audio),
//!   with `speech_secs` saying how much of `audio_secs` was speech;
//! - cleanup: `final_pass_chars` against `delivered_chars`;
//! - delivery: `outcome`, `driver`, `target` (the window the text went to
//!   was the take's), and `acknowledged_chars` (what the field itself says
//!   it gained, when it reports its text).
//!
//! A private take's line says only `"outcome": "private"`: no counts.
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;

/// How the take ended (the take's own view of `outcome.json`).
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The text went into the take's window.
    Delivered,
    /// Only the clipboard has it (no driver could insert it).
    ClipboardOnly,
    /// The take's window was gone: the text was copied.
    WindowClosed,
    /// The focus left the take's window for good: kept for "Bring it back".
    Recovered,
    /// Nothing could deliver it.
    Failed,
    /// A private field's take: never inserted anywhere else, never counted.
    Private,
    Cancelled,
    /// Transcribed, but no text (or only fillers).
    Empty,
    NoSpeech,
    TooShort,
    NoInput,
    /// Transcription failed.
    Error,
    /// Transcription failed everywhere; the audio is kept for a retry.
    AudioKept,
    /// The take ended on a path that said nothing: a bug to look for.
    Unknown,
}

impl Outcome {
    pub fn from_osd(kind: crate::osd::session::OutcomeKind) -> Self {
        use crate::osd::session::OutcomeKind as K;
        match kind {
            K::Ok | K::Delivered => Self::Delivered,
            K::ClipboardOnly => Self::ClipboardOnly,
            K::WindowClosed => Self::WindowClosed,
            K::Recovered => Self::Recovered,
            K::Failed | K::OutputFailed => Self::Failed,
            K::PrivateNotInserted => Self::Private,
            K::Cancelled => Self::Cancelled,
            K::Empty => Self::Empty,
            K::NoSpeech => Self::NoSpeech,
            K::TooShort => Self::TooShort,
            K::NoInput => Self::NoInput,
            K::Error => Self::Error,
            K::AudioKept => Self::AudioKept,
        }
    }
}

/// What put the text in (or where it went instead).
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Driver {
    /// An input-method commit: the fork's own, or Shuush's `shuush-ime`.
    Ime,
    /// Clipboard + paste keystroke.
    Paste,
    /// Synthesized keystrokes (wtype, eitype, dotool, ydotool, xdotool).
    Type,
    /// Clipboard mode: copied, as configured.
    Clipboard,
    /// Copied because every inserting driver failed or was skipped.
    ClipboardFallback,
    /// `--file` / file output mode.
    File,
    /// Saved in the take's directory for "Bring it back".
    Recovered,
    /// Nothing delivered it.
    Failed,
}

impl Driver {
    /// The driver for an output method's name ([`crate::output::TextOutput::name`]).
    pub fn from_name(name: &str, fell_back: bool) -> Self {
        if name.starts_with("preedit") {
            Self::Ime
        } else if name.starts_with("paste") {
            Self::Paste
        } else if name.starts_with("clipboard") || name.starts_with("pbcopy") {
            if fell_back {
                Self::ClipboardFallback
            } else {
                Self::Clipboard
            }
        } else if name.starts_with("file") {
            Self::File
        } else {
            Self::Type
        }
    }
}

/// Whether the window the text went to was the take's own.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    /// The take's window had the focus when the text went in.
    Same,
    /// Another window had it (the delivery was refused).
    Other,
    /// The take's window was gone.
    Closed,
    /// Not known: no target recorded, or nothing checked it.
    #[default]
    Unknown,
}

/// How the take's text was delivered, noted where it happens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Delivery {
    pub driver: Driver,
    /// An earlier driver in the chain failed or was skipped first.
    pub fell_back: bool,
    pub target: Target,
    /// The daemon focused the take's window for the text and gave the
    /// focus back (`[output] take_window`).
    pub visited: bool,
}

/// Milliseconds spent between the stop and the transcript, by stage.
#[derive(Debug, Default, Clone, Serialize, PartialEq)]
pub struct Stages {
    /// Stop to the transcript handed to cleanup (the fork's share of
    /// Shuush's `daemon_stop → transcript_ready`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_to_transcript_ms: Option<u64>,
    /// Closing the microphone at the stop (the release tail included).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capture_stop_ms: Option<u64>,
    /// Waiting for a background final-pass piece that was mid-decode at the stop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_wait_ms: Option<u64>,
    /// Decoding what the background pieces had not reached (or the whole take).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_decode_ms: Option<u64>,
    /// Decoding again in short pieces after the final pass failed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_retry_ms: Option<u64>,
    /// From the final pass's text to the transcript handed on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub handoff_ms: Option<u64>,
    /// Background pieces decoded while recording.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_pieces: Option<u32>,
    /// Seconds of audio left for the decode at the stop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_tail_secs: Option<f32>,
    /// Background pieces decoded again at the stop: the take's vocabulary
    /// changed after they were decoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_redecoded: Option<u32>,
    /// Whether the stop decoded that tail; `false` when the tail was ready
    /// (decoded in the pause before the stop) or had no speech.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub final_pass_tail_decoded: Option<bool>,
}

impl Stages {
    fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Default, Clone, Serialize, PartialEq)]
pub struct TakeCounts {
    /// Characters of live text shown when the take stopped.
    pub live_chars: Option<usize>,
    /// Characters the final pass (or the batch transcription) produced.
    pub final_pass_chars: Option<usize>,
    /// Characters delivered, after cleanup.
    pub delivered_chars: Option<usize>,
    /// Characters the field reports it gained where the text went in
    /// (its surrounding text, a joining space included), when it reports
    /// them: an input-method field of the take's window.
    pub acknowledged_chars: Option<usize>,
    /// Seconds of audio after the key went down.
    pub audio_secs: Option<f32>,
    /// Seconds of that audio voice-activity detection calls speech.
    pub speech_secs: Option<f32>,
    /// Times the take's field lost the keyboard during the take.
    pub focus_changes: Option<u32>,
    /// Times live words a field kept were removed.
    pub kept_words_removed: Option<u32>,
    /// Times another field of the take's window took the focus mid-take
    /// (another composer): from then on the live words stayed in the pill.
    pub field_changes: Option<u32>,
    /// Fields so left holding live words that were not removed (the owner
    /// did not go back to them during the take).
    pub kept_words_left: Option<u32>,
    /// The take's audio and where its key went down, for `speech_secs`;
    /// never written.
    #[serde(skip)]
    pub audio: Option<(Arc<Vec<f32>>, usize)>,
    /// How the take ended, noted when it was decided; never a count.
    #[serde(skip)]
    pub outcome: Option<Outcome>,
    #[serde(skip)]
    pub delivery: Option<Delivery>,
    /// Whether the app read a paste (`crate::output::Landing`).
    #[serde(skip)]
    pub landing: Option<crate::output::Landing>,
    #[serde(skip)]
    pub stages: Stages,
    /// The take was found private (post-processing marked it).
    #[serde(skip)]
    pub private: bool,
    /// The take's line is written (exactly one per take).
    #[serde(skip)]
    pub written: bool,
    /// When the daemon took the stop (for [`Stages`]).
    #[serde(skip)]
    pub stopped_at: Option<std::time::Instant>,
    /// When the daemon had the final pass's text (for [`Stages::handoff_ms`]).
    #[serde(skip)]
    pub final_pass_done_at: Option<std::time::Instant>,
}

impl TakeCounts {
    /// Note how the take ended; the first word on it stands, as in
    /// `outcome.json`.
    pub fn note_outcome(&mut self, outcome: Outcome) {
        self.outcome.get_or_insert(outcome);
    }

    /// The transcript is handed to cleanup now: the stop's share of the
    /// wait, and what came after the final pass's text.
    pub fn note_transcript_ready(&mut self) {
        let ms = |at: std::time::Instant| at.elapsed().as_millis() as u64;
        if let Some(at) = self.stopped_at {
            self.stages.stop_to_transcript_ms = Some(ms(at));
        }
        if let Some(at) = self.final_pass_done_at {
            self.stages.handoff_ms = Some(ms(at));
        }
    }
}

/// CLOCK_MONOTONIC in milliseconds, the clock `timing.jsonl` uses.
fn mono_ms() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: a valid pointer to a timespec on the stack.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000
}

/// The line appended for the take `id`.
pub fn line(id: &str, counts: &TakeCounts, mono_ms: u64) -> String {
    let outcome = counts.outcome.unwrap_or(Outcome::Unknown);
    let rec = if counts.private || outcome == Outcome::Private {
        serde_json::json!({
            "take_id": id,
            "event": "take_outcome",
            "mono_ms": mono_ms,
            "outcome": Outcome::Private,
        })
    } else {
        // How it ended overrides the driver that was tried: a refused
        // delivery that was kept is "recovered", whatever was attempted.
        let driver = match outcome {
            Outcome::Recovered => Some(Driver::Recovered),
            Outcome::Failed | Outcome::Error | Outcome::AudioKept => Some(Driver::Failed),
            _ => counts.delivery.map(|d| d.driver),
        };
        let mut rec = serde_json::json!({
            "take_id": id,
            "event": "take_outcome",
            "mono_ms": mono_ms,
            "outcome": outcome,
            "driver": driver,
            "counts": counts,
        });
        if let Some(d) = counts.delivery {
            rec["fell_back"] = d.fell_back.into();
            rec["target"] = serde_json::to_value(d.target).unwrap_or_default();
            rec["visited"] = d.visited.into();
        }
        if let Some(landing) = counts.landing {
            rec["landing"] = serde_json::to_value(landing).unwrap_or_default();
        }
        if !counts.stages.is_empty() {
            rec["stages_ms"] = serde_json::to_value(&counts.stages).unwrap_or_default();
        }
        rec
    };
    format!("{rec}\n")
}

/// Append the take's line to its `timing.jsonl` (in one write, O_APPEND,
/// mode 0600), when its directory exists.
pub fn record(take_dir: &Path, id: &str, counts: &TakeCounts) -> std::io::Result<()> {
    use std::io::Write;
    if !take_dir.is_dir() {
        return Ok(());
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.append(true).create(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    let mut file = opts.open(take_dir.join("timing.jsonl"))?;
    file.write_all(line(id, counts, mono_ms()).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_lines(dir: &Path) -> Vec<serde_json::Value> {
        std::fs::read_to_string(dir.join("timing.jsonl"))
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn the_outcome_line_holds_numbers_and_fixed_words_only_and_appends() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("timing.jsonl"),
            "{\"take_id\":\"7\",\"event\":\"key_release\",\"mono_ms\":1}\n",
        )
        .unwrap();
        let counts = TakeCounts {
            live_chars: Some(380),
            final_pass_chars: Some(407),
            delivered_chars: Some(407),
            acknowledged_chars: Some(408),
            audio_secs: Some(68.9),
            speech_secs: Some(51.5),
            focus_changes: Some(2),
            kept_words_removed: Some(2),
            field_changes: Some(1),
            kept_words_left: Some(0),
            audio: Some((Arc::new(vec![0.5; 16]), 4)),
            outcome: Some(Outcome::Delivered),
            delivery: Some(Delivery {
                driver: Driver::Ime,
                fell_back: false,
                target: Target::Same,
                visited: true,
            }),
            stages: Stages {
                stop_to_transcript_ms: Some(4150),
                final_pass_decode_ms: Some(3900),
                ..Stages::default()
            },
            ..TakeCounts::default()
        };
        record(dir.path(), "7", &counts).unwrap();
        let lines = read_lines(dir.path());
        assert_eq!(lines.len(), 2);
        let v = &lines[1];
        assert_eq!(v["event"], "take_outcome");
        assert_eq!(v["take_id"], "7");
        assert_eq!(v["outcome"], "delivered");
        assert_eq!(v["driver"], "ime");
        assert_eq!(v["target"], "same");
        assert_eq!(v["visited"], true);
        assert_eq!(v["fell_back"], false);
        let c = v["counts"].as_object().unwrap();
        assert!(c.values().all(|x| x.is_number()), "{c:?}");
        assert!(!c.contains_key("audio"));
        assert_eq!(c["live_chars"], 380);
        assert_eq!(c["acknowledged_chars"], 408);
        assert_eq!(c["focus_changes"], 2);
        assert_eq!(c["field_changes"], 1);
        assert_eq!(c["kept_words_left"], 0);
        let s = v["stages_ms"].as_object().unwrap();
        assert!(s.values().all(|x| x.is_number()), "{s:?}");
        assert_eq!(s["stop_to_transcript_ms"], 4150);
        assert!(!s.contains_key("final_pass_retry_ms"));
        // No directory: nothing is created.
        record(&dir.path().join("gone"), "8", &counts).unwrap();
        assert!(!dir.path().join("gone").exists());
    }

    #[test]
    fn a_private_take_says_only_that_it_was_private() {
        let dir = tempfile::tempdir().unwrap();
        for counts in [
            TakeCounts {
                delivered_chars: Some(12),
                outcome: Some(Outcome::Delivered),
                private: true,
                ..TakeCounts::default()
            },
            TakeCounts {
                outcome: Some(Outcome::Private),
                ..TakeCounts::default()
            },
        ] {
            record(dir.path(), "9", &counts).unwrap();
        }
        for v in read_lines(dir.path()) {
            let keys: Vec<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
            assert_eq!(v["outcome"], "private");
            assert!(
                !keys
                    .iter()
                    .any(|k| ["counts", "driver", "stages_ms"].contains(k)),
                "{keys:?}"
            );
        }
    }

    #[test]
    fn an_end_without_a_delivery_names_its_driver_from_the_outcome() {
        let line = |outcome| {
            let counts = TakeCounts {
                outcome,
                ..TakeCounts::default()
            };
            serde_json::from_str::<serde_json::Value>(&super::line("1", &counts, 0)).unwrap()
        };
        assert_eq!(line(Some(Outcome::Recovered))["driver"], "recovered");
        // A paste that was refused (focus elsewhere) and kept: "recovered".
        let refused = TakeCounts {
            outcome: Some(Outcome::Recovered),
            delivery: Some(Delivery {
                driver: Driver::Paste,
                fell_back: false,
                target: Target::Other,
                visited: false,
            }),
            ..TakeCounts::default()
        };
        let v: serde_json::Value = serde_json::from_str(&super::line("1", &refused, 0)).unwrap();
        assert_eq!(v["driver"], "recovered");
        assert_eq!(v["target"], "other");
        assert_eq!(line(Some(Outcome::Failed))["driver"], "failed");
        assert_eq!(
            line(Some(Outcome::Cancelled))["driver"],
            serde_json::Value::Null
        );
        assert_eq!(line(None)["outcome"], "unknown");
    }

    #[test]
    fn output_method_names_map_to_drivers() {
        for (name, fell_back, driver) in [
            ("preedit", false, Driver::Ime),
            ("preedit+submit", true, Driver::Ime),
            ("paste (clipboard + keystroke)", true, Driver::Paste),
            ("clipboard (wl-copy)", false, Driver::Clipboard),
            ("clipboard (wl-copy)", true, Driver::ClipboardFallback),
            ("wtype", false, Driver::Type),
            ("eitype", true, Driver::Type),
            ("dotool", false, Driver::Type),
        ] {
            assert_eq!(Driver::from_name(name, fell_back), driver, "{name}");
        }
    }
}
