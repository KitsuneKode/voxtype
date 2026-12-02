//! Per-take diagnostics, counts only: never a word of the take.
//!
//! Appended as one `take_counts` line to the take's timing record,
//! `$XDG_RUNTIME_DIR/voxtype/takes/<id>/timing.jsonl` (Shuush's
//! `shuush_timing.py` appends its stage events to the same file; it reads
//! only the events it knows). A report like "the result has half my words"
//! is checked against `live_chars` (what the take showed at the stop) and
//! `final_pass_chars` (what the full-context pass made of the same audio),
//! with `speech_secs` saying how much of `audio_secs` was speech.
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Default, Clone, Serialize, PartialEq)]
pub struct TakeCounts {
    /// Characters of live text shown when the take stopped.
    pub live_chars: Option<usize>,
    /// Characters the final pass (or the batch transcription) produced.
    pub final_pass_chars: Option<usize>,
    /// Characters delivered, after cleanup.
    pub delivered_chars: Option<usize>,
    /// Seconds of audio after the key went down.
    pub audio_secs: Option<f32>,
    /// Seconds of that audio voice-activity detection calls speech.
    pub speech_secs: Option<f32>,
    /// Times the take's field lost the keyboard during the take.
    pub focus_changes: Option<u32>,
    /// Times live words a field kept were removed.
    pub kept_words_removed: Option<u32>,
    /// The take's audio and where its key went down, for `speech_secs`;
    /// never written.
    #[serde(skip)]
    pub audio: Option<(Arc<Vec<f32>>, usize)>,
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
    let rec = serde_json::json!({
        "take_id": id,
        "event": "take_counts",
        "mono_ms": mono_ms,
        "counts": counts,
    });
    format!("{rec}\n")
}

/// Append the counts to the take's `timing.jsonl` (in one write, O_APPEND,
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

    #[test]
    fn the_counts_line_holds_numbers_only_and_appends() {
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
            audio_secs: Some(68.9),
            speech_secs: Some(51.5),
            focus_changes: Some(2),
            kept_words_removed: Some(2),
            audio: Some((Arc::new(vec![0.5; 16]), 4)),
        };
        record(dir.path(), "7", &counts).unwrap();
        let raw = std::fs::read_to_string(dir.path().join("timing.jsonl")).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2);
        let v: serde_json::Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(v["event"], "take_counts");
        assert_eq!(v["take_id"], "7");
        let c = v["counts"].as_object().unwrap();
        assert!(c.values().all(|x| x.is_number()), "{c:?}");
        assert!(!c.contains_key("audio"));
        assert_eq!(c["live_chars"], 380);
        assert_eq!(c["focus_changes"], 2);
        // No directory: nothing is created.
        record(&dir.path().join("gone"), "8", &counts).unwrap();
        assert!(!dir.path().join("gone").exists());
    }
}
