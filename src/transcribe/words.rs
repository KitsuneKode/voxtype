//! Word timings for `voxtype transcribe --json --words`.
//!
//! Transducer engines time words by the encoder frames their decoder emitted
//! each token on (TDT also predicts how many frames a token lasts). Whisper
//! times segments, and the words of a segment are spread over it. Engines
//! with no timing at all spread the words over the whole clip, and the
//! transcript says so with [`TimingSource::Estimated`].
//!
//! Whatever the source, the words come out in order, each starting no
//! earlier than the one before ends, and nothing past the audio's end.

use serde::{Deserialize, Serialize};

use super::TimedSegment;

/// Samples per second of the audio every engine takes.
const SAMPLE_RATE: u64 = 16_000;

/// Where the word times came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimingSource {
    /// Parakeet TDT: the frame each token was emitted on, and its predicted
    /// duration.
    Tdt,
    /// A transducer without a duration head (Parakeet unified): the frame
    /// each token was emitted on.
    Rnnt,
    /// Whisper's segment times, the words spread within each segment.
    Whisper,
    /// No timing from the engine: the words spread over the clip by length.
    Estimated,
}

/// One word and when it was said, in milliseconds from the audio's start.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Word {
    pub word: String,
    pub start_ms: u64,
    pub end_ms: u64,
}

/// A transcript with a time for each word.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordTranscript {
    pub text: String,
    pub words: Vec<Word>,
    pub timing_source: TimingSource,
}

impl WordTranscript {
    /// The engine's text with its words spread over `samples` by length.
    pub fn estimated(text: String, samples: usize) -> Self {
        let words = spread(&text, 0, duration_ms(samples));
        Self {
            text,
            words,
            timing_source: TimingSource::Estimated,
        }
    }

    /// Whisper's segments, each segment's words spread within it.
    pub fn from_segments(segments: &[TimedSegment], samples: usize) -> Self {
        let mut words = Vec::new();
        for segment in segments {
            let start = secs_to_ms(segment.start_secs);
            let end = secs_to_ms(segment.end_secs).max(start);
            words.extend(spread(&segment.text, start, end));
        }
        let text = segments
            .iter()
            .map(|s| s.text.trim())
            .filter(|t| !t.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Self {
            text,
            words: settle(words, duration_ms(samples)),
            timing_source: TimingSource::Whisper,
        }
    }
}

/// Length of `samples` of 16 kHz audio, in milliseconds.
pub fn duration_ms(samples: usize) -> u64 {
    samples as u64 * 1000 / SAMPLE_RATE
}

/// Offset of sample `index` of 16 kHz audio, in milliseconds.
pub fn sample_ms(index: usize) -> u64 {
    duration_ms(index)
}

fn secs_to_ms(secs: f32) -> u64 {
    if secs.is_finite() && secs > 0.0 {
        (secs as f64 * 1000.0).round() as u64
    } else {
        0
    }
}

/// One token of a transducer decode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameToken {
    /// What the token adds to the transcript; a leading space (or the
    /// sentencepiece word mark) starts a new word.
    pub text: String,
    /// The encoder frame the decoder emitted it on.
    pub frame: usize,
    /// Frames the token lasts by the TDT duration head; 0 when the model
    /// does not say (or the next token comes on the same frame).
    pub duration: usize,
}

/// Words from a transducer's tokens. A word starts on its first token's
/// frame and ends where its last token does (that token's frame plus its
/// duration, at least one frame). `offset_ms` places a piece of a longer
/// recording. The result is not yet [`settle`]d.
pub fn words_from_frames(tokens: &[FrameToken], frame_ms: f64, offset_ms: u64) -> Vec<Word> {
    let at = |frame: usize| offset_ms + (frame as f64 * frame_ms).round() as u64;
    let mut words: Vec<Word> = Vec::new();
    for token in tokens {
        let piece = token.text.replace('\u{2581}', " ");
        let start = at(token.frame);
        let end = at(token.frame + token.duration.max(1));
        match words.last_mut() {
            Some(word) if !piece.starts_with(char::is_whitespace) => {
                word.word.push_str(&piece);
                word.end_ms = word.end_ms.max(end);
            }
            _ => words.push(Word {
                word: piece.trim().to_string(),
                start_ms: start,
                end_ms: end,
            }),
        }
    }
    words.retain(|w| !w.word.is_empty());
    words
}

/// `text`'s words spread over `start_ms..end_ms` in proportion to their
/// length (a word's share counts one character of the space after it).
pub fn spread(text: &str, start_ms: u64, end_ms: u64) -> Vec<Word> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let weights: Vec<u64> = words.iter().map(|w| w.chars().count() as u64 + 1).collect();
    let total: u64 = weights.iter().sum();
    if total == 0 {
        return Vec::new();
    }
    let span = end_ms.saturating_sub(start_ms);
    let mut done = 0;
    words
        .iter()
        .zip(&weights)
        .map(|(word, weight)| {
            let from = start_ms + span * done / total;
            done += weight;
            Word {
                word: (*word).to_string(),
                start_ms: from,
                end_ms: start_ms + span * done / total,
            }
        })
        .collect()
}

/// Make word times safe to lay out: starts never go back, a word never ends
/// before it starts or after the next one starts, and nothing passes
/// `duration_ms`.
pub fn settle(mut words: Vec<Word>, duration_ms: u64) -> Vec<Word> {
    let mut floor = 0;
    for word in &mut words {
        word.start_ms = word.start_ms.max(floor).min(duration_ms);
        word.end_ms = word.end_ms.max(word.start_ms).min(duration_ms);
        floor = word.start_ms;
    }
    for i in 1..words.len() {
        let next_start = words[i].start_ms;
        let word = &mut words[i - 1];
        word.end_ms = word.end_ms.min(next_start).max(word.start_ms);
    }
    words
}

/// Words of overlapping windows over one recording, each word kept from the
/// window whose middle it falls in: a window `(start, end, words)` (samples,
/// and words already offset to the recording) owns the time from the middle
/// of its overlap with the previous window to the middle of its overlap
/// with the next. The overlap exists so no word is cut at a window's edge;
/// this keeps each such word once, from the window that heard all of it.
pub fn stitch_windows(windows: Vec<(usize, usize, Vec<Word>)>) -> Vec<Word> {
    let cuts: Vec<u64> = windows
        .windows(2)
        .map(|pair| (sample_ms(pair[1].0) + sample_ms(pair[0].1)) / 2)
        .collect();
    let mut out = Vec::new();
    for (i, (_, _, words)) in windows.into_iter().enumerate() {
        let from = if i == 0 { 0 } else { cuts[i - 1] };
        let to = cuts.get(i).copied().unwrap_or(u64::MAX);
        out.extend(
            words
                .into_iter()
                .filter(|w| w.start_ms >= from && w.start_ms < to),
        );
    }
    out
}

/// The text of `words`, joined by spaces.
pub fn join(words: &[Word]) -> String {
    words
        .iter()
        .map(|w| w.word.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(text: &str, frame: usize, duration: usize) -> FrameToken {
        FrameToken {
            text: text.to_string(),
            frame,
            duration,
        }
    }

    fn spans(words: &[Word]) -> Vec<(&str, u64, u64)> {
        words
            .iter()
            .map(|w| (w.word.as_str(), w.start_ms, w.end_ms))
            .collect()
    }

    fn assert_monotonic(words: &[Word], duration: u64) {
        for pair in words.windows(2) {
            assert!(pair[0].start_ms <= pair[1].start_ms, "{pair:?}");
            assert!(pair[0].end_ms <= pair[1].start_ms, "{pair:?}");
        }
        for w in words {
            assert!(w.start_ms <= w.end_ms && w.end_ms <= duration, "{w:?}");
        }
    }

    #[test]
    fn subword_tokens_group_into_words_timed_by_frames_and_durations() {
        let tokens = [
            tok(" Hel", 4, 1),
            tok("lo", 5, 2),
            tok(",", 7, 0),
            tok(" wor", 9, 1),
            tok("ld", 10, 3),
            tok(".", 13, 1),
        ];
        let words = words_from_frames(&tokens, 80.0, 0);
        assert_eq!(
            spans(&words),
            vec![("Hello,", 320, 640), ("world.", 720, 1120)]
        );
    }

    #[test]
    fn sentencepiece_marks_and_a_lone_mark_start_words() {
        let tokens = [
            tok("\u{2581}ok", 0, 2),
            tok("\u{2581}", 3, 0),
            tok("then", 3, 2),
        ];
        let words = words_from_frames(&tokens, 80.0, 1000);
        assert_eq!(
            spans(&words),
            vec![("ok", 1000, 1160), ("then", 1240, 1400)]
        );
    }

    #[test]
    fn a_zero_duration_token_lasts_one_frame() {
        let words = words_from_frames(&[tok(" a", 2, 0), tok(" b", 2, 1)], 80.0, 0);
        assert_eq!(spans(&words), vec![("a", 160, 240), ("b", 160, 240)]);
        let settled = settle(words, 10_000);
        assert_eq!(spans(&settled), vec![("a", 160, 160), ("b", 160, 240)]);
        assert_monotonic(&settled, 10_000);
    }

    #[test]
    fn settled_words_never_go_back_overlap_or_pass_the_end() {
        let words = vec![
            Word {
                word: "one".into(),
                start_ms: 500,
                end_ms: 900,
            },
            Word {
                word: "two".into(),
                start_ms: 400,
                end_ms: 300,
            },
            Word {
                word: "three".into(),
                start_ms: 1500,
                end_ms: 2500,
            },
            Word {
                word: "four".into(),
                start_ms: 2600,
                end_ms: 2700,
            },
        ];
        let settled = settle(words, 2000);
        assert_eq!(
            spans(&settled),
            vec![
                ("one", 500, 500),
                ("two", 500, 500),
                ("three", 1500, 2000),
                ("four", 2000, 2000)
            ]
        );
        assert_monotonic(&settled, 2000);
    }

    #[test]
    fn estimates_spread_words_by_length_over_the_clip() {
        let t = WordTranscript::estimated("hi there everyone".into(), 16_000 * 2);
        assert_eq!(t.timing_source, TimingSource::Estimated);
        assert_eq!(
            spans(&t.words),
            vec![
                ("hi", 0, 333),
                ("there", 333, 1000),
                ("everyone", 1000, 2000)
            ]
        );
        assert_monotonic(&t.words, 2000);
        assert!(WordTranscript::estimated(String::new(), 16_000)
            .words
            .is_empty());
    }

    #[test]
    fn whisper_segments_bound_their_words() {
        let segments = vec![
            TimedSegment {
                text: " Good morning.".into(),
                start_secs: 0.5,
                end_secs: 1.5,
            },
            TimedSegment {
                text: "Again".into(),
                start_secs: 2.0,
                end_secs: 9.0,
            },
        ];
        let t = WordTranscript::from_segments(&segments, 16_000 * 3);
        assert_eq!(t.timing_source, TimingSource::Whisper);
        assert_eq!(t.text, "Good morning. Again");
        assert_eq!(
            spans(&t.words),
            vec![
                ("Good", 500, 857),
                ("morning.", 857, 1500),
                ("Again", 2000, 3000)
            ]
        );
    }

    #[test]
    fn overlapping_windows_keep_each_word_once() {
        // Windows of 0-10 s and 8-18 s: the cut is at 9 s.
        let first = vec![
            Word {
                word: "early".into(),
                start_ms: 1000,
                end_ms: 1400,
            },
            Word {
                word: "edge".into(),
                start_ms: 8500,
                end_ms: 8900,
            },
            Word {
                word: "cut".into(),
                start_ms: 9600,
                end_ms: 10_000,
            },
        ];
        let second = vec![
            Word {
                word: "edge".into(),
                start_ms: 8520,
                end_ms: 8900,
            },
            Word {
                word: "cutoff".into(),
                start_ms: 9600,
                end_ms: 10_200,
            },
            Word {
                word: "late".into(),
                start_ms: 15_000,
                end_ms: 15_500,
            },
        ];
        let words = stitch_windows(vec![(0, 160_000, first), (128_000, 288_000, second)]);
        assert_eq!(join(&words), "early edge cutoff late");
    }

    #[test]
    fn the_schema_uses_lowercase_sources_and_millisecond_fields() {
        let t = WordTranscript {
            text: "hi".into(),
            words: vec![Word {
                word: "hi".into(),
                start_ms: 0,
                end_ms: 80,
            }],
            timing_source: TimingSource::Tdt,
        };
        let json = serde_json::to_value(&t).unwrap();
        assert_eq!(json["timing_source"], "tdt");
        assert_eq!(json["words"][0]["start_ms"], 0);
        assert_eq!(json["words"][0]["end_ms"], 80);
        assert_eq!(json["words"][0]["word"], "hi");
        assert_eq!(
            serde_json::to_value(TimingSource::Estimated).unwrap(),
            "estimated"
        );
    }
}
