//! `voxtype transcribe <file>` — one-shot transcription of an audio file,
//! on a running daemon's loaded model when it can take it
//! ([`voxtype::transcribe_service`]), else in this process.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Serialize;
use voxtype::transcribe::words::{self, TimingSource, Word, WordTranscript};
use voxtype::transcribe_service::{self, Routed};
use voxtype::{config, transcribe, vad};

/// How `voxtype transcribe` reports and where it runs.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Options {
    /// One JSON object on stdout; progress on stderr.
    pub json: bool,
    /// With `json`: a time for each word.
    pub words: bool,
    /// Try the running daemon's model first.
    pub use_daemon: bool,
}

/// What `--json` prints.
#[derive(Debug, Serialize)]
struct FileTranscript {
    /// The transcript after the `[text]` pipeline, as plain output prints it.
    text: String,
    duration_ms: u64,
    engine: String,
    timing_source: TimingSource,
    /// The words as recognized (before the `[text]` pipeline), timed.
    #[serde(skip_serializing_if = "Option::is_none")]
    words: Option<Vec<Word>>,
}

/// Transcribe an audio file
pub(crate) fn transcribe_file(
    config: &config::Config,
    path: &PathBuf,
    options: Options,
) -> anyhow::Result<()> {
    use hound::WavReader;

    // Plain output keeps its progress lines on stdout; JSON keeps stdout
    // for the object alone.
    let progress = |line: String| {
        if options.json {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    };

    progress(format!("Loading audio file: {:?}", path));

    let reader = WavReader::open(path)?;
    let spec = reader.spec();

    progress(format!(
        "Audio format: {} Hz, {} channel(s), {:?}",
        spec.sample_rate, spec.channels, spec.sample_format
    ));

    let mono_samples = transcribe::file::mono_samples(reader);
    if spec.sample_rate != 16000 {
        progress(format!(
            "Resampling from {} Hz to 16000 Hz...",
            spec.sample_rate
        ));
    }
    let final_samples = transcribe::file::to_16k(mono_samples, spec.sample_rate);

    progress(format!(
        "Processing {} samples ({:.2}s)...",
        final_samples.len(),
        final_samples.len() as f32 / 16000.0
    ));

    let duration_ms = words::duration_ms(final_samples.len());
    let engine = config.engine.name().to_string();

    // Run VAD if enabled
    let vad = vad::create_vad(config).unwrap_or_else(|e| {
        eprintln!("{}", vad::unavailable_notice(&config.vad, &e).1);
        None
    });
    if let Some(vad) = vad {
        progress(format!("VAD backend: {:?}", vad.backend));
        match vad.detector.detect(&final_samples) {
            Ok(result) => {
                progress(format!(
                    "VAD: {:.2}s speech ({:.1}% of audio)",
                    result.speech_duration_secs,
                    result.speech_ratio * 100.0
                ));
                if !result.has_speech {
                    progress("No speech detected, skipping transcription.".to_string());
                    if options.json {
                        let silent = WordTranscript::estimated(String::new(), final_samples.len());
                        print_json(config, silent, duration_ms, engine, options.words)?;
                    }
                    return Ok(());
                }
            }
            Err(e) => {
                eprintln!("VAD warning: {}", e);
                // Continue with transcription if VAD fails
            }
        }
    }

    let warm = if options.use_daemon {
        via_daemon(path, &engine, duration_ms)
    } else {
        None
    };

    if options.json {
        let transcript = match warm {
            Some(t) => t,
            None => transcribe::create_transcriber(config)?.transcribe_words(&final_samples)?,
        };
        return print_json(config, transcript, duration_ms, engine, options.words);
    }

    let text = match warm {
        Some(t) => t.text,
        None => transcribe::create_transcriber(config)?.transcribe(&final_samples)?,
    };
    println!("\n{}", process_transcript(config, &text));
    Ok(())
}

/// The file transcribed by the running daemon, or `None` when it cannot
/// take it (the caller then transcribes here).
fn via_daemon(path: &Path, engine: &str, duration_ms: u64) -> Option<WordTranscript> {
    // Generous: the daemon decodes far faster than real time on a GPU, and
    // a CPU fallback still well within it.
    let timeout = Duration::from_secs(60) + Duration::from_millis(duration_ms);
    match transcribe_service::transcribe_via_daemon(
        &transcribe_service::socket_path(),
        path,
        engine,
        timeout,
    ) {
        Routed::Done(transcript) => {
            tracing::info!("Transcribed on the running daemon's model");
            Some(transcript)
        }
        Routed::Declined(why) => {
            tracing::info!("Transcribing here; the daemon did not take the file ({why})");
            None
        }
    }
}

fn print_json(
    config: &config::Config,
    transcript: WordTranscript,
    duration_ms: u64,
    engine: String,
    with_words: bool,
) -> anyhow::Result<()> {
    let out = json_transcript(config, transcript, duration_ms, engine, with_words);
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}

fn json_transcript(
    config: &config::Config,
    transcript: WordTranscript,
    duration_ms: u64,
    engine: String,
    with_words: bool,
) -> FileTranscript {
    FileTranscript {
        text: process_transcript(config, &transcript.text),
        duration_ms,
        engine,
        timing_source: transcript.timing_source,
        words: with_words.then(|| words::settle(transcript.words, duration_ms)),
    }
}

/// Apply the configured text pipeline (replacements, spoken punctuation,
/// filler filtering) to the finished transcript — the same treatment the
/// daemon gives a batch dictation before output. `voxtype transcribe`
/// shipped without this, so a config that worked for dictation silently
/// did nothing here (#581).
fn process_transcript(config: &config::Config, text: &str) -> String {
    voxtype::text::TextProcessor::new_for_config(&config.text, config.text_language(), config)
        .process(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #581: `voxtype transcribe <file>` must honor [text] replacements and
    /// spoken punctuation like the daemon does.
    #[test]
    fn transcript_gets_replacements_and_spoken_punctuation() {
        let mut config = config::Config::default();
        config
            .text
            .replacements
            .insert("vox type".to_string(), "voxtype".to_string());
        config.text.spoken_punctuation = true;

        assert_eq!(
            process_transcript(&config, "I use vox type period"),
            "I use voxtype."
        );
    }

    fn transcript() -> WordTranscript {
        WordTranscript {
            text: "hello world".into(),
            words: vec![
                Word {
                    word: "hello".into(),
                    start_ms: 100,
                    end_ms: 500,
                },
                Word {
                    word: "world".into(),
                    start_ms: 600,
                    end_ms: 1500,
                },
            ],
            timing_source: TimingSource::Tdt,
        }
    }

    #[test]
    fn json_has_the_documented_fields_and_words_only_when_asked() {
        let config = config::Config::default();
        let without = serde_json::to_value(json_transcript(
            &config,
            transcript(),
            1200,
            "parakeet".into(),
            false,
        ))
        .unwrap();
        assert_eq!(without["text"], "hello world");
        assert_eq!(without["duration_ms"], 1200);
        assert_eq!(without["engine"], "parakeet");
        assert_eq!(without["timing_source"], "tdt");
        assert!(without.get("words").is_none());

        let with = serde_json::to_value(json_transcript(
            &config,
            transcript(),
            1200,
            "parakeet".into(),
            true,
        ))
        .unwrap();
        let words = with["words"].as_array().unwrap();
        assert_eq!(words.len(), 2);
        assert_eq!(words[0]["word"], "hello");
        assert_eq!(words[0]["start_ms"], 100);
        assert_eq!(
            words[1]["end_ms"], 1200,
            "no word ends past the audio's duration"
        );
    }

    #[test]
    fn an_empty_transcript_still_has_a_words_array() {
        let config = config::Config::default();
        let out = serde_json::to_value(json_transcript(
            &config,
            WordTranscript::estimated(String::new(), 16_000),
            1000,
            "whisper".into(),
            true,
        ))
        .unwrap();
        assert_eq!(out["text"], "");
        assert_eq!(out["timing_source"], "estimated");
        assert_eq!(out["words"], serde_json::json!([]));
    }
}
