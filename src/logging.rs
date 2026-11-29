//! The log filter every voxtype binary starts with.

use tracing_subscriber::EnvFilter;

/// The filter `RUST_LOG` asks for, or `default` when it is unset, empty or
/// not a valid filter.
///
/// An empty `RUST_LOG` counts as unset. tracing-subscriber reads an empty
/// value as a filter with no directives, which turns off every log line,
/// warnings and errors included, so `RUST_LOG=` in a shell or a unit file
/// would silence voxtype instead of leaving its default alone. Nix's
/// `buildRustPackage` exports an empty `RUST_LOG` into every build, which
/// hid the warnings that the integration tests check for.
pub fn env_filter(default: &str) -> EnvFilter {
    filter_from(std::env::var("RUST_LOG").ok().as_deref(), default)
}

fn filter_from(rust_log: Option<&str>, default: &str) -> EnvFilter {
    rust_log
        .filter(|value| !value.trim().is_empty())
        .and_then(|value| EnvFilter::try_new(value).ok())
        .unwrap_or_else(|| EnvFilter::new(default))
}

/// Whether dictated words may go into the log: `VOXTYPE_LOG_CONTENT=1` in
/// the daemon's environment, and nothing else. A debug log level alone keeps
/// lengths, not words, so `-v` for a timing problem does not record every
/// dictation, private ones included.
pub fn content_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VOXTYPE_LOG_CONTENT").is_ok_and(|v| v.trim() == "1"))
}

/// Dictated text as a log argument: the words, quoted, with content logging
/// on; otherwise only how many characters there were.
pub struct Content<'a>(pub Option<&'a str>);

/// Wrap dictated text for a log line (see [`Content`]).
pub fn content(text: &str) -> Content<'_> {
    Content(Some(text))
}

/// Optional dictated text for a log line (see [`Content`]).
pub fn content_opt(text: Option<&str>) -> Content<'_> {
    Content(text)
}

fn render(text: Option<&str>, on: bool, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match (text, on) {
        (None, _) => f.write_str("None"),
        (Some(t), true) => write!(f, "{t:?}"),
        (Some(t), false) => write!(f, "<{} chars>", t.chars().count()),
    }
}

impl std::fmt::Debug for Content<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        render(self.0, content_enabled(), f)
    }
}

impl std::fmt::Display for Content<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        render(self.0, content_enabled(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::filter_from;
    use tracing_subscriber::filter::LevelFilter;

    struct Shown<'a>(Option<&'a str>, bool);
    impl std::fmt::Display for Shown<'_> {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            super::render(self.0, self.1, f)
        }
    }

    #[test]
    fn dictated_words_stay_out_of_the_log_unless_content_logging_is_on() {
        let words = "my password is hunter two";
        assert_eq!(Shown(Some(words), false).to_string(), "<25 chars>");
        assert_eq!(Shown(Some(words), true).to_string(), format!("{words:?}"));
        assert_eq!(Shown(None, false).to_string(), "None");
        // The switch is its own environment variable, never the log level.
        if std::env::var_os("VOXTYPE_LOG_CONTENT").is_none() {
            assert_eq!(format!("{:?}", super::content(words)), "<25 chars>");
        }
    }

    #[test]
    fn unset_or_empty_rust_log_keeps_the_default() {
        for rust_log in [None, Some(""), Some("  ")] {
            assert_eq!(
                filter_from(rust_log, "voxtype=info,warn").max_level_hint(),
                Some(LevelFilter::INFO),
                "{rust_log:?}"
            );
        }
    }

    #[test]
    fn a_valid_rust_log_wins_and_an_invalid_one_falls_back() {
        assert_eq!(
            filter_from(Some("error"), "voxtype=info,warn").max_level_hint(),
            Some(LevelFilter::ERROR)
        );
        assert_eq!(
            filter_from(Some("voxtype=notalevel"), "voxtype=info,warn").max_level_hint(),
            Some(LevelFilter::INFO)
        );
    }
}
