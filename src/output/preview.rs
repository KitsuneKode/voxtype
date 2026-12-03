//! Live transcript preview file for streaming sessions
//!
//! Mirrors the in-progress transcript of a streaming session into a file
//! (`[output] streaming_preview_file`) so a status bar or OSD can show the
//! words as they are recognized, without anything reaching the cursor.
//!
//! Each write replaces the file atomically (stage a sibling, then rename),
//! so a reader never sees a half-written transcript. Writes are throttled to
//! one per [`MIN_WRITE_INTERVAL`]: an update that arrives sooner is held as
//! pending and written by [`PreviewFile::flush`] once
//! [`PreviewFile::flush_deadline`] passes, so the latest text always lands.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// One take's preview, shared with the IME thread. Field transitions, pending
/// flushes and teardown use the same lock so an old write cannot undo a scrub.
#[derive(Clone)]
pub struct TakePreview(std::sync::Arc<std::sync::Mutex<TakePreviewState>>);

struct TakePreviewState {
    file: Option<PreviewFile>,
    marker: PathBuf,
    hidden: bool,
    suppressed: bool,
    ended: bool,
    private_marker: Option<PathBuf>,
}

impl TakePreview {
    pub fn new(
        file: Option<PathBuf>,
        runtime: &Path,
        private_marker: Option<PathBuf>,
        private: bool,
    ) -> Self {
        Self(std::sync::Arc::new(std::sync::Mutex::new(
            TakePreviewState {
                file: file.map(PreviewFile::new),
                marker: runtime.join("sensitive_field"),
                hidden: false,
                suppressed: private,
                ended: false,
                private_marker,
            },
        )))
    }

    pub fn field_changed(&self, sensitive: bool) {
        let mut s = self.0.lock().unwrap();
        if s.ended || sensitive == s.hidden {
            return;
        }
        s.hidden = sensitive;
        if sensitive {
            s.suppressed = true;
            if let Some(file) = &mut s.file {
                file.clear();
            }
            if let Some(path) = &s.private_marker {
                let _ = std::fs::write(path, b"1");
                // The take's finished clauses go with its live words.
                if let Some(take_dir) = path.parent() {
                    crate::take_clauses::remove(take_dir);
                }
            }
            if let Err(e) = std::fs::write(&s.marker, b"1") {
                tracing::warn!("Cannot publish sensitive field: {e}");
            }
        } else {
            let _ = std::fs::remove_file(&s.marker);
        }
    }

    pub fn suppressed(&self) -> bool {
        self.0.lock().unwrap().suppressed
    }

    pub fn update(&self, text: &str) {
        let mut s = self.0.lock().unwrap();
        if !s.suppressed && !s.ended {
            if let Some(file) = &mut s.file {
                file.update(text);
            }
        }
    }

    pub fn flush_deadline(&self) -> Option<Instant> {
        self.0.lock().unwrap().file.as_ref()?.flush_deadline()
    }

    pub fn flush(&self) {
        if let Some(file) = &mut self.0.lock().unwrap().file {
            file.flush();
        }
    }

    pub fn clear(&self) {
        let mut s = self.0.lock().unwrap();
        if s.ended {
            return;
        }
        s.ended = true;
        if let Some(mut file) = s.file.take() {
            file.clear();
        }
        let _ = std::fs::remove_file(&s.marker);
    }
}

/// At most ~20 writes per second.
pub const MIN_WRITE_INTERVAL: Duration = Duration::from_millis(50);

/// One streaming session's preview file.
pub struct PreviewFile {
    path: PathBuf,
    /// What the file currently holds, to skip no-op rewrites.
    written: String,
    last_write: Option<Instant>,
    /// Newest text not yet written because of the throttle.
    pending: Option<String>,
}

impl PreviewFile {
    /// Start a session's preview at `path`, emptying any leftover content.
    pub fn new(path: PathBuf) -> Self {
        let mut preview = Self {
            path,
            written: String::new(),
            last_write: None,
            pending: None,
        };
        preview.write_now(String::new(), None);
        preview
    }

    /// Publish `text` as the current transcript, now if the throttle allows,
    /// otherwise at the next [`flush`](Self::flush).
    pub fn update(&mut self, text: &str) {
        self.update_at(text, Instant::now());
    }

    fn update_at(&mut self, text: &str, now: Instant) {
        if self.pending.is_none() && text == self.written {
            return;
        }
        match self.last_write {
            Some(at) if now.duration_since(at) < MIN_WRITE_INTERVAL => {
                self.pending = Some(text.to_string());
            }
            _ => self.write_now(text.to_string(), Some(now)),
        }
    }

    /// When the pending update becomes writable, if one is waiting.
    pub fn flush_deadline(&self) -> Option<Instant> {
        self.pending.as_ref()?;
        Some(
            self.last_write
                .map_or_else(Instant::now, |at| at + MIN_WRITE_INTERVAL),
        )
    }

    /// Write the pending update, if any.
    pub fn flush(&mut self) {
        if let Some(text) = self.pending.take() {
            self.write_now(text, Some(Instant::now()));
        }
    }

    /// Empty the file at session end, dropping any pending update.
    pub fn clear(&mut self) {
        self.pending = None;
        self.write_now(String::new(), Some(Instant::now()));
    }

    fn write_now(&mut self, text: String, at: Option<Instant>) {
        self.pending = None;
        if let Err(e) = write_atomic(&self.path, &text) {
            tracing::warn!("Failed to write streaming preview {:?}: {}", self.path, e);
        }
        self.written = text;
        self.last_write = at;
    }
}

fn write_atomic(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut staged = path.as_os_str().to_os_string();
    staged.push(".tmp");
    let staged = PathBuf::from(staged);
    std::fs::write(&staged, text)?;
    std::fs::rename(&staged, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&staged);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "voxtype-preview-test-{}-{}",
            std::process::id(),
            name
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("live_text")
    }

    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn new_empties_leftover_content() {
        let path = temp_path("new");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, "stale words from last time").unwrap();
        let _preview = PreviewFile::new(path.clone());
        assert_eq!(read(&path), "");
    }

    #[test]
    fn first_update_writes_immediately() {
        let path = temp_path("first");
        let mut preview = PreviewFile::new(path.clone());
        preview.update("hello");
        assert_eq!(read(&path), "hello");
        assert!(preview.flush_deadline().is_none());
    }

    #[test]
    fn rapid_updates_are_held_then_flushed_with_the_latest_text() {
        let path = temp_path("throttle");
        let mut preview = PreviewFile::new(path.clone());
        let t0 = Instant::now();
        preview.update_at("hello", t0);
        preview.update_at("hello wor", t0 + Duration::from_millis(10));
        preview.update_at("hello world", t0 + Duration::from_millis(20));
        assert_eq!(read(&path), "hello", "throttled updates must not write");
        assert_eq!(preview.flush_deadline(), Some(t0 + MIN_WRITE_INTERVAL));

        preview.flush();
        assert_eq!(read(&path), "hello world");
        assert!(preview.flush_deadline().is_none());
    }

    #[test]
    fn update_after_the_interval_writes_immediately() {
        let path = temp_path("interval");
        let mut preview = PreviewFile::new(path.clone());
        let t0 = Instant::now();
        preview.update_at("one", t0);
        preview.update_at("one two", t0 + MIN_WRITE_INTERVAL);
        assert_eq!(read(&path), "one two");
    }

    #[test]
    fn clear_empties_the_file_and_drops_pending() {
        let path = temp_path("clear");
        let mut preview = PreviewFile::new(path.clone());
        let t0 = Instant::now();
        preview.update_at("one", t0);
        preview.update_at("one two", t0 + Duration::from_millis(1));
        preview.clear();
        assert_eq!(read(&path), "");
        assert!(preview.flush_deadline().is_none());
        assert!(!path.with_file_name("live_text.tmp").exists());
    }

    #[test]
    fn a_sensitive_field_empties_the_preview_and_publishes_the_marker() {
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live_text");
        let private = dir.path().join("pp_private");
        let marker = dir.path().join("sensitive_field");
        let preview =
            TakePreview::new(Some(live.clone()), dir.path(), Some(private.clone()), false);
        preview.update("my name is");
        assert_eq!(read(&live), "my name is");

        preview.field_changed(true);
        assert!(marker.exists(), "the sensitive field is not published");
        assert!(private.exists(), "the take is not marked private");
        assert_eq!(read(&live), "");
        assert!(preview.suppressed());

        std::thread::sleep(MIN_WRITE_INTERVAL);
        preview.update("my name is hunter two");
        preview.flush();
        assert_eq!(
            read(&live),
            "",
            "words reached the preview after the field turned sensitive"
        );

        preview.field_changed(false);
        assert!(!marker.exists(), "the marker outlives the sensitive field");
        preview.update("my name is hunter two and more");
        assert_eq!(
            read(&live),
            "",
            "the take's words came back after leaving the field"
        );

        preview.field_changed(true);
        preview.clear();
        assert!(!marker.exists(), "the marker outlives the take");
        preview.field_changed(true);
        assert!(
            !marker.exists(),
            "a field change after the take published the marker"
        );
    }

    #[test]
    fn a_private_take_never_writes_the_preview() {
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live_text");
        let preview = TakePreview::new(Some(live.clone()), dir.path(), None, true);
        preview.update("secret words");
        preview.flush();
        assert_eq!(read(&live), "");
        assert!(preview.suppressed());
    }

    #[test]
    fn an_ordinary_field_leaves_the_preview_alone() {
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live_text");
        let preview = TakePreview::new(Some(live.clone()), dir.path(), None, false);
        preview.field_changed(false);
        preview.update("hello");
        assert_eq!(read(&live), "hello");
        assert!(!dir.path().join("sensitive_field").exists());
        assert!(!preview.suppressed());
        preview.clear();
        assert_eq!(read(&live), "");
    }
}
