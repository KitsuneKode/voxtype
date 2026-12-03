//! The take's finished clauses, for Shuush's speculative cleanup.
//!
//! The final pass decodes each clause the speaker finishes while they keep
//! speaking (`transcribe::incremental`). Cleanup that starts on those clauses
//! before the key comes up can only be reused if it was built from final
//! text, and the live preview is not that. So the daemon appends each
//! committed clause to `takes/<id>/clauses.txt`, in the runtime directory
//! (tmpfs), and removes the file when the take ends. The format is in
//! `docs/TAKE-CLAUSES.md`.
//!
//! This is the one file the daemon writes a take's words to. It follows the
//! take's privacy: never for a private take or while a sensitive field is
//! focused, removed the moment the take turns out to be private, and held
//! in memory (not written) until Shuush knows the take's field
//! (`privacy` says `known…`).

use crate::output::take::TakeIdentity;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The file's name in the take's directory.
pub const FILE: &str = "clauses.txt";

/// Text processing applied to each clause before it is written (the same
/// the take's transcript gets before cleanup).
pub type Process = Box<dyn Fn(&str) -> String + Send>;

/// How often a take with clauses checks whether it turned private, or its
/// held clauses can be written.
pub const WATCH: std::time::Duration = std::time::Duration::from_millis(100);

struct Inner {
    take: TakeIdentity,
    runtime: PathBuf,
    process: Process,
    /// Clauses not written yet: the field's verdict is still pending.
    held: Vec<String>,
    /// Something is in the file.
    written: bool,
    /// The take turned private or ended: nothing more, ever.
    closed: bool,
}

impl Inner {
    /// Private now, by any of the take's markers: Shuush's `pp_private`
    /// (or private at the start), a sensitive field, or a `privacy` verdict
    /// of `private`.
    fn private(&self) -> bool {
        self.take.private()
            || self.runtime.join("sensitive_field").exists()
            || std::fs::read_to_string(self.take.dir.join("privacy"))
                .is_ok_and(|v| v.trim_start().starts_with("private"))
    }

    fn close(&mut self) {
        self.held.clear();
        self.closed = true;
        remove(&self.take.dir);
    }

    fn flush(&mut self) {
        if self.closed {
            return;
        }
        if self.private() {
            self.close();
            return;
        }
        if self.held.is_empty() || !self.take.field_known() {
            return;
        }
        let mut lines = String::new();
        for line in self.held.drain(..) {
            lines.push_str(&line);
            lines.push('\n');
        }
        // One write(2) on an O_APPEND file: a reader sees whole lines.
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(self.take.dir.join(FILE))
            .and_then(|mut f| f.write_all(lines.as_bytes()));
        match written {
            Ok(()) => self.written = true,
            Err(e) => {
                tracing::warn!("Cannot write the take's clauses: {e}");
                self.close();
            }
        }
    }
}

fn lock(inner: &Mutex<Inner>) -> std::sync::MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where the final pass puts the take's committed clauses.
pub struct ClauseFile {
    inner: Arc<Mutex<Inner>>,
}

/// The daemon's side of a take's clause file: [`end`](Self::end) it when
/// the take is over; [`watch`](Self::watch) keeps it in step with the
/// take's privacy meanwhile.
#[derive(Clone)]
pub struct ClauseHandle {
    inner: Arc<Mutex<Inner>>,
}

impl ClauseFile {
    pub(crate) fn new(take: TakeIdentity, runtime: &Path, process: Process) -> (Self, ClauseHandle) {
        let inner = Arc::new(Mutex::new(Inner {
            take,
            runtime: runtime.to_path_buf(),
            process,
            held: Vec::new(),
            written: false,
            closed: false,
        }));
        (
            Self {
                inner: inner.clone(),
            },
            ClauseHandle { inner },
        )
    }

    /// Add a committed clause (its raw decode).
    pub fn push(&self, raw: &str) {
        let mut inner = lock(&self.inner);
        if inner.closed {
            return;
        }
        let text = (inner.process)(raw);
        // One clause, one line: no line breaks inside.
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if !text.is_empty() {
            inner.held.push(text);
        }
        inner.flush();
    }
}

impl ClauseHandle {
    /// Write held clauses once the field is known, remove the file the
    /// moment the take is private. Returns whether there is anything left
    /// to watch.
    pub fn poll(&self) -> bool {
        let mut inner = lock(&self.inner);
        if inner.written || !inner.held.is_empty() {
            inner.flush();
        }
        !inner.closed
    }

    /// The take is over (or private): remove the file, write nothing more.
    /// Holds the same lock as a write, so no clause lands after it.
    pub fn end(&self) {
        lock(&self.inner).close();
    }

    /// Poll every [`WATCH`] until the take ends.
    pub fn watch(&self) -> tokio::task::JoinHandle<()> {
        let handle = self.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(WATCH);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                if !handle.poll() {
                    break;
                }
            }
        })
    }
}

/// Remove a take's clause file (the take ended, or it is private).
pub fn remove(take_dir: &Path) {
    match std::fs::remove_file(take_dir.join(FILE)) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => tracing::warn!("Cannot remove the take's clauses: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    fn take(runtime: &Path, id: &str, privacy: &str) -> TakeIdentity {
        fs::write(runtime.join("take_id"), id).unwrap();
        let dir = runtime.join("takes").join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("privacy"), privacy).unwrap();
        TakeIdentity::capture(runtime).unwrap()
    }

    fn upper() -> Process {
        Box::new(|t: &str| t.to_uppercase())
    }

    #[test]
    fn clauses_are_appended_one_per_line_processed_and_private_to_the_owner() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "11", "known:atspi");
        let path = take.dir.join(FILE);
        let (file, _) = ClauseFile::new(take, rt.path(), upper());
        file.push("first clause,");
        file.push("  second\nclause. ");
        file.push("   ");
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "FIRST CLAUSE,\nSECOND CLAUSE.\n"
        );
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        remove(path.parent().unwrap());
        assert!(!path.exists());
    }

    #[test]
    fn a_pending_field_holds_the_clauses_until_it_is_known() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "12", "pending");
        let dir = take.dir.clone();
        let (file, _) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        assert!(!dir.join(FILE).exists(), "nothing written while pending");
        fs::write(dir.join("privacy"), "known:atspi").unwrap();
        file.push("two");
        assert_eq!(fs::read_to_string(dir.join(FILE)).unwrap(), "ONE\nTWO\n");
    }

    #[test]
    fn a_take_that_turns_private_loses_its_file_and_writes_nothing_more() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "13", "known:atspi");
        let dir = take.dir.clone();
        let (file, _) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        assert!(dir.join(FILE).exists());
        fs::write(dir.join("pp_private"), "1").unwrap();
        file.push("two");
        assert!(!dir.join(FILE).exists(), "removed at once");
        fs::remove_file(dir.join("pp_private")).unwrap();
        file.push("three");
        assert!(!dir.join(FILE).exists(), "never again for this take");
    }

    #[test]
    fn a_sensitive_field_or_an_unknown_one_never_gets_a_file() {
        let rt = tempfile::tempdir().unwrap();
        let take1 = take(rt.path(), "14", "unknown:no focused field");
        let dir1 = take1.dir.clone();
        let (file, _) = ClauseFile::new(take1, rt.path(), upper());
        file.push("one");
        assert!(!dir1.join(FILE).exists());

        let take2 = take(rt.path(), "15", "known:atspi");
        let dir2 = take2.dir.clone();
        fs::write(rt.path().join("sensitive_field"), "1").unwrap();
        let (file, _) = ClauseFile::new(take2, rt.path(), upper());
        file.push("one");
        assert!(!dir2.join(FILE).exists());
    }

    #[test]
    fn a_take_private_from_the_start_never_gets_a_file() {
        let rt = tempfile::tempdir().unwrap();
        fs::write(rt.path().join("take_id"), "16").unwrap();
        let dir = rt.path().join("takes").join("16");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("privacy"), "known:atspi").unwrap();
        fs::write(dir.join("pp_private"), "1").unwrap();
        let take = TakeIdentity::capture(rt.path()).unwrap();
        let (file, _) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn the_watch_writes_held_clauses_and_removes_a_file_that_turned_private() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "17", "pending");
        let dir = take.dir.clone();
        let (file, handle) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        assert!(handle.poll());
        assert!(!dir.join(FILE).exists());
        // The verdict comes in with no new clause: the watch writes.
        fs::write(dir.join("privacy"), "known:atspi").unwrap();
        assert!(handle.poll());
        assert_eq!(fs::read_to_string(dir.join(FILE)).unwrap(), "ONE\n");
        // Shuush marks the take private after the stop, with no clause
        // after it: the watch removes the file at once.
        fs::write(dir.join("pp_private"), "1").unwrap();
        assert!(!handle.poll(), "nothing left to watch");
        assert!(!dir.join(FILE).exists());
        file.push("two");
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn a_private_verdict_removes_the_file() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "18", "known:atspi");
        let dir = take.dir.clone();
        let (file, handle) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        assert!(dir.join(FILE).exists());
        fs::write(dir.join("privacy"), "private:password field").unwrap();
        assert!(!handle.poll());
        assert!(!dir.join(FILE).exists());
    }

    #[test]
    fn the_end_of_the_take_removes_the_file_and_stops_writes() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "19", "known:atspi");
        let dir = take.dir.clone();
        let (file, handle) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        handle.end();
        assert!(!dir.join(FILE).exists());
        // A clause decoded just before the end, delivered after it.
        file.push("two");
        assert!(!dir.join(FILE).exists());
        assert!(!handle.poll());
    }

    #[tokio::test(start_paused = true)]
    async fn the_watch_task_ends_with_the_take() {
        let rt = tempfile::tempdir().unwrap();
        let take = take(rt.path(), "20", "known:atspi");
        let (file, handle) = ClauseFile::new(take, rt.path(), upper());
        file.push("one");
        let task = handle.watch();
        tokio::time::sleep(WATCH * 3).await;
        assert!(!task.is_finished());
        handle.end();
        tokio::time::sleep(WATCH * 2).await;
        assert!(task.is_finished());
    }
}
