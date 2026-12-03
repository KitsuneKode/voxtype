//! Delivery contract for a Shuush recording. Only the start reads the shared ID.
use crate::error::OutputError;
use crate::osd::session::OutcomeKind;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Where a take's text may serve as context for the next take's cleanup:
/// the window it targets (address and class) and what Shuush knew of its
/// field's privacy. Equal scopes only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ContextScope {
    address: String,
    class: Option<String>,
    privacy: FieldPrivacy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FieldPrivacy {
    Known,
    Unknown,
    Private,
}

impl ContextScope {
    pub fn private(&self) -> bool {
        self.privacy == FieldPrivacy::Private
    }
}

#[derive(Clone, Debug)]
pub(crate) struct TakeIdentity {
    pub id: String,
    pub dir: PathBuf,
    target: Option<(String, Option<u64>)>,
    /// The target window's class, as Shuush's toggle recorded it.
    target_class: Option<String>,
    private_at_start: bool,
    /// What the drivers' last focus check before the text went in found
    /// (see [`check_target`]): 0 nothing checked, 1 the take's window, 2
    /// another. Shared by the take's clones, so the daemon reads what a
    /// driver saw.
    checked: std::sync::Arc<std::sync::atomic::AtomicU8>,
}

impl TakeIdentity {
    pub fn capture(runtime: &Path) -> Option<Self> {
        let id = fs::read_to_string(runtime.join("take_id")).ok()?;
        let id = id.trim();
        if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let dir = runtime.join("takes").join(id);
        // Shuush keeps the shared ID for its own async helpers. Claim it once
        // so a later ordinary hotkey recording doesn't reuse the old target.
        if fs::create_dir_all(&dir).is_err() {
            return None;
        }
        if fs::File::create_new(dir.join("claimed"))
            .is_err_and(|e| e.kind() == std::io::ErrorKind::AlreadyExists)
        {
            return None;
        }
        let window: Option<serde_json::Value> = fs::read(dir.join("target_window"))
            .ok()
            .and_then(|s| serde_json::from_slice(&s).ok());
        let target_class = window
            .as_ref()
            .and_then(|w| w["class"].as_str())
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(str::to_owned);
        let target = window.and_then(|w| {
            let address = w["address"].as_str()?.trim();
            if address.is_empty() || address == "0x0" {
                return None;
            }
            Some((
                address.to_owned(),
                w["pid"].as_u64().filter(|pid| *pid != 0),
            ))
        });
        let private_at_start =
            dir.join("pp_private").exists() || runtime.join("sensitive_field").exists();
        if private_at_start {
            let _ = fs::write(dir.join("pp_private"), b"1");
        }
        Some(Self {
            id: id.to_owned(),
            dir,
            target,
            target_class,
            private_at_start,
            checked: Default::default(),
        })
    }
    /// Tell Shuush the daemon takes this take's text to its window itself
    /// (`[output] take_window`): `take_window` in the take's directory.
    pub fn mark_take_window(&self) {
        if self.target.is_some() {
            let _ = fs::write(self.dir.join("take_window"), b"1");
        }
    }
    /// The take started in a terminal: live words go to the pill there, not
    /// into the prompt as a preedit, where the shell's own line editing
    /// (autosuggestions, highlighting) draws over and around them.
    pub fn target_is_terminal(&self) -> bool {
        self.target_class
            .as_deref()
            .is_some_and(crate::output::active_window::is_terminal_class)
    }

    /// The take's window, by its compositor address.
    pub fn target_address(&self) -> Option<&str> {
        self.target.as_ref().map(|(address, _)| address.as_str())
    }
    /// The window and field privacy the take's text may be context within;
    /// `None` without a known window.
    pub fn context_scope(&self) -> Option<ContextScope> {
        let (address, _) = self.target.as_ref()?;
        let privacy = if self.private() {
            FieldPrivacy::Private
        } else if self.field_known() {
            FieldPrivacy::Known
        } else {
            FieldPrivacy::Unknown
        };
        Some(ContextScope {
            address: address.clone(),
            class: self.target_class.clone(),
            privacy,
        })
    }
    /// Whether the window that had the focus at the last check before a
    /// driver put the text in was the take's (the chain checks before every
    /// driver, the input method's commit included): `None` when nothing
    /// checked, or the take has no known window.
    pub fn target_checked(&self) -> Option<bool> {
        match self.checked.load(std::sync::atomic::Ordering::Acquire) {
            1 => Some(true),
            2 => Some(false),
            _ => None,
        }
    }
    pub fn private(&self) -> bool {
        self.private_at_start || self.dir.join("pp_private").exists()
    }
    /// Whether Shuush knows the take's field is not private: its `privacy`
    /// file says `known…`. Still `pending`, `unknown…` or `private` is not
    /// known; no file at all (a Shuush from before the verdict) counts as known.
    pub fn field_known(&self) -> bool {
        match fs::read_to_string(self.dir.join("privacy")) {
            Ok(v) => v.trim_start().starts_with("known"),
            Err(e) => e.kind() == std::io::ErrorKind::NotFound,
        }
    }
    pub fn disposition(&self) -> Option<OutcomeKind> {
        match fs::read_to_string(self.dir.join("disposition"))
            .ok()?
            .trim()
        {
            "private_not_inserted" => Some(OutcomeKind::PrivateNotInserted),
            "recovered" if self.private() => Some(OutcomeKind::PrivateNotInserted),
            "recovered" => Some(OutcomeKind::Recovered),
            _ => None,
        }
    }
    /// Characters Shuush committed into the field itself (`shuush-ime`),
    /// from `ime_committed` in the take's directory: a post-process that
    /// answers with nothing because it delivered the text, not a take that
    /// came to nothing.
    pub fn ime_committed(&self) -> Option<usize> {
        fs::read_to_string(self.dir.join("ime_committed"))
            .ok()?
            .trim()
            .parse()
            .ok()
            .filter(|&chars| chars > 0)
    }
    pub fn target_lost(&self, text: &str) -> OutcomeKind {
        if let Some(outcome) = self.disposition() {
            return outcome;
        }
        if self.private() {
            let _ = fs::write(self.dir.join("disposition"), b"private_not_inserted");
            return OutcomeKind::PrivateNotInserted;
        }
        let save = || -> std::io::Result<()> {
            let mut file = tempfile::NamedTempFile::new_in(&self.dir)?;
            file.write_all(text.as_bytes())?;
            file.persist(self.dir.join("recovered.txt"))?;
            fs::write(self.dir.join("disposition"), b"recovered")
        };
        match save() {
            Ok(()) => OutcomeKind::Recovered,
            Err(e) => {
                tracing::warn!("Cannot save take for recovery: {e}");
                OutcomeKind::Failed
            }
        }
    }
    /// Whether the take's window has the focus now (always, for a take
    /// without a known window).
    pub(crate) async fn target_focused(&self) -> bool {
        let Some((expected, pid)) = &self.target else {
            return true;
        };
        super::active_window::focused_identity()
            .await
            .is_some_and(|(address, current_pid)| {
                address == *expected && pid.is_none_or(|p| Some(p) == current_pid)
            })
    }
}

// Individual drivers can check again after their own delay, immediately
// before invoking the compositor or keyboard tool.
tokio::task_local! { pub(crate) static DELIVERY_TAKE: Option<TakeIdentity>; }

pub(crate) async fn check_target() -> Result<(), OutputError> {
    if let Some(take) = DELIVERY_TAKE.try_with(Clone::clone).ok().flatten() {
        if take.disposition().is_some() {
            return Err(OutputError::TargetChanged);
        }
        let focused = take.target_focused().await;
        if take.target.is_some() {
            take.checked.store(
                if focused { 1 } else { 2 },
                std::sync::atomic::Ordering::Release,
            );
        }
        if !focused {
            return Err(OutputError::TargetChanged);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn start(runtime: &Path, id: &str, private: bool) {
        let dir = runtime.join("takes").join(id);
        fs::create_dir_all(&dir).unwrap();
        fs::write(runtime.join("take_id"), id).unwrap();
        fs::write(
            dir.join("target_window"),
            format!(r#"{{"address":"0x{id}","pid":{id}}}"#),
        )
        .unwrap();
        if private {
            fs::write(dir.join("pp_private"), "").unwrap();
        }
    }

    #[test]
    fn a_take_in_a_terminal_knows_it_from_its_window_class() {
        let runtime = tempfile::tempdir().unwrap();
        for (id, class, terminal) in [
            ("1", Some("com.mitchellh.ghostty"), true),
            ("2", Some("kitty"), true),
            ("3", Some("float-term"), true),
            ("4", Some("com.t3tools.t3code"), false),
            ("5", None, false),
        ] {
            let dir = runtime.path().join("takes").join(id);
            fs::create_dir_all(&dir).unwrap();
            fs::write(runtime.path().join("take_id"), id).unwrap();
            let class = class.map_or(String::new(), |c| format!(r#","class":"{c}""#));
            fs::write(
                dir.join("target_window"),
                format!(r#"{{"address":"0x{id}","pid":{id}{class}}}"#),
            )
            .unwrap();
            let take = TakeIdentity::capture(runtime.path()).unwrap();
            assert_eq!(take.target_is_terminal(), terminal, "take {id}");
        }
    }

    #[test]
    fn a_take_keeps_its_id_target_and_privacy_when_the_next_one_starts() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "1", false);
        let first = TakeIdentity::capture(runtime.path()).unwrap();

        // The second take starts while the first is post-processing, in a
        // password field this time.
        start(runtime.path(), "2", true);
        fs::write(runtime.path().join("sensitive_field"), "1").unwrap();
        let second = TakeIdentity::capture(runtime.path()).unwrap();

        assert_eq!(first.id, "1");
        assert_eq!(first.target, Some(("0x1".into(), Some(1))));
        assert!(
            !first.private(),
            "the next take's privacy leaked into this one"
        );
        assert_eq!(second.id, "2");
        assert_eq!(second.target, Some(("0x2".into(), Some(2))));
        assert!(second.private());
    }

    #[test]
    fn a_sensitive_field_at_the_start_makes_the_take_private() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "5", false);
        fs::write(runtime.path().join("sensitive_field"), "1").unwrap();
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        fs::remove_file(runtime.path().join("sensitive_field")).unwrap();
        assert!(take.private(), "the take forgot the field was sensitive");
        assert!(take.dir.join("pp_private").exists());
    }

    #[test]
    fn an_id_is_claimed_once_and_a_malformed_one_is_ignored() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "3", false);
        assert!(TakeIdentity::capture(runtime.path()).is_some());
        assert!(
            TakeIdentity::capture(runtime.path()).is_none(),
            "a later recording reused the last take's id"
        );
        for bad in ["", "../x", "12a", " "] {
            fs::write(runtime.path().join("take_id"), bad).unwrap();
            assert!(TakeIdentity::capture(runtime.path()).is_none(), "{bad:?}");
        }
        fs::remove_file(runtime.path().join("take_id")).unwrap();
        assert!(TakeIdentity::capture(runtime.path()).is_none());
    }

    #[test]
    fn a_lost_target_keeps_ordinary_text_for_recovery_only() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "7", false);
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        assert_eq!(take.target_lost("hello there"), OutcomeKind::Recovered);
        let saved = take.dir.join("recovered.txt");
        assert_eq!(fs::read_to_string(&saved).unwrap(), "hello there");
        assert_eq!(
            fs::metadata(&saved).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(
            fs::read_to_string(take.dir.join("disposition")).unwrap(),
            "recovered"
        );
        assert_eq!(take.disposition(), Some(OutcomeKind::Recovered));

        start(runtime.path(), "8", true);
        let private = TakeIdentity::capture(runtime.path()).unwrap();
        assert_eq!(
            private.target_lost("hunter two"),
            OutcomeKind::PrivateNotInserted
        );
        assert!(!private.dir.join("recovered.txt").exists());
        assert_eq!(
            fs::read_to_string(private.dir.join("disposition")).unwrap(),
            "private_not_inserted"
        );
    }

    #[test]
    fn a_take_shuush_committed_itself_reports_its_length() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "12", false);
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        assert_eq!(take.ime_committed(), None);
        for (marker, chars) in [("27\n", Some(27)), ("0", None), ("x", None)] {
            fs::write(take.dir.join("ime_committed"), marker).unwrap();
            assert_eq!(take.ime_committed(), chars, "{marker:?}");
        }
        assert_eq!(take.disposition(), None, "a commit is not a disposition");
    }

    #[test]
    fn shuush_recovering_a_private_take_still_reads_as_private() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "9", true);
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        assert_eq!(take.disposition(), None);
        fs::write(take.dir.join("disposition"), "recovered\n").unwrap();
        assert_eq!(take.disposition(), Some(OutcomeKind::PrivateNotInserted));
    }

    #[tokio::test]
    async fn delivery_outside_an_identified_take_is_never_blocked() {
        assert!(check_target().await.is_ok());
        assert!(DELIVERY_TAKE.scope(None, check_target()).await.is_ok());
    }

    #[tokio::test]
    async fn a_take_without_a_known_window_is_delivered_as_before() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "4", false);
        fs::write(runtime.path().join("takes/4/target_window"), "{}").unwrap();
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        assert!(DELIVERY_TAKE
            .scope(Some(take), check_target())
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn a_take_with_a_disposition_is_not_delivered() {
        let runtime = tempfile::tempdir().unwrap();
        start(runtime.path(), "5", false);
        fs::write(runtime.path().join("takes/5/target_window"), "{}").unwrap();
        fs::write(runtime.path().join("takes/5/disposition"), "recovered").unwrap();
        let take = TakeIdentity::capture(runtime.path()).unwrap();
        assert!(matches!(
            DELIVERY_TAKE.scope(Some(take), check_target()).await,
            Err(OutputError::TargetChanged)
        ));
    }
}
