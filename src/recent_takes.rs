//! The last few takes' audio, so a bad take can be transcribed again offline.
//!
//! `$XDG_RUNTIME_DIR/voxtype/recent_takes/<take>.wav` (tmpfs, the folder 0700,
//! each file 0600): at most [`KEEP`] takes, none older than [`MAX_AGE`]. A
//! take is kept only where `last_take.wav` is, by the same fail-closed rule
//! (`take_audio_may_be_kept`): a private take, or one whose field is not
//! known to be safe, is never kept, and one found private later is removed.
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// How many takes are kept.
pub const KEEP: usize = 5;
/// How long a take is kept.
pub const MAX_AGE: Duration = Duration::from_secs(30 * 60);

pub fn dir(runtime: &Path) -> PathBuf {
    runtime.join("recent_takes")
}

/// A take's file. `key` is the take's id (digits) or the daemon's own name
/// for a take with none; anything else is refused.
fn path(runtime: &Path, key: &str) -> Option<PathBuf> {
    let ok = !key.is_empty() && key.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-');
    ok.then(|| dir(runtime).join(format!("{key}.wav")))
}

/// Keep a copy of `wav` (a finished take's file, e.g. `last_take.wav`) as the
/// take `key`, then drop what is too many or too old. A copy, not a link:
/// nothing done to `wav` later reaches the kept take.
pub fn keep(runtime: &Path, key: &str, wav: &Path) -> bool {
    let Some(dest) = path(runtime, key) else {
        return false;
    };
    if create_private_dir(&dir(runtime)).is_err() {
        return false;
    }
    let tmp = dest.with_extension("wav.tmp");
    let _ = std::fs::remove_file(&tmp);
    let copied = (|| -> std::io::Result<()> {
        let mut from = std::fs::File::open(wav)?;
        let mut to = open_private(&tmp)?;
        std::io::copy(&mut from, &mut to)?;
        std::fs::rename(&tmp, &dest)
    })();
    if copied.is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    prune(runtime, SystemTime::now());
    true
}

/// Remove the take `key`'s file (it turned out private).
pub fn forget(runtime: &Path, key: &str) {
    if let Some(p) = path(runtime, key) {
        match std::fs::remove_file(&p) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                tracing::warn!("Cannot remove a private take's kept audio: {e}");
            }
            _ => {}
        }
    }
}

/// Remove takes older than [`MAX_AGE`] at `now`, and all but the newest
/// [`KEEP`].
pub fn prune(runtime: &Path, now: SystemTime) {
    let Ok(entries) = std::fs::read_dir(dir(runtime)) else {
        return;
    };
    let mut takes: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "wav"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    takes.sort_by_key(|t| std::cmp::Reverse(t.0));
    for (i, (at, p)) in takes.iter().enumerate() {
        let old = now.duration_since(*at).is_ok_and(|age| age > MAX_AGE);
        if old || i >= KEEP {
            let _ = std::fs::remove_file(p);
        }
    }
}

/// Prune again once the take just kept is too old (the daemon may see no
/// other take for a while).
pub fn expire_later(runtime: PathBuf) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            tokio::time::sleep(MAX_AGE + Duration::from_secs(1)).await;
            prune(&runtime, SystemTime::now());
        });
    }
}

#[cfg(unix)]
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)
}

#[cfg(unix)]
fn open_private(p: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(p)
}

#[cfg(not(unix))]
fn open_private(p: &Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn take(runtime: &Path, key: &str) -> PathBuf {
        let wav = runtime.join("last_take.wav");
        std::fs::write(&wav, key).unwrap();
        assert!(keep(runtime, key, &wav));
        path(runtime, key).unwrap()
    }

    #[test]
    fn the_last_five_takes_are_kept_privately() {
        let rt = tempfile::tempdir().unwrap();
        for i in 0..7 {
            take(rt.path(), &format!("{i}"));
            // mtime order is the take order.
            let p = path(rt.path(), &format!("{i}")).unwrap();
            let at = SystemTime::now() - Duration::from_secs(60 - i);
            std::fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(at)
                .unwrap();
        }
        prune(rt.path(), SystemTime::now());
        let mut kept: Vec<String> = std::fs::read_dir(dir(rt.path()))
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        kept.sort();
        assert_eq!(kept, ["2.wav", "3.wav", "4.wav", "5.wav", "6.wav"]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&dir(rt.path())), 0o700);
            assert_eq!(mode(&path(rt.path(), "6").unwrap()), 0o600);
        }
        // Writing last_take.wav, even in place, does not change a kept take.
        std::fs::write(rt.path().join("last_take.wav"), "next").unwrap();
        assert_eq!(
            std::fs::read_to_string(path(rt.path(), "6").unwrap()).unwrap(),
            "6"
        );
    }

    #[test]
    fn a_take_older_than_half_an_hour_goes() {
        let rt = tempfile::tempdir().unwrap();
        let p = take(rt.path(), "1");
        prune(
            rt.path(),
            SystemTime::now() + MAX_AGE - Duration::from_secs(5),
        );
        assert!(p.exists());
        prune(
            rt.path(),
            SystemTime::now() + MAX_AGE + Duration::from_secs(5),
        );
        assert!(!p.exists());
    }

    #[test]
    fn a_private_take_is_forgotten_and_odd_names_are_refused() {
        let rt = tempfile::tempdir().unwrap();
        let p = take(rt.path(), "42");
        forget(rt.path(), "42");
        assert!(!p.exists());
        let wav = rt.path().join("last_take.wav");
        assert!(!keep(rt.path(), "../escape", &wav));
        assert!(!keep(rt.path(), "", &wav));
    }
}
