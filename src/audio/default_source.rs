//! The sound server's default microphone, as PipeWire's `default` metadata
//! names it (`default.audio.source`), watched with `pw-metadata -m`.
//!
//! A warm stream (`[audio] warm_mic_secs`) opened on `device = "default"`
//! stays on the source that was the default when it opened. When a headset
//! or USB microphone is plugged in and becomes the default, the next take
//! must open the new one rather than resume the old stream, so the capture
//! compares [`Snapshot::generation`] at resume with the one at open. The
//! name also says whether the source is a Bluetooth one (`bluez_input…`),
//! which takes up to a few seconds to start (A2DP to HFP), so its warm
//! window is longer (`warm_mic_bluetooth_secs`).
//!
//! Without `pw-metadata` (no PipeWire) nothing is known and nothing changes:
//! [`current`] returns `None`.

use std::io::BufRead;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

/// What is known about the default source right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    /// Bumped each time the default source changes to another one.
    pub generation: u64,
    /// The source's node name.
    pub name: String,
}

impl Snapshot {
    /// A Bluetooth headset's microphone.
    pub fn bluetooth(&self) -> bool {
        self.name.starts_with("bluez_input") || self.name.starts_with("bluez_source")
    }
}

#[derive(Default)]
struct Shared {
    started: AtomicBool,
    generation: AtomicU64,
    name: Mutex<Option<String>>,
}

fn shared() -> &'static Shared {
    static SHARED: OnceLock<Shared> = OnceLock::new();
    SHARED.get_or_init(Shared::default)
}

impl Shared {
    /// Take in a name the server reported.
    fn saw(&self, name: String) {
        let mut current = self.name.lock().unwrap_or_else(|e| e.into_inner());
        match current.as_deref() {
            Some(old) if old == name => {}
            // The first name is what was the default all along.
            None => *current = Some(name),
            Some(old) => {
                tracing::info!("Default microphone changed: '{}' -> '{}'", old, name);
                *current = Some(name);
                self.generation.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    fn snapshot(&self) -> Option<Snapshot> {
        let name = self.name.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        Some(Snapshot {
            generation: self.generation.load(Ordering::SeqCst),
            name,
        })
    }
}

/// The source name in one line of `pw-metadata` output, when the line sets
/// `default.audio.source`:
/// `update: id:0 key:'default.audio.source' value:'{"name":"…"}' type:'…'`.
fn parse_line(line: &str) -> Option<String> {
    if !line.contains("key:'default.audio.source'") {
        return None;
    }
    let value = line.split("value:'").nth(1)?;
    let value = &value[..value.rfind("' type:").unwrap_or(value.len())];
    let json: serde_json::Value = serde_json::from_str(value).ok()?;
    json.get("name")?.as_str().map(str::to_owned)
}

/// Start watching (once per process; later calls do nothing).
pub fn watch() {
    let shared = shared();
    if shared.started.swap(true, Ordering::SeqCst) {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("default-source".into())
        .spawn(move || loop {
            let mut command = std::process::Command::new("pw-metadata");
            command
                .args(["-m", "-n", "default", "0"])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null());
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::process::CommandExt;
                // SAFETY: prctl is async-signal-safe; the watcher must not
                // outlive the daemon.
                unsafe {
                    command.pre_exec(|| {
                        libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                        Ok(())
                    });
                }
            }
            let mut child = match command.spawn() {
                Ok(child) => child,
                Err(e) => {
                    tracing::debug!("Not watching the default microphone: pw-metadata: {e}");
                    return;
                }
            };
            if let Some(out) = child.stdout.take() {
                for line in std::io::BufReader::new(out).lines() {
                    let Ok(line) = line else { break };
                    if let Some(name) = parse_line(&line) {
                        shared.saw(name);
                    }
                }
            }
            let _ = child.wait();
            // The sound server restarted (or the watcher died): look again
            // shortly; a change meanwhile shows up as a new name.
            std::thread::sleep(Duration::from_secs(2));
        });
    if let Err(e) = spawned {
        tracing::warn!("Cannot watch the default microphone: {e}");
    }
}

/// The default source as last reported, starting the watch if needed.
pub fn current() -> Option<Snapshot> {
    watch();
    shared().snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_default_source_from_pw_metadata_lines() {
        assert_eq!(
            parse_line(
                r#"update: id:0 key:'default.audio.source' value:'{"name":"bluez_input.AA_BB.0"}' type:'Spa:String:JSON'"#
            ),
            Some("bluez_input.AA_BB.0".into())
        );
        assert_eq!(
            parse_line(
                r#"update: id:0 key:'default.configured.audio.source' value:'{"name":"x"}' type:'Spa:String:JSON'"#
            ),
            None
        );
        assert_eq!(parse_line("Found \"default\" metadata 93"), None);
    }

    #[test]
    fn a_new_default_bumps_the_generation_and_the_first_does_not() {
        let s = Shared::default();
        assert_eq!(s.snapshot(), None);
        s.saw("easyeffects_source".into());
        assert_eq!(s.snapshot().unwrap().generation, 0);
        s.saw("easyeffects_source".into());
        assert_eq!(s.snapshot().unwrap().generation, 0);
        s.saw("bluez_input.AA_BB.0".into());
        let now = s.snapshot().unwrap();
        assert_eq!(now.generation, 1);
        assert!(now.bluetooth());
    }
}
