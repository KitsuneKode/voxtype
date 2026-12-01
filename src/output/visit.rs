//! A take's text goes to the window the take started in (`[output]
//! take_window`, Hyprland). When focus is elsewhere at the end, that window is
//! focused, the text inserted the usual way, and focus given back to where it
//! was; a window that is gone gets nothing.
//!
//! Waits end on events: Hyprland answers a focus request once the focus has
//! moved, the input method's own thread says when the field is ready, and a
//! shell panel's keys file is watched with inotify. Each wait has a limit
//! that only covers an event that never comes, and says so in the log.

use super::hypr_ipc;
use super::preedit::{state::Owner, PreeditHandle};
use std::time::Duration;

/// How long the focused field has to activate the input method and report
/// what it kept before the text is typed instead.
pub const FIELD_LIMIT: Duration = Duration::from_millis(400);

/// How long a shell panel (a launcher) may keep the keyboard before the text
/// is copied instead: the take's window cannot be focused under it.
pub const PANEL_LIMIT: Duration = Duration::from_secs(5);

/// Where the take's window is when its text is ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Spot {
    /// It has focus: deliver as usual.
    Here,
    /// Focus is elsewhere: on this window, panel, or nothing.
    Away(Owner),
    /// The window is gone.
    Closed,
    /// Hyprland did not answer: deliver as usual (the drivers still check).
    Unknown,
}

pub fn locate(target: &str) -> Spot {
    match hypr_ipc::window_exists(target) {
        None => return Spot::Unknown,
        Some(false) => return Spot::Closed,
        Some(true) => {}
    }
    match hypr_ipc::focused_owner() {
        Owner::Window(window) if window == target => Spot::Here,
        Owner::Unknown => Spot::Unknown,
        other => Spot::Away(other),
    }
}

/// Focus `target` and, when its field takes the input method (`field`), wait
/// until the field is ready. False when the focus could not be moved there.
pub async fn arrive(target: &str, preedit: Option<&PreeditHandle>, field: bool) -> bool {
    if !panel_closed(PANEL_LIMIT).await {
        tracing::warn!("A shell panel kept the keyboard: not visiting the take's window");
        return false;
    }
    let to = target.to_owned();
    let focused = tokio::task::spawn_blocking(move || hypr_ipc::focus_window(&to))
        .await
        .unwrap_or(false);
    if !focused {
        return false;
    }
    if field {
        if let Some(preedit) = preedit {
            if !preedit.wait_ready_in(Some(target), FIELD_LIMIT).await {
                tracing::warn!(
                    "The take's field did not take the input method within {} ms; typing instead",
                    FIELD_LIMIT.as_millis()
                );
            }
        }
    }
    true
}

/// Give focus back to the window it was taken from, unless you moved it on
/// meanwhile (then it stays where you put it).
pub async fn leave(target: &str, back: &Owner) {
    let Owner::Window(window) = back else {
        return;
    };
    if window.is_empty() {
        return;
    }
    let (target, window) = (target.to_owned(), window.clone());
    let _ = tokio::task::spawn_blocking(move || {
        if hypr_ipc::active_window().flatten().as_deref() == Some(target.as_str()) {
            hypr_ipc::focus_window(&window);
        }
    })
    .await;
}

/// Wait until no shell panel holds the keyboard, at most `limit`.
async fn panel_closed(limit: Duration) -> bool {
    if !hypr_ipc::panel_has_keys() {
        return true;
    }
    tokio::task::spawn_blocking(move || wait_panel_closed(limit))
        .await
        .unwrap_or(false)
}

#[cfg(target_os = "linux")]
fn wait_panel_closed(limit: Duration) -> bool {
    use inotify::{Inotify, WatchMask};
    use std::os::fd::AsRawFd;
    let Some(dir) = hypr_ipc::panel_keys_dir() else {
        return !hypr_ipc::panel_has_keys();
    };
    let Ok(mut inotify) = Inotify::init() else {
        return !hypr_ipc::panel_has_keys();
    };
    let mask = WatchMask::CLOSE_WRITE | WatchMask::MOVED_TO | WatchMask::DELETE | WatchMask::CREATE;
    if inotify.watches().add(&dir, mask).is_err() {
        return !hypr_ipc::panel_has_keys();
    }
    let end = std::time::Instant::now() + limit;
    let mut buffer = [0u8; 1024];
    while hypr_ipc::panel_has_keys() {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return false;
        }
        let mut fd = libc::pollfd {
            fd: inotify.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = left.as_millis().min(i32::MAX as u128) as i32;
        // SAFETY: one valid pollfd for the duration of the call.
        let ready = unsafe { libc::poll(&mut fd, 1, ms) };
        if ready < 0 {
            return !hypr_ipc::panel_has_keys();
        }
        if ready > 0 {
            let _ = inotify.read_events(&mut buffer);
        }
    }
    true
}

#[cfg(not(target_os = "linux"))]
fn wait_panel_closed(_limit: Duration) -> bool {
    !hypr_ipc::panel_has_keys()
}
