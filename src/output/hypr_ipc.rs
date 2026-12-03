//! Hyprland's IPC socket, asked directly (no `hyprctl` process): which window
//! holds the keyboard, whether a window still exists, and focusing one.
//!
//! The input-method thread asks [`focused_owner`] the moment a field
//! activates it, so the answer must come fast and never block for long: one
//! request on the socket, bounded by [`TIMEOUT`]. Anywhere but Hyprland every
//! answer is "unknown", and callers keep their old behaviour.

use super::preedit::state::Owner;
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_millis(250);

fn socket() -> Option<PathBuf> {
    let sig = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").filter(|s| !s.is_empty())?;
    let runtime = std::env::var_os("XDG_RUNTIME_DIR").filter(|s| !s.is_empty())?;
    let path = PathBuf::from(runtime)
        .join("hypr")
        .join(sig)
        .join(".socket.sock");
    path.exists().then_some(path)
}

fn request(cmd: &str) -> Option<String> {
    let mut stream = UnixStream::connect(socket()?).ok()?;
    stream.set_read_timeout(Some(TIMEOUT)).ok()?;
    stream.set_write_timeout(Some(TIMEOUT)).ok()?;
    stream.write_all(cmd.as_bytes()).ok()?;
    let mut out = String::new();
    stream.read_to_string(&mut out).ok()?;
    Some(out)
}

/// Whether `address` is a window address Hyprland prints (`0x` and hex).
pub fn valid_address(address: &str) -> bool {
    address.len() > 2
        && address.len() <= 18
        && address.starts_with("0x")
        && address[2..].bytes().all(|b| b.is_ascii_hexdigit())
        && address != "0x0"
}

/// `j/activewindow` as Hyprland prints it (what `hyprctl activewindow -j`
/// prints, without starting a process); `None` when it could not be asked.
pub(crate) fn active_window_json() -> Option<String> {
    request("j/activewindow")
}

/// The focused window's address: `Some(None)` when no window has focus,
/// `None` when Hyprland could not be asked.
pub fn active_window() -> Option<Option<String>> {
    let reply = request("j/activewindow")?;
    let value: serde_json::Value = serde_json::from_str(&reply).ok()?;
    Some(
        value["address"]
            .as_str()
            .filter(|a| valid_address(a))
            .map(str::to_owned),
    )
}

/// The file a shell writes `panel` into while one of its panels (a launcher,
/// a notification centre) holds the keyboard: Hyprland's focused window does
/// not change for a layer surface. `VOXTYPE_PANEL_KEYS_FILE` names it;
/// kuwai's is the default.
pub(crate) fn panel_keys_file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("VOXTYPE_PANEL_KEYS_FILE").filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let runtime = std::env::var_os("XDG_RUNTIME_DIR").filter(|s| !s.is_empty())?;
    Some(PathBuf::from(runtime).join("kuwai").join("keys"))
}

/// The folder of [`panel_keys_file`], to watch for its changes.
pub(crate) fn panel_keys_dir() -> Option<PathBuf> {
    panel_keys_file()?
        .parent()
        .map(std::path::Path::to_path_buf)
}

pub fn panel_has_keys() -> bool {
    panel_keys_file()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .is_some_and(|text| text.trim() == "panel")
}

/// Who holds the keyboard now: a window by its address, a shell panel, or
/// [`Owner::Unknown`] off Hyprland or when it does not answer.
pub fn focused_owner() -> Owner {
    if socket().is_none() {
        return Owner::Unknown;
    }
    if panel_has_keys() {
        return Owner::Panel;
    }
    match active_window() {
        Some(Some(address)) => Owner::Window(address),
        Some(None) => Owner::Window(String::new()),
        None => Owner::Unknown,
    }
}

/// Whether a mapped window with this address exists; `None` when Hyprland
/// could not be asked.
pub fn window_exists(address: &str) -> Option<bool> {
    let reply = request("j/clients")?;
    let clients: Vec<serde_json::Value> = serde_json::from_str(&reply).ok()?;
    Some(
        clients.iter().any(|c| {
            c["address"].as_str() == Some(address) && c["mapped"].as_bool().unwrap_or(true)
        }),
    )
}

/// Focus a window by its address, the way a click would (its workspace too).
/// True once Hyprland reports it focused.
pub fn focus_window(address: &str) -> bool {
    if !valid_address(address) {
        return false;
    }
    let lua = format!("dispatch hl.dsp.focus({{ window = \"address:{address}\" }})");
    let ok = request(&lua).is_some_and(|r| r.trim() == "ok")
        || request(&format!("dispatch focuswindow address:{address}"))
            .is_some_and(|r| r.trim() == "ok");
    ok && active_window().flatten().as_deref() == Some(address)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_hyprland_window_addresses_are_accepted() {
        assert!(valid_address("0x5603bd531410"));
        assert!(!valid_address("0x0"));
        assert!(!valid_address("0x"));
        assert!(!valid_address("5603bd531410"));
        assert!(!valid_address("0x56\" }) os.exit(1) --"));
        assert!(!valid_address("0x1234567890abcdef12"));
    }
}
