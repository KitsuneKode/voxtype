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
    request_at(&socket()?, cmd)
}

fn request_at(socket: &std::path::Path, cmd: &str) -> Option<String> {
    let mut stream = UnixStream::connect(socket).ok()?;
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

/// The request `hyprctl` sends for `command`, when `command` is a plain
/// `hyprctl dispatch ...` (an output hook such as entering a submap): words
/// and quotes only, no flags, no other shell syntax. `None` for anything
/// else, which then runs through the shell as before.
pub(crate) fn hyprctl_dispatch_request(command: &str) -> Option<String> {
    if has_shell_syntax(command) {
        return None;
    }
    let words = shlex::split(command)?;
    let [program, verb, args @ ..] = words.as_slice() else {
        return None;
    };
    if program != "hyprctl" || verb != "dispatch" || args.is_empty() {
        return None;
    }
    if args.iter().any(|a| a.starts_with('-') || a.contains('\n')) {
        return None;
    }
    // hyprctl joins its arguments with spaces.
    Some(format!("dispatch {}", args.join(" ")))
}

/// Whether `command` has shell syntax outside quotes (operators,
/// expansions, redirections, escapes): then only the shell can run it.
fn has_shell_syntax(command: &str) -> bool {
    let mut quote: Option<char> = None;
    for c in command.chars() {
        match quote {
            Some(q) if c == q => quote = None,
            // Inside double quotes the shell still expands these.
            Some('"') if matches!(c, '$' | '`' | '\\') => return true,
            Some(_) => {}
            None if c == '\'' || c == '"' => quote = Some(c),
            None if !(c.is_alphanumeric() || " \t_-.,:/=+@%^".contains(c)) => return true,
            None => {}
        }
    }
    quote.is_some()
}

/// Send `request` (from [`hyprctl_dispatch_request`]) to Hyprland; true
/// when it answered `ok`, as `hyprctl` would have.
pub(crate) fn dispatch(request: &str) -> bool {
    socket().is_some_and(|s| dispatched(&s, request))
}

fn dispatched(socket: &std::path::Path, request: &str) -> bool {
    request_at(socket, request).is_some_and(|r| r.trim() == "ok")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_hyprctl_dispatch_hook_goes_over_the_socket() {
        assert_eq!(
            hyprctl_dispatch_request(r#"hyprctl dispatch 'hl.dsp.submap("voxtype_suppress")'"#)
                .as_deref(),
            Some(r#"dispatch hl.dsp.submap("voxtype_suppress")"#)
        );
        assert_eq!(
            hyprctl_dispatch_request("hyprctl dispatch submap reset").as_deref(),
            Some("dispatch submap reset")
        );
        assert_eq!(
            hyprctl_dispatch_request(r#"hyprctl dispatch "submap" "voxtype""#).as_deref(),
            Some("dispatch submap voxtype")
        );
    }

    #[test]
    fn anything_else_still_runs_through_the_shell() {
        for command in [
            "hyprctl dispatch submap reset; notify-send done",
            "hyprctl dispatch submap reset && true",
            "hyprctl dispatch submap $SUBMAP",
            r#"hyprctl dispatch "submap $SUBMAP""#,
            "hyprctl dispatch submap `whoami`",
            "hyprctl dispatch submap reset > /dev/null",
            "hyprctl -i 1 dispatch submap reset",
            "hyprctl dispatch -- submap reset",
            "hyprctl keyword general:gaps_in 0",
            "hyprctl dispatch",
            "/usr/bin/hyprctl dispatch submap reset",
            "hyprctl dispatch 'submap reset",
            "hyprctl dispatch submap re\\set",
            "swaymsg mode default",
        ] {
            assert_eq!(hyprctl_dispatch_request(command), None, "{command}");
        }
    }

    /// Only Hyprland's `ok` counts; any other answer, or no socket, means
    /// the hook runs through the shell instead.
    #[test]
    fn only_ok_counts_as_dispatched() {
        use std::os::unix::net::UnixListener;
        let dir = std::env::temp_dir().join(format!("voxtype-hypr-ipc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(".socket.sock");
        let _ = std::fs::remove_file(&path);
        let listener = UnixListener::bind(&path).unwrap();
        let server = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for reply in ["ok", "Invalid dispatcher"] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0u8; 256];
                let n = stream.read(&mut buf).unwrap();
                seen.push(String::from_utf8_lossy(&buf[..n]).to_string());
                stream.write_all(reply.as_bytes()).unwrap();
            }
            seen
        });
        assert!(dispatched(&path, r#"dispatch hl.dsp.submap("reset")"#));
        assert!(!dispatched(&path, "dispatch nosuch"));
        assert_eq!(
            server.join().unwrap(),
            [r#"dispatch hl.dsp.submap("reset")"#, "dispatch nosuch"]
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!dispatched(&path, "dispatch submap reset"));
    }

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
