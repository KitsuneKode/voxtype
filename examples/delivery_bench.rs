//! Time the delivery path the daemon runs after a take's text is final:
//! from the call into the output chain to its return (the paste or type
//! tool has exited), with the owner-style `[output]` settings: modifier
//! guard on, pre/post output hooks through `hyprctl`.
//!
//! Nothing reaches a real desktop. The example makes a scratch PATH with
//! fake `wl-copy`, `wl-paste`, `wtype` and `hyprctl` (each a tiny shell
//! script, so every process start still costs what a real one does), a
//! fake Hyprland socket in a scratch `XDG_RUNTIME_DIR` (so no real
//! compositor is reached), and reads the keyboards only for their modifier
//! state.
//!
//!   cargo run --release --example delivery_bench --features preedit -- [N]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

use voxtype::config::OutputConfig;
use voxtype::output::{create_output_chain, output_with_fallback_report, OutputOptions};

fn fake(bin: &Path, name: &str, body: &str) {
    let path = bin.join(name);
    std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

fn percentile(sorted: &[Duration], p: f64) -> f64 {
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i].as_secs_f64() * 1000.0
}

#[tokio::main(flavor = "multi_thread")]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "voxtype=warn".into()),
        )
        .with_timer(tracing_subscriber::fmt::time::uptime())
        .init();
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(40);
    let scratch = std::env::temp_dir().join(format!("vdb-{}", std::process::id()));
    let bin = scratch.join("bin");
    let run = scratch.join("run");
    std::fs::create_dir_all(&bin).unwrap();
    std::fs::create_dir_all(&run).unwrap();
    std::fs::set_permissions(&run, std::fs::Permissions::from_mode(0o700)).unwrap();
    fake(&bin, "wl-copy", "cat >/dev/null");
    fake(&bin, "wl-paste", "echo 'Nothing is copied' >&2; exit 1");
    fake(
        &bin,
        "wtype",
        "case \" $* \" in *\" - \"*) cat >/dev/null;; esac",
    );
    fake(&bin, "hyprctl", "echo '{}'");
    // A fake Hyprland socket: `ok` to dispatches, an empty window to
    // `activewindow` (what the paste asks to pick its keys).
    let sig = "vdb";
    let hypr = run.join("hypr").join(sig);
    std::fs::create_dir_all(&hypr).unwrap();
    let listener = std::os::unix::net::UnixListener::bind(hypr.join(".socket.sock")).unwrap();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap_or(0);
            let request = String::from_utf8_lossy(&buf[..n]);
            let reply = if request.starts_with("dispatch") {
                "ok"
            } else {
                "{}"
            };
            let _ = stream.write_all(reply.as_bytes());
        }
    });
    // SAFETY: set before any other thread reads the environment.
    unsafe {
        std::env::set_var("HYPRLAND_INSTANCE_SIGNATURE", sig);
        std::env::set_var("PATH", format!("{}:/usr/bin:/bin", bin.display()));
        std::env::set_var("XDG_RUNTIME_DIR", &run);
        std::env::set_var("WAYLAND_DISPLAY", "voxtype-bench-nowhere");
        std::env::set_var("XDG_SESSION_TYPE", "wayland");
        std::env::remove_var("DISPLAY");
    }

    let hooks = r#"
pre_output_command = "hyprctl dispatch 'hl.dsp.submap(\"voxtype_suppress\")'"
post_output_command = "hyprctl dispatch 'hl.dsp.submap(\"reset\")'"
wait_for_modifier_release = true
type_delay_ms = 0
"#;
    let cases = [
        ("paste (long take)", "mode = \"paste\"", 400usize),
        ("type (short take)", "mode = \"type\"", 120usize),
    ];
    println!("delivery_bench: {n} runs per case (first run of each discarded)");
    for (label, mode, chars) in cases {
        let config: OutputConfig = toml::from_str(&format!("{mode}\n{hooks}")).unwrap();
        let chain = create_output_chain(&config);
        let text: String = "word ".repeat(chars / 5);
        let mut times = Vec::with_capacity(n);
        for i in 0..=n {
            let options = OutputOptions {
                history_context: None,
                pre_output_command: config.pre_output_command.as_deref(),
                post_output_command: config.post_output_command.as_deref(),
                wait_for_modifier_release: config.wait_for_modifier_release,
                modifier_release_timeout: Duration::from_millis(2500),
            };
            let start = Instant::now();
            let (_, result) = output_with_fallback_report(&chain, &text, options).await;
            let took = start.elapsed();
            let delivered = result.expect("delivery failed");
            if i == 0 {
                println!("  {label}: via {}", delivered.driver);
                continue;
            }
            times.push(took);
            // Dictations are seconds apart; let the previous one's work end.
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        times.sort();
        println!(
            "  {label}: p50 {:.1} ms  p90 {:.1} ms  p95 {:.1} ms  max {:.1} ms",
            percentile(&times, 0.5),
            percentile(&times, 0.9),
            percentile(&times, 0.95),
            percentile(&times, 1.0),
        );
    }
    let _ = std::fs::remove_dir_all(&scratch);
}
