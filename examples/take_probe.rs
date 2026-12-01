//! Drive a take's preedit and delivery against the running compositor, with no
//! daemon or audio: the same `PreeditHandle`, window check and visit the
//! daemon uses (`[output] take_window`). For sandboxed sessions only: it
//! focuses windows and commits text.
//!
//! Reads one command per line from the file named as its first argument (a
//! FIFO) and prints one line per result:
//!   begin ADDRESS          bind for a take that belongs to window ADDRESS
//!   set TEXT               the words so far
//!   deliver TEXT           the end of the take, the way the daemon ends it
//!   deliver_to ADDRESS TEXT  the end of an earlier take that belongs to ADDRESS
//!   cancel | end           a cancelled or finished take
//!   state                  whether the take's field has the input method
//!   quit
use std::io::BufRead;
use std::time::{Duration, Instant};
use voxtype::output::preedit::{CommitOutcome, PreeditHandle, TakeStart};
use voxtype::output::visit::{self, Spot};

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "voxtype=info".into()),
        )
        .init();
    let Some(path) = std::env::args().nth(1) else {
        eprintln!("usage: take_probe FIFO");
        return;
    };
    let Some(preedit) = PreeditHandle::wayland() else {
        println!("PREEDIT_UNSUPPORTED_BUILD");
        return;
    };
    let mut target = String::new();
    loop {
        let Ok(file) = std::fs::File::open(&path) else {
            return;
        };
        for line in std::io::BufReader::new(file).lines() {
            let Ok(line) = line else { break };
            let (cmd, arg) = line.split_once(' ').unwrap_or((line.as_str(), ""));
            match cmd {
                "begin" => {
                    target = arg.to_string();
                    preedit.begin_take(TakeStart {
                        target: Some(target.clone()),
                        take: Some("probe".into()),
                        shows: true,
                        ..TakeStart::default()
                    });
                    println!("BEGIN {target}");
                }
                "set" => preedit.set(arg),
                "state" => {
                    preedit.flush().await;
                    println!(
                        "STATE on_target={} target_seen={}",
                        preedit.text_input_active(),
                        preedit.target_seen()
                    );
                }
                "deliver" | "deliver_to" => {
                    let (to, arg) = if cmd == "deliver_to" {
                        arg.split_once(' ').unwrap_or((arg, ""))
                    } else {
                        (target.as_str(), arg)
                    };
                    let (target, to) = (to.to_string(), to.to_string());
                    let t0 = Instant::now();
                    let spot = tokio::task::spawn_blocking(move || visit::locate(&to))
                        .await
                        .unwrap_or(Spot::Unknown);
                    println!("SPOT {spot:?}");
                    if spot == Spot::Closed {
                        preedit.end();
                        println!("DELIVER copied window_closed");
                        continue;
                    }
                    let mut came_from = None;
                    if let Spot::Away(back) = &spot {
                        let field = preedit.window_seen(&target);
                        let ok = visit::arrive(&target, Some(&preedit), field).await;
                        println!(
                            "ARRIVE ok={ok} field={field} ms={}",
                            t0.elapsed().as_millis()
                        );
                        if ok {
                            came_from = Some(back.clone());
                        }
                    }
                    let outcome = preedit.commit_to(arg, &target).await;
                    let typed = if outcome == CommitOutcome::Committed {
                        "commit"
                    } else {
                        let _ = std::process::Command::new("wtype").arg(arg).status();
                        "typed"
                    };
                    if cmd == "deliver" {
                        preedit.end();
                    }
                    if let Some(back) = &came_from {
                        visit::leave(&target, back).await;
                    }
                    println!(
                        "DELIVER {typed} {outcome:?} back={came_from:?} ms={}",
                        t0.elapsed().as_millis()
                    );
                }
                "cancel" => {
                    preedit.release();
                    println!("CANCEL");
                }
                "end" => {
                    preedit.end();
                    println!("END");
                }
                "quit" => {
                    preedit.release_now().await;
                    return;
                }
                _ => {}
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    }
}
