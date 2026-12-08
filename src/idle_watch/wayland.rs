//! The compositor side of the idle watch: one thread, one connection, one
//! notification object only while a watch is armed and undecided. The
//! thread sleeps in `poll(2)` with no timeout between events.

use super::{Shared, ARM_TIMEOUT};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::time::Instant;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{wl_registry, wl_seat::WlSeat};
use wayland_client::{delegate_noop, Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notification_v1::{
    self, ExtIdleNotificationV1,
};
use wayland_protocols::ext::idle_notify::v1::client::ext_idle_notifier_v1::ExtIdleNotifierV1;

enum Cmd {
    Arm(u64),
    Stop,
}

/// The daemon's end of the thread: commands, and a byte to wake its poll.
pub(super) struct Backend {
    tx: Sender<Cmd>,
    wake: UnixStream,
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("idle_watch::Backend")
    }
}

impl Backend {
    pub(super) fn arm(&self, generation: u64) {
        self.send(Cmd::Arm(generation));
    }

    fn send(&self, cmd: Cmd) {
        if self.tx.send(cmd).is_ok() {
            // A full socket buffer already guarantees a wakeup.
            let _ = (&self.wake).write(&[1]);
        }
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.send(Cmd::Stop);
    }
}

struct App {
    shared: Arc<Shared>,
    notifier: ExtIdleNotifierV1,
    seat: WlSeat,
    qh: QueueHandle<App>,
    notification: Option<ExtIdleNotificationV1>,
}

impl App {
    fn arm(&mut self, generation: u64) {
        self.disarm();
        let timeout = ARM_TIMEOUT.as_millis() as u32;
        self.notification = Some(if self.notifier.version() >= 2 {
            self.notifier
                .get_input_idle_notification(timeout, &self.seat, &self.qh, generation)
        } else {
            self.notifier
                .get_idle_notification(timeout, &self.seat, &self.qh, generation)
        });
    }

    fn disarm(&mut self) {
        if let Some(notification) = self.notification.take() {
            notification.destroy();
        }
    }
}

impl Dispatch<ExtIdleNotificationV1, u64> for App {
    fn event(
        app: &mut Self,
        proxy: &ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        generation: &u64,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let now = Instant::now();
        // Events still queued for the object of an earlier watch.
        if app.notification.as_ref().map(Proxy::id) != Some(proxy.id()) {
            return;
        }
        let decided = {
            let mut watch = app.shared.watch();
            if watch.generation != *generation {
                return;
            }
            match event {
                ext_idle_notification_v1::Event::Idled => {
                    watch.idled(now);
                    false
                }
                ext_idle_notification_v1::Event::Resumed => watch.resumed(now),
                _ => false,
            }
        };
        if decided {
            app.disarm();
        }
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for App {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(App: ignore WlSeat);
delegate_noop!(App: ExtIdleNotifierV1);

/// Start the watch's thread. Connecting happens there, so a compositor
/// that is slow to answer never holds up the daemon.
pub(super) fn spawn(shared: Arc<Shared>) -> Option<Backend> {
    let (wake_rx, wake_tx) = UnixStream::pair().ok()?;
    wake_rx.set_nonblocking(true).ok()?;
    wake_tx.set_nonblocking(true).ok()?;
    let (tx, rx) = std::sync::mpsc::channel();
    let thread_shared = shared.clone();
    std::thread::Builder::new()
        .name("voxtype-idle".to_string())
        .spawn(move || {
            if let Err(e) = run(&thread_shared, rx, wake_rx) {
                tracing::info!("Idle watch: Wayland connection lost ({})", e);
            }
            thread_shared.live.store(false, Ordering::Release);
        })
        .map_err(|e| tracing::warn!("Idle watch: cannot start its thread ({})", e))
        .ok()?;
    Some(Backend { tx, wake: wake_tx })
}

/// Connect and bind the notifier and a seat, or say why not.
fn connect(shared: &Arc<Shared>) -> Option<(EventQueue<App>, App)> {
    let conn = Connection::connect_to_env()
        .map_err(|e| {
            tracing::info!(
                "Idle watch: no Wayland connection ({}); whether the user acted between takes stays unknown",
                e
            )
        })
        .ok()?;
    let (globals, queue) = registry_queue_init::<App>(&conn)
        .map_err(|e| tracing::info!("Idle watch: Wayland registry failed ({})", e))
        .ok()?;
    let qh = queue.handle();
    let notifier: ExtIdleNotifierV1 = globals
        .bind(&qh, 1..=2, ())
        .map_err(|_| {
            tracing::info!(
                "Compositor lacks ext_idle_notifier_v1; whether the user acted between takes stays unknown"
            )
        })
        .ok()?;
    let seat: WlSeat = globals
        .bind(&qh, 1..=1, ())
        .map_err(|_| tracing::info!("Idle watch: compositor has no wl_seat"))
        .ok()?;
    tracing::debug!(
        "Idle watch: ext_idle_notifier_v1 version {}",
        notifier.version()
    );
    shared
        .ignores_inhibitors
        .store(notifier.version() >= 2, Ordering::Release);
    shared.live.store(true, Ordering::Release);
    let app = App {
        shared: shared.clone(),
        notifier,
        seat,
        qh,
        notification: None,
    };
    Some((queue, app))
}

fn run(
    shared: &Arc<Shared>,
    rx: Receiver<Cmd>,
    mut wake_rx: UnixStream,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some((mut queue, mut app)) = connect(shared) else {
        return Ok(());
    };
    loop {
        queue.dispatch_pending(&mut app)?;
        let mut stop = false;
        let mut arm = None;
        loop {
            match rx.try_recv() {
                // Of several arms only the newest matters.
                Ok(Cmd::Arm(generation)) => arm = Some(generation),
                Ok(Cmd::Stop) | Err(TryRecvError::Disconnected) => {
                    stop = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
            }
        }
        if stop {
            app.disarm();
            app.notifier.destroy();
            let _ = queue.flush();
            return Ok(());
        }
        if let Some(generation) = arm {
            app.arm(generation);
        }
        queue.flush()?;
        let Some(guard) = queue.prepare_read() else {
            continue;
        };
        let mut fds = [
            libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: wake_rx.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: `fds` is a valid array of two pollfd for the call's duration.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.into());
        }
        if fds[0].revents != 0 {
            match guard.read() {
                Ok(_) => {}
                Err(wayland_client::backend::WaylandError::Io(e))
                    if e.kind() == std::io::ErrorKind::WouldBlock => {}
                Err(e) => return Err(e.into()),
            }
        } else {
            drop(guard);
        }
        if fds[1].revents != 0 {
            let mut buf = [0u8; 64];
            while matches!(wake_rx.read(&mut buf), Ok(n) if n > 0) {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::IdleWatch;
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    fn wait_for(what: impl Fn() -> bool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if what() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        false
    }

    /// Run by hand in a Wayland session: `cargo test --features preedit
    /// --lib idle_watch -- --ignored`. Passive: it only listens.
    #[test]
    #[ignore = "Needs a Wayland session with ext_idle_notifier_v1"]
    fn a_live_compositor_answers_and_the_watch_stops_when_dropped() {
        let watch = IdleWatch::start();
        assert!(
            wait_for(|| watch.is_live()),
            "the compositor never answered"
        );
        watch.arm();
        // Idle after the arm's timeout, unless the seat is in use right now.
        let idled = wait_for(|| watch.shared.watch().idled_at.is_some());
        eprintln!(
            "notifier v2: {}, idled: {idled}",
            watch.shared.ignores_inhibitors.load(Ordering::Acquire)
        );
        let shared = watch.shared.clone();
        drop(watch);
        assert!(
            wait_for(|| !shared.live.load(Ordering::Acquire)),
            "the thread outlived its watch"
        );
    }
}
