//! The in-process clipboard against a fake compositor: one that speaks
//! `ext-data-control-v1`, runs clipboard managers that read every new
//! selection, and plays the app a paste goes to.

use super::*;
use std::os::unix::net::UnixStream;

use wayland_protocols::ext::data_control::v1::server::{
    ext_data_control_device_v1 as sdev, ext_data_control_manager_v1 as smgr,
    ext_data_control_offer_v1 as soffer, ext_data_control_source_v1 as ssrc,
};
use wayland_server::protocol::wl_seat::WlSeat as SSeat;
use wayland_server::{
    backend::ClientData, Client, DataInit, Display, DisplayHandle, GlobalDispatch, New, Resource,
};

use crate::output::clipboard_restore::{restore_after_read, RestoreOutcome};
use crate::output::paste::{before_key_expecting, landing_of};
use crate::output::Landing;

fn rule(watchers: Option<usize>) -> SettleRule {
    SettleRule {
        watchers,
        floor: Duration::from_millis(200),
        grace: Duration::from_millis(40),
        cap: Duration::from_millis(2000),
    }
}

fn reads_at(key: Instant, starts_ms: &[i64]) -> Reads {
    Reads {
        marks: starts_ms
            .iter()
            .map(|&ms| ReadMark {
                started: if ms < 0 {
                    key - Duration::from_millis(ms.unsigned_abs())
                } else {
                    key + Duration::from_millis(ms as u64)
                },
            })
            .collect(),
        cancelled: false,
        keystroke: Some(key),
    }
}

fn ms(key: Instant, n: u64) -> Instant {
    key + Duration::from_millis(n)
}

#[test]
fn the_managers_reads_before_the_key_never_settle_a_paste() {
    let key = Instant::now();
    let reads = reads_at(key, &[-20, -19, -18]);
    assert_eq!(
        decide(&reads, ms(key, 500), &rule(Some(3))),
        Step::WaitUntil(ms(key, 2000))
    );
    assert_eq!(
        decide(&reads, ms(key, 2000), &rule(Some(3))),
        Step::Done(Settled::NoRead)
    );
}

#[test]
fn the_apps_read_settles_a_paste_after_the_grace() {
    let key = Instant::now();
    let reads = reads_at(key, &[-20, -19, -18, 30]);
    assert_eq!(
        decide(&reads, ms(key, 31), &rule(Some(3))),
        Step::WaitUntil(ms(key, 70))
    );
    assert_eq!(
        decide(&reads, ms(key, 70), &rule(Some(3))),
        Step::Done(Settled::Read)
    );
}

#[test]
fn a_manager_reading_late_is_not_taken_for_the_app() {
    let key = Instant::now();
    // Two of three managers read before the key, the third after it.
    let late = reads_at(key, &[-20, -19, 5]);
    assert_eq!(
        decide(&late, ms(key, 300), &rule(Some(3))),
        Step::WaitUntil(ms(key, 2000))
    );
    let then_app = reads_at(key, &[-20, -19, 5, 80]);
    assert_eq!(
        decide(&then_app, ms(key, 120), &rule(Some(3))),
        Step::Done(Settled::Read)
    );
}

#[test]
fn before_the_managers_are_counted_the_configured_delay_still_holds() {
    let key = Instant::now();
    let reads = reads_at(key, &[-5, 10]);
    assert_eq!(
        decide(&reads, ms(key, 60), &rule(None)),
        Step::WaitUntil(ms(key, 200))
    );
    assert_eq!(
        decide(&reads, ms(key, 200), &rule(None)),
        Step::Done(Settled::Read)
    );
}

#[test]
fn a_newer_copy_always_wins() {
    let key = Instant::now();
    let mut reads = reads_at(key, &[-5, 10]);
    reads.cancelled = true;
    assert_eq!(
        decide(&reads, ms(key, 60), &rule(Some(1))),
        Step::Done(Settled::NewerCopy)
    );
}

// ---- fake compositor ----

/// What the fake compositor's selection is.
enum Held {
    /// A client's data-control source.
    Source(ssrc::ExtDataControlSourceV1),
    /// An app's copy, served by the compositor itself: each type with its
    /// data ([`HANG`] for a type the app never answers).
    App(Vec<(String, Vec<u8>)>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ev {
    /// A selection was set, offered under these types.
    Set(Vec<String>),
    /// The app the paste went to read the selection.
    AppRead,
}

struct Server {
    dh: DisplayHandle,
    devices: Vec<sdev::ExtDataControlDeviceV1>,
    held: Option<Held>,
    /// Clipboard managers: each reads every new selection once.
    watchers: usize,
    log: Arc<Mutex<Vec<(Instant, Ev)>>>,
}

type SourceTypes = Mutex<Vec<String>>;

impl Server {
    fn mimes(&self) -> Vec<String> {
        match &self.held {
            None => Vec::new(),
            Some(Held::App(reps)) => reps.iter().map(|(m, _)| m.clone()).collect(),
            Some(Held::Source(src)) => src
                .data::<SourceTypes>()
                .map(|m| m.lock().unwrap().clone())
                .unwrap_or_default(),
        }
    }

    fn offer_to(&self, dev: &sdev::ExtDataControlDeviceV1) {
        if self.held.is_none() {
            dev.selection(None);
            return;
        }
        let Some(client) = dev.client() else { return };
        let offer = client
            .create_resource::<soffer::ExtDataControlOfferV1, (), Server>(&self.dh, 1, ())
            .unwrap();
        dev.data_offer(&offer);
        for mime in self.mimes() {
            offer.offer(mime);
        }
        dev.selection(Some(&offer));
    }

    fn set(&mut self, held: Option<Held>) {
        if let Some(Held::Source(old)) = &self.held {
            let same = matches!(&held, Some(Held::Source(new)) if new == old);
            if !same {
                old.cancelled();
            }
        }
        self.held = held;
        self.log
            .lock()
            .unwrap()
            .push((Instant::now(), Ev::Set(self.mimes())));
        for dev in self.devices.clone() {
            self.offer_to(&dev);
        }
        for _ in 0..self.watchers {
            if let Some(read) = self.read_into_pipe("text/plain;charset=utf-8") {
                std::thread::spawn(move || read_bounded(read, READ_TIMEOUT, usize::MAX));
            }
        }
    }

    /// Ask the selection for `mime`; the returned pipe gives the data.
    fn read_into_pipe(&self, mime: &str) -> Option<OwnedFd> {
        let (read, write) = pipe().unwrap();
        self.serve(mime, write)?;
        Some(read)
    }

    fn serve(&self, mime: &str, fd: OwnedFd) -> Option<()> {
        match self.held.as_ref()? {
            Held::Source(src) => src.send(mime.to_string(), fd.as_fd()),
            Held::App(reps) => {
                let data = reps
                    .iter()
                    .find(|(m, _)| m == mime)
                    .or_else(|| reps.first())
                    .map(|(_, d)| d.clone())
                    .unwrap_or_default();
                if data == HANG {
                    // Never written, never closed: a frozen owner.
                    std::mem::forget(fd);
                } else {
                    std::thread::spawn(move || write_bounded(fd, &data, READ_TIMEOUT));
                }
            }
        }
        Some(())
    }
}

struct TestClient;
impl ClientData for TestClient {}

impl GlobalDispatch<SSeat, ()> for Server {
    fn bind(
        _: &mut Self,
        _: &DisplayHandle,
        _: &Client,
        resource: New<SSeat>,
        _: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl wayland_server::Dispatch<SSeat, ()> for Server {
    fn request(
        _: &mut Self,
        _: &Client,
        _: &SSeat,
        _: wayland_server::protocol::wl_seat::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
    }
}

impl GlobalDispatch<smgr::ExtDataControlManagerV1, ()> for Server {
    fn bind(
        _: &mut Self,
        _: &DisplayHandle,
        _: &Client,
        resource: New<smgr::ExtDataControlManagerV1>,
        _: &(),
        data_init: &mut DataInit<'_, Self>,
    ) {
        data_init.init(resource, ());
    }
}

impl wayland_server::Dispatch<smgr::ExtDataControlManagerV1, ()> for Server {
    fn request(
        state: &mut Self,
        _: &Client,
        _: &smgr::ExtDataControlManagerV1,
        request: smgr::Request,
        _: &(),
        _: &DisplayHandle,
        data_init: &mut DataInit<'_, Self>,
    ) {
        match request {
            smgr::Request::CreateDataSource { id } => {
                data_init.init(id, SourceTypes::default());
            }
            smgr::Request::GetDataDevice { id, .. } => {
                let dev = data_init.init(id, ());
                state.offer_to(&dev);
                state.devices.push(dev);
            }
            _ => {}
        }
    }
}

impl wayland_server::Dispatch<ssrc::ExtDataControlSourceV1, SourceTypes> for Server {
    fn request(
        _: &mut Self,
        _: &Client,
        _: &ssrc::ExtDataControlSourceV1,
        request: ssrc::Request,
        types: &SourceTypes,
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
        if let ssrc::Request::Offer { mime_type } = request {
            types.lock().unwrap().push(mime_type);
        }
    }
}

impl wayland_server::Dispatch<sdev::ExtDataControlDeviceV1, ()> for Server {
    fn request(
        state: &mut Self,
        _: &Client,
        dev: &sdev::ExtDataControlDeviceV1,
        request: sdev::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
        match request {
            sdev::Request::SetSelection { source } => state.set(source.map(Held::Source)),
            sdev::Request::Destroy => state.devices.retain(|d| d != dev),
            _ => {}
        }
    }
}

impl wayland_server::Dispatch<soffer::ExtDataControlOfferV1, ()> for Server {
    fn request(
        state: &mut Self,
        _: &Client,
        _: &soffer::ExtDataControlOfferV1,
        request: soffer::Request,
        _: &(),
        _: &DisplayHandle,
        _: &mut DataInit<'_, Self>,
    ) {
        if let soffer::Request::Receive { mime_type, fd } = request {
            state.serve(&mime_type, fd);
        }
    }
}

/// Data of a type the fake app never answers.
const HANG: &[u8] = b"<never answers>";

enum Do {
    /// An app copies: each type with its data.
    AppCopy(Vec<(String, Vec<u8>)>),
    /// The app the paste went to reads the selection as this type.
    AppPaste(String, std::sync::mpsc::Sender<Vec<u8>>),
}

/// Start the fake compositor with `watchers` clipboard managers, and our
/// clipboard connected to it.
fn start(watchers: usize) -> (&'static Clipboard, FakeRef) {
    let (server_end, client_end) = UnixStream::pair().unwrap();
    let log = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = std::sync::mpsc::channel::<Do>();
    let thread_log = log.clone();
    std::thread::spawn(move || {
        let mut display: Display<Server> = Display::new().unwrap();
        let mut dh = display.handle();
        dh.create_global::<Server, SSeat, ()>(1, ());
        dh.create_global::<Server, smgr::ExtDataControlManagerV1, ()>(1, ());
        dh.insert_client(server_end, Arc::new(TestClient)).unwrap();
        let mut state = Server {
            dh: dh.clone(),
            devices: Vec::new(),
            held: None,
            watchers,
            log: thread_log,
        };
        loop {
            if display.dispatch_clients(&mut state).is_err() {
                return;
            }
            loop {
                match rx.try_recv() {
                    Ok(Do::AppCopy(reps)) => state.set(Some(Held::App(reps))),
                    Ok(Do::AppPaste(mime, reply)) => {
                        state
                            .log
                            .lock()
                            .unwrap()
                            .push((Instant::now(), Ev::AppRead));
                        let read = state.read_into_pipe(&mime);
                        std::thread::spawn(move || {
                            let data = read
                                .map(|fd| read_bounded(fd, READ_TIMEOUT, usize::MAX).unwrap())
                                .unwrap_or_default();
                            let _ = reply.send(data);
                        });
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                }
            }
            let _ = display.flush_clients();
            let fd = display.backend().poll_fd().as_raw_fd();
            let _ = wait_fd(fd, libc::POLLIN, Duration::from_millis(2));
        }
    });
    let conn = Connection::from_socket(client_end).unwrap();
    let clipboard = spawn(conn).unwrap();
    (Box::leak(Box::new(clipboard)), FakeRef { tx, log })
}

async fn settle_quietly() {
    tokio::time::sleep(Duration::from_millis(30)).await;
}

#[tokio::test]
async fn a_snapshot_reads_what_an_app_copied() {
    let (clipboard, fake) = start(0);
    assert_eq!(clipboard.snapshot(usize::MAX).await, Snapshot::Empty);
    fake.app_copy("the user's text");
    settle_quietly().await;
    match clipboard.snapshot(usize::MAX).await {
        Snapshot::Saved(c) => {
            assert_eq!(c.data, b"the user's text");
            assert_eq!(c.mime_type, "text/plain;charset=utf-8");
        }
        other => panic!("expected the app's copy, got {other:?}"),
    }
}

/// The restore waits for the app's read, not a timer: with three clipboard
/// managers and an app that reads 150 ms after the key (slower than the
/// 100 ms the timer allowed), the app still pastes the dictation and the
/// user's clipboard comes back right after.
#[tokio::test]
async fn the_clipboard_comes_back_only_after_the_app_has_read_the_paste() {
    let (clipboard, fake) = start(3);
    fake.app_copy("the user's text");
    settle_quietly().await;
    let Snapshot::Saved(original) = clipboard.snapshot(usize::MAX).await else {
        panic!("no snapshot");
    };

    // Teach the managers' count: a restore of text with no paste after it.
    let first = clipboard
        .copy(original.data.clone(), &original.mime_type)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(first.read_count(), 3, "three managers read a new selection");

    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    source.mark_keystroke();
    let restore = tokio::spawn(restore_after_read(
        clipboard,
        original.clone(),
        source.clone(),
        SettleRule {
            floor: Duration::from_millis(100),
            ..rule(Some(3))
        },
    ));
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(!restore.is_finished(), "restored before the app read");
    assert_eq!(fake.app_paste().await, "dictation");
    assert_eq!(restore.await.unwrap(), RestoreOutcome::Restored);
    assert_eq!(fake.app_paste().await, "the user's text");

    let events = fake.events();
    let read_at = events
        .iter()
        .find(|(_, e)| *e == Ev::AppRead)
        .map(|(t, _)| *t)
        .unwrap();
    let restored_at = events
        .iter()
        .rev()
        .filter(|(_, e)| matches!(e, Ev::Set(_)))
        .map(|(t, _)| *t)
        .next()
        .unwrap();
    let after = restored_at.duration_since(read_at);
    assert!(
        after >= Duration::from_millis(35) && after < Duration::from_millis(400),
        "restored {after:?} after the read"
    );
}

/// A copy the user makes after the paste is never overwritten.
#[tokio::test]
async fn a_copy_made_after_the_paste_is_kept() {
    let (clipboard, fake) = start(1);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    source.mark_keystroke();
    let original = ClipboardContent::new(b"older".to_vec(), "text/plain;charset=utf-8");
    let restore = tokio::spawn(restore_after_read(
        clipboard,
        original,
        source,
        rule(Some(1)),
    ));
    tokio::time::sleep(Duration::from_millis(20)).await;
    fake.app_copy("newer");
    assert_eq!(restore.await.unwrap(), RestoreOutcome::KeptNewerCopy);
    assert_eq!(fake.app_paste().await, "newer");
}

/// A key that pasted nothing still gets the clipboard back, at the cap.
#[tokio::test]
async fn without_a_read_the_clipboard_comes_back_at_the_cap() {
    let (clipboard, fake) = start(0);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    source.mark_keystroke();
    let original = ClipboardContent::new(b"older".to_vec(), "text/plain;charset=utf-8");
    let started = Instant::now();
    let outcome = restore_after_read(
        clipboard,
        original,
        source,
        SettleRule {
            cap: Duration::from_millis(300),
            ..rule(Some(0))
        },
    )
    .await;
    assert_eq!(outcome, RestoreOutcome::Restored);
    assert!(started.elapsed() >= Duration::from_millis(290));
    assert_eq!(fake.app_paste().await, "older");
}

/// Paste the dictation over `original` and let the restore run with no
/// app reading (it restores at the 300 ms cap).
async fn paste_and_restore(clipboard: &'static Clipboard, original: ClipboardContent) {
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    source.mark_keystroke();
    let outcome = restore_after_read(
        clipboard,
        original,
        source,
        SettleRule {
            cap: Duration::from_millis(300),
            ..rule(Some(0))
        },
    )
    .await;
    assert_eq!(outcome, RestoreOutcome::Restored);
}

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n fake picture";

/// A rich copy (markup, plain text, a picture) comes back with every
/// representation, each serving its own data, and text under every alias.
#[tokio::test]
async fn a_rich_copy_comes_back_with_every_representation() {
    let (clipboard, fake) = start(0);
    fake.app_copy_as(&[
        ("text/html", b"<b>hi</b>"),
        ("text/plain;charset=utf-8", b"hi"),
        ("UTF8_STRING", b"hi"),
        ("image/png", PNG),
        ("image/bmp", b"BM not worth keeping"),
    ]);
    settle_quietly().await;
    let Snapshot::Saved(original) = clipboard.snapshot(usize::MAX).await else {
        panic!("no snapshot");
    };
    assert_eq!(original.mime_type, "image/png");
    assert_eq!(original.data, PNG);
    let extra: Vec<&str> = original
        .extra
        .iter()
        .map(|r| r.mime_type.as_str())
        .collect();
    assert_eq!(extra, vec!["text/html", "text/plain;charset=utf-8"]);

    paste_and_restore(clipboard, original).await;
    assert_eq!(fake.app_paste_as("image/png").await, PNG);
    assert_eq!(fake.app_paste_as("text/html").await, b"<b>hi</b>");
    assert_eq!(fake.app_paste().await, "hi");
    assert_eq!(fake.app_paste_as("UTF8_STRING").await, b"hi");
    let offered = fake
        .events()
        .into_iter()
        .rev()
        .find_map(|(_, e)| match e {
            Ev::Set(types) => Some(types),
            Ev::AppRead => None,
        })
        .unwrap();
    assert_eq!(offered[0], "image/png");
    assert!(offered.contains(&"text/html".to_string()));
    assert!(!offered.contains(&"image/bmp".to_string()));
    for alias in TEXT_TYPES {
        assert!(offered.contains(&alias.to_string()), "{alias} not offered");
    }
}

/// An owner that never answers for one extra type costs the snapshot at
/// most the extra read's bound, and the rest is still saved.
#[tokio::test]
async fn a_type_the_owner_never_answers_does_not_hold_the_dictation() {
    let (clipboard, fake) = start(0);
    fake.app_copy_as(&[
        ("text/plain;charset=utf-8", b"kept"),
        ("text/html", HANG),
        ("text/uri-list", b"file:///tmp/a"),
    ]);
    settle_quietly().await;
    let started = Instant::now();
    let Snapshot::Saved(original) = clipboard.snapshot(usize::MAX).await else {
        panic!("no snapshot");
    };
    let took = started.elapsed();
    assert!(
        took < EXTRA_READ_TIMEOUT + Duration::from_millis(400),
        "snapshot took {took:?}"
    );
    assert_eq!(original.mime_type, "text/uri-list");
    let extra: Vec<&str> = original
        .extra
        .iter()
        .map(|r| r.mime_type.as_str())
        .collect();
    assert_eq!(extra, vec!["text/plain;charset=utf-8"]);
}

/// A password manager's copy is restored with its hint, so clipboard
/// history skips it again.
#[tokio::test]
async fn a_secret_comes_back_marked_secret() {
    let (clipboard, fake) = start(0);
    fake.app_copy_as(&[
        ("text/plain;charset=utf-8", b"hunter2"),
        ("x-kde-passwordManagerHint", b"secret"),
    ]);
    settle_quietly().await;
    let Snapshot::Saved(original) = clipboard.snapshot(usize::MAX).await else {
        panic!("no snapshot");
    };
    assert!(crate::output::clipboard_restore::capture::is_secret(
        &original
    ));
    assert_eq!(original.data, b"hunter2");
    paste_and_restore(clipboard, original).await;
    assert_eq!(fake.app_paste().await, "hunter2");
    assert_eq!(
        fake.app_paste_as("x-kde-passwordManagerHint").await,
        b"secret"
    );
}

#[test]
fn offers_put_the_kept_type_first_and_alias_text() {
    let mut content = ClipboardContent::new(b"<p>".to_vec(), "text/html");
    content
        .extra
        .push(crate::output::clipboard_restore::Representation {
            mime_type: "UTF8_STRING".into(),
            data: b"p".to_vec(),
        });
    let got: Vec<(String, Vec<u8>)> = offers(&content)
        .into_iter()
        .map(|(m, d)| (m, d.to_vec()))
        .collect();
    assert_eq!(got[0], ("text/html".to_string(), b"<p>".to_vec()));
    assert_eq!(got[1], ("UTF8_STRING".to_string(), b"p".to_vec()));
    assert_eq!(got.len(), 1 + TEXT_TYPES.len());
    assert!(got[2..].iter().all(|(_, d)| d == b"p"));
    // A picture alone offers only itself.
    let png = offers(&ClipboardContent::new(PNG.to_vec(), "image/png"));
    assert_eq!(png.len(), 1);
}

struct FakeRef {
    tx: std::sync::mpsc::Sender<Do>,
    log: Arc<Mutex<Vec<(Instant, Ev)>>>,
}

impl FakeRef {
    /// An app copies `data` as text, under every text alias.
    fn app_copy(&self, data: &str) {
        self.app_copy_as(
            &TEXT_TYPES
                .iter()
                .map(|t| (*t, data.as_bytes()))
                .collect::<Vec<_>>(),
        );
    }

    fn app_copy_as(&self, reps: &[(&str, &[u8])]) {
        self.tx
            .send(Do::AppCopy(
                reps.iter()
                    .map(|(m, d)| (m.to_string(), d.to_vec()))
                    .collect(),
            ))
            .unwrap();
    }

    async fn app_paste(&self) -> String {
        String::from_utf8(self.app_paste_as("text/plain;charset=utf-8").await).unwrap()
    }

    async fn app_paste_as(&self, mime: &str) -> Vec<u8> {
        let (reply, got) = std::sync::mpsc::channel();
        self.tx.send(Do::AppPaste(mime.to_string(), reply)).unwrap();
        tokio::task::spawn_blocking(move || got.recv().unwrap())
            .await
            .unwrap()
    }

    fn events(&self) -> Vec<(Instant, Ev)> {
        self.log.lock().unwrap().clone()
    }
}

fn waiting(created: Instant, starts_ms: &[u64]) -> Reads {
    Reads {
        marks: starts_ms
            .iter()
            .map(|&n| ReadMark {
                started: created + Duration::from_millis(n),
            })
            .collect(),
        cancelled: false,
        keystroke: None,
    }
}

#[test]
fn the_paste_key_waits_for_the_managers_it_knows_and_no_longer() {
    let t0 = Instant::now();
    let (quiet, cap) = (Duration::from_millis(12), Duration::from_millis(40));
    let step = |reads: &Reads, now: u64, expected| {
        managers_step(reads, t0, ms(t0, now), expected, quiet, cap)
    };
    assert_eq!(step(&waiting(t0, &[2, 3]), 4, Some(2)), None);
    assert_eq!(step(&waiting(t0, &[2]), 4, Some(2)), Some(ms(t0, 40)));
    assert_eq!(step(&waiting(t0, &[]), 0, Some(0)), None);
    assert_eq!(
        step(&waiting(t0, &[2]), 41, Some(2)),
        None,
        "a manager gone is not waited for"
    );
    // None known: until a quiet spell after the last read.
    assert_eq!(step(&waiting(t0, &[5]), 8, None), Some(ms(t0, 17)));
    assert_eq!(step(&waiting(t0, &[5]), 18, None), None);
    assert_eq!(step(&waiting(t0, &[]), 3, None), Some(ms(t0, 12)));
    assert_eq!(step(&waiting(t0, &[30, 35]), 38, None), Some(ms(t0, 40)));
}

fn held(clipboard: &'static Clipboard, source: &Arc<Source>) -> Option<crate::output::paste::Held> {
    Some((clipboard, source.clone()))
}

/// The receipt said "delivered" for pastes that never went in: the key
/// was sent, nothing more was known. A paste the app reads has landed, and
/// the managers' reads of the new selection are not taken for the app's.
#[tokio::test]
async fn a_paste_has_landed_only_when_the_app_reads_it() {
    let (clipboard, fake) = start(2);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    let held = held(clipboard, &source);
    before_key_expecting(&held, None).await;
    assert_eq!(
        source.reads_before_key(),
        2,
        "the managers read before the key"
    );
    let app = async {
        tokio::time::sleep(Duration::from_millis(60)).await;
        fake.app_paste().await
    };
    let ((landing, read_ms), pasted) = tokio::join!(landing_of(&held), app);
    assert_eq!(landing, Landing::Read);
    assert_eq!(pasted, "dictation");
    assert!(
        read_ms.is_some_and(|ms| (50..1000).contains(&ms)),
        "{read_ms:?}"
    );
}

/// The key reached no field (another surface had the keyboard, the field
/// had lost focus, the chord was dropped): nothing reads the paste, the
/// managers' reads notwithstanding, and the text is still on the clipboard.
#[tokio::test]
async fn a_paste_nothing_reads_is_not_read_and_stays_on_the_clipboard() {
    let (clipboard, fake) = start(3);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    let held = held(clipboard, &source);
    before_key_expecting(&held, None).await;
    let started = Instant::now();
    let (landing, read_ms) = landing_of(&held).await;
    assert_eq!(landing, Landing::NotRead);
    assert_eq!(read_ms, None);
    assert!(started.elapsed() >= LANDING_CAP - Duration::from_millis(10));
    assert_eq!(fake.app_paste().await, "dictation", "the take is lost");
}

/// Shuush copying the take (or anyone copying) right after the app's read
/// does not turn a landed paste into an unknown one.
#[tokio::test]
async fn a_paste_read_then_copied_over_has_landed() {
    let (clipboard, fake) = start(1);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    let held = held(clipboard, &source);
    before_key_expecting(&held, None).await;
    assert_eq!(fake.app_paste().await, "dictation");
    fake.app_copy("dictation");
    settle_quietly().await;
    assert!(source.cancelled());
    assert_eq!(landing_of(&held).await.0, Landing::Read);
}

/// A copy before any read: what the app got is not known.
#[tokio::test]
async fn a_paste_copied_over_before_a_read_is_replaced() {
    let (clipboard, fake) = start(0);
    let source = clipboard
        .copy(b"dictation".to_vec(), "text/plain;charset=utf-8")
        .await
        .unwrap();
    let held = held(clipboard, &source);
    before_key_expecting(&held, None).await;
    fake.app_copy("newer");
    let started = Instant::now();
    assert_eq!(landing_of(&held).await.0, Landing::Replaced);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "waited out the cap"
    );
}
