//! The clipboard held in-process, through Wayland data control
//! (`ext-data-control-v1`), for every paste: the read after the paste key
//! says the text went in (`Landing`), and `restore_clipboard = true` waits
//! for it before putting the old clipboard back.
//!
//! `wl-copy` cannot say when the focused app has read a paste: clipboard
//! managers (cliphist, wl-clip-persist) read every new selection the moment
//! it is set, so even `--paste-once` ends on their read, not the app's. A
//! restore on a timer either waits longer than it needs to or puts the old
//! clipboard back before a slow app has read the dictation, and the app then
//! pastes the old clipboard.
//!
//! Serving the selection ourselves shows every read as it starts. Reads
//! that start before the paste key are the managers'. The app's read starts
//! after the key; the clipboard managers' reads of a fresh selection are
//! counted on each restore, so a late manager is not taken for the app. A
//! newer copy by anyone else cancels our source: the compositor says so,
//! and the restore is dropped instead of overwriting it.
//!
//! One thread holds the connection. It answers reads of our sources from
//! their own threads (so a reader that never drains its pipe holds no one
//! else up), tracks the current selection for snapshots, and serves
//! commands from the async side.

use std::collections::VecDeque;
use std::io::{Read as _, Write as _};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tokio::sync::{oneshot, watch};
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{wl_registry, wl_seat::WlSeat};
use wayland_client::{
    delegate_noop, event_created_child, Connection, Dispatch, EventQueue, Proxy, QueueHandle,
};
use wayland_protocols::ext::data_control::v1::client::{
    ext_data_control_device_v1::{self, ExtDataControlDeviceV1},
    ext_data_control_manager_v1::ExtDataControlManagerV1,
    ext_data_control_offer_v1::{self, ExtDataControlOfferV1},
    ext_data_control_source_v1::{self, ExtDataControlSourceV1},
};

use super::clipboard_restore::capture::{
    capture_plan, with_extras, EXTRA_READ_TIMEOUT, MAX_EXTRA_BYTES,
};
use super::clipboard_restore::{ClipboardContent, Snapshot, READ_TIMEOUT, TEXT_TYPES};

/// Whether `mime` is one of the text types a text copy is offered under.
pub(crate) fn is_text_type(mime: &str) -> bool {
    TEXT_TYPES.iter().any(|t| t.eq_ignore_ascii_case(mime))
}

/// What a read of our selection looked like.
#[derive(Debug, Clone, Copy)]
struct ReadMark {
    started: Instant,
}

#[derive(Debug, Default)]
struct Reads {
    marks: Vec<ReadMark>,
    cancelled: bool,
    keystroke: Option<Instant>,
}

/// What a selection offers: each MIME type with its data, the first the
/// one a reader of an unknown type gets.
type Offers = Vec<(String, Arc<[u8]>)>;

/// The types and data that serve `content`: its main representation first,
/// then the others it kept, then every text alias missing, served the first
/// text representation (as `wl-copy` offers a text copy).
pub(crate) fn offers(content: &ClipboardContent) -> Offers {
    let mut out: Offers = Vec::with_capacity(content.extra.len() + TEXT_TYPES.len() + 1);
    let all = std::iter::once((content.mime_type.as_str(), content.data.as_slice())).chain(
        content
            .extra
            .iter()
            .map(|r| (r.mime_type.as_str(), r.data.as_slice())),
    );
    for (mime, data) in all {
        if !out.iter().any(|(m, _)| m.eq_ignore_ascii_case(mime)) {
            out.push((mime.to_string(), Arc::from(data)));
        }
    }
    let text = out
        .iter()
        .find(|(m, _)| is_text_type(m))
        .map(|(_, d)| d.clone());
    if let Some(text) = text {
        for alias in TEXT_TYPES {
            if !out.iter().any(|(m, _)| m.eq_ignore_ascii_case(alias)) {
                out.push((alias.to_string(), text.clone()));
            }
        }
    }
    out
}

/// A selection we serve. Kept alive by the connection thread until another
/// copy replaces it.
pub(crate) struct Source {
    offers: Offers,
    reads: Mutex<Reads>,
    changed: watch::Sender<u64>,
    created: Instant,
}

impl Source {
    fn new(offers: Offers) -> Arc<Self> {
        Arc::new(Self {
            offers,
            reads: Mutex::new(Reads::default()),
            changed: watch::Sender::new(0),
            created: Instant::now(),
        })
    }

    /// Reads that started before the paste key (all of them before it).
    pub(crate) fn reads_before_key(&self) -> usize {
        let reads = self.reads();
        match reads.keystroke {
            Some(key) => reads.marks.iter().filter(|m| m.started < key).count(),
            None => reads.marks.len(),
        }
    }

    /// How long after the paste key the app's read started, once it has.
    pub(crate) fn read_after_key(&self) -> Option<Duration> {
        let reads = self.reads();
        let key = reads.keystroke?;
        reads
            .marks
            .iter()
            .filter(|m| m.started >= key)
            .map(|m| m.started.duration_since(key))
            .min()
    }

    /// Before the paste key: give the clipboard managers' reads of this new
    /// selection time to start, so a read after the key is the app's alone.
    /// `expected` managers seen on earlier pastes end the wait as soon as
    /// they have read; with none known, it ends after `quiet` without a new
    /// read. Never longer than `cap` after the copy.
    pub(crate) async fn await_managers(
        &self,
        expected: Option<usize>,
        quiet: Duration,
        cap: Duration,
    ) {
        let mut changed = self.changed.subscribe();
        loop {
            let step = {
                let reads = self.reads();
                managers_step(&reads, self.created, Instant::now(), expected, quiet, cap)
            };
            match step {
                None => return,
                Some(at) => {
                    let _ = tokio::time::timeout_at(at.into(), changed.changed()).await;
                }
            }
        }
    }

    fn bump(&self) {
        self.changed.send_modify(|n| *n = n.wrapping_add(1));
    }

    fn reads(&self) -> std::sync::MutexGuard<'_, Reads> {
        self.reads.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The paste key is about to be pressed: reads from here on may be the
    /// app's.
    pub(crate) fn mark_keystroke(&self) {
        self.reads().keystroke = Some(Instant::now());
    }

    /// Reads started so far.
    pub(crate) fn read_count(&self) -> usize {
        self.reads().marks.len()
    }

    pub(crate) fn cancelled(&self) -> bool {
        self.reads().cancelled
    }

    fn cancel(&self) {
        self.reads().cancelled = true;
        self.bump();
    }

    /// The data offered as `mime`; the first offer's for a type not offered.
    fn data_for(&self, mime: &str) -> Arc<[u8]> {
        self.offers
            .iter()
            .find(|(m, _)| m.eq_ignore_ascii_case(mime))
            .or_else(|| self.offers.first())
            .map(|(_, d)| d.clone())
            .unwrap_or_else(|| Arc::from(&[][..]))
    }

    /// Serve one read on its own thread.
    fn serve(self: &Arc<Self>, mime: &str, fd: OwnedFd) {
        self.reads().marks.push(ReadMark {
            started: Instant::now(),
        });
        self.bump();
        let data = self.data_for(mime);
        let spawned = std::thread::Builder::new()
            .name("voxtype-clip-send".into())
            .spawn(move || {
                if let Err(e) = write_bounded(fd, &data, READ_TIMEOUT) {
                    tracing::debug!("clipboard: a reader stopped reading ({})", e);
                }
            });
        if let Err(e) = spawned {
            tracing::warn!("clipboard: could not answer a read ({})", e);
        }
    }

    /// Wait until the app the paste went to has read it, or a newer copy
    /// replaced it, or `cap` after the keystroke.
    pub(crate) async fn settle(&self, rule: SettleRule) -> Settled {
        let mut changed = self.changed.subscribe();
        loop {
            let step = {
                let reads = self.reads();
                decide(&reads, Instant::now(), &rule)
            };
            match step {
                Step::Done(settled) => return settled,
                Step::WaitUntil(at) => {
                    let _ = tokio::time::timeout_at(at.into(), changed.changed()).await;
                }
            }
        }
    }
}

/// Write all of `data` to `fd`, giving up when the reader takes longer than
/// `timeout` for any one chunk (a frozen app must not hold a thread forever).
fn write_bounded(fd: OwnedFd, data: &[u8], timeout: Duration) -> std::io::Result<()> {
    // SAFETY: fcntl on a descriptor we own.
    unsafe {
        let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
        if flags >= 0 {
            libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
        }
    }
    let mut file = std::fs::File::from(fd);
    let mut rest = data;
    while !rest.is_empty() {
        match file.write(rest) {
            Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
            Ok(n) => rest = &rest[n..],
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                wait_fd(file.as_raw_fd(), libc::POLLOUT, timeout)?
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn wait_fd(fd: i32, events: libc::c_short, timeout: Duration) -> std::io::Result<()> {
    let mut pfd = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    loop {
        // SAFETY: one valid pollfd for the call's duration.
        let n = unsafe { libc::poll(&mut pfd, 1, ms) };
        if n > 0 {
            return Ok(());
        }
        if n == 0 {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// Read all of `fd` with `timeout` overall.
fn read_bounded(fd: OwnedFd, timeout: Duration, limit: usize) -> std::io::Result<Vec<u8>> {
    let deadline = Instant::now() + timeout;
    let mut file = std::fs::File::from(fd);
    let mut out = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        wait_fd(file.as_raw_fd(), libc::POLLIN, left)?;
        match file.read(&mut buf) {
            Ok(0) => return Ok(out),
            Ok(n) => {
                out.extend_from_slice(&buf[..n]);
                if out.len() > limit {
                    return Err(std::io::Error::other("clipboard content too large"));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(e) => return Err(e),
        }
    }
}

fn pipe() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0; 2];
    // SAFETY: pipe2 fills two descriptors that we then own.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both were just opened and are owned by no one else.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

/// How a paste's clipboard is settled before the restore.
#[derive(Debug, Clone)]
pub(crate) struct SettleRule {
    /// Clipboard managers that read every new selection, learned on the
    /// last restore; `None` before the first.
    pub watchers: Option<usize>,
    /// Before the watchers are known, nothing is restored earlier than this
    /// after the keystroke (the configured delay, as before).
    pub floor: Duration,
    /// A read that starts within this of the last one belongs to the same
    /// paste (an app may read two types).
    pub grace: Duration,
    /// When no read comes (the key went to something that does not paste),
    /// restore anyway this long after the keystroke.
    pub cap: Duration,
}

/// The wait after the app's read before the restore.
pub(crate) const READ_GRACE: Duration = Duration::from_millis(40);
/// The longest a restore waits for the app to read.
pub(crate) const READ_CAP: Duration = Duration::from_millis(2000);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Settled {
    /// The app read the paste.
    Read,
    /// Someone copied something newer; leave it.
    NewerCopy,
    /// No read came within the cap.
    NoRead,
}

#[derive(Debug, PartialEq, Eq)]
enum Step {
    Done(Settled),
    WaitUntil(Instant),
}

fn decide(reads: &Reads, now: Instant, rule: &SettleRule) -> Step {
    if reads.cancelled {
        return Step::Done(Settled::NewerCopy);
    }
    let Some(key) = reads.keystroke else {
        // Not pasted yet; nothing to decide.
        return Step::WaitUntil(now + rule.cap);
    };
    let cap_at = key + rule.cap;
    let before_key = reads.marks.iter().filter(|m| m.started < key).count();
    let after_key = reads.marks.len() - before_key;
    // Managers read every selection once; with W of them the app's read is
    // the one past W, and it can only come after the key.
    let enough = after_key > 0
        && rule
            .watchers
            .is_none_or(|w| reads.marks.len() > w.max(before_key));
    if enough {
        let last = reads.marks.iter().map(|m| m.started).max().unwrap_or(key);
        let earliest = if rule.watchers.is_some() {
            last + rule.grace
        } else {
            (last + rule.grace).max(key + rule.floor)
        };
        if now >= earliest {
            return Step::Done(Settled::Read);
        }
        return Step::WaitUntil(earliest);
    }
    if now >= cap_at {
        return Step::Done(Settled::NoRead);
    }
    Step::WaitUntil(cap_at)
}

/// Whether the managers' wait before the paste key is over (`None`), or
/// until when it may still last.
fn managers_step(
    reads: &Reads,
    created: Instant,
    now: Instant,
    expected: Option<usize>,
    quiet: Duration,
    cap: Duration,
) -> Option<Instant> {
    let cap_at = created + cap;
    if now >= cap_at {
        return None;
    }
    match expected {
        Some(n) if reads.marks.len() >= n => None,
        Some(_) => Some(cap_at),
        None => {
            let last = reads
                .marks
                .iter()
                .map(|m| m.started)
                .max()
                .unwrap_or(created);
            let quiet_at = last + quiet;
            (now < quiet_at).then_some(quiet_at.min(cap_at))
        }
    }
}

/// The longest the paste key waits for the clipboard managers' reads.
pub(crate) const MANAGERS_CAP: Duration = Duration::from_millis(40);
/// With no managers known yet, this long without a new read ends the wait.
pub(crate) const MANAGERS_QUIET: Duration = Duration::from_millis(12);
/// How long after the paste key a paste may still be read: an app busy
/// redrawing (an Electron composer streaming an answer) can take a second.
pub(crate) const LANDING_CAP: Duration = Duration::from_millis(1500);
/// A read this soon after the last belongs to the same paste.
pub(crate) const LANDING_GRACE: Duration = Duration::from_millis(15);

/// Managers seen reading a paste's selection before its key, on the last
/// paste whose app read it; `usize::MAX` before the first.
static PASTE_MANAGERS: AtomicUsize = AtomicUsize::new(usize::MAX);

pub(crate) fn paste_managers() -> Option<usize> {
    match PASTE_MANAGERS.load(Ordering::Relaxed) {
        usize::MAX => None,
        n => Some(n),
    }
}

pub(crate) fn learn_paste_managers(n: usize) {
    PASTE_MANAGERS.store(n, Ordering::Relaxed);
}

/// Clipboard managers seen reading a fresh selection, `usize::MAX` before
/// the first restore counts them.
static WATCHERS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// How long after a restore its reads are counted as clipboard managers'.
const WATCH_WINDOW: Duration = Duration::from_millis(500);

pub(crate) fn watchers() -> Option<usize> {
    match WATCHERS.load(Ordering::Relaxed) {
        usize::MAX => None,
        n => Some(n),
    }
}

/// Count the reads of a restored text selection, which no paste follows:
/// they are all clipboard managers'.
pub(crate) fn learn_watchers(source: Arc<Source>) {
    tokio::spawn(async move {
        tokio::time::sleep(WATCH_WINDOW).await;
        if source.cancelled() {
            return;
        }
        let n = source.read_count();
        if watchers() != Some(n) {
            tracing::debug!(watchers = n, "clipboard: managers reading each selection");
        }
        WATCHERS.store(n, Ordering::Relaxed);
    });
}

/// Pipes a snapshot reads: the main representation, the extras, and
/// whether the copy is marked secret.
struct Pending {
    primary: (String, OwnedFd),
    extras: Vec<(String, OwnedFd)>,
    secret: bool,
}

enum Cmd {
    Copy {
        offers: Offers,
        /// Only if this source still holds the selection (a restore).
        over: Option<Arc<Source>>,
        reply: oneshot::Sender<Result<Option<Arc<Source>>, String>>,
    },
    Receive {
        reply: oneshot::Sender<Result<Option<Pending>, String>>,
    },
}

/// The connection thread's handle.
pub(crate) struct Clipboard {
    tx: Mutex<Sender<Cmd>>,
    wake: UnixStream,
    alive: Arc<AtomicBool>,
}

impl Clipboard {
    fn send(&self, cmd: Cmd) -> Result<(), String> {
        if !self.alive.load(Ordering::Acquire) {
            return Err("clipboard connection closed".into());
        }
        self.tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .send(cmd)
            .map_err(|_| "clipboard connection closed".to_string())?;
        let _ = (&self.wake).write(&[1]);
        Ok(())
    }

    pub(crate) fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    /// Make `data` the clipboard, offered as `mime` (and the text aliases
    /// when it is text). Returns once the compositor has it.
    pub(crate) async fn copy(&self, data: Vec<u8>, mime: &str) -> Result<Arc<Source>, String> {
        self.copy_over(offers(&ClipboardContent::new(data, mime)), None)
            .await?
            .ok_or_else(|| "clipboard connection closed".to_string())
    }

    /// Put `original` back on the clipboard, every representation it kept,
    /// unless `over`, the paste's source, was replaced meanwhile:
    /// `Ok(None)` then.
    pub(crate) async fn restore(
        &self,
        original: &ClipboardContent,
        over: &Arc<Source>,
    ) -> Result<Option<Arc<Source>>, String> {
        self.copy_over(offers(original), Some(over.clone())).await
    }

    async fn copy_over(
        &self,
        offers: Offers,
        over: Option<Arc<Source>>,
    ) -> Result<Option<Arc<Source>>, String> {
        let (reply, answer) = oneshot::channel();
        self.send(Cmd::Copy {
            offers,
            over,
            reply,
        })?;
        match tokio::time::timeout(READ_TIMEOUT, answer).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err("clipboard connection closed".into()),
            Err(_) => Err("the compositor did not take the clipboard in time".into()),
        }
    }

    /// Read the clipboard as a restore would save it: the main
    /// representation within `limit` and [`READ_TIMEOUT`], and beside it,
    /// all at once, the extras within their own bounds (see
    /// `clipboard_restore`), so the snapshot takes no longer than the main
    /// read or [`EXTRA_READ_TIMEOUT`], whichever is longer.
    pub(crate) async fn snapshot(&self, limit: usize) -> Snapshot {
        let (reply, answer) = oneshot::channel();
        if let Err(e) = self.send(Cmd::Receive { reply }) {
            return Snapshot::Failed(e);
        }
        let received = match tokio::time::timeout(READ_TIMEOUT, answer).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err("clipboard connection closed".into()),
            Err(_) => Err("the compositor did not answer in time".into()),
        };
        let pending = match received {
            Ok(Some(got)) => got,
            Ok(None) => return Snapshot::Empty,
            Err(e) => return Snapshot::Failed(e),
        };
        let (mime_type, fd) = pending.primary;
        let extras: Vec<_> = pending
            .extras
            .into_iter()
            .map(|(mime, fd)| {
                let read = tokio::task::spawn_blocking(move || {
                    read_bounded(fd, EXTRA_READ_TIMEOUT, MAX_EXTRA_BYTES)
                });
                (mime, read)
            })
            .collect();
        let read = tokio::task::spawn_blocking(move || read_bounded(fd, READ_TIMEOUT, limit)).await;
        let mut extra_data = Vec::with_capacity(extras.len());
        for (mime, read) in extras {
            let data = match read.await {
                Ok(Ok(data)) => Some(data),
                Ok(Err(e)) => {
                    tracing::debug!("clipboard: {} left out of the snapshot ({})", mime, e);
                    None
                }
                Err(_) => None,
            };
            extra_data.push((mime, data));
        }
        match read {
            Ok(Ok(data)) if data.is_empty() => Snapshot::Empty,
            Ok(Ok(data)) => Snapshot::Saved(with_extras(
                ClipboardContent::new(data, mime_type),
                extra_data,
                pending.secret,
            )),
            Ok(Err(e)) if e.kind() == std::io::ErrorKind::TimedOut => Snapshot::Failed(format!(
                "no answer within {:.0} s (the app that owns the clipboard may be frozen)",
                READ_TIMEOUT.as_secs_f32()
            )),
            Ok(Err(e)) => Snapshot::Failed(e.to_string()),
            Err(e) => Snapshot::Failed(e.to_string()),
        }
    }
}

static SHARED: OnceLock<Option<Clipboard>> = OnceLock::new();

/// The daemon's clipboard connection, opened on first use. `None` without a
/// Wayland session or when the compositor lacks data control; callers then
/// use `wl-copy` / `wl-paste` as before. Never connects in unit tests (the
/// test process may sit in a real session).
pub(crate) fn shared() -> Option<&'static Clipboard> {
    if cfg!(test) {
        return None;
    }
    SHARED
        .get_or_init(|| {
            std::env::var_os("WAYLAND_DISPLAY")?;
            let conn = Connection::connect_to_env()
                .map_err(|e| tracing::debug!("clipboard: no Wayland connection ({})", e))
                .ok()?;
            spawn(conn)
                .map_err(|e| {
                    tracing::info!("clipboard: data control unavailable ({}); using wl-copy", e)
                })
                .ok()
        })
        .as_ref()
        .filter(|c| c.alive())
}

struct App {
    manager: ExtDataControlManagerV1,
    device: ExtDataControlDeviceV1,
    qh: QueueHandle<App>,
    selection: Option<ExtDataControlOfferV1>,
    finished: bool,
}

type OfferTypes = Mutex<Vec<String>>;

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
delegate_noop!(App: ExtDataControlManagerV1);

impl Dispatch<ExtDataControlDeviceV1, ()> for App {
    fn event(
        app: &mut Self,
        _: &ExtDataControlDeviceV1,
        event: ext_data_control_device_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_device_v1::Event::Selection { id } => {
                if let Some(old) = std::mem::replace(&mut app.selection, id) {
                    old.destroy();
                }
            }
            ext_data_control_device_v1::Event::PrimarySelection { id: Some(offer) } => {
                offer.destroy();
            }
            ext_data_control_device_v1::Event::Finished => app.finished = true,
            _ => {}
        }
    }

    event_created_child!(App, ExtDataControlDeviceV1, [
        ext_data_control_device_v1::EVT_DATA_OFFER_OPCODE => (ExtDataControlOfferV1, OfferTypes::default()),
    ]);
}

impl Dispatch<ExtDataControlOfferV1, OfferTypes> for App {
    fn event(
        _: &mut Self,
        _: &ExtDataControlOfferV1,
        event: ext_data_control_offer_v1::Event,
        types: &OfferTypes,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let ext_data_control_offer_v1::Event::Offer { mime_type } = event {
            types
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(mime_type);
        }
    }
}

impl Dispatch<ExtDataControlSourceV1, Arc<Source>> for App {
    fn event(
        _: &mut Self,
        proxy: &ExtDataControlSourceV1,
        event: ext_data_control_source_v1::Event,
        source: &Arc<Source>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_data_control_source_v1::Event::Send { mime_type, fd } => {
                source.serve(&mime_type, fd)
            }
            ext_data_control_source_v1::Event::Cancelled => {
                source.cancel();
                proxy.destroy();
            }
            _ => {}
        }
    }
}

/// Bind data control on `conn` and start the connection thread.
pub(crate) fn spawn(conn: Connection) -> Result<Clipboard, String> {
    let (globals, queue) = registry_queue_init::<App>(&conn).map_err(|e| e.to_string())?;
    let qh = queue.handle();
    let manager: ExtDataControlManagerV1 = globals
        .bind(&qh, 1..=1, ())
        .map_err(|_| "no ext_data_control_manager_v1".to_string())?;
    let seat: WlSeat = globals
        .bind(&qh, 1..=1, ())
        .map_err(|_| "no wl_seat".to_string())?;
    let device = manager.get_data_device(&seat, &qh, ());
    let (wake_rx, wake_tx) = UnixStream::pair().map_err(|e| e.to_string())?;
    wake_rx.set_nonblocking(true).map_err(|e| e.to_string())?;
    wake_tx.set_nonblocking(true).map_err(|e| e.to_string())?;
    let alive = Arc::new(AtomicBool::new(true));
    let (tx, rx) = std::sync::mpsc::channel();
    let app = App {
        manager,
        device,
        qh,
        selection: None,
        finished: false,
    };
    let thread_alive = alive.clone();
    std::thread::Builder::new()
        .name("voxtype-clipboard".into())
        .spawn(move || {
            if let Err(e) = run(queue, app, rx, wake_rx) {
                tracing::warn!("clipboard: Wayland connection lost ({}); using wl-copy", e);
            }
            thread_alive.store(false, Ordering::Release);
        })
        .map_err(|e| e.to_string())?;
    Ok(Clipboard {
        tx: Mutex::new(tx),
        wake: wake_tx,
        alive,
    })
}

type RunResult = Result<(), Box<dyn std::error::Error>>;

fn run(
    mut queue: EventQueue<App>,
    mut app: App,
    rx: Receiver<Cmd>,
    mut wake: UnixStream,
) -> RunResult {
    // Learn the current selection before the first command.
    queue.roundtrip(&mut app)?;
    let mut cmds = VecDeque::new();
    loop {
        queue.dispatch_pending(&mut app)?;
        if app.finished {
            return Err("data control device finished".into());
        }
        loop {
            match rx.try_recv() {
                Ok(cmd) => cmds.push_back(cmd),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return Ok(()),
            }
        }
        while let Some(cmd) = cmds.pop_front() {
            match cmd {
                Cmd::Copy {
                    offers,
                    over,
                    reply,
                } => {
                    if over.as_ref().is_some_and(|s| s.cancelled()) {
                        let _ = reply.send(Ok(None));
                        continue;
                    }
                    let mimes: Vec<String> = offers.iter().map(|(m, _)| m.clone()).collect();
                    let source = Source::new(offers);
                    let proxy = app.manager.create_data_source(&app.qh, source.clone());
                    for mime in mimes {
                        proxy.offer(mime);
                    }
                    app.device.set_selection(Some(&proxy));
                    // The selection is ours once the compositor has
                    // processed the request; a paste key sent sooner by
                    // another client could reach the app first.
                    let done = queue.roundtrip(&mut app);
                    let _ = reply.send(match &done {
                        Ok(_) => Ok(Some(source)),
                        Err(e) => Err(e.to_string()),
                    });
                    done?;
                }
                Cmd::Receive { reply } => {
                    // Catch up on a copy made a moment ago.
                    queue.roundtrip(&mut app)?;
                    let _ = reply.send(receive(&mut app));
                    queue.flush()?;
                }
            }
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
                fd: wake.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: two valid pollfd for the call's duration.
        let n = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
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
            while matches!(wake.read(&mut buf), Ok(n) if n > 0) {}
        }
    }
}

/// Ask the selection's owner for every type a restore keeps (see
/// [`capture_plan`]); the caller reads the returned pipes.
fn receive(app: &mut App) -> Result<Option<Pending>, String> {
    let Some(offer) = &app.selection else {
        return Ok(None);
    };
    let types = offer
        .data::<OfferTypes>()
        .map(|t| t.lock().unwrap_or_else(|e| e.into_inner()).join("\n"))
        .unwrap_or_default();
    let Some(plan) = capture_plan(&types) else {
        return Ok(None);
    };
    let ask = |mime: &str| -> Result<OwnedFd, String> {
        let (read, write) = pipe().map_err(|e| e.to_string())?;
        offer.receive(mime.to_string(), write.as_fd());
        Ok(read)
    };
    let primary = (plan.primary.clone(), ask(&plan.primary)?);
    let mut extras = Vec::with_capacity(plan.extras.len());
    for mime in plan.extras {
        // Out of descriptors is no reason to lose the main representation.
        if let Ok(fd) = ask(&mime) {
            extras.push((mime, fd));
        }
    }
    Ok(Some(Pending {
        primary,
        extras,
        secret: plan.secret,
    }))
}

#[cfg(test)]
mod tests;
