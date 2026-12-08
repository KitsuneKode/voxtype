//! Whether the user touched the keyboard or pointer between two takes.
//!
//! A take that follows another into the same field is often the same
//! sentence going on, and its cleanup may join the two. That holds only
//! while the cursor stayed where the last take left it: a click, an arrow
//! key or a typed word in between means the new take starts somewhere else.
//!
//! The compositor knows, through `ext_idle_notifier_v1`. When a take's text
//! has gone in, [`IdleWatch::arm`] asks for a notification that turns idle
//! after [`ARM_TIMEOUT`] without input (the timeout runs from the
//! notification's creation, so the typing the take's own output did is
//! over by then). The next input after that is `resumed`; the watch keeps
//! the first one and drops the notification, so a watch costs at most two
//! events and no timers or polling. At the next take's start,
//! [`IdleWatch::user_acted_since_last_take`] reads the answer: input within
//! [`HOTKEY_GRACE`] of that start is the key that started it, not the user
//! moving on.
//!
//! The answer is `None` when it cannot be known: no Wayland session, a
//! compositor without the notifier, no take delivered yet, or a take that
//! started before the last one ended (`[audio] queue_dictations`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

#[cfg(all(target_os = "linux", feature = "preedit"))]
mod wayland;

/// Stillness after a delivered take before the seat counts as idle. Long
/// enough for the take's own output (a paste's Ctrl+V, ydotool's events)
/// to have reached the compositor.
pub const ARM_TIMEOUT: Duration = Duration::from_millis(150);

/// Input this close before a take's start is the key or button that
/// started it.
pub const HOTKEY_GRACE: Duration = Duration::from_millis(300);

/// How late an `idled` may arrive after [`ARM_TIMEOUT`] and still be on time.
const EVENT_SLACK: Duration = Duration::from_millis(250);

/// One armed watch: when it was armed and the first transitions since.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Watch {
    /// Bumped by every arm, so events of an older notification are ignored.
    generation: u64,
    armed_at: Option<Instant>,
    idled_at: Option<Instant>,
    resumed_at: Option<Instant>,
}

impl Watch {
    fn arm(&mut self, now: Instant) -> u64 {
        *self = Self {
            generation: self.generation.wrapping_add(1),
            armed_at: Some(now),
            idled_at: None,
            resumed_at: None,
        };
        self.generation
    }

    fn idled(&mut self, now: Instant) {
        if self.armed_at.is_some() && self.idled_at.is_none() {
            self.idled_at = Some(now);
        }
    }

    /// The first input after the seat went idle. True when it is the one the
    /// watch waited for, and the notification can go.
    fn resumed(&mut self, now: Instant) -> bool {
        if self.idled_at.is_none() || self.resumed_at.is_some() {
            return false;
        }
        self.resumed_at = Some(now);
        true
    }

    /// Whether the user acted between the arm and `take_start`.
    /// `ignores_inhibitors`: the notification counts input alone (notifier
    /// version 2), so a seat that never went idle had input.
    fn verdict(&self, take_start: Instant, ignores_inhibitors: bool) -> Option<bool> {
        let armed = self.armed_at?;
        let since = take_start.checked_duration_since(armed)?;
        if since.is_zero() {
            return None;
        }
        let idled = self.idled_at.filter(|at| *at <= take_start);
        if idled.is_some() {
            let acted = self
                .resumed_at
                .is_some_and(|at| at + HOTKEY_GRACE <= take_start);
            return Some(acted);
        }
        // Never idle: input kept the seat busy from the arm on, unless an
        // inhibitor (a playing video) held a version 1 notification awake.
        (ignores_inhibitors && since > ARM_TIMEOUT + EVENT_SLACK).then_some(true)
    }
}

/// What the daemon and the Wayland thread share.
#[derive(Debug, Default)]
struct Shared {
    watch: Mutex<Watch>,
    /// The compositor is connected and has the notifier.
    live: AtomicBool,
    /// The notifier is version 2: idle inhibitors do not hold it awake.
    ignores_inhibitors: AtomicBool,
}

impl Shared {
    fn watch(&self) -> MutexGuard<'_, Watch> {
        self.watch.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The daemon's handle on the idle watch. Cheap to query; the Wayland side
/// runs on its own thread and stops when this is dropped.
#[derive(Debug, Default)]
pub struct IdleWatch {
    shared: Arc<Shared>,
    #[cfg(all(target_os = "linux", feature = "preedit"))]
    backend: Option<wayland::Backend>,
}

impl IdleWatch {
    /// A watch that never knows (tests, builds without Wayland support).
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Start watching the compositor. Never blocks: connecting happens on
    /// the watch's thread, and every failure there leaves the watch
    /// answering `None`.
    #[cfg(all(target_os = "linux", feature = "preedit"))]
    pub fn start() -> Self {
        let shared = Arc::new(Shared::default());
        let backend = wayland::spawn(shared.clone());
        Self { shared, backend }
    }

    /// Without Wayland support built in, the watch never knows.
    #[cfg(not(all(target_os = "linux", feature = "preedit")))]
    pub fn start() -> Self {
        Self::disabled()
    }

    /// Whether the compositor answers (connected, notifier bound).
    pub fn is_live(&self) -> bool {
        self.shared.live.load(Ordering::Acquire)
    }

    /// A take's text has just gone in: watch for the user's next input.
    pub fn arm(&self) {
        let generation = self.shared.watch().arm(Instant::now());
        #[cfg(all(target_os = "linux", feature = "preedit"))]
        if let Some(backend) = &self.backend {
            backend.arm(generation);
        }
        #[cfg(not(all(target_os = "linux", feature = "preedit")))]
        let _ = generation;
    }

    /// Whether the user typed, clicked or moved the pointer between the
    /// last delivered take and a take that started at `take_start`. `None`
    /// when that cannot be known (see the module docs).
    pub fn user_acted_since_last_take(&self, take_start: Instant) -> Option<bool> {
        if !self.is_live() {
            return None;
        }
        let ignores_inhibitors = self.shared.ignores_inhibitors.load(Ordering::Acquire);
        self.shared.watch().verdict(take_start, ignores_inhibitors)
    }

    /// A watch whose compositor events the test supplies.
    #[cfg(test)]
    pub(crate) fn simulated(ignores_inhibitors: bool) -> Self {
        let watch = Self::disabled();
        watch.shared.live.store(true, Ordering::Release);
        watch
            .shared
            .ignores_inhibitors
            .store(ignores_inhibitors, Ordering::Release);
        watch
    }

    /// The compositor said the seat went idle.
    #[cfg(test)]
    pub(crate) fn simulate_idled(&self, at: Instant) {
        self.shared.watch().idled(at);
    }

    /// The compositor said input came back.
    #[cfg(test)]
    pub(crate) fn simulate_resumed(&self, at: Instant) {
        self.shared.watch().resumed(at);
    }

    /// Arm as if at `at`.
    #[cfg(test)]
    pub(crate) fn arm_at(&self, at: Instant) {
        self.shared.watch().arm(at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn armed(t0: Instant) -> Watch {
        let mut w = Watch::default();
        w.arm(t0);
        w
    }

    #[test]
    fn nothing_is_known_before_a_take_was_delivered() {
        let w = Watch::default();
        assert_eq!(w.verdict(Instant::now(), true), None);
    }

    #[test]
    fn a_still_seat_until_the_hotkey_is_a_continuation() {
        let t0 = Instant::now();
        let mut w = armed(t0);
        w.idled(t0 + ARM_TIMEOUT);
        // The key that starts the next take wakes the seat.
        let start = t0 + ms(4000);
        assert!(w.resumed(start - ms(20)));
        assert_eq!(w.verdict(start, true), Some(false));
        // Its event may also land after the take started.
        let mut late = armed(t0);
        late.idled(t0 + ARM_TIMEOUT);
        late.resumed(start + ms(5));
        assert_eq!(late.verdict(start, true), Some(false));
        // Or not at all yet.
        let mut quiet = armed(t0);
        quiet.idled(t0 + ARM_TIMEOUT);
        assert_eq!(quiet.verdict(start, true), Some(false));
    }

    #[test]
    fn input_between_takes_is_the_user_acting() {
        let t0 = Instant::now();
        let mut w = armed(t0);
        w.idled(t0 + ARM_TIMEOUT);
        assert!(w.resumed(t0 + ms(1200)));
        // Later transitions change nothing: the first input decided.
        assert!(!w.resumed(t0 + ms(3990)));
        assert_eq!(w.verdict(t0 + ms(4000), true), Some(true));
        // With an inhibitor-bound (version 1) notification too.
        assert_eq!(w.verdict(t0 + ms(4000), false), Some(true));
    }

    #[test]
    fn a_seat_that_never_went_idle_had_input() {
        let t0 = Instant::now();
        let w = armed(t0);
        assert_eq!(w.verdict(t0 + ms(3000), true), Some(true));
        // Too soon to tell.
        assert_eq!(w.verdict(t0 + ARM_TIMEOUT, true), None);
        // A version 1 notification may be held awake by an inhibitor.
        assert_eq!(w.verdict(t0 + ms(3000), false), None);
        // An idle that came only after the take started is the same case.
        let mut late = armed(t0);
        late.idled(t0 + ms(3100));
        assert_eq!(late.verdict(t0 + ms(3000), true), Some(true));
    }

    #[test]
    fn a_take_that_started_before_the_last_one_ended_is_unknown() {
        let t0 = Instant::now();
        let mut w = armed(t0 + ms(500));
        w.idled(t0 + ms(700));
        assert_eq!(w.verdict(t0, true), None);
    }

    #[test]
    fn a_new_arm_forgets_the_last_take() {
        let t0 = Instant::now();
        let mut w = armed(t0);
        w.idled(t0 + ARM_TIMEOUT);
        w.resumed(t0 + ms(1000));
        let generation = w.generation;
        let t1 = t0 + ms(5000);
        assert_eq!(w.arm(t1), generation + 1);
        assert_eq!(w.idled_at, None);
        assert_eq!(w.resumed_at, None);
        w.idled(t1 + ARM_TIMEOUT);
        assert_eq!(w.verdict(t1 + ms(2000), true), Some(false));
    }

    #[test]
    fn resumed_before_idled_is_ignored() {
        let t0 = Instant::now();
        let mut w = armed(t0);
        assert!(!w.resumed(t0 + ms(50)));
        assert_eq!(w.resumed_at, None);
    }

    #[test]
    fn a_watch_without_a_compositor_never_knows() {
        let watch = IdleWatch::disabled();
        watch.arm();
        assert!(!watch.is_live());
        assert_eq!(
            watch.user_acted_since_last_take(Instant::now() + ms(3000)),
            None
        );
    }

    #[test]
    fn the_handle_reads_what_the_compositor_said() {
        let watch = IdleWatch::simulated(true);
        let t0 = Instant::now();
        watch.arm_at(t0);
        watch.simulate_idled(t0 + ARM_TIMEOUT);
        assert_eq!(watch.user_acted_since_last_take(t0 + ms(2000)), Some(false));
        watch.simulate_resumed(t0 + ms(900));
        assert_eq!(watch.user_acted_since_last_take(t0 + ms(2000)), Some(true));
    }
}
