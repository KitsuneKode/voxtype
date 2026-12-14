//! Protocol-free model of one `zwp_input_method_v2` binding.
//!
//! The Wayland thread feeds it the compositor's events and the daemon's
//! commands and sends the requests it returns, so everything that decides
//! what the focused field shows is testable without a compositor.

/// Byte limit for one string in `set_preedit_string` / `commit_string`
/// (the protocol allows 4000; leave room for the message header).
pub const MAX_STRING_BYTES: usize = 3900;

/// The preedit shows the whole take up to what one protocol message holds
/// (about three minutes of speech). Past that it shows the take's tail from a
/// word start after an ellipsis, and the start moves [`TAIL_STEP`] at a time,
/// so the text in the field shifts about once every 45 seconds of speech, not
/// on every update. The whole take is still committed at the end.
pub const PREEDIT_MAX_BYTES: usize = MAX_STRING_BYTES;

/// How far the start of a tail past [`PREEDIT_MAX_BYTES`] moves at a time.
const TAIL_STEP: usize = PREEDIT_MAX_BYTES / 4;

/// The least time between two preedit updates of `len` bytes. A field redoes
/// the whole composition on every update, in Blink's editing code more than
/// in the page's script. In T3 Code an update took about 10 ms to reach the
/// screen early in a take, 30 ms at 1500 characters and 57 ms at 3000 (9 ms +
/// 16 µs a byte); headless Chrome with a ProseMirror editor spent 3 ms + 25 µs
/// a byte of main-thread time on one (71 ms at 3000, 99 ms at 3900). Past
/// [`PACE_FROM`] bytes updates are spaced six times the larger estimate
/// apart: a 1,200-byte take still shows every partial (they come every
/// 320 ms), a 2,000-byte one every 0.32 s, 3,000 bytes every 0.47 s, the
/// longest every 0.6 s. Nothing is dropped: the newest text goes when due.
pub fn preedit_pace(len: usize) -> std::time::Duration {
    if len < PACE_FROM {
        return std::time::Duration::ZERO;
    }
    let len = len as u64;
    let cost_us = (9_000 + 16 * len).max(3_000 + 25 * len);
    std::time::Duration::from_micros(cost_us * 6)
}

/// Shorter live text is shown as it comes: it costs the field little.
const PACE_FROM: usize = 1000;

/// How long a field that came back owing what it kept may take to answer the
/// probe before the words show anyway. Chromium answers within a frame or
/// two when it answers at all; after it resets the input method itself it
/// may never answer (2026-12-03 20:17:43), and the words must not stay away.
pub const PROBE_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// A report this soon after a removal may have been sent before the field
/// applied it: one that still shows the removed words is not acted on.
const REMOVAL_STALE: std::time::Duration = std::time::Duration::from_millis(300);

/// The preedit shown to a field that came back to us still owing what it
/// kept of our words: one zero-width space, invisible. Chromium reports its
/// text only when its composition changes (an empty commit gets no answer
/// from the Electron build T3 Code runs), so the binding shows this to make
/// the field say what it holds, removes what it kept, then shows the words.
pub const PROBE: &str = "\u{200B}";

/// A compositor event, already reduced to what the model cares about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Activate,
    Deactivate,
    /// `content_type` with a purpose whose text must not be shown (password, PIN).
    ContentHidden(bool),
    Done,
    /// Another input method holds the seat; this binding is dead.
    Unavailable,
    /// `surrounding_text`: the field's text around the cursor (`cursor` is a
    /// byte offset into `text`).
    Surrounding {
        text: String,
        cursor: u32,
    },
}

/// A request for the Wayland thread to send, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Preedit(String),
    CommitString(String),
    /// `delete_surrounding_text`: this many bytes before the cursor.
    DeleteBefore(u32),
    Commit(u32),
}

/// How a [`Ime::commit`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommitOutcome {
    /// The text went to the focused field through the input method.
    Committed,
    /// No text field with text-input-v3 is focused (XWayland, terminals and
    /// browsers without IME support): deliver some other way.
    NotActive,
    /// The input method is not bound (another IME owns the seat, the
    /// compositor lacks the protocol, or the binding was never made).
    Unavailable,
}

/// What the field said it gained from the take's last commit, for the
/// take's counts (a number, never the field's text).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Receipt {
    /// Nothing committed, or the field did not say: it reports no text, or
    /// the focus moved to another field first.
    #[default]
    Unknown,
    /// Committed; the field has not reported its text since.
    Waiting,
    /// Characters of the commit the field shows right before its cursor
    /// (all of them when it landed whole; fewer when the field changed or
    /// dropped some, or reports less text than that).
    Chars(usize),
}

/// Reports a field may send after a commit before one that shows it: a
/// report already on its way when the commit went out shows the text
/// without it.
const RECEIPT_REPORTS: u8 = 3;

/// The commit whose receipt is awaited.
#[derive(Debug)]
struct Awaited {
    owner: Owner,
    text: String,
    best: usize,
    reports: u8,
}

/// Live words a field was showing when it lost us, and its text before them.
#[derive(Debug, Clone)]
struct Lost {
    owner: Owner,
    /// What the field may hold right after `base` as typed text: the words
    /// it was showing, and when it lost us again before it said anything,
    /// those of each time (and [`PROBE`]) in turn. Never empty strings.
    kept: Vec<String>,
    base: Option<String>,
    /// The field came back and did not answer the probe in time: its words
    /// show again, and what it kept is removed if it reports later.
    unanswered: bool,
    /// Another field of the same window took the focus from it (switching
    /// threads in T3 Code: one composer, then another). Its words are still
    /// tracked, and removed only from a field that, the first time it reports
    /// after it takes the focus again, shows exactly `base` and them.
    stranded: bool,
}

/// Candidates a [`Lost`] keeps at most (each loss before an answer adds some).
const MAX_KEPT: usize = 32;

/// Fields left holding a take's words that the binding keeps track of at
/// most, all windows together.
const MAX_LOST: usize = 8;

/// Windows remembered as keeping live words on a focus loss (Chromium).
const MAX_KEEPERS: usize = 16;

/// A removal of kept words just sent: the field's text before the cursor as
/// it was reported then.
#[derive(Debug, Clone)]
struct Removal {
    before: String,
    at: Option<std::time::Instant>,
    retried: bool,
    /// The field reported other text since: the removal landed.
    applied: bool,
}

/// Which window an activating field belongs to, as the compositor says at
/// that moment: a window by its address (empty: none has focus), a shell
/// panel holding the keyboard, or unknown (a compositor that does not say).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Owner {
    #[default]
    Unknown,
    Window(String),
    Panel,
}

#[derive(Debug, Default)]
pub struct Ime {
    /// The window the take belongs to; `None` follows the focus.
    target: Option<String>,
    pending_owner: Option<Owner>,
    /// The window of the field that activated us last.
    owner: Owner,
    pending_active: Option<bool>,
    pending_hidden: Option<bool>,
    active: bool,
    hidden: bool,
    /// Number of `done` events seen: the serial `commit` must carry.
    serial: u32,
    /// What the daemon wants shown.
    text: String,
    /// What the field currently shows, as far as this binding knows.
    shown: String,
    unavailable: bool,
    pending_surrounding: Option<(String, usize)>,
    /// The focused field's text and cursor, as of the latest `done`.
    surrounding: Option<(String, usize)>,
    /// The field's text before the cursor when our preedit appeared in it.
    /// Surrounding text leaves the preedit out, so `base` + preedit reported
    /// as the text before the cursor means the field made it typed text.
    base: Option<String>,
    /// The preedit each window's field was showing when it lost us, newest
    /// last. Chromium keeps it as typed text (on blur, a click or a page
    /// shortcut); it is removed in that window's field only.
    lost: Vec<Lost>,
    /// Reactivated with `lost` pending and no field text yet: nothing but
    /// [`PROBE`] is shown until the field reports what it kept, and the
    /// words stay in the pill meanwhile.
    awaiting_field: bool,
    /// The field shows [`PROBE`] as its preedit.
    probing: bool,
    /// Times the take's field lost us during this take (a screenshot tool,
    /// Alt+Tab, a launcher): a count for the take's diagnostics.
    focus_losses: u32,
    /// Times words a field kept were removed during this take.
    kept_removed: u32,
    /// Byte offset in the daemon's text where the shown tail starts.
    tail_start: usize,
    /// This take already committed text, so later commits (live deltas,
    /// a sub-word piece among them) join as they are.
    take_committed: bool,
    receipt: Receipt,
    awaited: Option<Awaited>,
    /// The time now, as the Wayland thread last said ([`at`](Self::at)).
    clock: Option<std::time::Instant>,
    /// When to stop waiting for the field to answer the probe.
    probe_deadline: Option<std::time::Instant>,
    /// The field that left the probe unanswered and has said nothing since:
    /// it gets the words at once when it comes back, no probe.
    silent: Option<Owner>,
    /// The field that was shown the probe during this take: a probe it kept
    /// at the cursor is removed at delivery.
    probed: Option<Owner>,
    /// The take ended and the binding only lingers: no probe is shown.
    ended: bool,
    /// The latest live text, held back until [`next_send`](Self::next_send).
    pending: Option<String>,
    /// When the next preedit update may go (see [`preedit_pace`]).
    next_send: Option<std::time::Instant>,
    /// The last removal of kept words, until the field shows it applied.
    removal: Option<Removal>,
    /// The next report is the field's first since it took the focus: the
    /// only one that may show words a [`Lost::stranded`] field kept. Later
    /// reports come from a field the owner is using; text in them is theirs.
    fresh: bool,
    /// Another field of the take's window took over during this take: live
    /// text stays in the pill for the rest of it, so no further field is left
    /// holding words.
    field_changed: bool,
    /// Times that happened during this take.
    field_changes: u32,
    /// Times the words such a field kept were removed when it came back.
    stranded_removed: u32,
    /// Windows whose fields were seen to keep live words as typed text when
    /// they lost the focus. Such a field that comes back showing only its old
    /// text did not drop the words: it is another field.
    keepers: Vec<String>,
}

/// Characters after which dictated text starts without a space: opening
/// brackets and quotes, and the joiners of paths, handles and tags.
const NO_SPACE_AFTER: &[char] = &[
    '(', '[', '{', '<', '\u{201C}', '\u{2018}', '\u{00AB}', '\u{00BF}', '\u{00A1}', '/', '\\', '@',
    '#', '_', '-', '\u{2014}',
];

/// Whether `text`, dictated at a cursor with `before` in front of it, needs a
/// space to join it: the field's last character is not whitespace and does
/// not open something, and `text` starts with a word character. A straight
/// quote opens when whitespace, an opening bracket or nothing precedes it.
/// Case is left as it is.
pub fn needs_leading_space(before: &str, text: &str) -> bool {
    if !text.chars().next().is_some_and(char::is_alphanumeric) {
        return false;
    }
    let mut rest = before.chars().rev();
    let Some(last) = rest.next() else {
        return false;
    };
    if last.is_whitespace() || NO_SPACE_AFTER.contains(&last) {
        return false;
    }
    if last == '"' || last == '\'' {
        return rest
            .next()
            .is_some_and(|c| !c.is_whitespace() && !NO_SPACE_AFTER.contains(&c));
    }
    true
}

impl Ime {
    pub fn new() -> Self {
        Self::default()
    }

    /// The time now, for the binding's own deadlines: the Wayland thread
    /// says it before every event and command, and at every wake.
    pub fn at(&mut self, now: std::time::Instant) {
        self.clock = Some(now);
    }

    /// What is due now: the words back in a field that did not answer the
    /// probe in time, and live text held back by the pace.
    pub fn tick(&mut self) -> Vec<Request> {
        let Some(now) = self.clock else {
            return Vec::new();
        };
        let mut requests = Vec::new();
        if self.awaiting_field && self.probe_deadline.is_some_and(|d| now >= d) {
            requests = self.stop_waiting();
        }
        if self.pending.is_some() && self.next_send.is_none_or(|t| now >= t) {
            if let Some(text) = self.pending.take() {
                requests.extend(self.set(&text));
            }
        }
        requests
    }

    /// When [`tick`](Self::tick) has something to do.
    pub fn deadline(&self) -> Option<std::time::Instant> {
        let probe = self.probe_deadline.filter(|_| self.awaiting_field);
        let send = self
            .pending
            .as_ref()
            .and_then(|_| self.next_send.or(self.clock));
        [probe, send].into_iter().flatten().min()
    }

    /// The take ended and the binding only lingers. After a `delivered`
    /// take no probe is shown any more, and none is waited for: its text
    /// went in at the cursor, a probe would sit right after it, and a field
    /// that never answers keeps it until the message is sent (2026-12-03
    /// 20:18:10). After a cancelled take nothing went in: a field coming
    /// back owing its words is still probed, as during a take, within
    /// [`PROBE_WAIT`].
    pub fn end_take(&mut self, delivered: bool) {
        self.pending = None;
        if !delivered {
            return;
        }
        self.ended = true;
        // The take's text went into some field of a window whose other field
        // holds words of ours: that text could read exactly like them, so they
        // are not looked for any more.
        let stranded = self.lost.iter().filter(|l| l.stranded).count();
        if stranded > 0 {
            tracing::info!(
                fields = stranded,
                "Dictation preedit: a field another field of the window took over from may still hold live words; they are left as they are"
            );
            self.lost.retain(|l| !l.stranded);
        }
        if std::mem::take(&mut self.awaiting_field) {
            self.probe_deadline = None;
            if let Some(i) = self.lost_here() {
                self.lost[i].unanswered = true;
            }
        }
    }

    /// [`set`](Self::set), at most as often as [`preedit_pace`] allows for
    /// the text's length; the newest text waits for [`tick`](Self::tick).
    pub fn set_at(&mut self, text: &str) -> Vec<Request> {
        match (self.clock, self.next_send) {
            (Some(now), Some(next)) if now < next => {
                self.pending = Some(text.to_string());
                Vec::new()
            }
            _ => {
                self.pending = None;
                self.set(text)
            }
        }
    }

    /// The field did not answer the probe in time: show the words anyway.
    /// What it kept stays owed, removed if it reports later.
    fn stop_waiting(&mut self) -> Vec<Request> {
        self.awaiting_field = false;
        self.probe_deadline = None;
        self.silent = Some(self.owner.clone());
        if let Some(i) = self.lost_here() {
            self.lost[i].unanswered = true;
        }
        tracing::info!(
            ms = PROBE_WAIT.as_millis() as u64,
            "Dictation preedit: the field did not say what it kept; showing the live text again"
        );
        if let Some(text) = self.pending.take() {
            self.stage(&text);
        }
        let probed = std::mem::take(&mut self.probing);
        let requests = self.sync();
        self.unprobe(requests, probed)
    }

    /// `requests` with the probe gone, when it was showing and they show
    /// nothing in its place.
    fn unprobe(&self, mut requests: Vec<Request>, probed: bool) -> Vec<Request> {
        if probed && !requests.iter().any(|r| matches!(r, Request::Preedit(_))) {
            requests.retain(|r| !matches!(r, Request::Commit(_)));
            requests.push(Request::Preedit(String::new()));
            requests.push(Request::Commit(self.serial));
        }
        requests
    }

    /// A [`PROBE`] the field holds as typed text right before its cursor,
    /// in a field shown the probe during this take, as its latest report
    /// says (never one already acted on): its byte length.
    fn probe_at_cursor(&self) -> Option<u32> {
        if self.probed.as_ref() != Some(&self.owner) {
            return None;
        }
        let (before, _) = self.raw_field()?;
        if self.removal.as_ref().is_some_and(|r| r.before == before) {
            return None;
        }
        before.ends_with(PROBE).then_some(PROBE.len() as u32)
    }

    /// Note that the field no longer holds the last `len` bytes before its
    /// cursor (a deletion just sent), until it reports again.
    fn forget_before_cursor(&mut self, len: usize) {
        if let Some((text, cursor)) = self.surrounding.as_mut() {
            let at = (*cursor).min(text.len());
            let from = at.saturating_sub(len);
            if text.is_char_boundary(from) && text.is_char_boundary(at) {
                text.replace_range(from..at, "");
                *cursor = from;
            }
        }
    }

    /// A new take starts on this binding: its first text joins the field's,
    /// and its words show only in `target`'s fields (any field when `None`).
    pub fn begin_take(&mut self, target: Option<String>) {
        self.ended = false;
        self.probed = None;
        self.pending = None;
        self.take_committed = false;
        self.target = target;
        self.focus_losses = 0;
        self.kept_removed = 0;
        self.receipt = Receipt::Unknown;
        self.awaited = None;
        self.field_changed = false;
        self.field_changes = 0;
        self.stranded_removed = 0;
    }

    /// This take's counts: (times its field lost us, times kept words were
    /// removed).
    pub fn focus_counts(&self) -> (u32, u32) {
        (self.focus_losses, self.kept_removed)
    }

    /// What the field said it gained from this take's last commit.
    pub fn receipt(&self) -> Receipt {
        self.receipt
    }

    /// At a `done`: the field that took the commit says what it holds now
    /// (`reported`), or another field has us and the committed one's answer
    /// will never come.
    fn note_receipt(&mut self, reported: bool, reactivated: bool) {
        let Some(mut awaited) = self.awaited.take() else {
            return;
        };
        let elsewhere = reactivated || !self.active() || self.hidden || awaited.owner != self.owner;
        if elsewhere {
            self.receipt = if awaited.reports > 0 {
                Receipt::Chars(awaited.best)
            } else {
                Receipt::Unknown
            };
            return;
        }
        if !reported {
            self.awaited = Some(awaited);
            return;
        }
        let Some((before, _)) = self.raw_field() else {
            self.receipt = Receipt::Unknown;
            return;
        };
        awaited.best = awaited.best.max(shown_tail(before, &awaited.text));
        awaited.reports += 1;
        if awaited.best == awaited.text.chars().count() || awaited.reports >= RECEIPT_REPORTS {
            self.receipt = Receipt::Chars(awaited.best);
        } else {
            self.awaited = Some(awaited);
        }
    }

    /// The take's words are showing in its field right now (the pill leaves
    /// them out). Not while the field still owes what it kept: then they
    /// are the pill's, so they are never nowhere.
    pub fn words_in_field(&self) -> bool {
        self.on_target() && !self.awaiting_field && !self.hidden && !self.field_changed
    }

    /// The take's field came back and has not yet said what it kept: a
    /// delivery waits for it rather than land after the kept words.
    pub fn settling(&self) -> bool {
        self.on_target() && self.awaiting_field
    }

    /// An activation waits for its `done`: the window it belongs to must be
    /// given ([`place`](Self::place)) before that `done` is applied.
    pub fn activating(&self) -> bool {
        self.pending_active == Some(true)
    }

    /// The window of the field that is activating us.
    pub fn place(&mut self, owner: Owner) {
        self.pending_owner = Some(owner);
    }

    /// Whether the field that has us belongs to the take's window. Unknown
    /// owners count as the target: a compositor that never says keeps the
    /// old behaviour of following the focus.
    fn here(&self) -> bool {
        match (&self.target, &self.owner) {
            (None, _) | (_, Owner::Unknown) => true,
            (Some(target), Owner::Window(window)) => target == window,
            (Some(_), Owner::Panel) => false,
        }
    }

    /// The words the field that has us was left holding, if any. An unknown
    /// owner on either side is the old single-field behaviour: the newest.
    fn lost_here(&self) -> Option<usize> {
        let unknown = matches!(self.owner, Owner::Unknown);
        self.lost.iter().rposition(|l| {
            !l.stranded && (unknown || matches!(l.owner, Owner::Unknown) || l.owner == self.owner)
        })
    }

    /// A field of this window may hold words of ours: the one that just
    /// lost us, or one another field took over from.
    fn owed_here(&self) -> bool {
        self.lost_here()
            .is_some_and(|i| self.lost[i].base.is_some())
            || self
                .lost
                .iter()
                .any(|l| l.stranded && l.base.is_some() && l.owner == self.owner)
    }

    /// Windows known to keep live words on a focus loss, for the next binding.
    pub fn keepers(&self) -> &[String] {
        &self.keepers
    }

    /// What an earlier binding learned about [`keepers`](Self::keepers).
    pub fn learn_keepers(&mut self, keepers: &[String]) {
        self.keepers = keepers.to_vec();
    }

    fn note_keeper(&mut self) {
        if let Owner::Window(w) = &self.owner {
            if !w.is_empty() && self.keepers.last() != Some(w) {
                let w = w.clone();
                self.keepers.retain(|k| *k != w);
                self.keepers.push(w);
                let over = self.keepers.len().saturating_sub(MAX_KEEPERS);
                self.keepers.drain(..over);
            }
        }
    }

    /// This take's (times another field of its window took over, fields
    /// still holding its words that it could not remove).
    pub fn field_counts(&self) -> (u32, u32) {
        let left = self.field_changes.saturating_sub(self.stranded_removed);
        (self.field_changes, left)
    }

    /// The window of the field that activated us last.
    pub fn owner(&self) -> Option<&Owner> {
        Some(&self.owner)
    }

    /// A field of the take's window is focused and listening to us.
    pub fn on_target(&self) -> bool {
        self.active() && self.here()
    }

    /// Live words a field may have kept as typed text when it lost us, not
    /// yet removed: the binding must stay to remove them when it comes back.
    pub fn lost_pending(&self) -> bool {
        !self.lost.is_empty()
    }

    /// The take's field has us and nothing about it is still to be learned:
    /// words it kept are removed, a commit lands now.
    pub fn ready(&self) -> bool {
        self.on_target() && self.settled()
    }

    /// The field that has us answered what it kept: a commit lands now.
    fn settled(&self) -> bool {
        self.active()
            && !self.awaiting_field
            && self.lost_here().is_none_or(|i| self.lost[i].unanswered)
    }

    /// The window whose field has us and is ready for a commit, if any.
    pub fn ready_owner(&self) -> Option<&Owner> {
        self.settled().then_some(&self.owner)
    }

    fn owns(&self, window: Option<&str>) -> bool {
        match window {
            None => self.here(),
            Some(w) => match &self.owner {
                Owner::Unknown => true,
                Owner::Window(o) => o == w,
                Owner::Panel => false,
            },
        }
    }

    /// The field's text before the cursor, without our preedit.
    fn before_cursor(&self) -> Option<&str> {
        match &self.base {
            Some(base) => Some(base),
            None => self.field().map(|(before, _)| before),
        }
    }

    /// The space `text` needs in front to join the field's text, while the
    /// take has committed nothing yet.
    fn join(&self, text: &str) -> &'static str {
        let join = !self.take_committed
            && self
                .before_cursor()
                .is_some_and(|before| needs_leading_space(before, text));
        if join {
            " "
        } else {
            ""
        }
    }

    /// Whether a text-input-v3 field is focused and listening to us.
    pub fn active(&self) -> bool {
        self.active && !self.unavailable
    }

    pub fn sensitive(&self) -> bool {
        self.on_target() && self.hidden
    }

    pub fn unavailable(&self) -> bool {
        self.unavailable
    }

    pub fn on_event(&mut self, event: Event) -> Vec<Request> {
        match event {
            Event::Activate => {
                self.pending_active = Some(true);
                // Activation resets the content type to its default.
                self.pending_hidden.get_or_insert(false);
            }
            Event::Surrounding { text, cursor } => {
                self.pending_surrounding = Some((text, cursor as usize));
            }
            Event::Deactivate => self.pending_active = Some(false),
            Event::ContentHidden(hidden) => self.pending_hidden = Some(hidden),
            Event::Unavailable => {
                self.unavailable = true;
                self.active = false;
                self.shown.clear();
            }
            Event::Done => {
                self.serial = self.serial.wrapping_add(1);
                let was_active = self.active;
                let was_here = self.on_target();
                let reactivated = self.pending_active == Some(true);
                let reported = self.pending_surrounding.is_some();
                if self.pending_surrounding.is_some() {
                    // The field said what it holds: nothing left to wait for.
                    self.awaiting_field = false;
                    self.probe_deadline = None;
                }
                if let Some(active) = self.pending_active.take() {
                    self.active = active;
                    self.awaiting_field = false;
                    self.probe_deadline = None;
                    // A (re)activation starts the field with no preedit: it
                    // is a fresh focus, maybe a different field.
                    self.lose_shown();
                    let owner = self.pending_owner.take().unwrap_or_default();
                    self.owner = if active { owner } else { Owner::Unknown };
                    self.fresh = active;
                    if self.pending_surrounding.is_none() {
                        self.surrounding = None;
                    }
                }
                if let Some(hidden) = self.pending_hidden.take() {
                    self.hidden = hidden;
                }
                if let Some(surrounding) = self.pending_surrounding.take() {
                    self.surrounding = Some(surrounding);
                }
                if !self.active && was_active {
                    self.lose_shown();
                }
                if !self.active {
                    self.surrounding = None;
                }
                if was_here && !self.on_target() {
                    self.focus_losses = self.focus_losses.saturating_add(1);
                }
                if reported && self.active() && self.silent.as_ref() == Some(&self.owner) {
                    self.silent = None;
                }
                self.note_receipt(reported, reactivated);
                // Chromium reports the field's text only when its
                // composition changes: show the invisible probe and wait,
                // at most PROBE_WAIT. Only while a take runs, and not in a
                // field that left the last probe unanswered.
                if reactivated
                    && !self.ended
                    && !self.hidden
                    && self.silent.as_ref() != Some(&self.owner)
                    && self.owed_here()
                    && self.raw_field().is_none()
                {
                    self.awaiting_field = true;
                    self.probing = true;
                    self.probed = Some(self.owner.clone());
                    self.probe_deadline = self.clock.map(|now| now + PROBE_WAIT);
                    return vec![
                        Request::Preedit(PROBE.to_string()),
                        Request::Commit(self.serial),
                    ];
                }
                if self.awaiting_field {
                    return Vec::new();
                }
                // The field's first report while our words show: what is
                // before the cursor is what was there before them.
                if reported
                    && self.base.is_none()
                    && !self.shown.is_empty()
                    && self.lost_here().is_none()
                {
                    self.base = self.field().map(|(before, _)| before.to_string());
                }
                // A field that comes back gets the newest words at once.
                if reactivated {
                    if let Some(text) = self.pending.take() {
                        self.stage(&text);
                    }
                }
                let kept = self.take_kept(reported && self.fresh);
                if reported {
                    self.fresh = false;
                }
                let probed = std::mem::take(&mut self.probing);
                let mut requests = self.sync();
                if let Some(len) = kept {
                    requests.retain(|r| !matches!(r, Request::Commit(_)));
                    requests.insert(0, Request::DeleteBefore(len));
                    requests.push(Request::Commit(self.serial));
                }
                // The probe goes, whatever is shown in its place.
                return self.unprobe(requests, probed);
            }
        }
        Vec::new()
    }

    /// The focused field's text before and after the cursor, when a field
    /// whose text may be read is focused (never a password field).
    pub fn field(&self) -> Option<(&str, &str)> {
        if !self.here() {
            return None;
        }
        self.raw_field()
    }

    /// [`field`](Self::field) for any window's field.
    fn raw_field(&self) -> Option<(&str, &str)> {
        if !self.active() || self.hidden {
            return None;
        }
        let (text, cursor) = self.surrounding.as_ref()?;
        let mut at = (*cursor).min(text.len());
        while !text.is_char_boundary(at) {
            at -= 1;
        }
        Some(text.split_at(at))
    }

    /// Show `text` as the preedit: all of it, or its tail past
    /// [`PREEDIT_MAX_BYTES`].
    pub fn set(&mut self, text: &str) -> Vec<Request> {
        self.pending = None;
        self.stage(text);
        self.sync()
    }

    /// Make `text` what the field is to show, without sending it.
    fn stage(&mut self, text: &str) {
        let join = self.join(text.trim_start());
        let room = PREEDIT_MAX_BYTES - join.len();
        self.text = format!("{join}{}", self.tail(text, room));
    }

    /// `text`, or its tail after "…" when it does not fit in `room` bytes.
    /// The tail starts at a word, and its start moves only when the tail
    /// outgrows the room, then by [`TAIL_STEP`].
    fn tail(&mut self, text: &str, room: usize) -> String {
        const MARK: usize = '\u{2026}'.len_utf8();
        let mut start = self.tail_start.min(text.len());
        if start == 0 && text.len() <= room {
            self.tail_start = 0;
            return text.to_string();
        }
        if text.len() - start + MARK > room {
            start = text.len() - (room - MARK - TAIL_STEP);
        }
        while !text.is_char_boundary(start) {
            start += 1;
        }
        if start > 0 && !text[..start].ends_with(char::is_whitespace) {
            if let Some(space) = text[start..].find(char::is_whitespace) {
                start += space;
            }
        }
        let body = text[start..].trim_start();
        start = text.len() - body.len();
        self.tail_start = start;
        if start == 0 {
            body.to_string()
        } else {
            format!("\u{2026}{body}")
        }
    }

    /// An empty commit, for a field that reports its text only in answer to
    /// one (Chromium flushes surrounding text when it receives a `done`).
    /// Nothing while a preedit is shown: its own commits do the asking.
    pub fn ask_field(&self) -> Vec<Request> {
        if self.on_target() && !self.hidden && self.shown.is_empty() && !self.awaiting_field {
            vec![Request::Commit(self.serial)]
        } else {
            Vec::new()
        }
    }

    /// Remove the preedit, and a probe the field kept at its cursor.
    pub fn clear(&mut self) -> Vec<Request> {
        self.text.clear();
        self.tail_start = 0;
        self.pending = None;
        self.next_send = None;
        self.warn_if_kept();
        let stray = self.active().then(|| self.probe_at_cursor()).flatten();
        let mut requests = if self.probing && self.active() {
            // The field still owes its answer; that answer still removes
            // what it kept, but the probe goes now.
            self.probing = false;
            vec![
                Request::Preedit(String::new()),
                Request::Commit(self.serial),
            ]
        } else {
            self.sync()
        };
        if let Some(len) = stray {
            tracing::info!(
                "Dictation preedit: the field kept the probe at its cursor; removing it"
            );
            self.forget_before_cursor(len as usize);
            requests.retain(|r| !matches!(r, Request::Commit(_)));
            requests.insert(0, Request::DeleteBefore(len));
            requests.push(Request::Commit(self.serial));
        }
        requests
    }

    /// The field lost us: what it showed (our words, or the probe) may stay
    /// in it as typed text.
    fn lose_shown(&mut self) {
        self.removal = None;
        let probing = std::mem::take(&mut self.probing);
        let shown = std::mem::take(&mut self.shown);
        let base = self.base.take();
        let new = if probing {
            PROBE.to_string()
        } else if !shown.is_empty() {
            shown
        } else {
            return;
        };
        let owner = self.owner.clone();
        let old = self
            .lost
            .iter()
            .rposition(|l| !l.stranded && l.owner == owner)
            .map(|i| self.lost.remove(i));
        let lost = match old {
            // It has said nothing since it lost us last time: it may hold
            // what it kept then, what it kept now, or both in turn.
            Some(old) if old.base.is_some() && (base.is_none() || base == old.base) => {
                let mut kept = old.kept.clone();
                for k in &old.kept {
                    kept.push(format!("{k}{new}"));
                }
                kept.push(new);
                kept.dedup();
                let over = kept.len().saturating_sub(MAX_KEPT);
                kept.drain(..over);
                Lost {
                    owner,
                    kept,
                    base: old.base,
                    unanswered: false,
                    stranded: false,
                }
            }
            _ if probing => return,
            _ => Lost {
                owner,
                kept: vec![new],
                base,
                unanswered: false,
                stranded: false,
            },
        };
        self.lost.push(lost);
        let over = self.lost.len().saturating_sub(MAX_LOST);
        self.lost.drain(..over);
    }

    fn warn_if_kept(&self) {
        if !self.lost.is_empty() && !self.active() {
            tracing::warn!(
                "Dictation preedit: the field lost focus while showing live text and may have kept it"
            );
        }
    }

    /// The byte length to delete before the cursor when the field turned our
    /// preedit into typed text: its text before the cursor is exactly the
    /// text it had when the preedit appeared, followed by that preedit.
    /// `fresh`: this is the field's first report since it took the focus.
    fn take_kept(&mut self, fresh: bool) -> Option<u32> {
        if !self.active() || self.hidden {
            return None;
        }
        let (before, after) = {
            let (before, after) = self.raw_field()?;
            (before.to_string(), after.len())
        };
        // A field the owner is using: text in it that reads like words a
        // field of this window was left holding is the owner's, typed or
        // pasted. Those words are not looked for any more.
        if !fresh {
            let owner = self.owner.clone();
            self.lost.retain(|l| {
                !(l.stranded && l.owner == owner && typed_toward(&before, l))
            });
        }
        let lost = self.lost_here();
        let stranded_here = self
            .lost
            .iter()
            .any(|l| l.stranded && l.owner == self.owner);
        // Another window's field with nothing of ours: its text is none of
        // the take's business. What was lost elsewhere stays to be removed
        // there.
        if lost.is_none() && !stranded_here && !self.here() {
            return None;
        }
        // A field reports at most 4000 bytes around its cursor: a longer
        // text comes cut at the front.
        let trimmed = before.len() + after >= MAX_STRING_BYTES;
        let mut kept = match lost {
            Some(i) => {
                let l = &self.lost[i];
                l.base
                    .as_deref()
                    .and_then(|base| kept_len(&before, base, &l.kept, trimmed))
            }
            None => self.base.as_deref().and_then(|base| {
                kept_len(&before, base, std::slice::from_ref(&self.shown), trimmed)
            }),
        };
        let mut from = lost.filter(|_| kept.is_some());
        // A field another one took over from, back and showing exactly its
        // text and the words it kept: only in its first report, before the
        // owner can have typed anything.
        if kept.is_none() && fresh {
            let found = self.lost.iter().enumerate().rev().find_map(|(i, l)| {
                if !l.stranded || l.owner != self.owner {
                    return None;
                }
                let base = l.base.as_deref()?;
                kept_len(&before, base, &l.kept, trimmed).map(|len| (i, len))
            });
            if let Some((i, len)) = found {
                kept = Some(len);
                from = Some(i);
            }
        }
        // The same text as when the last removal went out: a report sent
        // before the field applied it, or a removal it did not apply. Never
        // the first (the owner's text before them would go); once, when it
        // is old enough to be the field's own state.
        // Chromium may send an older report after a newer one (the page's
        // own update, made before the removal reached it, after the one it
        // predicts): within the window such a report is never acted on.
        let mut retry = false;
        if let Some(removal) = self.removal.as_mut() {
            if removal.before == before && kept.is_some() {
                let fresh = match (removal.at, self.clock) {
                    (Some(at), Some(now)) => now.saturating_duration_since(at) < REMOVAL_STALE,
                    _ => true,
                };
                if fresh {
                    return None;
                }
                if !removal.applied {
                    if removal.retried {
                        tracing::info!(
                            "Dictation preedit: the field still shows the words removed twice; leaving them"
                        );
                        removal.at = self.clock;
                        return None;
                    }
                    retry = true;
                }
            } else if removal.before != before {
                removal.applied = true;
            }
        }
        if let Some(len) = kept {
            tracing::info!(
                bytes = len,
                retry,
                "Dictation preedit: the field kept the live text as typed text; removing it"
            );
            self.kept_removed = self.kept_removed.saturating_add(1);
            self.removal = Some(Removal {
                before: before.clone(),
                at: self.clock,
                retried: retry,
                applied: false,
            });
            let len = len as u32;
            if let Some(i) = from {
                let gone = self.lost.remove(i);
                if gone.stranded {
                    self.stranded_removed = self.stranded_removed.saturating_add(1);
                } else {
                    self.note_keeper();
                }
                if self.here() {
                    self.base = gone.base;
                }
            }
            // The field has no preedit of ours now: show it again.
            self.shown.clear();
            return Some(len);
        }
        if let Some(i) = lost {
            let l = &self.lost[i];
            let unchanged = l.base.as_deref().is_some_and(|base| same_text(&before, base));
            // The words are there with the owner's own typing after them:
            // the same field, and nothing of it is removed.
            let typed_after = l.base.as_deref().is_some_and(|base| {
                before.strip_prefix(base).is_some_and(|rest| {
                    l.kept
                        .iter()
                        .any(|k| !k.is_empty() && starts_with_text(rest, k))
                })
            });
            let keeper = matches!(&self.owner, Owner::Window(w) if self.keepers.contains(w));
            // Neither the words nor only the text it had before them: another
            // field of the window (another composer), or the app changed this
            // one meanwhile. A field known to keep words that shows only its
            // old text is another field as well. Both look the same to an
            // input method when they hold the same text (two empty composers),
            // so the words stay in the pill for the rest of the take: no
            // further field is left holding them.
            let other_field = if unchanged { keeper } else { !typed_after };
            if matches!(self.owner, Owner::Window(_)) && l.base.is_some() && other_field {
                tracing::info!(
                    "Dictation preedit: another field of the window has the focus; what the first one kept is removed only if it comes back unchanged, and live text stays in the pill for the rest of the take"
                );
                self.lost[i].stranded = true;
                self.field_changed = true;
                self.field_changes = self.field_changes.saturating_add(1);
                if self.here() {
                    self.base = Some(before);
                }
                return None;
            }
            // Dropped, or another field of the same window: it starts over
            // from here. Said, so every "may have kept it" has its answer.
            tracing::info!(
                "Dictation preedit: the field did not keep the live text; nothing to remove"
            );
            self.lost.remove(i);
            if self.here() {
                self.base = Some(before);
            }
        }
        None
    }

    /// Replace the preedit with `text`, committed into the field.
    pub fn commit(&mut self, text: &str) -> (CommitOutcome, Vec<Request>) {
        self.commit_to(text, None)
    }

    /// [`commit`](Self::commit) into a field of `window` only (an earlier
    /// take's window, while this binding is already the next take's);
    /// `None`: the take's own window.
    pub fn commit_to(&mut self, text: &str, window: Option<&str>) -> (CommitOutcome, Vec<Request>) {
        if self.unavailable {
            return (CommitOutcome::Unavailable, Vec::new());
        }
        if !self.active || !self.owns(window) {
            self.text.clear();
            self.warn_if_kept();
            return (CommitOutcome::NotActive, Vec::new());
        }
        let joined = format!("{}{text}", self.join(text));
        if !text.is_empty() {
            self.take_committed = true;
        }
        let stray = self.probe_at_cursor();
        let mut requests = Vec::new();
        let mut first = true;
        for chunk in chunks(&joined) {
            if first {
                requests.push(Request::Preedit(String::new()));
                first = false;
            }
            requests.push(Request::CommitString(chunk.to_string()));
            requests.push(Request::Commit(self.serial));
        }
        if first && (!self.shown.is_empty() || self.probing || stray.is_some()) {
            requests.push(Request::Preedit(String::new()));
            requests.push(Request::Commit(self.serial));
        }
        if let Some(len) = stray {
            // A probe the field kept at its cursor goes in the same commit
            // (the protocol deletes before it inserts).
            tracing::info!(
                "Dictation preedit: the field kept the probe at its cursor; removing it"
            );
            self.forget_before_cursor(len as usize);
            requests.insert(0, Request::DeleteBefore(len));
        }
        if !joined.is_empty() {
            self.receipt = Receipt::Waiting;
            self.awaited = Some(Awaited {
                owner: self.owner.clone(),
                text: joined,
                best: 0,
                reports: 0,
            });
        }
        self.probing = false;
        self.awaiting_field = false;
        self.probe_deadline = None;
        self.pending = None;
        self.next_send = None;
        self.text.clear();
        self.tail_start = 0;
        self.shown.clear();
        if let Some(i) = self.lost_here() {
            self.lost.remove(i);
        }
        self.base = None;
        (CommitOutcome::Committed, requests)
    }

    fn sync(&mut self) -> Vec<Request> {
        if !self.on_target() || self.awaiting_field {
            return Vec::new();
        }
        let want = if self.hidden || self.field_changed {
            ""
        } else {
            self.text.as_str()
        };
        if want == self.shown {
            return Vec::new();
        }
        if want.is_empty() {
            self.base = None;
        } else if self.base.is_none() {
            self.base = self.field().map(|(before, _)| before.to_string());
        }
        self.shown = want.to_string();
        self.next_send = (!self.shown.is_empty())
            .then(|| self.clock.map(|now| now + preedit_pace(self.shown.len())))
            .flatten();
        vec![
            Request::Preedit(self.shown.clone()),
            Request::Commit(self.serial),
        ]
    }
}

/// The byte length of what follows `base` in `before`, when that is exactly
/// one of `candidates`: words the field kept of ours, and nothing typed
/// besides. A no-break space counts as a space (a contenteditable field turns
/// a space at an edge into one). A `trimmed` report (the field sends at most
/// 4000 bytes around its cursor) may start inside `base`: then what precedes
/// the candidate must be the end of `base`.
fn kept_len(before: &str, base: &str, candidates: &[String], trimmed: bool) -> Option<usize> {
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    let same = |a: &str, b: &str| a.chars().map(norm).eq(b.chars().map(norm));
    if let Some(rest) = before.strip_prefix(base) {
        if candidates.iter().any(|c| !c.is_empty() && same(rest, c)) {
            return Some(rest.len());
        }
    }
    if !trimmed {
        return None;
    }
    candidates.iter().filter(|c| !c.is_empty()).find_map(|c| {
        let cut = before.len().checked_sub(c.len())?;
        let (head, rest) = (before.get(..cut)?, before.get(cut..)?);
        (same(rest, c) && base.ends_with(head)).then_some(rest.len())
    })
}

/// `a` and `b` are the same text, a no-break space counting as a space.
fn same_text(a: &str, b: &str) -> bool {
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    a.chars().map(norm).eq(b.chars().map(norm))
}

/// `text` starts with `prefix`, a no-break space counting as a space.
fn starts_with_text(text: &str, prefix: &str) -> bool {
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    let mut t = text.chars().map(norm);
    prefix.chars().map(norm).all(|c| t.next() == Some(c))
}

/// `before` is the text `lost` was left at, followed by the start of (or all
/// of) one of the words it may hold: what typing or pasting them gives.
fn typed_toward(before: &str, lost: &Lost) -> bool {
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    let Some(rest) = lost.base.as_deref().and_then(|base| before.strip_prefix(base)) else {
        return false;
    };
    !rest.is_empty()
        && lost.kept.iter().any(|k| {
            let mut k = k.chars().map(norm);
            rest.chars().map(norm).all(|c| k.next() == Some(c))
        })
}

/// Characters at the end of `text` that `before` also ends with: how much of
/// a commit the field shows right before its cursor. A no-break space counts
/// as a space, as in [`kept_len`].
fn shown_tail(before: &str, text: &str) -> usize {
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    before
        .chars()
        .rev()
        .map(norm)
        .zip(text.chars().rev().map(norm))
        .take_while(|(a, b)| a == b)
        .count()
}

/// `text` in pieces of at most [`MAX_STRING_BYTES`], cut at char boundaries.
fn chunks(text: &str) -> impl Iterator<Item = &str> {
    let mut rest = text;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let mut end = rest.len().min(MAX_STRING_BYTES);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        let (head, tail) = rest.split_at(end);
        rest = tail;
        Some(head)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preedit(text: &str, serial: u32) -> Vec<Request> {
        vec![Request::Preedit(text.to_string()), Request::Commit(serial)]
    }

    fn activated() -> Ime {
        let mut ime = Ime::new();
        ime.on_event(Event::Activate);
        ime.on_event(Event::Done);
        ime
    }

    #[test]
    fn nothing_is_sent_before_the_compositor_activates_us() {
        let mut ime = Ime::new();
        assert!(ime.set("hello").is_empty());
        assert!(!ime.active());
        // Activation shows what was asked for meanwhile.
        assert!(
            ime.on_event(Event::Activate).is_empty(),
            "applies only at done"
        );
        assert_eq!(ime.on_event(Event::Done), preedit("hello", 1));
    }

    #[test]
    fn partials_update_the_preedit_and_skip_repeats() {
        let mut ime = activated();
        assert_eq!(ime.set("hel"), preedit("hel", 1));
        assert_eq!(ime.set("hello"), preedit("hello", 1));
        assert!(ime.set("hello").is_empty());
    }

    #[test]
    fn commit_replaces_the_preedit_with_the_final_text() {
        let mut ime = activated();
        ime.set("hello wold");
        let (outcome, requests) = ime.commit("Hello, world.");
        assert_eq!(outcome, CommitOutcome::Committed);
        assert_eq!(
            requests,
            vec![
                Request::Preedit(String::new()),
                Request::CommitString("Hello, world.".to_string()),
                Request::Commit(1),
            ]
        );
        // Nothing left to clear afterwards.
        assert!(ime.clear().is_empty());
    }

    #[test]
    fn empty_commit_only_clears_the_preedit() {
        let mut ime = activated();
        ime.set("hello");
        let (outcome, requests) = ime.commit("");
        assert_eq!(outcome, CommitOutcome::Committed);
        assert_eq!(requests, preedit("", 1));
    }

    #[test]
    fn cancel_clears_the_preedit() {
        let mut ime = activated();
        ime.set("hello");
        assert_eq!(ime.clear(), preedit("", 1));
        assert!(ime.clear().is_empty());
    }

    #[test]
    fn commit_without_a_focused_field_reports_not_active() {
        let mut ime = Ime::new();
        ime.set("hello");
        assert_eq!(ime.commit("hello"), (CommitOutcome::NotActive, Vec::new()));
        // The dropped text must not reappear if a field focuses later.
        ime.on_event(Event::Activate);
        assert!(ime.on_event(Event::Done).is_empty());
    }

    #[test]
    fn unavailable_disables_everything() {
        let mut ime = activated();
        ime.set("hello");
        assert!(ime.on_event(Event::Unavailable).is_empty());
        assert!(!ime.active());
        assert!(ime.set("hello world").is_empty());
        assert_eq!(ime.commit("x"), (CommitOutcome::Unavailable, Vec::new()));
    }

    #[test]
    fn focus_moving_to_another_field_carries_the_preedit_along() {
        let mut ime = activated();
        ime.set("hello");
        // Old field loses focus: it drops its own preedit, we send nothing.
        ime.on_event(Event::Deactivate);
        assert!(ime.on_event(Event::Done).is_empty());
        assert!(!ime.active());
        assert!(ime.set("hello there").is_empty());
        // New field focuses: it gets the current text.
        ime.on_event(Event::Activate);
        assert_eq!(ime.on_event(Event::Done), preedit("hello there", 3));
        // Commits carry the serial of the latest done.
        let (_, requests) = ime.commit("Hello there.");
        assert_eq!(requests.last(), Some(&Request::Commit(3)));
    }

    #[test]
    fn reactivation_of_the_same_field_resends_the_preedit() {
        let mut ime = activated();
        ime.set("hello");
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Activate);
        assert_eq!(ime.on_event(Event::Done), preedit("hello", 2));
    }

    fn surrounding(before: &str) -> Event {
        Event::Surrounding {
            text: before.to_string(),
            cursor: before.len() as u32,
        }
    }

    /// A field of window 0xa that took a commit reports its text: the
    /// receipt is how much of the commit (its joining space included) it
    /// shows before the cursor. One report already on its way without the
    /// commit is not the answer; the next one is.
    #[test]
    fn a_commit_s_receipt_is_what_the_field_shows_of_it() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        ime.on_event(Event::Activate);
        ime.on_event(surrounding("Notes"));
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Unknown, "nothing committed yet");

        ime.commit("and more words.");
        assert_eq!(ime.receipt(), Receipt::Waiting);
        ime.on_event(surrounding("Notes"));
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Waiting, "a stale report");
        ime.on_event(surrounding("Notes and more words."));
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Chars(" and more words.".len()));

        // A field that changed the end (an autocorrect) shows only the tail
        // after the change; after three reports that is the answer.
        ime.begin_take(Some("0xa".into()));
        ime.commit("teh end");
        for _ in 0..RECEIPT_REPORTS {
            ime.on_event(surrounding("Notes and more words. the end"));
            ime.on_event(Event::Done);
        }
        assert_eq!(ime.receipt(), Receipt::Chars(" end".len()));
    }

    /// Two fields in one window: the text went into the first, and the
    /// focus moved to the second before the first said what it holds. The
    /// second field's text is not the first's answer.
    #[test]
    fn a_second_field_of_the_window_is_not_the_first_one_s_receipt() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Done);
        ime.commit("hello");
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
        ime.on_event(Event::Activate);
        ime.on_event(surrounding("hello"));
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Unknown);
    }

    /// A field that never reports its text leaves the receipt waiting; the
    /// daemon's wait for it is bounded, and a password field is never read.
    #[test]
    fn a_field_that_reports_nothing_gives_no_receipt() {
        let mut ime = activated();
        ime.commit("hello");
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Waiting);
        ime.on_event(Event::ContentHidden(true));
        ime.on_event(surrounding("hello"));
        ime.on_event(Event::Done);
        assert_eq!(ime.receipt(), Receipt::Unknown);
    }

    /// A take showing `live` in a field whose text before the cursor is `base`.
    fn showing(base: &str, live: &str) -> Ime {
        let mut ime = Ime::new();
        ime.on_event(Event::Activate);
        ime.on_event(surrounding(base));
        ime.on_event(Event::Done);
        ime.set(live);
        ime
    }

    const LIVE: &str = "Also it's very weird";

    #[test]
    fn dictated_text_joins_the_field_with_a_space_only_where_one_is_missing() {
        let cases = [
            ("as well as in here.", "What is", true),
            ("word", "next", true),
            ("He said \"hi\"", "then", true),
            ("it's the dogs'", "bowl", true),
            ("Done. ", "Next", false),
            ("Done.\n", "Next", false),
            ("", "Start", false),
            ("call(", "x", false),
            ("a [", "b", false),
            ("say \"", "hi", false),
            ("(\"", "hi", false),
            ("\u{201C}", "hi", false),
            ("~/src/", "main", false),
            ("mail me@", "example", false),
            ("well-", "known", false),
            ("here.", ", and", false),
            ("here.", " What", false),
            ("here.", "", false),
            ("here.", "\u{2026}", false),
        ];
        for (before, text, want) in cases {
            assert_eq!(
                needs_leading_space(before, text),
                want,
                "{before:?} + {text:?}"
            );
        }
    }

    #[test]
    fn a_take_after_a_sentence_shows_and_commits_with_a_space() {
        let mut ime = showing("as well as in here.", "What is going on");
        assert_eq!(ime.shown, " What is going on");
        let (_, requests) = ime.commit("What is going on right now?");
        assert!(
            requests.contains(&Request::CommitString(
                " What is going on right now?".into()
            )),
            "{requests:?}"
        );
    }

    #[test]
    fn a_take_keeps_the_cleanups_own_space_and_case() {
        let mut ime = showing("in here.", "what is");
        let (_, requests) = ime.commit(" what is it?");
        assert!(requests.contains(&Request::CommitString(" what is it?".into())));
    }

    #[test]
    fn a_field_that_never_reported_its_text_gets_no_space() {
        let mut ime = activated();
        assert_eq!(ime.set("What"), preedit("What", 1));
        let (_, requests) = ime.commit("What now?");
        assert!(requests.contains(&Request::CommitString("What now?".into())));
    }

    #[test]
    fn the_space_appears_once_a_late_field_reports_its_text() {
        let mut ime = activated();
        ime.set("What");
        ime.on_event(surrounding("in here."));
        ime.on_event(Event::Done);
        assert_eq!(ime.set("What is"), preedit(" What is", 2));
    }

    #[test]
    fn only_the_takes_first_commit_joins() {
        let mut ime = showing("in here.", "wor");
        let (_, first) = ime.commit("wor");
        assert!(first.contains(&Request::CommitString(" wor".into())));
        ime.on_event(surrounding("in here. wor"));
        ime.on_event(Event::Done);
        let (_, second) = ime.commit("ld");
        assert!(
            second.contains(&Request::CommitString("ld".into())),
            "{second:?}"
        );
        ime.begin_take(None);
        let (_, next) = ime.commit("Next.");
        assert!(
            next.contains(&Request::CommitString(" Next.".into())),
            "{next:?}"
        );
    }

    #[test]
    fn a_long_takes_tail_keeps_its_joining_space() {
        let long = "word ".repeat(900);
        let ime = showing("here.", long.trim_end());
        assert!(ime.shown.starts_with(" \u{2026}"), "{:?}", &ime.shown[..8]);
    }

    fn removes_and_reshows(serial: u32) -> Vec<Request> {
        vec![
            Request::DeleteBefore(LIVE.len() as u32),
            Request::Preedit(LIVE.to_string()),
            Request::Commit(serial),
        ]
    }

    // Chromium keeps a preedit as typed text when its field loses focus; the
    // final commit then landed after that copy ("weirdAlso, it's very weird.").
    // Chromium 152 reports the field's text only after our next commit.
    #[test]
    fn a_preedit_kept_on_focus_loss_is_removed_once_the_field_reports_it() {
        let mut ime = showing("Done.\n\n", LIVE);
        ime.on_event(Event::Deactivate);
        assert!(ime.on_event(Event::Done).is_empty());
        ime.on_event(Event::Activate);
        assert_eq!(
            ime.on_event(Event::Done),
            preedit(PROBE, 3),
            "asks for the field's text with the invisible probe, not the words"
        );
        assert!(ime.set(LIVE).is_empty(), "still waiting for the field");
        ime.on_event(surrounding(&format!("Done.\n\n{LIVE}")));
        assert_eq!(ime.on_event(Event::Done), removes_and_reshows(4));
        let (_, requests) = ime.commit("Also, it's very weird.");
        assert!(!requests
            .iter()
            .any(|r| matches!(r, Request::DeleteBefore(_))));
    }

    // Chrome 158 sends the field's text with the activation.
    #[test]
    fn a_preedit_kept_on_focus_loss_is_removed_when_reported_at_activation() {
        let mut ime = showing("Done.\n\n", LIVE);
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
        ime.on_event(Event::Activate);
        ime.on_event(surrounding(&format!("Done.\n\n{LIVE}")));
        assert_eq!(ime.on_event(Event::Done), removes_and_reshows(3));
    }

    // A click in the field or a page shortcut commits the composition with no
    // deactivation at all.
    #[test]
    fn a_preedit_the_field_committed_in_place_is_removed() {
        let mut ime = showing("Done. ", LIVE);
        ime.on_event(surrounding(&format!("Done. {LIVE}")));
        assert_eq!(ime.on_event(Event::Done), removes_and_reshows(2));
    }

    // Chromium 152 sends its text only in answer to a commit: with no preedit
    // (`read_field`), an empty one asks for it.
    #[test]
    fn a_field_is_asked_for_its_text_only_while_nothing_is_shown() {
        let mut ime = activated();
        assert_eq!(ime.ask_field(), vec![Request::Commit(1)]);
        ime.set("hello");
        assert!(ime.ask_field().is_empty(), "the preedit's own commits ask");
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
        assert!(ime.ask_field().is_empty(), "no field");
    }

    #[test]
    fn a_field_still_showing_the_preedit_is_left_alone() {
        let mut ime = showing("Done. ", LIVE);
        ime.on_event(surrounding("Done. "));
        assert!(ime.on_event(Event::Done).is_empty());
    }

    // Text that merely ends with the same words, or another field, is the
    // user's own: nothing is deleted.
    #[test]
    fn text_that_only_ends_like_the_preedit_is_never_deleted() {
        for field in [LIVE.to_string(), format!("Other text. {LIVE}")] {
            let mut ime = showing("Done. ", LIVE);
            ime.on_event(Event::Deactivate);
            ime.on_event(Event::Done);
            ime.on_event(Event::Activate);
            ime.on_event(surrounding(&field));
            assert_eq!(ime.on_event(Event::Done), preedit(LIVE, 3), "{field:?}");
        }
    }

    #[test]
    fn password_fields_never_show_the_preedit_but_still_take_the_commit() {
        let mut ime = Ime::new();
        ime.set("secret");
        ime.on_event(Event::Activate);
        ime.on_event(Event::ContentHidden(true));
        assert!(ime.on_event(Event::Done).is_empty());
        assert!(ime.set("secret words").is_empty());
        let (outcome, requests) = ime.commit("secret words");
        assert_eq!(outcome, CommitOutcome::Committed);
        assert!(requests.contains(&Request::CommitString("secret words".to_string())));
        // A later field of normal type shows text again.
        ime.on_event(Event::Activate);
        ime.on_event(Event::Done);
        assert_eq!(ime.set("visible"), preedit("visible", 2));
    }

    #[test]
    fn the_field_text_is_read_at_done_and_never_from_password_fields() {
        let mut ime = activated();
        ime.on_event(Event::Surrounding {
            text: "héllo world".into(),
            cursor: 6,
        });
        assert_eq!(ime.field(), None, "applies only at done");
        ime.on_event(Event::Done);
        assert_eq!(ime.field(), Some(("héllo", " world")));
        // A cursor inside a character is clamped back to its start.
        ime.on_event(Event::Surrounding {
            text: "é".into(),
            cursor: 1,
        });
        ime.on_event(Event::Done);
        assert_eq!(ime.field(), Some(("", "é")));
        ime.on_event(Event::ContentHidden(true));
        ime.on_event(Event::Done);
        assert_eq!(ime.field(), None);
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
        ime.on_event(Event::Activate);
        ime.on_event(Event::Done);
        assert_eq!(
            ime.field(),
            None,
            "a new focus starts with no text until the field sends it"
        );
    }

    fn shown(requests: &[Request]) -> &str {
        match requests.first() {
            Some(Request::Preedit(text)) => text,
            other => panic!("expected a preedit, got {other:?}"),
        }
    }

    #[test]
    fn a_long_take_shows_its_tail_from_a_word_start() {
        let mut ime = activated();
        let words: Vec<String> = (0..1000).map(|i| format!("word{i}")).collect();
        let take = words.join(" ");
        let requests = ime.set(&take);
        let tail = shown(&requests);
        assert!(tail.len() <= PREEDIT_MAX_BYTES, "{}", tail.len());
        let body = tail.strip_prefix('\u{2026}').expect("marked as cut");
        assert!(take.ends_with(body));
        assert!(
            take.contains(&format!(" {body}")),
            "starts at a word: {body}"
        );

        // The whole take still goes into the field at the end.
        let (_, requests) = ime.commit(&take);
        let committed: String = requests
            .iter()
            .filter_map(|r| match r {
                Request::CommitString(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(committed, take);
    }

    #[test]
    fn the_tail_start_moves_every_few_words_not_on_every_update() {
        let mut ime = activated();
        let words: Vec<String> = (0..2000).map(|i| format!("word{i}")).collect();
        let mut starts = Vec::new();
        for n in 1..=words.len() {
            let requests = ime.set(&words[..n].join(" "));
            let body = shown(&requests).trim_start_matches('\u{2026}').to_string();
            let first = body.split(' ').next().unwrap().to_string();
            if starts.last() != Some(&first) {
                starts.push(first);
            }
        }
        // About 975 bytes (~130 of these words) between moves.
        assert!(starts.len() < words.len() / 100, "{} moves", starts.len());
    }

    #[test]
    fn a_new_take_starts_showing_from_its_first_word() {
        let mut ime = activated();
        ime.set(&"long take ".repeat(500));
        ime.commit("Long take.");
        assert_eq!(ime.set("next"), preedit("next", 1));
        ime.set(&"another long take ".repeat(300));
        ime.clear();
        assert_eq!(ime.set("again"), preedit("again", 1));
    }

    #[test]
    fn a_revised_take_keeps_a_word_aligned_tail() {
        let mut ime = activated();
        let take = "alpha beta gamma delta ".repeat(200);
        ime.set(&take);
        // The final pass rewrites the take: the old cut lands mid-word.
        let revised = "Alpha, beta; gamma! delta? ".repeat(200);
        let requests = ime.set(&revised);
        let body = shown(&requests).trim_start_matches('\u{2026}');
        assert!(revised.ends_with(body));
        assert!(revised.contains(&format!(" {body}")), "{body}");
    }

    #[test]
    fn long_text_is_shown_by_its_tail_and_committed_in_pieces() {
        let mut ime = activated();
        let long = "é".repeat(MAX_STRING_BYTES); // 2 bytes each
        let requests = ime.set(&long);
        let Request::Preedit(shown) = &requests[0] else {
            panic!("expected a preedit, got {requests:?}");
        };
        assert!(shown.len() <= MAX_STRING_BYTES);
        assert!(shown.starts_with('…'));
        assert!(long.ends_with(shown.trim_start_matches('…')));

        let (_, requests) = ime.commit(&long);
        let committed: String = requests
            .iter()
            .filter_map(|r| match r {
                Request::CommitString(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(committed, long);
        assert!(requests.iter().all(|r| match r {
            Request::CommitString(s) | Request::Preedit(s) => s.len() <= MAX_STRING_BYTES,
            Request::Commit(_) | Request::DeleteBefore(_) => true,
        }));
        assert_eq!(
            requests
                .iter()
                .filter(|r| matches!(r, Request::Commit(_)))
                .count(),
            2
        );
    }

    fn activated_in(ime: &mut Ime, owner: &str) -> Vec<Request> {
        ime.on_event(Event::Activate);
        ime.place(if owner == "panel" {
            Owner::Panel
        } else {
            Owner::Window(owner.into())
        });
        ime.on_event(Event::Done)
    }

    fn leave(ime: &mut Ime) {
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
    }

    #[test]
    fn another_windows_field_never_shows_or_takes_the_takes_words() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activated_in(&mut ime, "0xa");
        assert_eq!(ime.set("hello"), preedit("hello", 1));
        leave(&mut ime);
        assert!(activated_in(&mut ime, "0xb").is_empty());
        assert!(ime.set("hello there").is_empty());
        assert!(!ime.on_target());
        assert!(ime.field().is_none(), "another window's text was read");
        assert_eq!(
            ime.commit("Hello there."),
            (CommitOutcome::NotActive, Vec::new())
        );
    }

    #[test]
    fn a_panel_field_is_never_the_takes() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        ime.set("hello");
        assert!(activated_in(&mut ime, "panel").is_empty());
        assert!(!ime.sensitive());
    }

    #[test]
    fn words_kept_in_the_takes_field_are_removed_only_there() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Surrounding {
            text: "Hi ".into(),
            cursor: 3,
        });
        ime.on_event(Event::Done);
        ime.set("hello");
        leave(&mut ime);
        assert!(ime.lost_pending());
        // Another window whose field reads exactly like the kept text.
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xb".into()));
        ime.on_event(Event::Surrounding {
            text: "Hi hello".into(),
            cursor: 8,
        });
        let other = ime.on_event(Event::Done);
        assert!(
            !other.iter().any(|r| matches!(r, Request::DeleteBefore(_))),
            "deleted text in another window: {other:?}"
        );
        assert!(ime.lost_pending());
        leave(&mut ime);
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Surrounding {
            text: "Hi hello".into(),
            cursor: 8,
        });
        let back = ime.on_event(Event::Done);
        assert_eq!(back[0], Request::DeleteBefore(5));
        assert!(!ime.lost_pending());
        assert!(ime.ready());
    }

    #[test]
    fn words_kept_by_the_last_take_are_removed_when_its_window_comes_back() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Surrounding {
            text: String::new(),
            cursor: 0,
        });
        ime.on_event(Event::Done);
        ime.set("hello");
        leave(&mut ime);
        ime.clear();
        ime.begin_take(Some("0xb".into()));
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::Surrounding {
            text: "hello".into(),
            cursor: 5,
        });
        let back = ime.on_event(Event::Done);
        assert_eq!(back.first(), Some(&Request::DeleteBefore(5)));
    }

    #[test]
    fn a_field_still_owing_its_text_is_not_ready() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activated_in(&mut ime, "0xa");
        ime.on_event(Event::Surrounding {
            text: String::new(),
            cursor: 0,
        });
        ime.on_event(Event::Done);
        ime.set("hello");
        leave(&mut ime);
        // Chromium: no text until it is asked with a commit.
        activated_in(&mut ime, "0xa");
        assert!(!ime.ready(), "ready before the kept words were looked at");
        ime.on_event(Event::Surrounding {
            text: "hello".into(),
            cursor: 5,
        });
        ime.on_event(Event::Done);
        assert!(ime.ready());
    }

    fn activate_with(ime: &mut Ime, owner: &str, text: &str) -> Vec<Request> {
        ime.on_event(Event::Activate);
        ime.place(Owner::Window(owner.into()));
        ime.on_event(Event::Surrounding {
            text: text.into(),
            cursor: text.len() as u32,
        });
        ime.on_event(Event::Done)
    }

    #[test]
    fn two_takes_in_two_windows_each_keep_their_own_kept_words() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set("first");
        leave(&mut ime);
        ime.clear();
        // Take 2 in window B, while take 1's text is still on its way.
        ime.begin_take(Some("0xb".into()));
        activate_with(&mut ime, "0xb", "");
        assert_eq!(ime.set("second"), preedit("second", ime.serial));
        leave(&mut ime);
        // Take 1's visit to A: A kept "first"; B kept "second".
        let in_a = activate_with(&mut ime, "0xa", "first");
        assert_eq!(in_a.first(), Some(&Request::DeleteBefore(5)));
        assert_eq!(ime.ready_owner(), Some(&Owner::Window("0xa".into())));
        assert_eq!(
            ime.commit("First."),
            (CommitOutcome::NotActive, Vec::new()),
            "take 2's commit went into A"
        );
        let (outcome, requests) = ime.commit_to("First.", Some("0xa"));
        assert_eq!(outcome, CommitOutcome::Committed);
        assert!(requests.contains(&Request::CommitString("First.".into())));
        leave(&mut ime);
        // Back in B: its kept words go, take 2's words show again.
        ime.set("second take");
        let in_b = activate_with(&mut ime, "0xb", "second");
        assert_eq!(in_b.first(), Some(&Request::DeleteBefore(6)));
        assert!(in_b.contains(&Request::Preedit("second take".into())));
        assert!(!ime.lost_pending());
    }

    /// A Chromium (T3 Code) composer as the input method sees it: it keeps
    /// the composition as typed text when it loses focus, reports its text
    /// (without the composition) only when the composition changes, and
    /// applies each commit in the protocol's order.
    struct Chromium {
        before: String,
        /// The empty composer reports two bytes after the cursor ("surrounding
        /// text len=2 cursor=0" all through the 19:33 take).
        after: String,
        composing: String,
        /// Requests since the last `commit`.
        pending: Vec<Request>,
        /// The composition changed since the field last reported.
        changed: bool,
        /// Reports nothing at all (Chromium after it reset the input method
        /// and re-enabled without its text, 2026-12-03 20:17:43).
        silent: bool,
        /// Ignores the next deletion (Chromium clamps it to a stale view of
        /// its text right after a refocus).
        drop_next_delete: bool,
    }

    impl Chromium {
        fn new(before: &str) -> Self {
            Self {
                before: before.into(),
                after: "\n\n".into(),
                composing: String::new(),
                pending: Vec::new(),
                changed: false,
                silent: false,
                drop_next_delete: false,
            }
        }

        fn apply(&mut self, requests: Vec<Request>) {
            for r in requests {
                if let Request::Commit(_) = r {
                    let mut preedit = None;
                    let mut delete = 0;
                    let mut commit = String::new();
                    for p in self.pending.drain(..) {
                        match p {
                            Request::Preedit(t) => preedit = Some(t),
                            Request::DeleteBefore(n) => delete = n as usize,
                            Request::CommitString(t) => commit.push_str(&t),
                            Request::Commit(_) => {}
                        }
                    }
                    // 1. the preedit goes, 2. delete, 3. commit, 5. new preedit.
                    // An empty commit changes nothing, and gets no answer.
                    if delete > 0 && std::mem::take(&mut self.drop_next_delete) {
                        delete = 0;
                    }
                    let was = (self.before.clone(), std::mem::take(&mut self.composing));
                    let keep = self.before.len() - delete;
                    assert!(self.before.is_char_boundary(keep));
                    self.before.truncate(keep);
                    self.before.push_str(&commit);
                    // An unset preedit is an empty one.
                    self.composing = preedit.unwrap_or_default();
                    self.changed |= (self.before.clone(), self.composing.clone()) != was;
                } else {
                    self.pending.push(r);
                }
            }
        }

        /// Chromium on blur: the composition becomes typed text.
        fn blur(&mut self) {
            let kept = std::mem::take(&mut self.composing);
            self.before.push_str(&kept);
        }

        /// What the field reports after a change, if anything changed.
        fn report(&mut self) -> Option<Event> {
            if self.silent {
                return None;
            }
            std::mem::take(&mut self.changed).then(|| Event::Surrounding {
                text: format!("{}{}", self.before, self.after),
                cursor: self.before.len() as u32,
            })
        }

        /// Text a reader sees: what is typed, plus the composition.
        fn typed(&self) -> String {
            format!("{}{}", self.before, self.after)
        }
    }

    /// One round trip: what the binding sent reaches the field, and the
    /// field answers (with its text when its composition changed).
    fn exchange(ime: &mut Ime, field: &mut Chromium, requests: Vec<Request>) {
        let mut requests = requests;
        while !requests.is_empty() {
            field.apply(requests);
            requests = match field.report() {
                Some(text) => {
                    ime.on_event(text);
                    ime.on_event(Event::ContentHidden(false));
                    ime.on_event(Event::Done)
                }
                None => Vec::new(),
            };
        }
    }

    fn come_back(ime: &mut Ime, field: &mut Chromium, window: &str) {
        ime.on_event(Event::Activate);
        ime.on_event(Event::ContentHidden(false));
        ime.place(Owner::Window(window.into()));
        let requests = ime.on_event(Event::Done);
        exchange(ime, field, requests);
    }

    fn go_away(ime: &mut Ime, field: &mut Chromium) {
        field.blur();
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::ContentHidden(false));
        assert!(ime.on_event(Event::Done).is_empty());
    }

    /// The live words of a long take, `n` words.
    fn long_take(n: usize) -> String {
        (0..n)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The take of 2026-12-02 19:32:56 in T3 Code: a long take (then showing
    /// a "…" tail; now all its words), a screenshot mid-take (Deactivate, Activate 8 ms later, the
    /// field reporting no text), twice, then the final pass delivered. The
    /// field kept the tail as typed text each time; none of it may stay, the
    /// words must be visible somewhere all along, and the text lands once.
    #[test]
    fn the_1933_screenshot_mid_take_leaves_no_residue_and_the_words_stay_visible() {
        const T3: &str = "0x55d0c0a1b2c0";
        for delivery in ["commit", "paste"] {
            let mut field = Chromium::new("");
            let mut ime = Ime::new();
            ime.begin_take(Some(T3.into()));
            // The composer activates with no text reported.
            come_back(&mut ime, &mut field, T3);
            for n in [3, 20, 60, 90] {
                let requests = ime.set(&long_take(n));
                exchange(&mut ime, &mut field, requests);
            }
            assert_eq!(field.composing, long_take(90), "{delivery}");
            assert!(ime.words_in_field());

            for (shot, n) in [(1, 100), (2, 110)] {
                go_away(&mut ime, &mut field);
                assert!(!field.before.is_empty(), "Chromium kept the tail");
                assert!(!ime.words_in_field(), "away: the words are the pill's");
                // Words keep coming while the screenshot tool has focus.
                assert!(ime.set(&long_take(n)).is_empty());
                come_back(&mut ime, &mut field, T3);
                assert_eq!(field.before, "", "shot {shot}: residue left ({delivery})");
                assert_eq!(field.composing, long_take(n), "shot {shot}");
                assert!(ime.words_in_field(), "back: the words are the field's");
                assert!(ime.ready());
            }
            assert_eq!(ime.focus_counts(), (2, 2));

            let final_text = "Word zero, word one. The final pass.";
            match delivery {
                "commit" => {
                    let (outcome, requests) = ime.commit(final_text);
                    assert_eq!(outcome, CommitOutcome::Committed);
                    exchange(&mut ime, &mut field, requests);
                }
                _ => {
                    // Paste mode: the preedit is cleared, then ctrl+v.
                    let requests = ime.clear();
                    exchange(&mut ime, &mut field, requests);
                    field.before.push_str(final_text);
                }
            }
            assert_eq!(field.composing, "");
            assert_eq!(field.typed(), format!("{final_text}\n\n"), "{delivery}");
        }
    }

    /// The same screenshot, but the field reports nothing even for the
    /// probe: the words stay in the pill, and a delivery would know the
    /// field is still settling.
    #[test]
    fn a_field_that_never_answers_keeps_the_words_in_the_pill() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set("hello there");
        leave(&mut ime);
        assert_eq!(activated_in(&mut ime, "0xa"), preedit(PROBE, 3));
        assert!(ime.set("hello there again").is_empty());
        assert!(!ime.words_in_field());
        assert!(ime.settling());
        assert!(!ime.ready());
        // The take ends: the probe goes, and the field still owes its answer.
        assert_eq!(ime.clear(), preedit("", 3));
        assert!(ime.lost_pending());
    }

    /// Focus left again before the field answered the probe: the field may
    /// hold the old words and the probe after them. Both go.
    #[test]
    fn words_and_probe_kept_by_a_second_blur_are_removed_together() {
        let mut field = Chromium::new("Note: ");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("first words");
        exchange(&mut ime, &mut field, requests);
        let requests = ime.set("first words here");
        exchange(&mut ime, &mut field, requests);
        go_away(&mut ime, &mut field);
        // Back, the probe shows, and focus leaves before the field answers.
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        field.apply(ime.on_event(Event::Done));
        field.changed = false;
        go_away(&mut ime, &mut field);
        assert_eq!(field.before, format!("Note: first words here{PROBE}"));
        ime.set("first words here and more");
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "Note: ");
        assert_eq!(field.composing, "first words here and more");
    }

    /// Text the owner typed while the words were away is theirs: the kept
    /// words are not removed when anything else is in the field with them.
    #[test]
    fn kept_words_with_the_owners_typing_after_them_stay() {
        let mut field = Chromium::new("");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for t in ["one", "one two"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut field, requests);
        }
        go_away(&mut ime, &mut field);
        field.before.push_str(" typed by hand");
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "one two typed by hand");
        assert!(!ime.lost_pending());
        assert!(ime.words_in_field());
    }

    /// A field that drops the composition on blur (GTK, Firefox) answers the
    /// probe with its own text: nothing is deleted.
    #[test]
    fn a_field_that_dropped_the_words_loses_nothing() {
        let mut field = Chromium::new("Mine. ");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for t in ["one", "one two"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut field, requests);
        }
        field.composing.clear();
        ime.on_event(Event::Deactivate);
        ime.on_event(Event::Done);
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "Mine. ");
        assert_eq!(field.composing, "one two");
    }

    /// A contenteditable field may keep a space at the edge of the words as
    /// a no-break space: still exactly the words, and removed by its bytes.
    #[test]
    fn kept_words_with_a_no_break_space_are_still_removed() {
        let mut ime = showing("Done.", "next words");
        assert_eq!(ime.shown, " next words");
        leave(&mut ime);
        ime.on_event(Event::Activate);
        let kept = "Done.\u{a0}next words";
        ime.on_event(surrounding(kept));
        let requests = ime.on_event(Event::Done);
        assert_eq!(
            requests[0],
            Request::DeleteBefore(("\u{a0}next words").len() as u32)
        );
    }

    // ---- 2026-12-03: the owner's report on live text in the field ----

    use std::time::{Duration, Instant};

    /// A take's live words, `bytes` long or a little more; a longer one
    /// starts with a shorter one, as a take grows.
    fn take_of(bytes: usize) -> String {
        let mut s = String::new();
        let mut i = 0;
        while s.len() < bytes {
            if !s.is_empty() {
                s.push(' ');
            }
            s.push_str(&format!("word{i}"));
            i += 1;
        }
        s
    }

    fn report_now(ime: &mut Ime, before: &str, after: &str) -> Vec<Request> {
        ime.on_event(Event::Surrounding {
            text: format!("{before}{after}"),
            cursor: before.len() as u32,
        });
        ime.on_event(Event::ContentHidden(false));
        ime.on_event(Event::Done)
    }

    /// Problem 1: a three-minute take (about 3,800 bytes) shows every word
    /// in the field, and never the "…".
    #[test]
    fn a_three_minute_take_shows_every_word_and_no_ellipsis() {
        let mut field = Chromium::new("");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for bytes in (40..=3800).step_by(40) {
            let text = take_of(bytes);
            let requests = ime.set(&text);
            exchange(&mut ime, &mut field, requests);
            assert_eq!(field.composing, text, "at {bytes} bytes");
        }
        assert!(!field.composing.contains('\u{2026}'));
    }

    /// Past the protocol's limit the field shows as much of the take as one
    /// message holds, from a word start, and the start moves in big steps.
    #[test]
    fn past_the_protocol_limit_the_field_keeps_a_long_tail_that_moves_rarely() {
        let mut ime = activated();
        let mut starts: Vec<usize> = Vec::new();
        for bytes in (3700..=12000).step_by(20) {
            let text = take_of(bytes);
            let requests = ime.set(&text);
            let Some(Request::Preedit(shown)) = requests.first().cloned() else {
                continue;
            };
            assert!(shown.len() <= MAX_STRING_BYTES, "{}", shown.len());
            if text.len() <= MAX_STRING_BYTES {
                assert_eq!(shown, text);
                continue;
            }
            let body = shown.trim_start_matches('\u{2026}');
            assert!(shown.starts_with('\u{2026}'));
            assert!(text.ends_with(body));
            assert!(body.starts_with("word"), "from a word start");
            assert!(body.len() >= MAX_STRING_BYTES / 2, "{}", body.len());
            let start = text.len() - body.len();
            if starts.last() != Some(&start) {
                starts.push(start);
            }
        }
        // 8,000 bytes past the limit (about six more minutes of speech).
        assert!(starts.len() <= 10, "the start moved {} times", starts.len());
    }

    /// Problem 1, cost: a long preview reaches the field at most as often as
    /// its length allows, and the newest words always arrive.
    #[test]
    fn long_live_text_is_paced_by_its_length_and_the_newest_words_arrive() {
        let t0 = Instant::now();
        let mut ime = activated();
        let mut sends: Vec<(Duration, usize)> = Vec::new();
        let mut text = String::new();
        let mut step = 0u64;
        let mut bytes = 20;
        while bytes <= 3800 || !step.is_multiple_of(8) {
            let now = t0 + Duration::from_millis(40 * step);
            ime.at(now);
            let mut requests = Vec::new();
            if step.is_multiple_of(8) && bytes <= 3800 {
                text = take_of(bytes);
                bytes += 18;
                requests.extend(ime.set_at(&text));
            }
            requests.extend(ime.tick());
            for r in &requests {
                if let Request::Preedit(t) = r {
                    sends.push((now - t0, t.len()));
                }
            }
            step += 1;
        }
        // Drain what is still due.
        for extra in 1..=40u64 {
            ime.at(t0 + Duration::from_millis(40 * (step + extra)));
            for r in ime.tick() {
                if let Request::Preedit(t) = r {
                    sends.push((Duration::from_millis(40 * (step + extra)), t.len()));
                }
            }
        }
        assert_eq!(
            sends.last().map(|s| s.1),
            Some(text.len()),
            "the newest words arrive"
        );
        for pair in sends.windows(2) {
            let gap = pair[1].0 - pair[0].0;
            let len = pair[1].1;
            if len < 1200 {
                assert!(
                    gap <= Duration::from_millis(320),
                    "short text is not held: {gap:?} at {len}"
                );
            }
            assert!(
                gap >= preedit_pace(len).saturating_sub(Duration::from_millis(40)),
                "{gap:?} at {len}"
            );
        }
        let late: Vec<_> = sends.iter().filter(|s| s.1 > 3000).collect();
        assert!(late.len() >= 2);
        for pair in late.windows(2) {
            assert!(pair[1].0 - pair[0].0 >= Duration::from_millis(400));
        }
    }

    /// Problem 2: the field came back owing what it kept and never answers
    /// the probe. The words show again within 300 ms, and what it kept is
    /// still removed when it does answer later.
    #[test]
    fn a_field_that_never_answers_the_probe_gets_the_words_back_within_300_ms() {
        let t0 = Instant::now();
        let mut field = Chromium::new("Note: ");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for t in ["first words", "first words here"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut field, requests);
        }
        go_away(&mut ime, &mut field);
        field.silent = true;
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.composing, PROBE);
        assert!(ime.set("first words here and more").is_empty());
        ime.at(t0 + Duration::from_millis(100));
        assert!(ime.tick().is_empty());
        assert!(ime
            .deadline()
            .is_some_and(|d| d <= t0 + Duration::from_millis(300)));
        ime.at(t0 + Duration::from_millis(300));
        let requests = ime.tick();
        exchange(&mut ime, &mut field, requests);
        assert_eq!(field.composing, "first words here and more");
        assert!(ime.words_in_field());
        assert!(!ime.settling());
        assert!(ime.ready(), "a delivery does not wait for it any longer");
        // It answers with its next report: what it kept goes, once.
        field.silent = false;
        field.changed = true;
        let requests = ime.set("first words here and more words");
        exchange(&mut ime, &mut field, requests);
        assert_eq!(field.before, "Note: ");
        assert_eq!(field.composing, "first words here and more words");
        assert_eq!(ime.focus_counts(), (1, 1));
    }

    /// A field that left the probe unanswered is not probed again while it
    /// stays silent: the words show at once when it comes back.
    #[test]
    fn a_silent_field_is_not_probed_again() {
        let t0 = Instant::now();
        let mut field = Chromium::new("");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("one two");
        exchange(&mut ime, &mut field, requests);
        field.composing.clear();
        field.silent = true;
        go_away(&mut ime, &mut field);
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.composing, PROBE);
        ime.at(t0 + Duration::from_millis(300));
        let requests = ime.tick();
        exchange(&mut ime, &mut field, requests);
        assert_eq!(field.composing, "one two");
        go_away(&mut ime, &mut field);
        ime.set("one two three");
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.composing, "one two three");
        assert!(!field.typed().contains(PROBE));
    }

    /// Problem 3, the take of 2026-12-03 20:17:43 in T3 Code: Chromium reset
    /// the input method mid-take (the words went, no report after), the
    /// probe waited, the text was pasted at the stop, and when T3 got the
    /// keyboard back from a panel the lingering binding showed the probe
    /// again, after the pasted text. Sending the message committed it.
    #[test]
    fn the_2017_take_never_leaves_the_probe_in_the_sent_message() {
        const T3: &str = "0x55d0c0a1b2c0";
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let mut field = Chromium::new("");
        let mut ime = Ime::new();
        ime.at(ms(0));
        ime.begin_take(Some(T3.into()));
        come_back(&mut ime, &mut field, T3);
        for n in [3, 20, 40] {
            let requests = ime.set(&long_take(n));
            exchange(&mut ime, &mut field, requests);
        }
        // Chromium resets: the composition goes, and nothing is reported.
        let mut at = 1000;
        for _ in 0..4 {
            field.composing.clear();
            field.silent = true;
            ime.at(ms(at));
            go_away(&mut ime, &mut field);
            come_back(&mut ime, &mut field, T3);
            at += 1500;
            ime.at(ms(at));
            let requests = ime.tick();
            exchange(&mut ime, &mut field, requests);
        }
        // The stop: the paste profile clears the preedit, then pastes.
        let requests = ime.clear();
        exchange(&mut ime, &mut field, requests);
        assert_eq!(field.composing, "");
        field.before.push_str("The final text.");
        ime.end_take(true);
        // 20:18:08 a panel takes the keys, 20:18:10 T3 has them back.
        at += 14_000;
        ime.at(ms(at));
        field.blur();
        leave(&mut ime);
        activated_in(&mut ime, "panel");
        leave(&mut ime);
        come_back(&mut ime, &mut field, T3);
        ime.at(ms(at + 13_000));
        let requests = ime.tick();
        exchange(&mut ime, &mut field, requests);
        // 20:18:23 the owner sends the message: the composition is committed.
        field.blur();
        assert_eq!(field.before, "The final text.");
        assert!(!field.typed().contains(PROBE));
    }

    /// Problem 3, at delivery: a probe the field kept right at the cursor
    /// goes in the same commit as the text.
    #[test]
    fn a_probe_kept_at_the_cursor_goes_with_the_delivery() {
        let t0 = Instant::now();
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "Hi. ");
        ime.set("words");
        leave(&mut ime);
        // Back with nothing reported: the probe; focus bounces before an answer.
        assert_eq!(activated_in(&mut ime, "0xa"), preedit(PROBE, 3));
        leave(&mut ime);
        assert_eq!(
            activated_in(&mut ime, "0xa").first(),
            Some(&Request::Preedit(PROBE.into()))
        );
        // The owner typed between, so the kept words are theirs to keep, but
        // the probe is at the cursor.
        report_now(&mut ime, &format!("Hi. words typed{PROBE}"), "\n");
        let (_, requests) = ime.commit("Final.");
        assert_eq!(
            requests.first(),
            Some(&Request::DeleteBefore(PROBE.len() as u32))
        );
        assert!(
            requests.contains(&Request::CommitString(" Final.".into()))
                || requests.contains(&Request::CommitString("Final.".into()))
        );
        // Also when the take ends by a paste: the probe goes with the clear.
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "Hi. ");
        ime.set("words");
        leave(&mut ime);
        activated_in(&mut ime, "0xa");
        leave(&mut ime);
        activated_in(&mut ime, "0xa");
        report_now(&mut ime, &format!("Hi. words typed{PROBE}"), "\n");
        assert_eq!(
            ime.clear().first(),
            Some(&Request::DeleteBefore(PROBE.len() as u32))
        );
    }

    /// Problem 4: the field's report that still shows the words it kept,
    /// sent before it applied their removal, never removes them again: the
    /// second removal would take the owner's own text.
    #[test]
    fn kept_words_are_removed_once_when_a_stale_report_repeats_them() {
        let t0 = Instant::now();
        let mut field = Chromium::new("My own text. ");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("live words");
        exchange(&mut ime, &mut field, requests);
        go_away(&mut ime, &mut field);
        // Back: the probe, and the field says what it kept.
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        field.apply(ime.on_event(Event::Done));
        let removal = report_now(&mut ime, "My own text. live words", "\n\n");
        assert_eq!(removal.first(), Some(&Request::DeleteBefore(10)));
        // Before the field applies that, a report it made earlier arrives
        // (19 ms later at 20:16:59), and again after its newer one.
        ime.at(t0 + Duration::from_millis(19));
        let again = report_now(&mut ime, "My own text. live words", "\n\n");
        assert!(
            !again.iter().any(|r| matches!(r, Request::DeleteBefore(_))),
            "{again:?}"
        );
        field.apply(removal);
        field.apply(again);
        ime.at(t0 + Duration::from_millis(40));
        report_now(&mut ime, "My own text. ", "\n\n");
        ime.at(t0 + Duration::from_millis(60));
        let late = report_now(&mut ime, "My own text. live words", "\n\n");
        assert!(
            !late.iter().any(|r| matches!(r, Request::DeleteBefore(_))),
            "{late:?}"
        );
        field.apply(late);
        assert_eq!(field.before, "My own text. ", "the owner's text stays");
        assert_eq!(field.composing, "live words");
        assert_eq!(ime.focus_counts(), (1, 1));
    }

    /// Problem 4, the other way round: the field did not apply the removal
    /// (Chromium clamps it right after a refocus). A report that still shows
    /// the kept words well after the removal gets one more removal, never
    /// more, and never one inside the window where reports can be stale.
    #[test]
    fn a_removal_the_field_did_not_apply_is_retried_once() {
        let t0 = Instant::now();
        let mut field = Chromium::new("My own text. ");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("live words");
        exchange(&mut ime, &mut field, requests);
        go_away(&mut ime, &mut field);
        field.drop_next_delete = true;
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "My own text. live words", "not applied");
        // The 20:16:59 pattern: the same report again and again.
        for (n, ms) in [(1, 19u64), (2, 1600), (3, 1601), (4, 2400)] {
            ime.at(t0 + Duration::from_millis(ms));
            let before = field.before.clone();
            let requests = report_now(&mut ime, &before, "\n\n");
            field.apply(requests);
            match n {
                1 => assert_eq!(field.before, "My own text. live words", "stale window"),
                _ => assert_eq!(field.before, "My own text. ", "report {n}"),
            }
        }
        assert_eq!(ime.focus_counts().1, 2, "one removal and one retry");
    }

    /// Text held back by the pace survives the field's reports meanwhile,
    /// and a field that comes back gets it at once.
    #[test]
    fn held_live_text_is_not_lost_to_a_report_and_shows_on_return() {
        let t0 = Instant::now();
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        let first = take_of(2000);
        assert_eq!(ime.set_at(&first), preedit(&first, 1));
        let newer = take_of(2010);
        assert!(ime.set_at(&newer).is_empty(), "held by the pace");
        report_now(&mut ime, "", "\n");
        ime.at(t0 + preedit_pace(first.len()));
        assert_eq!(ime.tick(), preedit(&newer, 2));
        let newest = take_of(2020);
        ime.at(t0 + preedit_pace(first.len()) + Duration::from_millis(10));
        assert!(ime.set_at(&newest).is_empty());
        leave(&mut ime);
        let back = activate_with(&mut ime, "0xa", "");
        assert_eq!(back.first(), Some(&Request::Preedit(newest.clone())));
    }

    // ---- audit of in-field live text, 2026-12-03 ----

    /// Alt+Tab to another app whose field happens to end with the same
    /// words, and back: nothing is shown or removed in the other app, and
    /// the take's field gets its words back with what it kept removed.
    #[test]
    fn alt_tab_away_and_back_touches_only_the_takes_field() {
        let mut ours = Chromium::new("Ask: ");
        let mut theirs = Chromium::new("notes: hello there");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut ours, "0xa");
        for t in ["hello", "hello there"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut ours, requests);
        }
        go_away(&mut ime, &mut ours);
        theirs.changed = true;
        come_back(&mut ime, &mut theirs, "0xb");
        assert!(ime.set("hello there again").is_empty());
        assert_eq!(theirs.before, "notes: hello there");
        assert_eq!(theirs.composing, "");
        theirs.blur();
        leave(&mut ime);
        come_back(&mut ime, &mut ours, "0xa");
        assert_eq!(ours.before, "Ask: ");
        assert_eq!(ours.composing, "hello there again");
        assert_eq!(theirs.before, "notes: hello there");
        // The take ending while the other app has the focus: nothing goes there.
        go_away(&mut ime, &mut ours);
        come_back(&mut ime, &mut theirs, "0xb");
        assert_eq!(
            ime.commit_to("Hello.", Some("0xa")).0,
            CommitOutcome::NotActive
        );
        assert_eq!(theirs.before, "notes: hello there");
    }

    /// The owner types into the focused field: it reports its new text.
    fn owner_types(ime: &mut Ime, field: &mut Chromium, text: &str) {
        field.before.push_str(text);
        field.changed = true;
        if let Some(report) = field.report() {
            ime.on_event(report);
            let requests = ime.on_event(Event::Done);
            exchange(ime, field, requests);
        }
    }

    /// Switching threads in T3 Code mid-take: one composer loses the focus
    /// to another of the same window, and Chromium keeps the live words in
    /// the first. Nothing of the second is touched, the words stay in the
    /// pill from then on (no second field is left holding them), and the
    /// first loses them when it comes back during the take.
    #[test]
    fn switching_composers_in_one_window_touches_neither_composer_wrongly() {
        const T3: &str = "0x55d0c0a1b2c0";
        let mut a = Chromium::new("Thread A draft: ");
        let mut b = Chromium::new("Thread B draft: ");
        let mut ime = Ime::new();
        ime.begin_take(Some(T3.into()));
        come_back(&mut ime, &mut a, T3);
        for t in ["one", "one two"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut a, requests);
        }
        go_away(&mut ime, &mut a);
        assert_eq!(a.before, "Thread A draft: one two", "Chromium kept them");
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        assert_eq!(b.before, "Thread B draft: ");
        assert_eq!(b.composing, "", "no live words in the second composer");
        assert!(!ime.words_in_field(), "the pill has them");
        assert_eq!(ime.field_counts(), (1, 1));
        assert!(ime.set("one two three").is_empty());
        assert!(ime.ready(), "the second composer can take the text");
        // Back to the first composer, still during the take.
        go_away(&mut ime, &mut b);
        assert_eq!(b.before, "Thread B draft: ");
        come_back(&mut ime, &mut a, T3);
        assert_eq!(a.before, "Thread A draft: ", "the kept words are gone");
        assert_eq!(a.composing, "");
        assert_eq!(ime.field_counts(), (1, 0));
        let (outcome, requests) = ime.commit("One two three.");
        assert_eq!(outcome, CommitOutcome::Committed);
        exchange(&mut ime, &mut a, requests);
        assert_eq!(a.typed(), "Thread A draft: One two three.\n\n");
        assert_eq!(b.typed(), "Thread B draft: \n\n");
    }

    /// Two empty composers look the same to an input method. Once the window
    /// is known to keep live words on a focus loss, an empty field coming
    /// back is the other composer: the first one's words are tracked, and
    /// the live text stays in the pill.
    #[test]
    fn two_empty_composers_of_a_window_known_to_keep_words() {
        const T3: &str = "0x55d0c0a1b2c0";
        let mut a = Chromium::new("");
        let mut b = Chromium::new("");
        let mut ime = Ime::new();
        ime.begin_take(Some(T3.into()));
        come_back(&mut ime, &mut a, T3);
        let requests = ime.set("hello");
        exchange(&mut ime, &mut a, requests);
        // A screenshot: the first composer keeps the words and loses them.
        go_away(&mut ime, &mut a);
        come_back(&mut ime, &mut a, T3);
        assert_eq!(a.before, "");
        assert_eq!(ime.keepers(), [T3.to_string()]);
        let requests = ime.set("hello there");
        exchange(&mut ime, &mut a, requests);
        // Another thread.
        go_away(&mut ime, &mut a);
        assert_eq!(a.before, "hello there");
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        assert_eq!((b.before.as_str(), b.composing.as_str()), ("", ""));
        assert!(!ime.words_in_field());
        assert_eq!(ime.field_counts(), (1, 1));
        go_away(&mut ime, &mut b);
        come_back(&mut ime, &mut a, T3);
        assert_eq!(a.before, "", "removed from the first composer");
        assert_eq!(b.before, "");
    }

    /// What the owner types into the second composer is theirs, even when
    /// it reads exactly like the words the first one kept, and stays when
    /// that composer loses and regains the focus.
    #[test]
    fn the_owners_typing_is_never_taken_for_the_first_composers_words() {
        const T3: &str = "0x55d0c0a1b2c0";
        let mut a = Chromium::new("");
        let mut b = Chromium::new("");
        let mut ime = Ime::new();
        ime.learn_keepers(&[T3.to_string()]);
        ime.begin_take(Some(T3.into()));
        come_back(&mut ime, &mut a, T3);
        let requests = ime.set("hello there");
        exchange(&mut ime, &mut a, requests);
        go_away(&mut ime, &mut a);
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        assert_eq!(ime.field_counts(), (1, 1));
        owner_types(&mut ime, &mut b, "hello");
        owner_types(&mut ime, &mut b, " there");
        assert_eq!(b.before, "hello there");
        go_away(&mut ime, &mut b);
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        assert_eq!(b.before, "hello there", "the owner's words stay");
        // Pasted in one go, then the focus bounces: still theirs.
        let mut c = Chromium::new("");
        let mut ime = Ime::new();
        ime.learn_keepers(&[T3.to_string()]);
        ime.begin_take(Some(T3.into()));
        let mut a = Chromium::new("");
        come_back(&mut ime, &mut a, T3);
        let requests = ime.set("hello there");
        exchange(&mut ime, &mut a, requests);
        go_away(&mut ime, &mut a);
        c.changed = true;
        come_back(&mut ime, &mut c, T3);
        owner_types(&mut ime, &mut c, "hello there");
        go_away(&mut ime, &mut c);
        c.changed = true;
        come_back(&mut ime, &mut c, T3);
        assert_eq!(c.before, "hello there");
    }

    /// The take's text lands in the second composer and reads exactly like
    /// the words the first one kept: once it is delivered they are not
    /// looked for any more, so the delivered text never goes.
    #[test]
    fn delivered_text_that_reads_like_kept_words_is_never_removed() {
        const T3: &str = "0x55d0c0a1b2c0";
        let mut a = Chromium::new("");
        let mut b = Chromium::new("");
        let mut ime = Ime::new();
        ime.learn_keepers(&[T3.to_string()]);
        ime.begin_take(Some(T3.into()));
        come_back(&mut ime, &mut a, T3);
        let requests = ime.set("Hello there.");
        exchange(&mut ime, &mut a, requests);
        go_away(&mut ime, &mut a);
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        let (outcome, requests) = ime.commit("Hello there.");
        assert_eq!(outcome, CommitOutcome::Committed);
        exchange(&mut ime, &mut b, requests);
        ime.end_take(true);
        assert_eq!(ime.field_counts(), (1, 1), "the first composer still has them");
        go_away(&mut ime, &mut b);
        b.changed = true;
        come_back(&mut ime, &mut b, T3);
        assert_eq!(b.before, "Hello there.");
        go_away(&mut ime, &mut b);
        come_back(&mut ime, &mut a, T3);
        assert_eq!(a.before, "Hello there.", "left as they are after delivery");
    }

    /// A field whose app changed it while away (a message sent from it, say)
    /// shows neither its old text nor the words: nothing is removed from it,
    /// and the live text goes to the pill.
    #[test]
    fn a_field_the_app_changed_while_away_loses_nothing() {
        let mut field = Chromium::new("Draft: ");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("one two");
        exchange(&mut ime, &mut field, requests);
        go_away(&mut ime, &mut field);
        field.before = "Sent. ".into();
        field.changed = true;
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "Sent. ");
        assert_eq!(field.composing, "");
        assert!(!ime.words_in_field());
    }

    /// A terminal takes the focus (it has no text-input: only a
    /// deactivation), words keep coming, and the field comes back.
    #[test]
    fn a_terminal_and_back_leaves_no_residue() {
        let mut field = Chromium::new("");
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        let requests = ime.set("one two");
        exchange(&mut ime, &mut field, requests);
        go_away(&mut ime, &mut field);
        assert!(ime.set("one two three").is_empty());
        assert!(!ime.words_in_field());
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "");
        assert_eq!(field.composing, "one two three");
        // Had the take ended in the terminal, nothing would go there.
        go_away(&mut ime, &mut field);
        assert_eq!(ime.commit("x").0, CommitOutcome::NotActive);
    }

    /// A password field appears mid-take in the take's window: the words
    /// leave the field and stay out while it is hidden, nothing kept is
    /// removed from it, and no probe is shown into it.
    #[test]
    fn a_password_field_mid_take_never_shows_or_loses_text() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set("secret words");
        leave(&mut ime);
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        ime.on_event(Event::ContentHidden(true));
        ime.on_event(Event::Surrounding {
            text: "secret words".into(),
            cursor: 12,
        });
        let requests = ime.on_event(Event::Done);
        assert!(requests.is_empty(), "{requests:?}");
        assert!(ime.set("secret words more").is_empty());
        assert!(ime.field().is_none());
        assert!(ime.sensitive());
        // It turns back into a plain field: the words show again.
        ime.on_event(Event::ContentHidden(false));
        let requests = ime.on_event(Event::Done);
        assert!(requests.contains(&Request::Preedit("secret words more".into())));
    }

    /// A five-minute take whose words the field kept, after text of the
    /// owner's: the field's report is cut to 4000 bytes, and the words are
    /// still removed, and only they.
    #[test]
    fn a_long_kept_take_is_removed_from_a_cut_report() {
        let owner_text = format!("{} ", "owner's earlier words".repeat(30));
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", &owner_text);
        let words = take_of(3800);
        ime.set(&words);
        leave(&mut ime);
        let full = format!("{owner_text}{words}");
        let cut = &full[full.len() - 3998..];
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        let requests = report_now(&mut ime, cut, "\n\n");
        assert_eq!(
            requests.first(),
            Some(&Request::DeleteBefore(words.len() as u32))
        );
        // Text that is not the words, cut the same way, stays.
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", &owner_text);
        ime.set(&words);
        leave(&mut ime);
        let edited = format!("{owner_text}{words} and the owner's own");
        let cut = &edited[edited.len() - 3998..];
        ime.on_event(Event::Activate);
        ime.place(Owner::Window("0xa".into()));
        let requests = report_now(&mut ime, cut, "\n\n");
        assert!(!requests
            .iter()
            .any(|r| matches!(r, Request::DeleteBefore(_))));
    }

    /// A very fast stop: the final text replaces whatever shows (the probe,
    /// or words held by the pace), and nothing held is sent after it.
    #[test]
    fn a_fast_stop_commits_once_and_sends_nothing_after() {
        let t0 = Instant::now();
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set_at(&take_of(2000));
        assert!(ime.set_at(&take_of(2050)).is_empty());
        let (outcome, requests) = ime.commit("Final.");
        assert_eq!(outcome, CommitOutcome::Committed);
        assert!(requests.contains(&Request::CommitString("Final.".into())));
        ime.at(t0 + Duration::from_secs(5));
        assert!(ime.tick().is_empty());
        assert_eq!(ime.deadline(), None);
        // Stopped while the probe waited: it goes in the same commit.
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set("words");
        leave(&mut ime);
        activated_in(&mut ime, "0xa");
        let (_, requests) = ime.commit("Final.");
        assert_eq!(requests[0], Request::Preedit(String::new()));
        assert!(ime.tick().is_empty());
        assert_eq!(ime.deadline(), None);
    }

    /// A launcher (a shell panel) takes the keys mid-take and the owner
    /// types into it: no words or probe there, and its text is never read
    /// as the take's field.
    #[test]
    fn a_launcher_mid_take_gets_nothing() {
        let mut ime = Ime::new();
        ime.begin_take(Some("0xa".into()));
        activate_with(&mut ime, "0xa", "");
        ime.set("words");
        leave(&mut ime);
        assert!(activated_in(&mut ime, "panel").is_empty());
        let requests = report_now(&mut ime, "words", "");
        assert!(requests.is_empty(), "{requests:?}");
        assert!(ime.field().is_none());
        assert!(ime.lost_pending(), "still owed by the take's field");
    }

    /// A cancelled take whose words the field kept: nothing of the take
    /// went in, so a field coming back is still probed (and only for
    /// PROBE_WAIT), and what it kept is removed when it answers.
    #[test]
    fn after_a_cancelled_take_the_field_is_still_probed_within_the_bound() {
        let t0 = Instant::now();
        let mut field = Chromium::new("Ask: ");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for t in ["one", "one two"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut field, requests);
        }
        go_away(&mut ime, &mut field);
        ime.end_take(false);
        let requests = ime.clear();
        exchange(&mut ime, &mut field, requests);
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.before, "Ask: ");
        assert_eq!(field.composing, "");
        // Silent this time: the probe goes within the bound.
        let mut field = Chromium::new("Ask: ");
        let mut ime = Ime::new();
        ime.at(t0);
        ime.begin_take(Some("0xa".into()));
        come_back(&mut ime, &mut field, "0xa");
        for t in ["one", "one two"] {
            let requests = ime.set(t);
            exchange(&mut ime, &mut field, requests);
        }
        go_away(&mut ime, &mut field);
        ime.end_take(false);
        assert!(ime.clear().is_empty(), "nothing shown while away");
        field.silent = true;
        come_back(&mut ime, &mut field, "0xa");
        assert_eq!(field.composing, PROBE);
        ime.at(t0 + PROBE_WAIT);
        let requests = ime.tick();
        exchange(&mut ime, &mut field, requests);
        assert_eq!(field.composing, "");
    }
}
