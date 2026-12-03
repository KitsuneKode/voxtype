//! Protocol-free model of one `zwp_input_method_v2` binding.
//!
//! The Wayland thread feeds it the compositor's events and the daemon's
//! commands and sends the requests it returns, so everything that decides
//! what the focused field shows is testable without a compositor.

/// Byte limit for one string in `set_preedit_string` / `commit_string`
/// (the protocol allows 4000; leave room for the message header).
pub const MAX_STRING_BYTES: usize = 3900;

/// The preedit shows at most this much of the take's tail. A field redoes the
/// whole composition on every update (layout, and in ProseMirror editors a
/// transaction and a re-render), so the cost grows with the take: in T3 Code
/// an update took 10 ms to reach the screen early in a take, 30 ms at 1500
/// characters and 57 ms at 3000; showing only the tail keeps it near 10 ms.
/// The whole take is still committed at the end. When the tail outgrows this
/// it restarts at a word about half as far back, so the text in the field
/// moves every dozen words or so, not on every update.
pub const PREEDIT_TAIL_BYTES: usize = 240;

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
    words: String,
    base: Option<String>,
    /// The field also lost us while showing [`PROBE`] after these words:
    /// it may hold that as well.
    probe: bool,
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

    /// A new take starts on this binding: its first text joins the field's,
    /// and its words show only in `target`'s fields (any field when `None`).
    pub fn begin_take(&mut self, target: Option<String>) {
        self.take_committed = false;
        self.target = target;
        self.focus_losses = 0;
        self.kept_removed = 0;
        self.receipt = Receipt::Unknown;
        self.awaited = None;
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
        self.on_target() && !self.awaiting_field && !self.hidden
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
        self.lost
            .iter()
            .rposition(|l| unknown || matches!(l.owner, Owner::Unknown) || l.owner == self.owner)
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
        self.active() && !self.awaiting_field && self.lost_here().is_none()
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
                }
                if let Some(active) = self.pending_active.take() {
                    self.active = active;
                    self.awaiting_field = false;
                    // A (re)activation starts the field with no preedit: it
                    // is a fresh focus, maybe a different field.
                    self.lose_shown();
                    let owner = self.pending_owner.take().unwrap_or_default();
                    self.owner = if active { owner } else { Owner::Unknown };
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
                self.note_receipt(reported, reactivated);
                // Chromium reports the field's text only when its
                // composition changes: show the invisible probe and wait.
                if reactivated
                    && !self.hidden
                    && self
                        .lost_here()
                        .is_some_and(|i| self.lost[i].base.is_some())
                    && self.raw_field().is_none()
                {
                    self.awaiting_field = true;
                    self.probing = true;
                    return vec![
                        Request::Preedit(PROBE.to_string()),
                        Request::Commit(self.serial),
                    ];
                }
                if self.awaiting_field {
                    return Vec::new();
                }
                let kept = self.take_kept();
                let probed = std::mem::take(&mut self.probing);
                let mut requests = self.sync();
                if let Some(len) = kept {
                    requests.retain(|r| !matches!(r, Request::Commit(_)));
                    requests.insert(0, Request::DeleteBefore(len));
                    requests.push(Request::Commit(self.serial));
                }
                // The probe goes, whatever is shown in its place.
                if probed && !requests.iter().any(|r| matches!(r, Request::Preedit(_))) {
                    requests.retain(|r| !matches!(r, Request::Commit(_)));
                    requests.push(Request::Preedit(String::new()));
                    requests.push(Request::Commit(self.serial));
                }
                return requests;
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

    /// Show `text` as the preedit, or its tail when long (see
    /// [`PREEDIT_TAIL_BYTES`]).
    pub fn set(&mut self, text: &str) -> Vec<Request> {
        let join = self.join(text.trim_start());
        self.text = format!("{join}{}", self.tail(text));
        self.sync()
    }

    fn tail(&mut self, text: &str) -> String {
        let mut start = self.tail_start.min(text.len());
        if text.len() - start > PREEDIT_TAIL_BYTES {
            start = text.len() - PREEDIT_TAIL_BYTES / 2;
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

    /// Remove the preedit.
    pub fn clear(&mut self) -> Vec<Request> {
        self.text.clear();
        self.tail_start = 0;
        self.warn_if_kept();
        if self.probing && self.active() {
            // The field still owes its answer; that answer still removes
            // what it kept, but the probe goes now.
            self.probing = false;
            return vec![
                Request::Preedit(String::new()),
                Request::Commit(self.serial),
            ];
        }
        self.sync()
    }

    fn lose_shown(&mut self) {
        if std::mem::take(&mut self.probing) {
            let owner = self.owner.clone();
            if let Some(lost) = self.lost.iter_mut().rev().find(|l| l.owner == owner) {
                lost.probe = true;
            }
        }
        if !self.shown.is_empty() {
            let owner = self.owner.clone();
            self.lost.retain(|l| l.owner != owner);
            self.lost.push(Lost {
                owner,
                words: std::mem::take(&mut self.shown),
                base: self.base.take(),
                probe: false,
            });
        }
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
    fn take_kept(&mut self) -> Option<u32> {
        if !self.active() || self.hidden {
            return None;
        }
        let lost = self.lost_here();
        // Another window's field with nothing of ours: its text is none of
        // the take's business. What was lost elsewhere stays to be removed
        // there.
        if lost.is_none() && !self.here() {
            return None;
        }
        let before = self.raw_field()?.0.to_string();
        let kept = match lost {
            Some(i) => {
                let l = &self.lost[i];
                let mut candidates = vec![l.words.clone()];
                if l.probe {
                    candidates.insert(0, format!("{}{PROBE}", l.words));
                    candidates.push(PROBE.to_string());
                }
                l.base
                    .as_deref()
                    .and_then(|base| kept_len(&before, base, &candidates))
            }
            None => self
                .base
                .as_deref()
                .and_then(|base| kept_len(&before, base, std::slice::from_ref(&self.shown))),
        };
        if let Some(len) = kept {
            tracing::info!(
                bytes = len,
                "Dictation preedit: the field kept the live text as typed text; removing it"
            );
            self.kept_removed = self.kept_removed.saturating_add(1);
            let len = len as u32;
            if let Some(i) = lost {
                let gone = self.lost.remove(i);
                if self.here() {
                    self.base = gone.base;
                }
            }
            // The field has no preedit of ours now: show it again.
            self.shown.clear();
            return Some(len);
        }
        if let Some(i) = lost {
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
        if first && (!self.shown.is_empty() || self.probing) {
            requests.push(Request::Preedit(String::new()));
            requests.push(Request::Commit(self.serial));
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
        let want = if self.hidden { "" } else { self.text.as_str() };
        if want == self.shown {
            return Vec::new();
        }
        if want.is_empty() {
            self.base = None;
        } else if self.base.is_none() {
            self.base = self.field().map(|(before, _)| before.to_string());
        }
        self.shown = want.to_string();
        vec![
            Request::Preedit(self.shown.clone()),
            Request::Commit(self.serial),
        ]
    }
}

/// The byte length of what follows `base` in `before`, when that is exactly
/// one of `candidates`: words the field kept of ours, and nothing typed
/// besides. A no-break space counts as a space (a contenteditable field turns
/// a space at an edge into one).
fn kept_len(before: &str, base: &str, candidates: &[String]) -> Option<usize> {
    let rest = before.strip_prefix(base)?;
    let norm = |c: char| if c == '\u{a0}' { ' ' } else { c };
    candidates
        .iter()
        .any(|c| !c.is_empty() && rest.chars().map(norm).eq(c.chars().map(norm)))
        .then_some(rest.len())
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
        let long = "word ".repeat(80);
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
        let words: Vec<String> = (0..300).map(|i| format!("word{i}")).collect();
        let take = words.join(" ");
        let requests = ime.set(&take);
        let tail = shown(&requests);
        assert!(
            tail.len() <= PREEDIT_TAIL_BYTES + '\u{2026}'.len_utf8(),
            "{tail}"
        );
        let body = tail.strip_prefix('\u{2026}').expect("marked as cut");
        assert!(take.ends_with(body));
        assert!(
            take.contains(&format!(" {body}")),
            "starts at a word: {body}"
        );

        // The whole take still goes into the field at the end.
        let (_, requests) = ime.commit(&take);
        assert!(requests.contains(&Request::CommitString(take.clone())));
    }

    #[test]
    fn the_tail_start_moves_every_few_words_not_on_every_update() {
        let mut ime = activated();
        let words: Vec<String> = (0..300).map(|i| format!("word{i}")).collect();
        let mut starts = Vec::new();
        for n in 1..=words.len() {
            let requests = ime.set(&words[..n].join(" "));
            let body = shown(&requests).trim_start_matches('\u{2026}').to_string();
            let first = body.split(' ').next().unwrap().to_string();
            if starts.last() != Some(&first) {
                starts.push(first);
            }
        }
        // About 120 bytes (~17 of these words) between moves.
        assert!(starts.len() < words.len() / 10, "{} moves", starts.len());
    }

    #[test]
    fn a_new_take_starts_showing_from_its_first_word() {
        let mut ime = activated();
        ime.set(&"long take ".repeat(60));
        ime.commit("Long take.");
        assert_eq!(ime.set("next"), preedit("next", 1));
        ime.set(&"another long take ".repeat(30));
        ime.clear();
        assert_eq!(ime.set("again"), preedit("again", 1));
    }

    #[test]
    fn a_revised_take_keeps_a_word_aligned_tail() {
        let mut ime = activated();
        let take = "alpha beta gamma delta ".repeat(20);
        ime.set(&take);
        // The final pass rewrites the take: the old cut lands mid-word.
        let revised = "Alpha, beta; gamma! delta? ".repeat(20);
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
    }

    impl Chromium {
        fn new(before: &str) -> Self {
            Self {
                before: before.into(),
                after: "\n\n".into(),
                composing: String::new(),
                pending: Vec::new(),
                changed: false,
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

    /// The live words of a long take: its shown tail starts with "…".
    fn long_take(n: usize) -> String {
        (0..n)
            .map(|i| format!("word{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The take of 2026-12-02 19:32:56 in T3 Code: a long take showing its
    /// "…" tail, a screenshot mid-take (Deactivate, Activate 8 ms later, the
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
            assert!(field.composing.starts_with('\u{2026}'), "{delivery}");
            assert!(ime.words_in_field());

            for (shot, n) in [(1, 100), (2, 110)] {
                go_away(&mut ime, &mut field);
                assert!(!field.before.is_empty(), "Chromium kept the tail");
                assert!(!ime.words_in_field(), "away: the words are the pill's");
                // Words keep coming while the screenshot tool has focus.
                assert!(ime.set(&long_take(n)).is_empty());
                come_back(&mut ime, &mut field, T3);
                assert_eq!(field.before, "", "shot {shot}: residue left ({delivery})");
                assert!(field.composing.starts_with('\u{2026}'), "shot {shot}");
                assert!(long_take(n).ends_with(field.composing.trim_start_matches('\u{2026}')));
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
}
