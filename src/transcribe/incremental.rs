//! Final pass that keeps up with the recording.
//!
//! The streaming final pass (`[parakeet] streaming_final_pass`) used to wait
//! for the stop and then decode the whole recording, so the wait at stop grew
//! with the recording. Now every clause the speaker finishes is decoded while
//! they are still speaking, so at the stop only the last clause is left, and
//! often nothing at all.
//!
//! - **A pause ends a clause.** When the speaker has been quiet for
//!   `final_pass_pause_secs` after speech, the audio from the last cut to the
//!   middle of that pause is decoded in the background with full context
//!   (the offline decode and vocabulary rescoring the stop would run). A
//!   clause of at least `final_pass_min_clause_secs` is committed: it is
//!   final, and the next one starts at the cut. A shorter one is kept as the
//!   *candidate* for the end of the take: if the key comes up with nothing
//!   said after it, it is the rest of the transcript and the stop decodes
//!   nothing; if the speaker carries on, the next pause decodes it again
//!   with what follows. Cuts are only ever inside a pause, never in a word.
//! - **The end of a take** shorter than a clause (a few words, or a breath,
//!   after the last committed clause) is never decoded alone: the candidate
//!   then starts at that clause and replaces it at the stop, so the end gets
//!   the context the whole-take decode would have given it.
//! - **Continuous speech** with no pause is still cut every
//!   `final_pass_segment_secs`, at its quietest stretch
//!   (`segment::plan_segments`), so one decode never has to fit a long take.
//! - **Vocabulary**: each decode remembers the transcriber's vocabulary
//!   generation. The stop sets the take's final vocabulary; a clause decoded
//!   with other terms is decoded again, at the same cut, so the delivered
//!   text is what those terms give.
//!
//! The tap sits between the audio capture and the level/streaming pump and
//! keeps its own copy of the samples. The pump forwards the same chunks in
//! the same order, and the capture's `stop()` returns that same sample
//! stream, so an offset into the copy is an offset into the final
//! recording (the drained-stop path relies on the same property).

use super::segment::plan_segments;
use super::Transcriber;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

/// How often the worker looks for a finished clause.
pub const POLL: Duration = Duration::from_millis(100);

/// A piece of continuous speech is cut only once the uncommitted audio is
/// this much longer than the piece limit, so the planner always has the
/// whole candidate window [limit/2, limit] plus some audio after it to judge
/// the pause.
const LOOKAHEAD_SECS: f32 = 1.0;

/// Level frames: 20 ms, as `segment::plan_segments`.
const FRAME_SECS: f32 = 0.02;

/// Loud frames in a row that count as speech (60 ms): a key click or a pop
/// is one or two.
const SPEECH_RUN: usize = 3;

/// A recording whose loud and quiet frames are closer than this (dB) has no
/// pause to find: noise, or one long sound.
const MIN_RANGE_DB: f32 = 10.0;

/// When a pause cuts a clause (`[parakeet] final_pass_pause_secs`,
/// `final_pass_tail_pause_secs`, `final_pass_min_clause_secs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauseRule {
    /// Quiet after speech that ends a clause, in seconds. 0 = never cut at
    /// pauses: pieces only every `final_pass_segment_secs`, the rest at the
    /// stop (the behaviour before pause cuts).
    pub pause_secs: f32,
    /// Shorter quiet after which the take so far is decoded as if the key
    /// had come up there (the *candidate*): when it does come up with
    /// nothing said since, that decode is the rest of the transcript. 0 =
    /// no candidates.
    pub tail_secs: f32,
    /// Shortest clause committed on its own. A shorter one waits for the
    /// next pause, so a few words are not decoded apart from their sentence.
    pub min_clause_secs: f32,
}

impl PauseRule {
    pub const OFF: Self = Self {
        pause_secs: 0.0,
        tail_secs: 0.0,
        min_clause_secs: 0.0,
    };
}

/// One decoded stretch of the recording.
#[derive(Debug, Clone, PartialEq)]
pub struct Clause {
    /// Samples, from the start of the recording.
    pub start: usize,
    pub end: usize,
    pub text: String,
    /// The transcriber's vocabulary generation through the whole decode;
    /// `None` when it changed mid-decode.
    pub generation: Option<u64>,
}

/// What the stop has to do for the audio after the committed clauses.
#[derive(Debug, Clone, PartialEq)]
pub enum Rest {
    /// The candidate decoded while recording is the rest: nothing was said
    /// after it. It covers the recording from sample `from`, which is the
    /// start of the last committed clause when the candidate took that
    /// clause in (see [`Clauses::anchor`]): its text then replaces that
    /// clause's.
    Ready { from: usize, text: String },
    /// Nothing was said after the last committed clause.
    Silent,
    /// Decode the recording from this sample on.
    Decode(usize),
}

/// What a decode of a [`Span`] is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The take so far, as if it ended here (decoded as a recording's end).
    Tail,
    /// A clause ended by a pause: committed.
    Clause,
    /// A stretch of continuous speech cut at the segment limit: committed.
    Piece,
}

/// A stretch [`Clauses::next`] wants decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub kind: Kind,
}

/// What the worker does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Decode(Span),
    /// The candidate's pause grew into a clause pause: commit it as it is.
    Promote,
}

/// A quiet run after speech, in frames.
#[derive(Debug, Clone, Copy)]
struct Run {
    start: usize,
    len: usize,
    /// Still quiet at the end of what is recorded.
    open: bool,
}

/// Where the clauses of one recording are, decided from its audio levels.
/// No model in here: the worker and the benchmark
/// (`examples/pause_final_pass.rs`) run the same decisions.
pub struct Clauses {
    sample_rate: u32,
    frame: usize,
    /// Level of every complete frame recorded so far, in dB.
    db: Vec<f32>,
    segment_secs: f32,
    segment: usize,
    trigger: usize,
    pause_frames: usize,
    tail_frames: usize,
    min_clause: usize,
    /// Committed clauses, in order, contiguous from the start.
    pub parts: Vec<Clause>,
    /// The take decoded up to the pause it is in, as if it ended there.
    pub candidate: Option<Clause>,
}

impl Clauses {
    pub fn new(sample_rate: u32, segment_secs: f32, rule: PauseRule) -> Self {
        let sr = sample_rate as f32;
        let frame = ((FRAME_SECS * sr) as usize).max(1);
        let frames = |secs: f32| {
            if secs > 0.0 {
                ((secs / FRAME_SECS).round() as usize).max(2)
            } else {
                0
            }
        };
        Self {
            sample_rate,
            frame,
            db: Vec::new(),
            segment_secs,
            segment: (segment_secs.max(0.0) * sr) as usize,
            trigger: ((segment_secs + LOOKAHEAD_SECS) * sr) as usize,
            pause_frames: frames(rule.pause_secs),
            tail_frames: frames(rule.tail_secs),
            min_clause: (rule.min_clause_secs.max(0.0) * sr) as usize,
            parts: Vec::new(),
            candidate: None,
        }
    }

    /// Samples covered by the committed clauses.
    pub fn committed(&self) -> usize {
        self.parts.last().map_or(0, |p| p.end)
    }

    /// Take in the recording so far (`recorded` grows between calls; only
    /// its new complete frames are measured).
    pub fn observe(&mut self, recorded: &[f32]) {
        let complete = recorded.len() / self.frame;
        for i in self.db.len()..complete {
            self.db
                .push(frame_db(&recorded[i * self.frame..(i + 1) * self.frame]));
        }
    }

    /// Noise floor and speech level of the recording so far (its 10th and
    /// 90th percentile frames), when they are far enough apart to tell a
    /// pause from speech.
    fn levels(&self) -> Option<(f32, f32)> {
        if self.db.len() < 10 {
            return None;
        }
        let mut sorted = self.db.clone();
        sorted.sort_by(f32::total_cmp);
        let floor = sorted[sorted.len() / 10];
        let speech = sorted[sorted.len() * 9 / 10];
        (speech - floor >= MIN_RANGE_DB).then_some((floor, speech))
    }

    /// The quiet runs after speech since the last committed clause. Quiet is
    /// the bar `segment::plan_segments` cuts at.
    fn runs(&self) -> Vec<Run> {
        let Some((floor, speech)) = self.levels() else {
            return Vec::new();
        };
        let quiet = floor + 0.25 * (speech - floor);
        let from = self.committed().div_ceil(self.frame);
        let mut runs = Vec::new();
        let (mut loud, mut spoke, mut still, mut start) = (0usize, false, 0usize, 0usize);
        for (i, &db) in self.db.iter().enumerate().skip(from) {
            if db < quiet {
                if still == 0 {
                    start = i;
                }
                still += 1;
                loud = 0;
            } else {
                if still > 0 && spoke {
                    runs.push(Run {
                        start,
                        len: still,
                        open: false,
                    });
                }
                still = 0;
                loud += 1;
                spoke |= loud >= SPEECH_RUN;
            }
        }
        if still > 0 && spoke {
            runs.push(Run {
                start,
                len: still,
                open: true,
            });
        }
        runs
    }

    /// Where a candidate ending at `end` starts: at the last cut, or, when
    /// less than `min_clause_secs` has been said since it, at the start of
    /// the last clause. A few words (or a breath) at the end of a take are
    /// then never decoded apart from the clause before them: alone, a model
    /// guesses at them (a breath can come out as "Okay."), and with the
    /// clause they get the context the stop's whole-take decode had.
    fn anchor(&self, end: usize) -> usize {
        let committed = self.committed();
        match self.parts.last() {
            Some(last) if end.saturating_sub(committed) < self.min_clause => last.start,
            _ => committed,
        }
    }

    /// Whether the candidate is the take decoded up to `run`.
    fn candidate_in(&self, run: &Run) -> bool {
        self.candidate.as_ref().is_some_and(|c| {
            c.start == self.anchor(c.end)
                && c.end > run.start * self.frame
                && c.end <= (run.start + run.len) * self.frame
        })
    }

    /// What to do next, given `recorded` (all of it, observed).
    ///
    /// The first pause of `pause_secs` after a clause of `min_clause_secs`
    /// commits it, cut half a pause after the last loud frame, so never
    /// inside a word, and fixed as soon as the pause is long enough: however
    /// long the pause goes on, the same stretch is decoded. When the take
    /// was already decoded in that pause as a candidate, that decode is the
    /// clause (its end is `tail_secs` into the pause). A pause of `tail_secs`
    /// at the end of what is recorded makes a candidate.
    pub fn next(&self, recorded: &[f32]) -> Option<Step> {
        let start = self.committed();
        if self.pause_frames > 0 || self.tail_frames > 0 {
            let runs = self.runs();
            if self.pause_frames > 0 {
                for run in runs.iter().filter(|r| r.len >= self.pause_frames) {
                    if self.candidate_in(run) {
                        let (from, end) = self.candidate.as_ref().map_or((0, 0), |c| (c.start, c.end));
                        if from == start && end - start >= self.min_clause {
                            return Some(Step::Promote);
                        }
                    }
                    let end = (run.start + self.pause_frames / 2) * self.frame;
                    if end - start >= self.min_clause {
                        return Some(Step::Decode(Span {
                            start,
                            end,
                            kind: Kind::Clause,
                        }));
                    }
                }
            }
            if let Some(run) = runs.last().filter(|r| {
                self.tail_frames > 0 && r.open && r.len >= self.tail_frames
            }) {
                if !self.candidate_in(run) {
                    let end = (run.start + self.tail_frames) * self.frame;
                    return Some(Step::Decode(Span {
                        start: self.anchor(end),
                        end,
                        kind: Kind::Tail,
                    }));
                }
            }
        }
        if self.segment > 0 && recorded.len() >= start + self.trigger {
            let tail = &recorded[start..];
            let (_, end) = plan_segments(tail, self.sample_rate, self.segment_secs)[0];
            let end = end.min(self.segment).min(tail.len());
            if end > 0 {
                return Some(Step::Decode(Span {
                    start,
                    end: start + end,
                    kind: Kind::Piece,
                }));
            }
        }
        None
    }

    /// Record a decode of `span`. Returns the clause when it was committed.
    pub fn decoded(&mut self, span: Span, text: &str, generation: Option<u64>) -> Option<&Clause> {
        let clause = Clause {
            start: span.start,
            end: span.end,
            text: text.trim().to_string(),
            generation,
        };
        if span.kind == Kind::Tail {
            if span.start == self.anchor(span.end) {
                self.candidate = Some(clause);
            }
            return None;
        }
        if span.start != self.committed() {
            return None;
        }
        self.candidate = None;
        self.parts.push(clause);
        self.parts.last()
    }

    /// Commit the candidate as a clause ([`Step::Promote`]).
    pub fn promote(&mut self) -> Option<&Clause> {
        let clause = self.candidate.take()?;
        if clause.start != self.committed() {
            return None;
        }
        self.parts.push(clause);
        self.parts.last()
    }

    /// Drop the clauses from `index` on (their audio goes to the rest).
    pub fn truncate(&mut self, index: usize) {
        self.parts.truncate(index);
        self.candidate = None;
    }

    /// Drop the clauses that start at sample `from` or later.
    pub fn truncate_from(&mut self, from: usize) {
        let keep = self.parts.iter().take_while(|p| p.start < from).count();
        self.truncate(keep);
    }

    /// Whether `audio[from..]` has no speech in it: no run of loud frames,
    /// by a bar just above the noise floor (lower than the cut's, so a soft
    /// last word is decoded rather than dropped). Unknown levels count as
    /// speech.
    pub fn silent_after(&self, audio: &[f32], from: usize) -> bool {
        let Some((floor, speech)) = self.levels() else {
            return false;
        };
        let bar = floor + (0.15 * (speech - floor)).max(6.0);
        let first = (from / self.frame * self.frame).min(audio.len());
        let mut loud = 0usize;
        for frame in audio[first..].chunks(self.frame) {
            if frame_db(frame) >= bar {
                loud += 1;
                if loud >= SPEECH_RUN {
                    return false;
                }
            } else {
                loud = 0;
            }
        }
        true
    }

    /// What the stop does after the committed clauses, for the whole
    /// recording `captured` (observed) and the vocabulary generation the
    /// stop decodes with.
    pub fn rest(&self, captured: &[f32], generation: u64) -> Rest {
        let committed = self.committed();
        if committed > 0 && self.silent_after(captured, committed) {
            return Rest::Silent;
        }
        if let Some(c) = &self.candidate {
            if c.start == self.anchor(c.end)
                && c.generation == Some(generation)
                && c.end <= captured.len()
                && self.silent_after(captured, c.end)
            {
                return Rest::Ready {
                    from: c.start,
                    text: c.text.clone(),
                };
            }
        }
        Rest::Decode(committed)
    }
}

fn frame_db(frame: &[f32]) -> f32 {
    let e = frame.iter().map(|s| s * s).sum::<f32>() / frame.len().max(1) as f32;
    10.0 * (e + 1e-10).log10()
}

/// Where [`IncrementalFinalPass::finish`] spent the stop's time.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct FinishTimes {
    /// Waiting for the decode the worker was running at the stop.
    pub wait: Duration,
    /// Decoding what the background clauses had not reached (and clauses
    /// decoded again for a new vocabulary).
    pub decode: Duration,
    /// Clauses decoded while recording.
    pub pieces: usize,
    /// Of those, decoded again at the stop for the take's final vocabulary.
    pub redecoded: usize,
    /// Samples after the last committed clause.
    pub tail_samples: usize,
    /// The stop decoded that tail (it was neither ready nor silent).
    pub tail_decoded: bool,
}

/// The final pass at the stop: the clauses decoded while recording, and the
/// rest of the recording.
#[derive(Debug)]
pub struct Finished {
    /// Text of the clauses decoded while recording, in order.
    pub parts: Vec<String>,
    /// Samples, from the start of the recording, those clauses cover.
    pub committed: usize,
    /// The text of `captured[committed..]`.
    pub rest: Result<String, crate::error::TranscribeError>,
    pub times: FinishTimes,
}

impl Finished {
    /// The whole recording's text: the clauses, then `rest` (the decode of
    /// the rest, or its retry).
    pub fn text(parts: Vec<String>, rest: &str) -> String {
        let mut parts: Vec<String> = parts.into_iter().filter(|p| !p.is_empty()).collect();
        let rest = rest.trim();
        if !rest.is_empty() {
            parts.push(rest.to_string());
        }
        parts.join(" ")
    }
}

/// Run before each background decode (see [`Hooks::refresh`]).
pub type Refresh = Arc<dyn Fn(&dyn Transcriber) + Send + Sync>;

/// Takes each committed clause (see [`Hooks::clause`]).
pub type ClauseSink = Box<dyn FnMut(&str) + Send>;

/// Says whether to hold off decoding (see [`Hooks::wait`]).
pub type Wait = Arc<dyn Fn() -> bool + Send + Sync>;

/// What the daemon hooks into the worker.
#[derive(Default)]
pub struct Hooks {
    /// Run before each background decode: the daemon reads the take's
    /// profile `terms_file` again there when it changed, so clauses use the
    /// terms a helper wrote after the key went down.
    pub refresh: Option<Refresh>,
    /// Each clause, as it is committed (never a candidate).
    pub clause: Option<ClauseSink>,
    /// While this says so, start no decode (a queued take waits for the
    /// primary take's final pass, whose text is wanted first).
    pub wait: Option<Wait>,
}

pub struct IncrementalFinalPass {
    /// Flipped to `true` at stop/cancel; wakes the worker immediately.
    stop: tokio::sync::watch::Sender<bool>,
    /// The model, once it is loaded (a take can start while it loads).
    model: tokio::sync::watch::Sender<Option<Arc<dyn Transcriber>>>,
    worker: tokio::task::JoinHandle<Clauses>,
    sample_rate: u32,
    /// The tap's copy of the recording, to check at the stop that it is a
    /// prefix of what the capture returned.
    recorded: Arc<Mutex<Vec<f32>>>,
}

impl IncrementalFinalPass {
    /// Start tapping `chunk_rx`. Returns the worker and the receiver the
    /// caller should read instead of `chunk_rx` (same chunks, same order).
    /// Without a `transcriber` the worker only records until
    /// [`attach`](Self::attach) gives it one.
    pub fn start(
        mut chunk_rx: mpsc::Receiver<Vec<f32>>,
        transcriber: Option<Arc<dyn Transcriber>>,
        sample_rate: u32,
        segment_secs: f32,
        rule: PauseRule,
        hooks: Hooks,
    ) -> (Self, mpsc::Receiver<Vec<f32>>) {
        let recorded = Arc::new(Mutex::new(Vec::<f32>::new()));
        let (fwd_tx, fwd_rx) = mpsc::channel::<Vec<f32>>(64);

        let rec = recorded.clone();
        tokio::spawn(async move {
            let mut forwarding = true;
            while let Some(chunk) = chunk_rx.recv().await {
                if let Ok(mut r) = rec.lock() {
                    r.extend_from_slice(&chunk);
                }
                // The pump goes away on stop/cancel; keep recording until the
                // capture closes so the copy stays a prefix of the recording.
                if forwarding && fwd_tx.send(chunk).await.is_err() {
                    forwarding = false;
                }
            }
        });

        let (stop, mut stop_rx) = tokio::sync::watch::channel(false);
        let (model, model_rx) = tokio::sync::watch::channel(transcriber);
        let Hooks {
            refresh,
            mut clause,
            wait,
        } = hooks;
        let tapped = recorded.clone();
        let worker = tokio::spawn(async move {
            let recorded = tapped;
            let mut clauses = Clauses::new(sample_rate, segment_secs, rule);
            loop {
                // Wake on the stop at once: the stop is waiting on us.
                tokio::select! {
                    _ = tokio::time::sleep(POLL) => {}
                    _ = stop_rx.changed() => break,
                }
                if *stop_rx.borrow() {
                    break;
                }
                let Some(t) = model_rx.borrow().clone() else {
                    continue;
                };
                if wait.as_ref().is_some_and(|w| w()) {
                    continue;
                }
                let (span, piece) = {
                    let Ok(r) = recorded.lock() else { break };
                    clauses.observe(&r);
                    match clauses.next(&r) {
                        Some(Step::Decode(span)) => (span, r[span.start..span.end].to_vec()),
                        Some(Step::Promote) => {
                            if let Some(done) = clauses.promote() {
                                if let (Some(sink), false) = (clause.as_mut(), done.text.is_empty()) {
                                    sink(&done.text);
                                }
                            }
                            continue;
                        }
                        None => continue,
                    }
                };
                let started = std::time::Instant::now();
                let refresh = refresh.clone();
                let decoded = tokio::task::spawn_blocking(move || {
                    if let Some(refresh) = &refresh {
                        refresh(t.as_ref());
                    }
                    let before = t.vocabulary_generation();
                    // A candidate is decoded exactly as the stop would decode
                    // the take ending there.
                    let text = if span.kind == Kind::Tail {
                        t.transcribe(&piece)
                    } else {
                        t.transcribe_piece(&piece)
                    };
                    let generation = (t.vocabulary_generation() == before).then_some(before);
                    text.map(|text| (text, generation))
                })
                .await;
                match decoded {
                    Ok(Ok((text, generation))) => {
                        tracing::debug!(
                            "Final pass: decoded a {:.1}s {:?} in the background in {}ms",
                            (span.end - span.start) as f32 / sample_rate as f32,
                            span.kind,
                            started.elapsed().as_millis()
                        );
                        if let Some(done) = clauses.decoded(span, &text, generation) {
                            if let (Some(sink), false) = (clause.as_mut(), done.text.is_empty()) {
                                sink(&done.text);
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        // Leave the rest to the decode at stop.
                        tracing::warn!("Background final-pass piece failed: {}", e);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!("Background final-pass task failed: {}", e);
                        break;
                    }
                }
            }
            clauses
        });

        (
            Self {
                stop,
                model,
                worker,
                sample_rate,
                recorded,
            },
            fwd_rx,
        )
    }

    /// Give the worker the model a take started without (it was loading).
    pub fn attach(&self, transcriber: Arc<dyn Transcriber>) {
        self.model.send_replace(Some(transcriber));
    }

    /// Finish the final pass for the whole recording `captured`: stop the
    /// worker (letting a decode it is running finish, since that is work the
    /// stop would otherwise redo), decode again any clause whose vocabulary
    /// is not the take's final one, then the rest, unless the candidate
    /// already is the rest or nothing was said after the last clause. A
    /// failed decode of that rest keeps the clauses: only the rest is
    /// retried.
    pub async fn finish(
        self,
        transcriber: Arc<dyn Transcriber>,
        captured: Arc<Vec<f32>>,
    ) -> Finished {
        let started = std::time::Instant::now();
        let _ = self.stop.send(true);
        let sample_rate = self.sample_rate;
        let mut clauses = self
            .worker
            .await
            .unwrap_or_else(|_| Clauses::new(sample_rate, 0.0, PauseRule::OFF));
        let mut times = FinishTimes {
            wait: started.elapsed(),
            ..FinishTimes::default()
        };
        let decoding = std::time::Instant::now();
        // The tap's copy must be a prefix of the recording: a chunk the
        // capture dropped (its channel was full) would shift every cut. Never
        // stitch text onto audio that does not line up.
        let covered = clauses
            .committed()
            .max(clauses.candidate.as_ref().map_or(0, |c| c.end));
        let lines_up = covered <= captured.len()
            && self
                .recorded
                .lock()
                .is_ok_and(|r| covered <= r.len() && r[..covered] == captured[..covered]);
        if !lines_up {
            tracing::warn!(
                "Final pass: background pieces do not match the recording; decoding it whole"
            );
            clauses.truncate(0);
        }
        clauses.observe(&captured);
        let generation = transcriber.vocabulary_generation();
        // A candidate that is the rest replaces the clauses it covers, which
        // then need no second decode for the vocabulary.
        let mut ready = match clauses.rest(&captured, generation) {
            Rest::Ready { from, text } => {
                clauses.truncate_from(from);
                Some(text)
            }
            _ => None,
        };
        let mut i = 0;
        while i < clauses.parts.len() {
            if clauses.parts[i].generation == Some(generation) {
                i += 1;
                continue;
            }
            let (start, end) = (clauses.parts[i].start, clauses.parts[i].end);
            let piece = captured[start..end].to_vec();
            let t = transcriber.clone();
            match tokio::task::spawn_blocking(move || t.transcribe_piece(&piece)).await {
                Ok(Ok(text)) => {
                    clauses.parts[i].text = text.trim().to_string();
                    clauses.parts[i].generation = Some(generation);
                    times.redecoded += 1;
                    i += 1;
                }
                _ => {
                    // The rest now starts at this clause: decode it all.
                    clauses.truncate(i);
                    ready = None;
                    break;
                }
            }
        }
        let committed = clauses.committed();
        times.pieces = clauses.parts.len();
        times.tail_samples = captured.len() - committed;
        let rest = match ready.map_or_else(|| clauses.rest(&captured, generation), |text| {
            Rest::Ready {
                from: committed,
                text,
            }
        }) {
            Rest::Ready { text, .. } => Ok(text),
            Rest::Silent => Ok(String::new()),
            Rest::Decode(from) => {
                times.tail_decoded = true;
                let tail = captured[from..].to_vec();
                if tail.is_empty() {
                    Ok(String::new())
                } else {
                    let t = transcriber.clone();
                    tokio::task::spawn_blocking(move || t.transcribe(&tail))
                        .await
                        .map_err(|e| {
                            crate::error::TranscribeError::InferenceFailed(e.to_string())
                        })
                        .and_then(|r| r)
                }
            }
        };
        times.decode = decoding.elapsed();
        if times.pieces > 0 || !times.tail_decoded {
            tracing::debug!(
                "Final pass: {} background clause(s), {} decoded again, tail {}",
                times.pieces,
                times.redecoded,
                if times.tail_decoded {
                    "decoded"
                } else {
                    "ready"
                }
            );
        }
        Finished {
            parts: clauses.parts.into_iter().map(|p| p.text).collect(),
            committed,
            rest,
            times,
        }
    }

    /// Drop the session's work (cancel). A piece mid-decode finishes in the
    /// background and is discarded.
    pub fn abandon(self) {
        let _ = self.stop.send(true);
        self.worker.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 16_000;

    fn tone(secs: f32) -> Vec<f32> {
        (0..(secs * SR as f32) as usize)
            .map(|i| 0.3 * (i as f32 * 0.07).sin())
            .collect()
    }

    /// Quiet room noise, never digital zero.
    fn hush(secs: f32) -> Vec<f32> {
        (0..(secs * SR as f32) as usize)
            .map(|i| 0.0005 * ((i * 7919 % 1000) as f32 / 500.0 - 1.0))
            .collect()
    }

    fn take(parts: &[(bool, f32)]) -> Vec<f32> {
        let mut a = Vec::new();
        for &(speech, secs) in parts {
            a.extend(if speech { tone(secs) } else { hush(secs) });
        }
        a
    }

    const RULE: PauseRule = PauseRule {
        pause_secs: 0.45,
        tail_secs: 0.25,
        min_clause_secs: 3.0,
    };

    /// Drive the planner over `audio` as the worker would, every poll, with
    /// decodes that take no time and return the span as text.
    fn run(audio: &[f32], rule: PauseRule) -> Clauses {
        let mut c = Clauses::new(SR, 20.0, rule);
        let step = (POLL.as_secs_f32() * SR as f32) as usize;
        let mut at = 0;
        while at < audio.len() {
            at = (at + step).min(audio.len());
            c.observe(&audio[..at]);
            while let Some(step) = c.next(&audio[..at]) {
                match step {
                    Step::Decode(span) => {
                        let text = format!("{}-{}", span.start, span.end);
                        c.decoded(span, &text, Some(0));
                    }
                    Step::Promote => {
                        c.promote();
                    }
                }
            }
        }
        c.observe(audio);
        c
    }

    #[test]
    fn a_pause_after_a_long_enough_clause_commits_it_inside_the_pause() {
        let audio = take(&[
            (false, 0.3),
            (true, 3.5),
            (false, 0.6),
            (true, 2.0),
            (false, 0.2),
        ]);
        let c = run(&audio, RULE);
        assert_eq!(c.parts.len(), 1, "{:?}", c.parts);
        let cut = c.parts[0].end as f32 / SR as f32;
        // Inside the pause [3.8, 4.4], at least a fifth of a second from
        // either side: no word is split.
        assert!((3.95..=4.25).contains(&cut), "cut at {cut}");
        // The last clause is still speech: the stop decodes it.
        assert_eq!(c.rest(&audio, 0), Rest::Decode(c.parts[0].end));
    }

    #[test]
    fn a_short_take_that_pauses_before_the_stop_needs_no_decode_at_the_stop() {
        // Two seconds of speech, then the key comes up 0.7 s later.
        let audio = take(&[(false, 0.3), (true, 2.0), (false, 0.7)]);
        let c = run(&audio, RULE);
        assert!(c.parts.is_empty(), "too short to commit on its own");
        let candidate = c.candidate.clone().expect("decoded while recording");
        assert_eq!(
            c.rest(&audio, 0),
            Rest::Ready {
                from: 0,
                text: candidate.text
            }
        );
        // A different vocabulary at the stop: decoded again.
        assert_eq!(c.rest(&audio, 1), Rest::Decode(0));
    }

    #[test]
    fn speech_after_a_short_clause_decodes_it_again_with_what_follows() {
        let audio = take(&[
            (false, 0.3),
            (true, 1.5),
            (false, 0.6),
            (true, 2.5),
            (false, 0.6),
        ]);
        let c = run(&audio, RULE);
        // 1.5 s alone was too short; 0.3 + 1.5 + 0.6 + 2.5 + half a pause is
        // one clause, committed at the second pause.
        assert_eq!(c.parts.len(), 1, "{:?}", c.parts);
        assert_eq!(c.parts[0].start, 0);
        assert!(c.parts[0].end as f32 / SR as f32 > 5.0);
        assert_eq!(c.rest(&audio, 0), Rest::Silent);
    }

    #[test]
    fn a_soft_word_after_the_last_clause_is_decoded_not_dropped() {
        let mut audio = take(&[(false, 0.3), (true, 3.5), (false, 0.8)]);
        // A word at a twentieth of the speech level (-26 dB).
        audio.extend(tone(0.3).iter().map(|s| s * 0.05));
        audio.extend(hush(0.2));
        let c = run(&audio, RULE);
        assert_eq!(c.parts.len(), 1);
        assert_eq!(c.rest(&audio, 0), Rest::Decode(c.parts[0].end));
    }

    #[test]
    fn a_click_after_the_last_clause_is_not_speech() {
        let mut audio = take(&[(false, 0.3), (true, 3.5), (false, 0.8)]);
        audio.extend(tone(0.02)); // one loud frame: the key
        audio.extend(hush(0.1));
        let c = run(&audio, RULE);
        assert_eq!(c.rest(&audio, 0), Rest::Silent);
    }

    #[test]
    fn without_pause_cuts_only_long_takes_get_pieces() {
        let audio = take(&[
            (false, 0.3),
            (true, 3.5),
            (false, 0.6),
            (true, 3.0),
            (false, 0.5),
        ]);
        let c = run(&audio, PauseRule::OFF);
        assert!(c.parts.is_empty() && c.candidate.is_none());
        assert_eq!(c.rest(&audio, 0), Rest::Decode(0));
    }

    #[test]
    fn continuous_speech_is_still_cut_at_the_segment_limit() {
        let audio = take(&[(false, 0.3), (true, 30.0)]);
        let c = run(&audio, RULE);
        assert_eq!(c.parts.len(), 1);
        assert!(c.parts[0].end <= 20 * SR as usize);
    }

    #[test]
    fn noise_alone_never_cuts() {
        let audio = hush(5.0);
        let c = run(&audio, RULE);
        assert!(c.parts.is_empty() && c.candidate.is_none());
        assert!(!c.silent_after(&audio, 0), "unknown levels count as speech");
    }

    /// A model whose text is the length it decoded, counting decodes, with
    /// a vocabulary generation the test can move.
    #[derive(Default)]
    struct Model {
        decodes: Mutex<Vec<(usize, bool)>>,
        generation: std::sync::atomic::AtomicU64,
    }
    impl Transcriber for Model {
        fn transcribe(&self, audio: &[f32]) -> Result<String, crate::error::TranscribeError> {
            self.decodes.lock().unwrap().push((audio.len(), true));
            Ok(format!("rest{}", audio.len()))
        }
        fn transcribe_piece(&self, audio: &[f32]) -> Result<String, crate::error::TranscribeError> {
            self.decodes.lock().unwrap().push((audio.len(), false));
            Ok(format!("piece{}", audio.len()))
        }
        fn vocabulary_generation(&self) -> u64 {
            self.generation.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    type Written = Arc<Mutex<Vec<String>>>;

    async fn record(audio: &[f32], model: Option<Arc<Model>>) -> (IncrementalFinalPass, Written) {
        let (tx, rx) = mpsc::channel(256);
        let written = Written::default();
        let sink = written.clone();
        let (pass, mut forwarded) = IncrementalFinalPass::start(
            rx,
            model.map(|m| m as Arc<dyn Transcriber>),
            SR,
            20.0,
            RULE,
            Hooks {
                refresh: None,
                clause: Some(Box::new(move |t: &str| {
                    sink.lock().unwrap().push(t.to_string())
                })),
                wait: None,
            },
        );
        tokio::spawn(async move { while forwarded.recv().await.is_some() {} });
        // In real time, a tenth of a second at a time.
        for chunk in audio.chunks(SR as usize / 10) {
            tx.send(chunk.to_vec()).await.unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        (pass, written)
    }

    #[tokio::test(start_paused = true)]
    async fn the_stop_after_a_pause_decodes_nothing_and_clauses_are_published() {
        // The key comes up in a short pause after a second clause long
        // enough to stand on its own.
        let audio = take(&[
            (false, 0.3),
            (true, 3.5),
            (false, 0.6),
            (true, 3.2),
            (false, 0.4),
        ]);
        let model = Arc::new(Model::default());
        let (pass, written) = record(&audio, Some(model.clone())).await;
        let decodes = model.decodes.lock().unwrap().len();
        let done = pass.finish(model.clone(), Arc::new(audio.clone())).await;
        assert_eq!(done.parts.len(), 1);
        assert!(!done.times.tail_decoded, "the candidate is the rest");
        let rest = done.rest.unwrap();
        // Decoded as the end of a recording, as the stop would have.
        assert!(rest.starts_with("rest"), "{rest}");
        assert_eq!(
            model.decodes.lock().unwrap().len(),
            decodes,
            "nothing decoded at the stop"
        );
        assert_eq!(
            *written.lock().unwrap(),
            done.parts,
            "committed clauses only"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn clauses_decoded_with_other_terms_are_decoded_again_at_the_same_cut() {
        let audio = take(&[
            (false, 0.3),
            (true, 3.5),
            (false, 0.6),
            (true, 3.5),
            (false, 0.6),
            (true, 1.0),
        ]);
        let model = Arc::new(Model::default());
        let (pass, _) = record(&audio, Some(model.clone())).await;
        let before = model.decodes.lock().unwrap().len();
        model
            .generation
            .store(7, std::sync::atomic::Ordering::SeqCst);
        let done = pass.finish(model.clone(), Arc::new(audio.clone())).await;
        assert!(done.parts.len() >= 2, "{:?}", done.parts);
        assert_eq!(done.times.redecoded, done.parts.len());
        let decodes = model.decodes.lock().unwrap().clone();
        let again: Vec<usize> = decodes[before..]
            .iter()
            .filter(|d| !d.1)
            .map(|d| d.0)
            .collect();
        let cuts: Vec<usize> = done
            .parts
            .iter()
            .map(|p| p.trim_start_matches("piece").parse().unwrap())
            .collect();
        assert_eq!(again, cuts, "the same stretches, decoded again");
        assert!(done.times.tail_decoded, "the last clause is still speech");
    }

    #[tokio::test(start_paused = true)]
    async fn a_take_that_starts_while_the_model_loads_gets_clauses_once_it_is_there() {
        let audio = take(&[(false, 0.3), (true, 3.5), (false, 0.6), (true, 1.0)]);
        let model = Arc::new(Model::default());
        let (tx, rx) = mpsc::channel(256);
        let (pass, mut forwarded) =
            IncrementalFinalPass::start(rx, None, SR, 20.0, RULE, Hooks::default());
        tokio::spawn(async move { while forwarded.recv().await.is_some() {} });
        for (i, chunk) in audio.chunks(SR as usize / 10).enumerate() {
            if i == 10 {
                pass.attach(model.clone());
            }
            tx.send(chunk.to_vec()).await.unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
        let done = pass.finish(model.clone(), Arc::new(audio)).await;
        assert_eq!(done.parts.len(), 1);
    }

    #[test]
    fn a_short_end_after_a_clause_is_decoded_with_that_clause() {
        // A clause, a pause, then a breath at a twentieth of the speech
        // level, and the key comes up. Alone, that breath is a guess for
        // the model; with the clause before it, it is what the whole take's
        // decode would have heard.
        let mut audio = take(&[(false, 0.3), (true, 3.5), (false, 0.6)]);
        audio.extend(tone(0.4).iter().map(|s| s * 0.05));
        audio.extend(hush(0.7));
        let c = run(&audio, RULE);
        assert_eq!(c.parts.len(), 1, "{:?}", c.parts);
        let candidate = c.candidate.clone().expect("decoded in the last pause");
        assert_eq!(candidate.start, 0, "anchored at the last clause");
        assert_eq!(
            c.rest(&audio, 0),
            Rest::Ready {
                from: 0,
                text: candidate.text
            }
        );
    }

    #[tokio::test(start_paused = true)]
    async fn a_ready_end_replaces_the_clause_it_took_in() {
        let mut audio = take(&[(false, 0.3), (true, 3.5), (false, 0.6), (true, 0.5)]);
        audio.extend(hush(0.8));
        let model = Arc::new(Model::default());
        let (pass, written) = record(&audio, Some(model.clone())).await;
        let decodes = model.decodes.lock().unwrap().len();
        let done = pass.finish(model.clone(), Arc::new(audio.clone())).await;
        assert!(done.parts.is_empty(), "{:?}", done.parts);
        assert_eq!(done.committed, 0);
        assert!(!done.times.tail_decoded);
        // One decode of the take from its start, as the stop's would be.
        let rest = done.rest.unwrap();
        let len: usize = rest.trim_start_matches("rest").parse().unwrap();
        assert!(len as f32 > 4.6 * SR as f32, "{rest}");
        assert_eq!(model.decodes.lock().unwrap().len(), decodes, "none at the stop");
        assert_eq!(written.lock().unwrap().len(), 1, "the clause was published");
    }

    /// A model that hears words, not text: each run of voiced frames is a
    /// word, named by its loudness (every word of a synthetic take has its
    /// own). A cut inside a word makes two words of it, and a word dropped
    /// or decoded twice shows in the text, so a take decoded in clauses
    /// must give exactly the words of the take decoded whole.
    struct Words;
    impl Words {
        fn hear(audio: &[f32]) -> String {
            let mut words = Vec::new();
            let mut loudest: Option<f32> = None;
            for frame in audio.chunks(320) {
                let rms = (frame.iter().map(|s| s * s).sum::<f32>() / frame.len() as f32).sqrt();
                if rms > 0.02 {
                    loudest = Some(loudest.map_or(rms, |l: f32| l.max(rms)));
                } else if let Some(l) = loudest.take() {
                    words.push(format!("w{}", (l * 1000.0).round()));
                }
            }
            if let Some(l) = loudest {
                words.push(format!("w{}", (l * 1000.0).round()));
            }
            words.join(" ")
        }
    }
    impl Transcriber for Words {
        fn transcribe(&self, audio: &[f32]) -> Result<String, crate::error::TranscribeError> {
            Ok(Self::hear(audio))
        }
    }

    /// A small deterministic generator, so a failure names its seed.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn between(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.next()
        }
    }

    /// Phrases of words with short gaps, pauses of every length between
    /// them, up to 45 s, and a stop anywhere: in a pause, right after a
    /// word, or inside one.
    fn random_take(seed: u64) -> Vec<f32> {
        let mut r = Lcg(seed);
        let mut audio = hush(r.between(0.05, 0.6));
        let secs = r.between(1.0, 45.0);
        let mut word = 0usize;
        while (audio.len() as f32) < secs * SR as f32 {
            for _ in 0..1 + (r.next() * 8.0) as usize {
                // Distinct loudness per word (rms 0.10 .. 0.29), in steps
                // the model tells apart.
                let amp = (0.1 + 0.001 * (word % 190) as f32) * std::f32::consts::SQRT_2;
                word += 1;
                let len = (r.between(0.12, 0.5) * SR as f32) as usize;
                audio.extend((0..len).map(|i| amp * (i as f32 * 0.21).sin()));
                audio.extend(hush(r.between(0.06, 0.16)));
            }
            audio.extend(hush(r.between(0.1, 1.6)));
        }
        let end = r.between(0.0, 1.2);
        if end < 0.15 {
            // Released mid-word: the take ends on speech.
            let amp = 0.3 * std::f32::consts::SQRT_2;
            audio.extend((0..(end * SR as f32) as usize + 800).map(|i| amp * (i as f32 * 0.21).sin()));
        } else {
            audio.extend(hush(end));
        }
        audio
    }

    #[tokio::test(start_paused = true)]
    async fn clause_seams_never_lose_or_repeat_a_word() {
        for seed in 1..=60u64 {
            let audio = random_take(seed);
            let model = Arc::new(Words);
            let (tx, rx) = mpsc::channel(1024);
            let (pass, mut forwarded) = IncrementalFinalPass::start(
                rx,
                Some(model.clone() as Arc<dyn Transcriber>),
                SR,
                20.0,
                RULE,
                Hooks::default(),
            );
            tokio::spawn(async move { while forwarded.recv().await.is_some() {} });
            for chunk in audio.chunks(SR as usize / 10) {
                tx.send(chunk.to_vec()).await.unwrap();
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            let done = pass.finish(model.clone(), Arc::new(audio.clone())).await;
            let pieces = done.parts.len();
            let text = Finished::text(done.parts, &done.rest.unwrap());
            assert_eq!(
                text,
                Words::hear(&audio),
                "seed {seed}: {:.1}s take in {pieces} clauses",
                audio.len() as f32 / SR as f32
            );
        }
    }

    #[tokio::test(start_paused = true)]
    async fn a_cancelled_take_publishes_nothing_more() {
        /// Every decode takes a while, so the cancel lands mid-decode.
        struct Slow;
        impl Transcriber for Slow {
            fn transcribe(&self, audio: &[f32]) -> Result<String, crate::error::TranscribeError> {
                std::thread::sleep(Duration::from_millis(50));
                Ok(format!("{}", audio.len()))
            }
        }
        let audio = take(&[(false, 0.3), (true, 3.5), (false, 0.6), (true, 3.5), (false, 0.6)]);
        let written = Written::default();
        let sink = written.clone();
        let (tx, rx) = mpsc::channel(256);
        let (pass, mut forwarded) = IncrementalFinalPass::start(
            rx,
            Some(Arc::new(Slow) as Arc<dyn Transcriber>),
            SR,
            20.0,
            RULE,
            Hooks {
                refresh: None,
                clause: Some(Box::new(move |t: &str| sink.lock().unwrap().push(t.to_string()))),
                wait: None,
            },
        );
        tokio::spawn(async move { while forwarded.recv().await.is_some() {} });
        // Up to just after the first pause: its clause is being decoded.
        for chunk in audio[..(4.5 * SR as f32) as usize].chunks(SR as usize / 10) {
            tx.send(chunk.to_vec()).await.unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        pass.abandon();
        let before = written.lock().unwrap().len();
        // The decode in flight finishes on its thread; its clause goes
        // nowhere.
        std::thread::sleep(Duration::from_millis(120));
        for chunk in audio[(4.5 * SR as f32) as usize..].chunks(SR as usize / 10) {
            let _ = tx.send(chunk.to_vec()).await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(written.lock().unwrap().len(), before);
    }
}
