//! A stopped take owns the delivery pipeline until its output finishes. The
//! input task can keep recording in the meantime. Only the daemon takes work
//! from the front, so neither a live streaming driver nor a slow output hook
//! can interleave two dictations.
use super::*;
use std::collections::VecDeque;
use std::sync::Mutex;
use tokio::sync::{mpsc, oneshot, watch, Notify};

#[derive(Default)]
pub(super) struct Overrides {
    pub output: Option<OutputOverride>,
    pub profile: Option<String>,
    pub post_process: Option<bool>,
    pub smart_submit: Option<bool>,
    pub auto_submit: Option<bool>,
    pub shift_enter: Option<bool>,
}

impl Overrides {
    pub fn read() -> Self {
        Self {
            output: read_output_mode_override(),
            profile: read_profile_override(),
            post_process: read_bool_override("post_process"),
            smart_submit: read_bool_override("smart_auto_submit"),
            auto_submit: read_bool_override("auto_submit"),
            shift_enter: read_bool_override("shift_enter"),
        }
    }
}

pub(super) struct Take {
    pub identity: Option<TakeIdentity>,
    pub sequence: u64,
    pub model: Option<String>,
    pub options: Overrides,
    pub samples: Vec<f32>,
    pub prefix: usize,
    /// Samples the release tail added after the stop.
    pub tail: usize,
    pub started: Instant,
    pub external: bool,
    /// `record start --no-osd`, read when the take started.
    pub no_osd: bool,
    /// Its clauses decoded while it recorded (see [`BackgroundPass`]).
    pub background: Option<QueuedPass>,
}

/// The final pass's background clauses for a take recorded while another
/// is still being transcribed or delivered, so a queued take too has only
/// its last clause left when its turn comes. Same decisions and decodes as
/// a primary take's (`transcribe::incremental`), on the same model, with
/// two differences: a decode waits while the primary take's own final pass
/// runs (that take's text comes first), and the take's vocabulary is not
/// set from here (the model's is the primary take's then); clauses decoded
/// with other terms are decoded again at the take's turn.
pub(super) struct BackgroundPass {
    /// The loaded model, kept current by the daemon.
    pub model: Arc<Mutex<Option<Arc<dyn Transcriber>>>>,
    /// The primary take's final pass is decoding.
    pub busy: Arc<std::sync::atomic::AtomicBool>,
    pub sample_rate: u32,
    pub segment_secs: f32,
    pub rule: crate::transcribe::incremental::PauseRule,
    pub text: Arc<crate::text::TextProcessor>,
    pub english: bool,
}

impl BackgroundPass {
    fn start(
        &self,
        chunks: mpsc::Receiver<Vec<f32>>,
        identity: Option<&TakeIdentity>,
    ) -> (mpsc::Receiver<Vec<f32>>, QueuedPass) {
        let (file, clauses) = match identity.filter(|t| !t.private()) {
            Some(take) => {
                let text = self.text.clone();
                let english = self.english;
                // The take's directory is `<runtime>/takes/<id>`.
                let runtime = take
                    .dir
                    .parent()
                    .and_then(Path::parent)
                    .map_or_else(Config::runtime_dir, Path::to_path_buf);
                let (file, handle) = crate::take_clauses::ClauseFile::new(
                    take.clone(),
                    &runtime,
                    Box::new(move |raw: &str| text.process_recording(raw, None, english)),
                );
                handle.watch();
                (Some(file), Some(handle))
            }
            None => (None, None),
        };
        let busy = self.busy.clone();
        let hooks = crate::transcribe::incremental::Hooks {
            refresh: None,
            clause: file.map(|f| {
                Box::new(move |c: &str| f.push(c)) as crate::transcribe::incremental::ClauseSink
            }),
            wait: Some(Arc::new(move || busy.load(std::sync::atomic::Ordering::SeqCst))),
        };
        let (pass, rx) = crate::transcribe::incremental::IncrementalFinalPass::start(
            chunks,
            lock(&self.model).clone(),
            self.sample_rate,
            self.segment_secs,
            self.rule,
            hooks,
        );
        (
            rx,
            QueuedPass {
                pass: Some(pass),
                clauses,
            },
        )
    }
}

/// A queued take's background pass and clause file. Dropped unused (the
/// take was cancelled, or the daemon is going away), it stops the one and
/// removes the other.
pub(super) struct QueuedPass {
    pass: Option<crate::transcribe::incremental::IncrementalFinalPass>,
    clauses: Option<crate::take_clauses::ClauseHandle>,
}

impl QueuedPass {
    pub fn into_parts(
        mut self,
    ) -> (
        Option<crate::transcribe::incremental::IncrementalFinalPass>,
        Option<crate::take_clauses::ClauseHandle>,
    ) {
        (self.pass.take(), self.clauses.take())
    }
}

impl Drop for QueuedPass {
    fn drop(&mut self) {
        if let Some(pass) = self.pass.take() {
            pass.abandon();
        }
        if let Some(clauses) = self.clauses.take() {
            clauses.end();
        }
    }
}

impl Take {
    /// What the take recorded after its key went down.
    fn pressed(&self) -> &[f32] {
        &self.samples[self.prefix.min(self.samples.len())..]
    }
}

/// Stopped takes that may wait for delivery at once. Each holds its audio
/// in memory, and a fourth means the delivery has fallen far behind.
pub(super) const MAX_WAITING: usize = 3;

#[derive(Default)]
struct Order {
    sequence: u64,
    primary: &'static str,
    processing: bool,
    cancel: bool,
    skip: bool,
    recording: bool,
    waiting: VecDeque<Take>,
}

impl Order {
    fn state(&self) -> &'static str {
        if self.recording {
            "recording"
        } else if self.processing || !self.waiting.is_empty() {
            "transcribing"
        } else {
            self.primary
        }
    }
    fn next(&mut self) -> u64 {
        self.sequence += 1;
        self.sequence
    }
    /// Whether the primary take is still being transcribed or delivered,
    /// so a cancel or skip set now reaches it. Set while idle, one would
    /// land on whatever take came next.
    fn primary_busy(&self) -> bool {
        self.processing || self.primary == "transcribing"
    }
}

/// A panic while the lock was held must not take intake down with it: the
/// guarded state is plain fields, each change a few assignments.
fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[derive(Default)]
pub(super) struct TakeQueue {
    order: Mutex<Order>,
    path: Option<PathBuf>,
    /// Where `record` leaves its control files (`cancel`, `cancel_ack`,
    /// `start_requested`): the runtime directory, or a test's own.
    dir: PathBuf,
    managed: bool,
    processing: watch::Sender<bool>,
    pub ready: Notify,
    #[cfg(test)]
    published: Mutex<Vec<&'static str>>,
}

impl TakeQueue {
    pub fn new(path: Option<PathBuf>) -> Self {
        Self {
            path,
            dir: Config::runtime_dir(),
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn running_in(path: Option<PathBuf>, dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            ..Self::running(path)
        }
    }

    pub fn running(path: Option<PathBuf>) -> Self {
        Self {
            managed: true,
            ..Self::new(path)
        }
    }
    fn change<R>(&self, change: impl FnOnce(&mut Order) -> R) -> R {
        let mut order = lock(&self.order);
        let before = order.state();
        let result = change(&mut order);
        if order.state() != before {
            if let Some(path) = &self.path {
                write_state_file(path, order.state());
            }
            #[cfg(test)]
            lock(&self.published).push(order.state());
        }
        result
    }

    /// Every state written to the state file, in order.
    #[cfg(test)]
    pub fn published(&self) -> Vec<&'static str> {
        lock(&self.published).clone()
    }
    pub fn primary(&self, state: &'static str) {
        self.change(|q| {
            q.primary = state;
            if state == "idle" {
                q.processing = false;
                q.cancel = false;
                q.skip = false;
            }
            if self.managed && state == "transcribing" {
                q.processing = true;
            }
        });
        self.processing.send_replace(state == "transcribing");
    }
    /// Number the primary take whose capture just ended.
    pub fn primary_captured(&self) {
        let sequence = self.change(|q| q.next());
        tracing::debug!(sequence, "Dictation capture finished");
    }
    #[cfg(test)]
    pub fn primary_finished_capture(&self) {
        self.primary_captured();
        self.primary("transcribing");
    }
    fn accepting_overlap(&self) -> bool {
        let q = lock(&self.order);
        q.processing || q.primary == "transcribing" || q.recording || !q.waiting.is_empty()
    }
    pub fn skip_post_process(&self) -> bool {
        let mut q = lock(&self.order);
        if std::mem::take(&mut q.skip) {
            return true;
        }
        !q.recording
            && q.waiting.is_empty()
            && !self.dir.join(START_REQUEST_FILE).exists()
            && read_bool_override("post_process") == Some(false)
    }
    pub fn cancel_primary(&self) -> bool {
        let mut q = lock(&self.order);
        if std::mem::take(&mut q.cancel) {
            return true;
        }
        if q.recording || !q.waiting.is_empty() {
            return false;
        }
        let cancel = self.dir.join("cancel");
        if cancel_targets_start(
            read_trigger_stamp(&self.dir.join(START_REQUEST_FILE)),
            read_trigger_stamp(&cancel),
        ) {
            return false;
        }
        std::fs::remove_file(cancel).is_ok()
    }
    pub fn next_for_delivery(&self) -> Option<Take> {
        self.change(|q| {
            if q.primary != "idle" {
                return None;
            }
            let take = q.waiting.pop_front()?;
            q.primary = "transcribing";
            q.processing = self.managed;
            Some(take)
        })
    }

    fn finish(&self, mut take: Take) {
        self.change(|q| {
            take.sequence = q.next();
            q.waiting.push_back(take);
            q.recording = false;
        });
        self.ready.notify_one();
    }
    /// Cancel the most recent take that hasn't started delivering, or else
    /// the primary one if it is still busy, and acknowledge `record cancel`.
    /// Decided in one change: the primary may have finished since the input
    /// was routed here, and then there is nothing to cancel.
    fn cancel_latest(&self) -> Option<Take> {
        self.change(|q| {
            let take = q.waiting.pop_back();
            if take.is_none() && q.primary_busy() {
                q.cancel = true;
            }
            acknowledge_queue_cancel(&self.dir);
            take
        })
    }

    /// Mark a queued take as recording. A `record cancel` older than this
    /// start drops the latest waiting take, or the busy primary one.
    fn start_recording(&self, request_at: Option<u128>) -> Option<Take> {
        self.change(|q| {
            let cancel = self.dir.join("cancel");
            let mut dropped = None;
            if cancel.exists() && !cancel_targets_start(request_at, read_trigger_stamp(&cancel)) {
                dropped = q.waiting.pop_back();
                if dropped.is_none() && q.primary_busy() {
                    q.cancel = true;
                }
                acknowledge_queue_cancel(&self.dir);
            }
            q.recording = true;
            dropped
        })
    }

    /// `record stop --no-post-process` with no queued take recording: it
    /// applies to the latest waiting take, or the busy primary one.
    fn skip_latest(&self, post_process: Option<bool>) {
        self.change(|q| {
            if let Some(take) = q.waiting.back_mut() {
                if let Some(v) = post_process {
                    take.options.post_process = Some(v);
                }
            } else if post_process == Some(false) && q.primary_busy() {
                q.skip = true;
            }
        });
    }
}

pub(super) enum Input {
    Key(HotkeyEvent),
    Start,
    Stop,
}
pub(super) struct Routed(pub Input, pub oneshot::Sender<()>);

struct Recording {
    identity: Option<TakeIdentity>,
    capture: Box<dyn AudioCapture>,
    model: Option<String>,
    profile: Option<String>,
    started: Instant,
    external: bool,
    no_osd: bool,
    tracker: Option<audio::levels::SpeechTracker>,
    media: Option<recording_media::Lease>,
    background: Option<QueuedPass>,
}

pub(super) struct CaptureServices {
    pub mic: audio::cpal_capture::DictationMic,
    pub levels: Option<audio::levels::LevelHub>,
    pub media: recording_media::Media,
    pub feedback: Option<audio::feedback::Player>,
    /// Off unless the daemon's final pass decodes clauses in the background.
    pub background: Option<BackgroundPass>,
}
impl CaptureServices {
    fn play(&self, event: SoundEvent) {
        if let Some(f) = &self.feedback {
            f.play(event);
        }
    }
}

pub(super) struct Inputs {
    pub keys: Option<mpsc::Receiver<HotkeyEvent>>,
    pub start: tokio::signal::unix::Signal,
    pub stop: tokio::signal::unix::Signal,
}

impl Inputs {
    async fn recv(&mut self) -> Input {
        tokio::select! {
            Some(key) = async {
                match &mut self.keys { Some(rx) => rx.recv().await, None => std::future::pending().await }
            } => Input::Key(key),
            _ = self.start.recv() => Input::Start,
            _ = self.stop.recv() => Input::Stop,
        }
    }

    pub async fn route(
        mut self,
        primary: mpsc::Sender<Routed>,
        queue: Arc<TakeQueue>,
        config: Config,
        services: CaptureServices,
    ) {
        // Off, every input goes to the daemon's loop as it did before
        // queueing existed, and this task never opens the microphone.
        let queueing = config.audio.queue_dictations;
        let mut active: Option<Recording> = None;
        let mut tick = tokio::time::interval(Duration::from_millis(50));
        let mut processing = queue.processing.subscribe();
        loop {
            let input = tokio::select! {
                biased;
                _ = primary.closed() => return,
                input = self.recv() => input,
                _ = tick.tick(), if queueing && queue.accepting_overlap() => {
                    if (active.is_some() || !lock(&queue.order).waiting.is_empty()) && queue.dir.join("cancel").exists() {
                        Input::Key(HotkeyEvent::Cancel)
                    } else if let Some(r) = &active {
                        let silent = match (&r.tracker, config.audio.external_trigger_silence_timeout_secs) {
                            (Some(t), Some(limit)) => t.silence_elapsed().await.as_secs_f32() >= limit,
                            _ => false,
                        };
                        if silent || r.started.elapsed().as_secs() >= u64::from(config.audio.max_duration_secs) { Input::Stop } else { continue }
                    } else {continue}
                }
            };
            let _stop_ack = if matches!(input, Input::Stop) {
                Some(StopAck)
            } else {
                None
            };
            if !queueing
                || !queue.accepting_overlap()
                || matches!(&input, Input::Start) && queue.dir.join("recover").exists()
            {
                let (ack, done) = oneshot::channel();
                processing.borrow_and_update();
                if primary.send(Routed(input, ack)).await.is_err() {
                    return;
                }
                // A stop can itself await the eager decode or final pass.
                // Resume intake as soon as it has relinquished the microphone.
                tokio::select! {
                    _ = done => {},
                    _ = processing.wait_for(|busy| *busy) => {},
                }
                continue;
            }
            let cancelled = matches!(input, Input::Key(HotkeyEvent::Cancel));
            let start = match input {
                Input::Key(HotkeyEvent::Cancel) => {
                    if active.is_none() {
                        if let Some(take) = queue.cancel_latest() {
                            report_cancelled(
                                &config,
                                &take.options,
                                take.identity.as_ref(),
                                take.no_osd,
                            );
                            keep_cancelled(&config, take.pressed().to_vec()).await;
                        }
                        continue;
                    }
                    None
                }
                Input::Key(HotkeyEvent::PasteLast) => continue,
                Input::Key(HotkeyEvent::Released)
                    if config.hotkey.mode == ActivationMode::Toggle =>
                {
                    continue
                }
                Input::Key(HotkeyEvent::Pressed {
                    model_override,
                    profile_override,
                }) => {
                    if active.is_none() {
                        Some((model_override, profile_override, false))
                    } else if config.hotkey.mode == ActivationMode::PushToTalk {
                        continue;
                    } else {
                        None
                    }
                }
                Input::Start if active.is_none() => Some((None, None, true)),
                Input::Stop if active.is_none() => {
                    queue.skip_latest(Overrides::read().post_process);
                    continue;
                }
                Input::Start => {
                    drop(StartRequest::read());
                    continue;
                }
                Input::Key(HotkeyEvent::Released) | Input::Stop => None,
            };
            if let Some((model, profile, external)) = start {
                let identity = TakeIdentity::capture(&queue.dir);
                // As a primary take does: Shuush's cleanup then doesn't keep
                // this take's text back when the focus has moved on by the
                // time it is delivered, which a queued take's usually has.
                if config.output.take_window {
                    if let Some(take) = &identity {
                        take.mark_take_window();
                    }
                }
                let waiting = lock(&queue.order).waiting.len();
                if waiting >= MAX_WAITING {
                    tracing::warn!(
                        "{waiting} dictations are waiting to be delivered; not starting another"
                    );
                    services.play(SoundEvent::Error);
                    if let Some(take) = &identity {
                        record_take_outcome(take, crate::take_counts::Outcome::Error);
                    }
                    if external {
                        let _request = StartRequest::read();
                        apply_start_options();
                        let options = Overrides::read();
                        let _ = read_model_override();
                        let _ = read_bool_override("no_osd");
                        report_outcome(
                            &config,
                            &options,
                            TranscriptOutcome::error(
                                "Three dictations are already waiting to be delivered; try again once one is",
                            ),
                        );
                    }
                    continue;
                }
                let request = external.then(StartRequest::read);
                let older_cancel =
                    queue.start_recording(request.as_ref().and_then(|r| r.issued_at));
                if let Some(take) = older_cancel {
                    report_cancelled(&config, &take.options, take.identity.as_ref(), take.no_osd);
                    keep_cancelled(&config, take.pressed().to_vec()).await;
                }
                if external {
                    apply_start_options();
                }
                let model = model.or_else(read_model_override);
                let no_osd = read_bool_override("no_osd").unwrap_or(false);
                if let Some(problem) = model
                    .as_deref()
                    .and_then(|name| crate::model_catalog::override_route(&config, name).err())
                {
                    tracing::error!("Model override failed: {}", problem);
                    services.play(SoundEvent::Error);
                    if let Some(take) = &identity {
                        record_take_outcome(take, crate::take_counts::Outcome::Error);
                    }
                    let options = Overrides::read();
                    report_outcome(&config, &options, TranscriptOutcome::error(&problem));
                    queue.change(|q| q.recording = false);
                    let n = &config.output.notification;
                    send_notification(
                        "Voxtype: Model Override Failed",
                        &problem,
                        n.show_engine_icon,
                        config.engine,
                        &n.urgency,
                    )
                    .await;
                    continue;
                }
                if config.output.notification.on_recording_start {
                    let n = &config.output.notification;
                    let body = if external {
                        "External trigger"
                    } else if config.hotkey.mode == ActivationMode::Toggle {
                        "Press hotkey again to stop"
                    } else {
                        "Recording..."
                    };
                    send_notification_with_lifetime(
                        "Recording Started",
                        body,
                        n.show_engine_icon,
                        config.engine,
                        &n.urgency,
                        Lifetime::UntilClosed,
                    )
                    .await;
                }
                let refused = identity.clone();
                let result = async {
                    let media = services.media.acquire(&config.audio).await;
                    let mut capture = services.mic.capture(&config.audio)?;
                    let chunks = capture.start().await?;
                    let (chunks, background) = match &services.background {
                        Some(b) => {
                            let (chunks, pass) = b.start(chunks, identity.as_ref());
                            (chunks, Some(pass))
                        }
                        None => (chunks, None),
                    };
                    let tracker = external
                        .then_some(config.audio.external_trigger_silence_timeout_secs)
                        .flatten()
                        .map(|_| {
                            audio::levels::SpeechTracker::new(
                                config.audio.external_trigger_speech_threshold_dbfs,
                            )
                        });
                    if let Some(hub) = &services.levels {
                        audio::levels::spawn_emitter_with_streaming_tap(
                            chunks,
                            hub.frame_sink(),
                            None,
                            None,
                            tracker.clone(),
                        );
                    } else if let Some(t) = tracker.clone() {
                        audio::levels::spawn_silence_tracker(chunks, t);
                    }
                    Ok::<_, crate::error::AudioError>(Recording {
                        identity,
                        capture,
                        model,
                        profile,
                        external,
                        no_osd,
                        started: Instant::now(),
                        tracker,
                        media,
                        background,
                    })
                }
                .await;
                match result {
                    Ok(r) => {
                        active = Some(r);
                        services.play(SoundEvent::RecordingStart);
                        if let Some(cmd) = &config.output.pre_recording_command {
                            if let Err(e) = output::run_hook(cmd, "pre_recording").await {
                                tracing::warn!("{e}");
                            }
                        }
                    }
                    Err(e) => {
                        if let Some(take) = &refused {
                            record_take_outcome(take, crate::take_counts::Outcome::Error);
                        }
                        let options = Overrides::read();
                        report_outcome(&config, &options, TranscriptOutcome::error(&e.to_string()));
                        services.play(SoundEvent::Error);
                        tracing::error!("Queued microphone capture failed: {e}");
                        queue.change(|q| q.recording = false);
                    }
                }
            } else if let Some(mut r) = active.take() {
                let prefix = r.capture.pre_roll_samples();
                let cancel = queue.dir.join("cancel");
                let tail = if cancelled {
                    0
                } else {
                    audio::release_tail::hold(
                        r.capture.as_mut(),
                        config.audio.release_tail(),
                        &config.vad,
                        || cancel.exists(),
                    )
                    .await
                };
                let samples = r.capture.stop().await;
                r.media.take();
                let mut options = Overrides::read();
                options.profile = options.profile.or(r.profile);
                if cancelled || queue.dir.join("cancel").exists() {
                    services.play(SoundEvent::Cancelled);
                    report_cancelled(&config, &options, r.identity.as_ref(), r.no_osd);
                    queue.change(|q| {
                        acknowledge_queue_cancel(&queue.dir);
                        q.recording = false;
                    });
                    if let Ok(mut samples) = samples {
                        samples.drain(..prefix.min(samples.len()));
                        keep_cancelled(&config, samples).await;
                    }
                } else if let Ok(samples) = samples {
                    services.play(SoundEvent::RecordingStop);
                    queue.finish(Take {
                        identity: r.identity,
                        sequence: 0,
                        samples,
                        prefix,
                        tail,
                        options,
                        started: r.started,
                        external: r.external,
                        no_osd: r.no_osd,
                        model: r.model,
                        background: r.background.take(),
                    });
                    end_recording_notification(
                        "Recording Stopped",
                        "Transcribing...",
                        &config.output.notification,
                        config.engine,
                    )
                    .await;
                } else {
                    report_cancelled(&config, &options, r.identity.as_ref(), r.no_osd);
                    queue.change(|q| q.recording = false);
                }
                if r.external {
                    if let Some(cmd) = &config.audio.external_trigger_stop_command {
                        let _ = output::run_hook(cmd, "external_trigger_stop").await;
                    }
                }
            }
        }
    }
}

/// Keep a cancelled queued take for `record recover`, as a cancelled primary
/// take is, and say whether it was kept.
async fn keep_cancelled(config: &Config, pressed: Vec<f32>) {
    let kept = keep_cancelled_take(pressed).await;
    end_recording_notification(
        "Cancelled",
        if kept {
            KEPT_BODY
        } else {
            "Recording discarded"
        },
        &config.output.notification,
        config.engine,
    )
    .await;
}

/// A queued take that ends without text says so where a primary take
/// does: its `--file` sidecar, and, for a take with an id, the OSD outcome
/// under that id (a frontend following another take ignores it).
fn report_cancelled(
    config: &Config,
    options: &Overrides,
    identity: Option<&TakeIdentity>,
    no_osd: bool,
) {
    report_outcome(config, options, TranscriptOutcome::empty());
    if let Some(take) = identity {
        record_take_outcome(take, crate::take_counts::Outcome::Cancelled);
        let now = osd::session::now_unix_ms();
        osd::session::write_outcome(
            &Config::runtime_dir(),
            &osd::session::OsdOutcome {
                outcome: osd::session::OutcomeKind::Cancelled.for_identified_take(),
                take_id: Some(take.id.clone()),
                session_started_at_ms: now,
                suppressed: no_osd,
                chars: 0,
                limit_reached: false,
                at_ms: now,
            },
        );
    }
}
/// The one `take_outcome` line of a queued take that ends here, before the
/// daemon ever has it (cancelled, or refused before it recorded).
fn record_take_outcome(take: &TakeIdentity, outcome: crate::take_counts::Outcome) {
    let counts = crate::take_counts::TakeCounts {
        outcome: Some(outcome),
        private: take.private(),
        ..Default::default()
    };
    if let Err(e) = crate::take_counts::record(&take.dir, &take.id, &counts) {
        tracing::debug!("Could not write the take's outcome: {e}");
    }
}

fn report_outcome(config: &Config, options: &Overrides, outcome: TranscriptOutcome) {
    let out = apply_output_override(&config.output, options.output.clone());
    if out.mode == OutputMode::File {
        if let Some(path) = out.file_path {
            write_result_sidecar(&path, &outcome);
        }
    }
}

fn acknowledge_queue_cancel(dir: &Path) {
    if let Some(stamp) = read_trigger_stamp(&dir.join("cancel")) {
        let _ = std::fs::write(dir.join("cancel_ack"), stamp.to_string());
    }
    let _ = std::fs::remove_file(dir.join("cancel"));
}

pub(super) struct ControlFiles(PathBuf);
impl ControlFiles {
    pub fn publish(dir: &Path, enabled: bool) -> std::io::Result<Self> {
        for key in ["stop_requested", "start_options", "cancel_ack"] {
            let _ = std::fs::remove_file(dir.join(key));
        }
        let marker = dir.join("queue_pid");
        if enabled {
            std::fs::write(&marker, std::process::id().to_string())?;
        } else if let Err(e) = std::fs::remove_file(&marker) {
            if e.kind() != std::io::ErrorKind::NotFound {
                return Err(e);
            }
        }
        Ok(Self(marker))
    }
}
impl Drop for ControlFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
struct StopAck;
impl Drop for StopAck {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(Config::runtime_dir().join("stop_requested"));
    }
}
pub(super) fn apply_start_options() {
    let dir = Config::runtime_dir();
    let path = dir.join("start_options");
    if let Ok(bytes) = std::fs::read(&path) {
        let _ = std::fs::remove_file(path);
        if let Ok(options) =
            serde_json::from_slice::<std::collections::BTreeMap<String, String>>(&bytes)
        {
            for (key, value) in options {
                if RECORDING_OVERRIDE_FILES.contains(&key.as_str()) || key == "no_osd_override" {
                    if let Err(e) = std::fs::write(dir.join(key), value) {
                        tracing::warn!("Recording option: {e}");
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_pid_matches_the_intake_switch_and_clears_stale_state() {
        let dir = tempfile::tempdir().unwrap();
        let pid = dir.path().join("queue_pid");
        std::fs::write(&pid, "stale").unwrap();
        let off =
            ControlFiles::publish(dir.path(), Config::default().audio.queue_dictations).unwrap();
        assert!(!pid.exists());
        drop(off);
        let on = ControlFiles::publish(dir.path(), true).unwrap();
        assert_eq!(
            std::fs::read_to_string(&pid).unwrap(),
            std::process::id().to_string()
        );
        drop(on);
        assert!(!pid.exists());
    }

    fn sample_take(tag: f32) -> Take {
        Take {
            identity: None,
            sequence: 0,
            model: None,
            options: Overrides::default(),
            samples: vec![tag; 160],
            prefix: 0,
            tail: 0,
            started: Instant::now(),
            external: false,
            no_osd: false,
            background: None,
        }
    }

    #[test]
    fn sequence_numbers_and_state_file_stay_in_order_across_overlapping_takes() {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state");
        let queue = TakeQueue::running_in(Some(state.clone()), dir.path());
        let read_state = || std::fs::read_to_string(&state).unwrap();

        queue.primary("idle");
        assert_eq!(read_state(), "idle");

        // Primary starts and stops recording (sequence 1).
        queue.primary("recording");
        assert_eq!(read_state(), "recording");
        queue.primary_finished_capture();
        assert_eq!(read_state(), "transcribing");
        assert!(queue.accepting_overlap());

        // Overlapping take 2 records and finishes while take 1 is transcribing.
        queue.change(|q| q.recording = true);
        assert_eq!(read_state(), "recording");
        queue.finish(sample_take(2.0));
        assert_eq!(read_state(), "transcribing");

        // Overlapping take 3 records and finishes while take 1 is still transcribing.
        queue.change(|q| q.recording = true);
        assert_eq!(read_state(), "recording");
        queue.finish(sample_take(3.0));
        assert_eq!(read_state(), "transcribing");

        // While take 1 is still transcribing, delivery does not release take 2.
        assert!(queue.next_for_delivery().is_none());

        // Take 1 finishes: state must stay "transcribing" (no idle flicker) because take 2 & 3 wait.
        queue.primary("idle");
        assert_eq!(read_state(), "transcribing");

        // Take 2 is popped next with sequence 2, then take 3 with sequence 3.
        let t2 = queue.next_for_delivery().expect("take 2 ready");
        assert_eq!(t2.sequence, 2);
        assert_eq!(t2.samples[0], 2.0);
        assert_eq!(read_state(), "transcribing");
        assert!(queue.next_for_delivery().is_none());

        // Cancel waiting take 3 before take 2 finishes: take 3 is dropped.
        let dropped = queue.cancel_latest().expect("take 3 dropped");
        assert_eq!(dropped.sequence, 3);

        // Take 2 finishes with nothing left waiting or recording: state becomes idle immediately.
        queue.primary("idle");
        assert_eq!(read_state(), "idle");
        assert!(!queue.accepting_overlap());
        assert!(queue.next_for_delivery().is_none());
    }

    /// The primary take finishes between the routing check and the cancel:
    /// nothing is left to cancel, so nothing may stay armed for the next take,
    /// and `record cancel` is still acknowledged.
    #[test]
    fn a_cancel_that_arrives_after_the_primary_finished_arms_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let queue = TakeQueue::running_in(Some(dir.path().join("state")), dir.path());
        let cancel = dir.path().join("cancel");
        let armed = || lock(&queue.order).cancel;

        queue.primary_finished_capture();
        assert!(queue.accepting_overlap());
        queue.primary("idle");
        std::fs::write(&cancel, "41").unwrap();
        assert!(queue.cancel_latest().is_none());
        assert!(!armed());
        assert!(!cancel.exists());
        assert_eq!(
            std::fs::read_to_string(dir.path().join("cancel_ack")).unwrap(),
            "41"
        );
        assert!(!queue.cancel_primary());

        std::fs::write(&cancel, "42").unwrap();
        assert!(queue.start_recording(None).is_none());
        assert!(
            !armed(),
            "a stale cancel at a start while idle arms nothing"
        );
        assert!(!cancel.exists());
        queue.change(|q| q.recording = false);

        queue.skip_latest(Some(false));
        assert!(!lock(&queue.order).skip);

        queue.primary_finished_capture();
        assert!(queue.cancel_latest().is_none());
        assert!(armed(), "a busy primary take is cancelled");
        queue.skip_latest(Some(false));
        assert!(queue.skip_post_process());
        assert!(queue.cancel_primary());
        assert!(!armed());
    }

    #[test]
    fn a_panic_while_the_queue_is_locked_does_not_poison_it() {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state");
        let queue = TakeQueue::running_in(Some(state.clone()), dir.path());
        let crashed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            queue.change(|q| {
                q.recording = true;
                panic!("a change that panics");
            })
        }));
        assert!(crashed.is_err());
        assert!(queue.order.is_poisoned());
        assert!(queue.accepting_overlap());
        queue.change(|q| q.recording = false);
        queue.primary("idle");
        assert_eq!(std::fs::read_to_string(&state).unwrap(), "idle");
        assert!(!queue.accepting_overlap());
    }

    #[test]
    fn active_overlapping_recording_is_not_overwritten_when_primary_finishes() {
        let dir = tempfile::tempdir().unwrap();
        let state = dir.path().join("state");
        let queue = TakeQueue::running_in(Some(state.clone()), dir.path());
        let read_state = || std::fs::read_to_string(&state).unwrap();

        queue.primary_finished_capture();
        assert_eq!(read_state(), "transcribing");

        queue.change(|q| q.recording = true);
        assert_eq!(read_state(), "recording");

        // Primary finishes while the new take is still recording.
        queue.primary("idle");
        assert_eq!(read_state(), "recording");
        assert!(queue.accepting_overlap());

        // Cancelling the active recording with no other work returns straight to idle.
        queue.change(|q| q.recording = false);
        assert_eq!(read_state(), "idle");
        assert!(!queue.accepting_overlap());
    }

    /// A queued take decodes its clauses while it records, waits while the
    /// primary take's final pass runs, writes them to its own take's
    /// `clauses.txt`, and a cancel (dropping it) stops the pass and removes
    /// the file.
    #[tokio::test(start_paused = true)]
    async fn a_queued_take_decodes_its_clauses_while_it_records() {
        struct Len(std::sync::atomic::AtomicUsize);
        impl Transcriber for Len {
            fn transcribe(&self, audio: &[f32]) -> std::result::Result<String, crate::error::TranscribeError> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(format!("clause of {} samples.", audio.len()))
            }
        }
        let rt = tempfile::tempdir().unwrap();
        std::fs::write(rt.path().join("take_id"), "41").unwrap();
        let dir = rt.path().join("takes/41");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("privacy"), "known:atspi").unwrap();
        let identity = TakeIdentity::capture(rt.path()).unwrap();
        let model = Arc::new(Len(Default::default()));
        let busy = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let background = BackgroundPass {
            model: Arc::new(Mutex::new(Some(model.clone() as Arc<dyn Transcriber>))),
            busy: busy.clone(),
            sample_rate: 16_000,
            segment_secs: 20.0,
            rule: crate::transcribe::incremental::PauseRule {
                pause_secs: 0.45,
                tail_secs: 0.25,
                min_clause_secs: 3.0,
            },
            text: Arc::new(crate::text::TextProcessor::new(&Default::default())),
            english: true,
        };
        let (tx, rx) = mpsc::channel(256);
        let (_forwarded, pass) = background.start(rx, Some(&identity));
        let speech = |secs: f32| (0..(secs * 16_000.0) as usize).map(|i| 0.3 * (i as f32 * 0.07).sin());
        let hush = |secs: f32| (0..(secs * 16_000.0) as usize).map(|i| 0.0005 * ((i * 7919 % 1000) as f32 / 500.0 - 1.0));
        let audio: Vec<f32> = hush(0.3).chain(speech(3.5)).chain(hush(0.8)).chain(speech(1.0)).collect();
        let mut fed = 0;
        let mut feed = |upto: f32, tx: mpsc::Sender<Vec<f32>>| {
            let end = ((upto * 16_000.0) as usize).min(audio.len());
            let chunks: Vec<Vec<f32>> = audio[fed..end].chunks(1600).map(<[f32]>::to_vec).collect();
            fed = end;
            async move {
                for c in chunks {
                    tx.send(c).await.unwrap();
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
            }
        };
        // The primary take's final pass is running: nothing is decoded.
        feed(4.8, tx.clone()).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(model.0.load(std::sync::atomic::Ordering::SeqCst), 0);
        // It is done: the clause is decoded and published for this take.
        busy.store(false, std::sync::atomic::Ordering::SeqCst);
        feed(5.6, tx.clone()).await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        let file = dir.join(crate::take_clauses::FILE);
        let written = std::fs::read_to_string(&file).unwrap();
        assert_eq!(written.lines().count(), 1, "{written}");
        // Cancelled: the pass and the file go with it.
        drop(pass);
        assert!(!file.exists());
    }
}
