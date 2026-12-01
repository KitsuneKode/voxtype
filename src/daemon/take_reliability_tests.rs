// A take is never lost to its model. When the GPU can't load or run the
// model, the same model transcribes the take on the CPU; when that fails too
// the audio is kept (without pre-roll, never for a private field) and the
// history entry points at it. Every case that can write a file runs in a
// private child process with its own home and runtime directories, and no
// case loads a real model: the CPU fallback is a fake.

/// A model the GPU can't run: every transcription fails as an exhausted
/// CUDA arena does.
struct GpuFull;
impl Transcriber for GpuFull {
    fn transcribe(&self, _audio: &[f32]) -> TranscriptionResult {
        Err(crate::error::TranscribeError::InferenceFailed(
            "BFCArena: Failed to allocate memory for requested buffer".into(),
        ))
    }
}

/// The model on the CPU: answers `text`, or fails when `text` is `None`.
/// Each load is counted; a load waits for `gate` when there is one.
struct CpuModel {
    text: Option<&'static str>,
    heard: std::sync::Mutex<Vec<usize>>,
}
impl Transcriber for CpuModel {
    fn transcribe(&self, audio: &[f32]) -> TranscriptionResult {
        self.heard.lock().unwrap().push(audio.len());
        self.text.map(str::to_string).ok_or_else(|| {
            crate::error::TranscribeError::InferenceFailed("the CPU failed too".into())
        })
    }
    fn as_streaming(&self) -> Option<&dyn crate::transcribe::StreamingTranscriber> {
        Some(self)
    }
}
impl crate::transcribe::StreamingTranscriber for CpuModel {
    fn start_stream(
        &self,
        mut samples_rx: tokio::sync::mpsc::Receiver<Vec<f32>>,
    ) -> std::result::Result<StreamHandle, crate::error::TranscribeError> {
        let (_events, events_rx) = tokio::sync::mpsc::channel(1);
        let (cancel, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            tokio::select! {
                _ = async { while samples_rx.recv().await.is_some() {} } => {}
                _ = cancel_rx => {}
            }
            Ok(())
        });
        Ok(StreamHandle {
            events: events_rx,
            cancel,
            task,
        })
    }
}

struct CpuFallbackProbe {
    model: Arc<CpuModel>,
    loads: Arc<std::sync::atomic::AtomicUsize>,
    gate: Arc<std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>>,
}

impl CpuFallbackProbe {
    fn new(text: Option<&'static str>) -> Self {
        Self {
            model: Arc::new(CpuModel {
                text,
                heard: Default::default(),
            }),
            loads: Default::default(),
            gate: Default::default(),
        }
    }
    /// The next load waits until the returned sender sends or drops.
    fn hold(&self) -> std::sync::mpsc::Sender<()> {
        let (release, wait) = std::sync::mpsc::channel();
        *self.gate.lock().unwrap() = Some(wait);
        release
    }
    fn fallback(&self) -> CpuFallback {
        let (model, loads, gate) = (self.model.clone(), self.loads.clone(), self.gate.clone());
        Arc::new(move |_: &Config| {
            loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if let Some(wait) = gate.lock().unwrap().take() {
                let _ = wait.recv_timeout(Duration::from_secs(10));
            }
            if model.text.is_none() {
                return Some(Err(crate::error::TranscribeError::InitFailed(
                    "the CPU could not load it either".into(),
                )));
            }
            Some(Ok(model.clone() as Arc<dyn Transcriber>))
        })
    }
    fn loads(&self) -> usize {
        self.loads.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn heard(&self) -> Vec<usize> {
        self.model.heard.lock().unwrap().clone()
    }
}

/// Recordings kept for a retry, in this private case's state directory.
fn kept_recordings() -> Vec<PathBuf> {
    std::fs::read_dir(crate::failed_recording::dir())
        .map(|dir| dir.map(|e| e.unwrap().path()).collect())
        .unwrap_or_default()
}

fn osd_outcome() -> String {
    let text =
        std::fs::read_to_string(Config::runtime_dir().join(osd::session::OUTCOME_FILE)).unwrap();
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    json["outcome"].as_str().unwrap().to_string()
}

/// No desktop notification leaves a private case.
fn no_notifications(root: &Path) {
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::env::set_var("PATH", &bin);
}

/// Record `samples` (the first `pre` of them pre-roll) as a batch take with
/// `daemon`, stop it, and hand its transcription to the result handler.
async fn batch_take(daemon: &mut Daemon, samples: Vec<f32>, pre: usize) -> State {
    daemon
        .mic
        .fixtures
        .lock()
        .unwrap()
        .push_back(Box::new(WarmAudio {
            samples,
            prefix: pre,
            started: opened_flag(),
        }));
    let mut capture = Some(daemon.start_recording_capture(false).await.unwrap());
    assert_eq!(daemon.pre_roll_samples, pre);
    let mut state = State::Recording {
        started_at: Instant::now(),
        model_override: None,
    };
    daemon.begin_osd_session(&state);
    daemon.update_state("recording");
    assert!(
        daemon
            .start_transcription_task(&mut state, &mut capture, None)
            .await
    );
    state
}

async fn finish_take(daemon: &mut Daemon, state: &mut State) {
    let result = daemon.transcription_task.take().unwrap().await;
    daemon.handle_transcription_result(state, result).await;
}

/// The GPU fails the take; the model on the CPU transcribes the same audio
/// and its text is delivered. Nothing is kept: nothing was lost.
#[tokio::test]
async fn a_take_the_gpu_fails_is_transcribed_on_the_cpu() {
    const NAME: &str =
        "daemon::tests::history_contracts::a_take_the_gpu_fails_is_transcribed_on_the_cpu";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.transcriber_preloaded = Some(Arc::new(GpuFull));
    let cpu = CpuFallbackProbe::new(Some("written on the cpu"));
    daemon.cpu_fallback = cpu.fallback();

    let mut state = batch_take(&mut daemon, warm_take(0, 24000), 0).await;
    finish_take(&mut daemon, &mut state).await;

    assert_eq!(cpu.loads(), 1);
    assert_eq!(cpu.heard(), [24000], "the whole take, once");
    assert_eq!(
        std::fs::read_to_string(root.path().join("transcript.txt"))
            .unwrap()
            .trim(),
        "written on the cpu"
    );
    assert!(kept_recordings().is_empty());
    let entries = wait_for_entries(root.path(), 1).await;
    assert_eq!(entries[0].outcome, crate::history::Outcome::Delivered);
    assert_eq!(entries[0].audio_ref, None);
}

/// A model that can't even load (a full GPU at load time) is not the end of
/// the take either: the CPU loads it and transcribes the take.
#[tokio::test]
async fn a_take_whose_model_cannot_load_is_transcribed_on_the_cpu() {
    const NAME: &str =
        "daemon::tests::history_contracts::a_take_whose_model_cannot_load_is_transcribed_on_the_cpu";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon
        .config
        .set_model_for(TranscriptionEngine::Parakeet, "/nonexistent/parakeet-model");
    daemon.transcriber_preloaded = None;
    let cpu = CpuFallbackProbe::new(Some("loaded on the cpu"));
    daemon.cpu_fallback = cpu.fallback();

    let mut state = batch_take(&mut daemon, warm_take(0, 24000), 0).await;
    finish_take(&mut daemon, &mut state).await;

    assert_eq!(cpu.heard(), [24000]);
    assert_eq!(
        std::fs::read_to_string(root.path().join("transcript.txt"))
            .unwrap()
            .trim(),
        "loaded on the cpu"
    );
    assert!(kept_recordings().is_empty());
}

/// The GPU and the CPU both fail. The take's audio, from where the key went
/// down (no pre-roll), is kept; its history entry points at it for `voxtype
/// history retry`, and the OSD says it was kept instead of that the take
/// failed.
#[tokio::test]
async fn when_the_gpu_and_the_cpu_fail_the_audio_is_kept_for_a_retry() {
    const NAME: &str = "daemon::tests::history_contracts::when_the_gpu_and_the_cpu_fail_the_audio_is_kept_for_a_retry";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    daemon.transcriber_preloaded = Some(Arc::new(GpuFull));
    let cpu = CpuFallbackProbe::new(None);
    daemon.cpu_fallback = cpu.fallback();
    let (pre, pressed) = (4000, 24000);

    let mut state = batch_take(&mut daemon, warm_take(pre, pressed), pre).await;
    finish_take(&mut daemon, &mut state).await;

    assert_eq!(cpu.loads(), 1);
    assert!(state.is_idle());
    let kept = kept_recordings();
    assert_eq!(kept.len(), 1);
    assert_eq!(wav_len(&kept[0]), pressed, "no pre-roll on disk");
    assert_eq!(osd_outcome(), "audio_kept");
    let entries = wait_for_entries(root.path(), 1).await;
    assert_eq!(
        entries[0].outcome,
        crate::history::Outcome::TranscriptionFailed
    );
    assert_eq!(
        entries[0].audio_ref.as_deref(),
        Some(kept[0].to_str().unwrap())
    );
    assert!(
        entries[0]
            .error
            .as_deref()
            .unwrap()
            .contains("allocate memory"),
        "the GPU's error, the real cause: {:?}",
        entries[0].error
    );
    assert!(!root.path().join("transcript.txt").exists());
}

/// A take in a private field keeps nothing when both fail: no file, no
/// reference, and the OSD says it failed.
#[tokio::test]
async fn a_private_take_that_fails_keeps_nothing() {
    const NAME: &str = "daemon::tests::history_contracts::a_private_take_that_fails_keeps_nothing";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    daemon.transcriber_preloaded = Some(Arc::new(GpuFull));
    let cpu = CpuFallbackProbe::new(None);
    daemon.cpu_fallback = cpu.fallback();
    let runtime = Config::runtime_dir();
    std::fs::create_dir_all(&runtime).unwrap();
    std::fs::write(runtime.join("sensitive_field"), "1").unwrap();

    let mut state = batch_take(&mut daemon, warm_take(0, 24000), 0).await;
    finish_take(&mut daemon, &mut state).await;

    assert!(kept_recordings().is_empty());
    assert_eq!(osd_outcome(), "error");
}

/// A cancel while the CPU is still transcribing ends the take there: the
/// late text is never delivered and nothing is kept.
#[tokio::test]
async fn a_cancel_during_the_cpu_fallback_delivers_and_keeps_nothing() {
    const NAME: &str = "daemon::tests::history_contracts::a_cancel_during_the_cpu_fallback_delivers_and_keeps_nothing";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    daemon.transcriber_preloaded = Some(Arc::new(GpuFull));
    let cpu = CpuFallbackProbe::new(Some("too late"));
    let release = cpu.hold();
    daemon.cpu_fallback = cpu.fallback();

    let mut state = batch_take(&mut daemon, warm_take(0, 24000), 0).await;
    until_true(|| cpu.loads() == 1).await;
    daemon
        .cancel_requested_session(
            &mut state, &mut None, &mut None, &mut None, &mut None, &mut None,
        )
        .await;
    assert!(state.is_idle());
    assert!(daemon.transcription_task.is_none());
    drop(release);
    tokio::time::sleep(Duration::from_millis(100)).await;

    assert!(!root.path().join("transcript.txt").exists());
    assert!(kept_recordings().is_empty());
    assert_eq!(osd_outcome(), "cancelled");
}

/// A streaming take whose model the GPU can't load, after its retries, gets
/// the model on the CPU and goes on: the mic's buffered audio is attached to
/// the CPU stream. Once the take is over the CPU model is dropped, so the
/// next take tries the GPU again.
#[tokio::test]
async fn a_streaming_take_goes_on_on_the_cpu_when_the_gpu_cannot_load() {
    let mut daemon = parakeet_daemon(false);
    let cpu = CpuFallbackProbe::new(Some("streamed on the cpu"));
    daemon.cpu_fallback = cpu.fallback();
    let (pending, loaded) = failed_streaming_load(STREAMING_LOAD_RETRY_MS.len(), false);
    let mut state = non_file_streaming_state();
    let mut capture: Option<Box<dyn AudioCapture>> =
        Some(Box::new(FakeCapture(Some(vec![0.25; 4800]))));
    let (mut handle, mut session, mut chain) = (None, None, None);

    daemon
        .complete_streaming_load(
            pending,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;
    let mut on_cpu = daemon.streaming_load_task.take().expect("a CPU load");
    assert!(on_cpu.on_cpu);
    let loaded = (&mut on_cpu.task).await;
    daemon
        .complete_streaming_load(
            on_cpu,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;

    assert_eq!(cpu.loads(), 1);
    assert!(state.is_streaming(), "the take goes on");
    assert!(handle.is_some(), "the CPU model streams the take");
    assert!(capture.is_some(), "the mic still records");
    assert!(daemon.preloaded_on_cpu);
    assert!(daemon.transcriber_preloaded.is_some());

    if let Some(h) = handle.take() {
        let _ = h.cancel.send(());
        let _ = h.task.await;
    }
    daemon.drop_cpu_fallback();
    assert!(!daemon.preloaded_on_cpu);
    assert!(
        daemon.transcriber_preloaded.is_none(),
        "the next take loads on the GPU"
    );
}

/// A streaming take whose model neither the GPU nor the CPU could load is
/// ended, and its audio kept without its pre-roll, with the history entry
/// pointing at it.
#[tokio::test]
async fn a_streaming_take_no_model_could_serve_keeps_its_audio() {
    const NAME: &str =
        "daemon::tests::history_contracts::a_streaming_take_no_model_could_serve_keeps_its_audio";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    let cpu = CpuFallbackProbe::new(None);
    daemon.cpu_fallback = cpu.fallback();
    let (pre, pressed) = (4000, 24000);
    daemon.pre_roll_samples = pre;
    let mut state = non_file_streaming_state();
    daemon.begin_osd_session(&state);
    daemon.update_state("streaming");
    let mut capture: Option<Box<dyn AudioCapture>> = Some(Box::new(WarmAudio {
        samples: warm_take(pre, pressed),
        prefix: pre,
        started: opened_flag(),
    }));
    let (mut handle, mut session, mut chain) = (None, None, None);
    let (pending, loaded) = failed_streaming_load(STREAMING_LOAD_RETRY_MS.len(), false);

    daemon
        .complete_streaming_load(
            pending,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;
    let mut on_cpu = daemon.streaming_load_task.take().expect("a CPU load");
    let loaded = (&mut on_cpu.task).await;
    daemon
        .complete_streaming_load(
            on_cpu,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;

    assert!(state.is_idle());
    assert!(capture.is_none(), "the mic is stopped");
    let kept = kept_recordings();
    assert_eq!(kept.len(), 1);
    assert_eq!(wav_len(&kept[0]), pressed, "no pre-roll on disk");
    assert_eq!(osd_outcome(), "audio_kept");
    let entries = wait_for_entries(root.path(), 1).await;
    assert_eq!(
        entries[0].outcome,
        crate::history::Outcome::TranscriptionFailed
    );
    assert_eq!(
        entries[0].audio_ref.as_deref(),
        Some(kept[0].to_str().unwrap())
    );
}

/// A cancel while the CPU model is still loading ends the take; the load
/// that finishes afterwards keeps nothing and its model is dropped.
#[tokio::test]
async fn a_cancel_while_the_cpu_model_loads_keeps_nothing() {
    const NAME: &str =
        "daemon::tests::history_contracts::a_cancel_while_the_cpu_model_loads_keeps_nothing";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    daemon.transcriber_preloaded = None;
    let cpu = CpuFallbackProbe::new(Some("never shown"));
    let release = cpu.hold();
    daemon.cpu_fallback = cpu.fallback();
    let mut state = non_file_streaming_state();
    daemon.begin_osd_session(&state);
    daemon.update_state("streaming");
    let mut capture: Option<Box<dyn AudioCapture>> =
        Some(Box::new(FakeCapture(Some(vec![0.25; 24000]))));
    let (mut handle, mut session, mut chain) = (None, None, None);
    let (pending, loaded) = failed_streaming_load(STREAMING_LOAD_RETRY_MS.len(), false);
    daemon
        .complete_streaming_load(
            pending,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;
    let mut on_cpu = daemon.streaming_load_task.take().expect("a CPU load");
    until_true(|| cpu.loads() == 1).await;

    daemon
        .cancel_requested_session(
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
            &mut None,
        )
        .await;
    assert!(state.is_idle());
    drop(release);
    let loaded = (&mut on_cpu.task).await;
    daemon
        .complete_streaming_load(
            on_cpu,
            loaded,
            &mut state,
            &mut capture,
            &mut handle,
            &mut session,
            &mut chain,
        )
        .await;

    assert!(state.is_idle(), "a late load doesn't revive the take");
    assert!(handle.is_none());
    daemon.drop_cpu_fallback();
    assert!(daemon.transcriber_preloaded.is_none());
    assert!(kept_recordings().is_empty());
    assert_eq!(osd_outcome(), "cancelled");
}

/// A final pass the GPU can't do, whole or in pieces, is decoded on the CPU.
#[tokio::test]
async fn a_final_pass_the_gpu_cannot_do_runs_on_the_cpu() {
    let gpu = Arc::new(ArenaLimited {
        limit: 0,
        calls: Default::default(),
    });
    let audio = Arc::new(paused_speech(12));
    let first = gpu.transcribe(&audio);
    let started = Instant::now();
    let cpu = CpuFallbackProbe::new(Some("the whole take"));
    let text = retry_failed_final_pass(
        first,
        gpu.clone(),
        audio.clone(),
        16000,
        started,
        Some((cpu.fallback(), Config::default())),
    )
    .await;
    assert_eq!(text.unwrap(), "the whole take");
    assert_eq!(cpu.heard(), [12 * 16000]);

    let failing = CpuFallbackProbe::new(None);
    let first = gpu.transcribe(&audio);
    let text = retry_failed_final_pass(
        first,
        gpu,
        audio,
        16000,
        started,
        Some((failing.fallback(), Config::default())),
    )
    .await;
    assert!(
        text.unwrap_err().to_string().contains("allocate memory"),
        "the GPU's error is the one reported"
    );
}

/// An on-stop streaming take whose final pass failed everywhere, with
/// nothing streamed to fall back on, keeps its audio instead of ending as
/// "nothing heard".
#[tokio::test]
async fn a_failed_final_pass_with_nothing_streamed_keeps_the_audio() {
    const NAME: &str = "daemon::tests::history_contracts::a_failed_final_pass_with_nothing_streamed_keeps_the_audio";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let (mut daemon, _) = quiet_daemon(root.path());
    daemon.config.audio.keep_failed_recordings = true;
    let (pre, pressed) = (4000, 24000);
    daemon.pre_roll_samples = pre;
    let mut state = State::Streaming {
        started_at: Instant::now(),
        model_override: None,
        partial_buffer: String::new(),
        finalized_text: String::new(),
        typed_chars: 0,
        file_output_path: None,
        defer_commit: true,
    };
    daemon.begin_osd_session(&state);
    daemon.update_state("streaming");
    let audio = Arc::new(warm_take(pre, pressed));
    daemon.final_pass_task = Some(tokio::spawn(async move {
        (Err("Failed to allocate memory".to_string()), audio)
    }));
    let mut session = Some(StreamingSession::new());

    daemon
        .end_streaming(
            &mut state,
            &mut None,
            &mut None,
            &mut session,
            &mut None,
            StreamingEndReason::Completed,
        )
        .await;

    assert!(state.is_idle());
    let kept = kept_recordings();
    assert_eq!(kept.len(), 1);
    assert_eq!(wav_len(&kept[0]), pressed);
    assert_eq!(osd_outcome(), "audio_kept");
    let entries = wait_for_entries(root.path(), 1).await;
    assert_eq!(
        entries[0].outcome,
        crate::history::Outcome::TranscriptionFailed
    );
    assert!(entries[0].audio_ref.is_some());
}
