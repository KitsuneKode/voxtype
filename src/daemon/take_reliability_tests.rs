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
        Vec::new(),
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
        Vec::new(),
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
        (
            Err("Failed to allocate memory".to_string()),
            audio,
            Default::default(),
        )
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

/// An on-stop streaming take whose final pass failed everywhere but that
/// streamed some text: the streamed text still goes out, and the recording
/// is kept (without its pre-roll) so `voxtype history retry` can redo it.
#[tokio::test]
async fn a_failed_final_pass_after_streamed_text_delivers_it_and_keeps_the_audio() {
    const NAME: &str = "daemon::tests::history_contracts::a_failed_final_pass_after_streamed_text_delivers_it_and_keeps_the_audio";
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
        (
            Err("Failed to allocate memory".to_string()),
            audio,
            Default::default(),
        )
    }));
    let mut session = StreamingSession::new();
    session.commit_segment_silent("we were saying something");
    let mut session = Some(session);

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
    finish_transcription(&mut daemon).await;

    let kept = kept_recordings();
    assert_eq!(kept.len(), 1, "the recording is kept for a retry");
    assert_eq!(wav_len(&kept[0]), pressed, "without its pre-roll");
    assert_ne!(osd_outcome(), "audio_kept", "the take did land");
    let typed = std::fs::read_to_string(root.path().join("transcript.txt")).unwrap_or_default();
    assert!(
        typed.contains("we were saying something"),
        "the streamed text went out: {typed:?}"
    );
    let entries = wait_for_entries(root.path(), 1).await;
    assert!(
        entries[0].audio_ref.is_some(),
        "history links the kept recording"
    );
}

// Queued takes with `[output] take_window`.

/// Shuush's toggle at a key-down: take `id` starts in window `0x<id>`.
fn shuush_starts(id: &str) {
    let runtime = Config::runtime_dir();
    let dir = runtime.join("takes").join(id);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("target_window"),
        format!(r#"{{"address":"0x{id}","pid":{id}}}"#),
    )
    .unwrap();
    std::fs::write(runtime.join("take_id"), id).unwrap();
}

/// A stand-in Hyprland for one private case: its IPC socket answers which
/// window has focus, which windows exist and focus requests, and a `hyprctl`
/// on PATH answers `activewindow -j` the same. Every focus change is logged.
/// The real compositor is never asked: the socket lives in the case's own
/// runtime directory under a made-up signature.
struct FakeHyprland {
    focused: Arc<std::sync::Mutex<String>>,
    focus_log: Arc<std::sync::Mutex<Vec<String>>>,
}

impl FakeHyprland {
    fn start(root: &Path, windows: &[&str], focused: &str) -> Self {
        use std::io::{Read, Write};
        let runtime = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").unwrap());
        assert!(
            runtime.starts_with(std::env::temp_dir()),
            "a private runtime"
        );
        std::env::set_var("HYPRLAND_INSTANCE_SIGNATURE", "voxtype-test");
        let dir = runtime.join("hypr").join("voxtype-test");
        std::fs::create_dir_all(&dir).unwrap();
        let listener = std::os::unix::net::UnixListener::bind(dir.join(".socket.sock")).unwrap();
        let state = root.join("activewindow.json");
        let publish = {
            let state = state.clone();
            // A window's pid is its address read as a number, as
            // `shuush_starts` records it.
            move |address: &str| {
                let pid = u64::from_str_radix(&address[2..], 16).unwrap();
                std::fs::write(
                    &state,
                    format!(r#"{{"address":"{address}","pid":{pid},"class":"test"}}"#),
                )
                .unwrap()
            }
        };
        publish(focused);
        let bin = root.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        crate::test_support::write_script(
            &bin.join("hyprctl"),
            // Shell builtins only: PATH holds nothing else in a private case.
            &format!(
                "#!/bin/sh\nIFS= read -r line < {}\nprintf '%s\\n' \"$line\"\n",
                state.display()
            ),
        );
        let me = Self {
            focused: Arc::new(std::sync::Mutex::new(focused.to_string())),
            focus_log: Default::default(),
        };
        let (current, log) = (me.focused.clone(), me.focus_log.clone());
        let windows: Vec<String> = windows.iter().map(|w| w.to_string()).collect();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut buffer = [0u8; 512];
                let n = stream.read(&mut buffer).unwrap_or(0);
                let request = String::from_utf8_lossy(&buffer[..n]).to_string();
                let reply = if request == "j/activewindow" {
                    let address = current.lock().unwrap().clone();
                    let pid = u64::from_str_radix(&address[2..], 16).unwrap();
                    format!(r#"{{"address":"{address}","pid":{pid},"class":"test"}}"#)
                } else if request == "j/clients" {
                    let clients: Vec<_> = windows
                        .iter()
                        .map(|w| format!(r#"{{"address":"{w}","mapped":true}}"#))
                        .collect();
                    format!("[{}]", clients.join(","))
                } else if let Some(at) = request.find("address:") {
                    let address: String = request[at + 8..]
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric())
                        .collect();
                    if windows.contains(&address) {
                        *current.lock().unwrap() = address.clone();
                        publish(&address);
                        log.lock().unwrap().push(address);
                        "ok".to_string()
                    } else {
                        "no such window".to_string()
                    }
                } else {
                    String::new()
                };
                let _ = stream.write_all(reply.as_bytes());
            }
        });
        me
    }

    fn focus_log(&self) -> Vec<String> {
        self.focus_log.lock().unwrap().clone()
    }

    /// You click into window `address`.
    fn focus(&self, address: &str) {
        use std::io::{Read, Write};
        let socket = PathBuf::from(std::env::var_os("XDG_RUNTIME_DIR").unwrap())
            .join("hypr/voxtype-test/.socket.sock");
        let mut stream = std::os::unix::net::UnixStream::connect(socket).unwrap();
        stream
            .write_all(format!("dispatch focuswindow address:{address}").as_bytes())
            .unwrap();
        let mut reply = String::new();
        let _ = stream.read_to_string(&mut reply);
        assert_eq!(reply, "ok");
    }
}

/// Names a queued take by its audio: `take <first sample>`.
struct TaggedTakes;
impl Transcriber for TaggedTakes {
    fn transcribe(&self, audio: &[f32]) -> TranscriptionResult {
        Ok(format!("take {:.1}", audio[0]))
    }
}

/// Three takes in three windows while the first is still transcribing: the
/// second waits, the third is cancelled while it records, the fourth waits
/// behind the second. The first finishes last of all its peers' recordings.
/// Each delivered take goes to its own window, in take order, once; the
/// cancelled one never; each queued take is marked as one the daemon takes
/// to its window; and the state file says what is happening throughout.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_takes_go_to_their_own_windows_in_order_once() {
    const NAME: &str =
        "daemon::tests::history_contracts::queued_takes_go_to_their_own_windows_in_order_once";
    if !enter_private_case(NAME) {
        return;
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let root = tempfile::tempdir().unwrap();
            no_notifications(root.path());
            // You are in another window (0x99) when the takes are delivered.
            let hyprland =
                FakeHyprland::start(root.path(), &["0x1", "0x2", "0x3", "0x4", "0x99"], "0x99");
            let runtime = Config::runtime_dir();
            std::fs::create_dir_all(&runtime).unwrap();
            let (mut daemon, h) = QueueHarness::new(root.path(), Arc::new(TaggedTakes));
            daemon.config.output.mode = crate::config::OutputMode::Type;
            daemon.config.output.file_path = None;
            daemon.config.output.take_window = true;
            daemon.config.output.wait_for_modifier_release = false;
            let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
            daemon.test_deliveries = Some(deliveries.clone());
            shuush_starts("1");
            daemon.take = TakeIdentity::capture(&runtime);
            let opened: Vec<_> = [0.3, 0.4, 0.5]
                .into_iter()
                .map(|level| {
                    let started = opened_flag();
                    daemon
                        .mic
                        .fixtures
                        .lock()
                        .unwrap()
                        .push_back(Box::new(LifecycleAudio {
                            samples: vec![level; 8000],
                            started: started.clone(),
                        }));
                    started
                })
                .collect();
            let task = tokio::task::spawn_local(async move { daemon.run().await });
            let delivered = || deliveries.lock().unwrap().clone();
            h.primary_transcribing().await;

            // Take 2, in window 0x2, waits behind take 1.
            shuush_starts("2");
            h.press(None).await;
            until_true(|| is_set(&opened[0]) && h.says("recording")).await;
            assert!(runtime.join("takes/2/take_window").exists());
            h.events.send(HotkeyEvent::Released).await.unwrap();
            until_true(|| h.says("transcribing")).await;

            // Take 3, in window 0x3, is cancelled while it records.
            shuush_starts("3");
            h.press(None).await;
            until_true(|| is_set(&opened[1]) && h.says("recording")).await;
            h.events.send(HotkeyEvent::Cancel).await.unwrap();
            until_true(|| h.says("transcribing")).await;
            let outcome: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(runtime.join(osd::session::OUTCOME_FILE)).unwrap(),
            )
            .unwrap();
            assert_eq!(outcome["take_id"], "3");
            assert_eq!(outcome["outcome"], "cancelled");

            // Take 4, in window 0x4, waits behind take 2.
            shuush_starts("4");
            h.press(None).await;
            until_true(|| is_set(&opened[2]) && h.says("recording")).await;
            h.events.send(HotkeyEvent::Released).await.unwrap();
            until_true(|| h.says("transcribing")).await;
            assert!(runtime.join("takes/4/take_window").exists());
            assert!(delivered().is_empty(), "nothing overtakes take 1");

            h.release.send(()).unwrap();
            until_true(|| delivered().len() >= 3).await;
            until_true(|| h.says("idle")).await;
            tokio::time::sleep(Duration::from_millis(200)).await;
            let got: Vec<_> = delivered()
                .into_iter()
                .map(|d| (d.text, d.take, d.window))
                .collect();
            let one = |text: &str, id: &str| {
                (
                    text.to_string(),
                    Some(id.to_string()),
                    Some(format!("0x{id}")),
                )
            };
            assert_eq!(
                got,
                [
                    one("First transcript", "1"),
                    one("take 0.3", "2"),
                    one("take 0.5", "4"),
                ]
            );
            assert!(h.says("idle"));
            assert_eq!(
                hyprland.focus_log(),
                ["0x1", "0x99", "0x2", "0x99", "0x4", "0x99"],
                "each take's window is visited for its text and focus comes back"
            );
            // Each take has exactly one outcome line: the delivered ones
            // say they went into their own window on a visit, the cancelled
            // one that it was cancelled.
            for id in ["1", "2", "4"] {
                let lines = take_outcomes(&runtime.join("takes").join(id), 1).await;
                assert_eq!(lines.len(), 1, "take {id}: {lines:?}");
                assert_eq!(lines[0]["outcome"], "delivered", "take {id}");
                assert_eq!(lines[0]["target"], "same", "take {id}");
                assert_eq!(lines[0]["visited"], true, "take {id}");
                assert_eq!(lines[0]["driver"], "type", "take {id}");
            }
            let cancelled = take_outcomes(&runtime.join("takes/3"), 1).await;
            assert_eq!(cancelled.len(), 1, "{cancelled:?}");
            assert_eq!(cancelled[0]["outcome"], "cancelled");
            task.abort();
            let _ = task.await;
        })
        .await;
}

// Every take ends with exactly one `take_outcome` line, whichever way.

/// A daemon that types into windows of a fake Hyprland, its deliveries
/// recorded, with nothing post-processed and nothing notified.
fn typing_daemon(root: &Path) -> (Daemon, Arc<std::sync::Mutex<Vec<TestDelivery>>>) {
    let mut daemon = history_daemon(root);
    daemon.config.output.mode = crate::config::OutputMode::Type;
    daemon.config.output.file_path = None;
    daemon.config.output.wait_for_modifier_release = false;
    daemon.config.output.notification.on_transcription = false;
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    daemon.test_deliveries = Some(deliveries.clone());
    std::fs::create_dir_all(Config::runtime_dir()).unwrap();
    (daemon, deliveries)
}

/// Take `id` (started in window `0x<id>`) is transcribed as `text` and
/// handed on; its `take_outcome` lines once it has one.
async fn deliver_take(daemon: &mut Daemon, id: &str, text: &str) -> Vec<serde_json::Value> {
    daemon.take = TakeIdentity::capture(&Config::runtime_dir());
    assert_eq!(daemon.take.as_ref().map(|t| t.id.as_str()), Some(id));
    daemon.reset_take_counts();
    daemon.begin_osd_session(&State::Recording {
        started_at: Instant::now(),
        model_override: None,
    });
    let mut state = State::Transcribing { audio: Vec::new() };
    daemon
        .handle_transcription_result(&mut state, Ok(Ok(text.to_string())))
        .await;
    let lines = take_outcomes(&Config::runtime_dir().join("takes").join(id), 1).await;
    // Nothing more comes for it, even once the daemon is idle again.
    daemon.finish_take_outcome(crate::take_counts::Outcome::Unknown, 0);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        take_outcomes(&Config::runtime_dir().join("takes").join(id), 1)
            .await
            .len(),
        1,
        "take {id} has one line"
    );
    lines
}

/// You switched away during the take and came back before its text was
/// ready: it goes in, into its own window, with no visit. Another take,
/// whose window you left for good, is kept for "Bring it back" and says
/// the focus was elsewhere.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_says_whether_its_window_had_the_focus_when_its_text_went_in() {
    const NAME: &str = "daemon::tests::history_contracts::a_take_says_whether_its_window_had_the_focus_when_its_text_went_in";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let hyprland = FakeHyprland::start(root.path(), &["0x6", "0x7", "0x99"], "0x6");
    let (mut daemon, deliveries) = typing_daemon(root.path());

    shuush_starts("6");
    hyprland.focus("0x99");
    hyprland.focus("0x6");
    let lines = deliver_take(&mut daemon, "6", "back in time").await;
    assert_eq!(deliveries.lock().unwrap().len(), 1);
    assert_eq!(lines[0]["outcome"], "delivered");
    assert_eq!(lines[0]["driver"], "type");
    assert_eq!(lines[0]["target"], "same");
    assert_eq!(lines[0]["visited"], false);
    let typed = deliveries.lock().unwrap()[0].text.chars().count();
    assert_eq!(lines[0]["counts"]["delivered_chars"], typed);
    assert_eq!(lines[0]["counts"]["final_pass_chars"], 12);

    shuush_starts("7");
    hyprland.focus("0x99");
    let lines = deliver_take(&mut daemon, "7", "left for good").await;
    assert_eq!(deliveries.lock().unwrap().len(), 1, "nothing typed elsewhere");
    assert_eq!(lines[0]["outcome"], "recovered");
    assert_eq!(lines[0]["driver"], "recovered");
    assert_eq!(lines[0]["target"], "other");
    assert_eq!(lines[0]["counts"]["delivered_chars"], 0);
}

/// The take's window closed before its text was ready: the text is
/// copied, and the line says the window was gone.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_take_whose_window_closed_says_so() {
    const NAME: &str =
        "daemon::tests::history_contracts::a_take_whose_window_closed_says_so";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    no_notifications(root.path());
    let _hyprland = FakeHyprland::start(root.path(), &["0x99"], "0x99");
    let (mut daemon, deliveries) = typing_daemon(root.path());
    daemon.config.output.take_window = true;

    shuush_starts("8");
    let lines = deliver_take(&mut daemon, "8", "into the void").await;
    assert_eq!(lines[0]["outcome"], "window_closed");
    assert_eq!(lines[0]["driver"], "clipboard_fallback");
    assert_eq!(lines[0]["target"], "closed");
    let copied = deliveries.lock().unwrap()[0].text.chars().count();
    assert_eq!(lines[0]["counts"]["delivered_chars"], copied);
}

/// Shuush's own input method committed the take's text, and its cleanup
/// answered with nothing because of that: the take is delivered by the
/// input method, into its window, and nothing is typed a second time.
/// A take Shuush recovered itself (its disposition) and one that came to
/// nothing each have their line too.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn takes_that_end_before_the_output_chain_still_say_how() {
    const NAME: &str =
        "daemon::tests::history_contracts::takes_that_end_before_the_output_chain_still_say_how";
    if !enter_private_case(NAME) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let _hyprland = FakeHyprland::start(root.path(), &["0x5", "0x9", "0x4"], "0x5");
    let (mut daemon, deliveries) = typing_daemon(root.path());
    daemon.post_processor = Some(PostProcessor::new(&crate::config::PostProcessConfig {
        command: "true".into(),
        timeout_ms: 5000,
        fallback_on_empty: false,
        ..Default::default()
    }));

    shuush_starts("5");
    let runtime = Config::runtime_dir();
    std::fs::write(runtime.join("takes/5/ime_committed"), "17").unwrap();
    let lines = deliver_take(&mut daemon, "5", "committed by shuush").await;
    assert!(deliveries.lock().unwrap().is_empty(), "typed a second time");
    assert_eq!(lines[0]["outcome"], "delivered");
    assert_eq!(lines[0]["driver"], "ime");
    assert_eq!(lines[0]["target"], "same");
    assert_eq!(lines[0]["counts"]["delivered_chars"], 17);
    assert_eq!(lines[0]["counts"]["final_pass_chars"], 19);

    daemon.post_processor = None;
    shuush_starts("9");
    std::fs::write(runtime.join("takes/9/disposition"), "recovered").unwrap();
    let lines = deliver_take(&mut daemon, "9", "kept by shuush").await;
    assert!(deliveries.lock().unwrap().is_empty());
    assert_eq!(lines[0]["outcome"], "recovered");
    assert_eq!(lines[0]["driver"], "recovered");

    shuush_starts("4");
    let lines = deliver_take(&mut daemon, "4", "").await;
    assert_eq!(lines[0]["outcome"], "empty");
    assert_eq!(lines[0]["driver"], serde_json::Value::Null);
}
