//! `voxtype transcribe` on the daemon's loaded model.
//!
//! Transcribing a file in a fresh process loads the model first: seconds,
//! and hundreds of MB, before the first sample is decoded. When the daemon
//! is running with its model loaded and nothing to dictate, the command
//! hands the file to it over `$XDG_RUNTIME_DIR/voxtype/transcribe.sock`
//! instead, and transcribes in-process whenever the daemon cannot take it
//! (not running, busy, no model loaded, another engine, an older daemon).
//!
//! One JSON line each way:
//!
//! ```text
//! -> {"v":1,"path":"/abs/take.wav","engine":"parakeet"}
//! <- {"status":"accepted"}
//! <- {"status":"done","transcript":{"text":…,"words":[…],"timing_source":…}}
//! ```
//!
//! or, at once, `busy`, `unavailable`, `rejected` or `unsupported` (each
//! with a `message`), and `failed` in place of `done`.
//!
//! A dictation always comes first. The daemon takes a file only from its
//! own user, one at a time, only while idle and outside a meeting, and
//! decodes it on a low-priority thread of its own on an engine instance of
//! its own (see each engine's `transcribe_words`). It opens the path itself
//! and only takes a regular WAV file of at most [`MAX_FILE_BYTES`] holding
//! at most [`MAX_AUDIO_SECS`]; anything else goes back to the command,
//! which transcribes it in-process.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::transcribe::words::WordTranscript;
use crate::transcribe::Transcriber;

/// The protocol a request speaks; a daemon answers any other `unsupported`.
pub const PROTOCOL_VERSION: u32 = 1;
/// Largest file the daemon opens.
pub const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Longest audio the daemon decodes: 30 minutes is 115 MB of samples held
/// in the daemon while it works.
pub const MAX_AUDIO_SECS: f64 = 30.0 * 60.0;
/// Largest request line the daemon reads.
const MAX_REQUEST_BYTES: u64 = 16 * 1024;
/// Largest reply line the command reads.
const MAX_REPLY_BYTES: u64 = 64 * 1024 * 1024;
/// How long either side waits for the other's request or first reply.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);

/// Where the daemon listens.
pub fn socket_path() -> PathBuf {
    Config::runtime_dir().join("transcribe.sock")
}

/// The command's request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    pub v: u32,
    /// Absolute path of the WAV file.
    pub path: PathBuf,
    /// The engine the command would transcribe with; the daemon declines a
    /// file meant for another.
    pub engine: String,
}

/// The daemon's replies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "lowercase")]
pub enum Reply {
    /// The file is being transcribed; `done` or `failed` follows.
    Accepted,
    Done {
        transcript: WordTranscript,
    },
    Failed {
        message: String,
    },
    /// A dictation, a meeting or another file has the model.
    Busy {
        message: String,
    },
    /// No model is loaded (still loading, unloaded when idle, or an engine
    /// the daemon does not keep resident).
    Unavailable {
        message: String,
    },
    /// The request names a file the daemon will not open, or another engine.
    Rejected {
        message: String,
    },
    /// Another protocol version, or not a request at all.
    Unsupported {
        message: String,
    },
}

/// How a hand-off to the daemon ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Routed {
    /// The daemon transcribed the file.
    Done(WordTranscript),
    /// It could not; why, for the log. The command transcribes in-process.
    Declined(String),
}

/// Hand `path` to the daemon listening on `socket`. Gives up (and says
/// why) on anything but a transcript: no daemon, a busy one, a reply that
/// takes longer than `result_timeout`.
pub fn transcribe_via_daemon(
    socket: &Path,
    path: &Path,
    engine: &str,
    result_timeout: Duration,
) -> Routed {
    let path = match std::fs::canonicalize(path) {
        Ok(p) => p,
        Err(e) => return Routed::Declined(format!("cannot resolve the file: {e}")),
    };
    let stream = match std::os::unix::net::UnixStream::connect(socket) {
        Ok(s) => s,
        Err(e) => return Routed::Declined(format!("no daemon listening: {e}")),
    };
    let request = Request {
        v: PROTOCOL_VERSION,
        path,
        engine: engine.to_string(),
    };
    let sent = stream
        .set_write_timeout(Some(HANDSHAKE_TIMEOUT))
        .and_then(|()| stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT)))
        .and_then(|()| {
            let mut line = serde_json::to_vec(&request).map_err(std::io::Error::other)?;
            line.push(b'\n');
            (&stream).write_all(&line)
        });
    if let Err(e) = sent {
        return Routed::Declined(format!("the daemon did not take the request: {e}"));
    }
    let mut reader = BufReader::new(&stream);
    match read_reply(&mut reader) {
        Ok(Reply::Accepted) => {}
        Ok(other) => return Routed::Declined(describe(&other)),
        Err(e) => return Routed::Declined(e),
    }
    if let Err(e) = stream.set_read_timeout(Some(result_timeout)) {
        return Routed::Declined(e.to_string());
    }
    match read_reply(&mut reader) {
        Ok(Reply::Done { transcript }) => Routed::Done(transcript),
        Ok(other) => Routed::Declined(describe(&other)),
        Err(e) => Routed::Declined(e),
    }
}

fn read_reply(reader: &mut impl BufRead) -> Result<Reply, String> {
    let mut line = String::new();
    match reader.take(MAX_REPLY_BYTES).read_line(&mut line) {
        Ok(0) => return Err("the daemon closed the connection".into()),
        Ok(_) => {}
        Err(e) => return Err(format!("no reply from the daemon: {e}")),
    }
    serde_json::from_str(line.trim_end()).map_err(|e| format!("unreadable reply: {e}"))
}

fn describe(reply: &Reply) -> String {
    match reply {
        Reply::Accepted => "accepted without a transcript".into(),
        Reply::Done { .. } => "done".into(),
        Reply::Failed { message } => format!("failed: {message}"),
        Reply::Busy { message } => format!("busy: {message}"),
        Reply::Unavailable { message } => format!("unavailable: {message}"),
        Reply::Rejected { message } => format!("rejected: {message}"),
        Reply::Unsupported { message } => format!("unsupported: {message}"),
    }
}

/// What the daemon shares with its file service.
pub struct Service {
    /// The daemon's resident model, as it keeps it for queued takes.
    pub model: Arc<Mutex<Option<Arc<dyn Transcriber>>>>,
    /// Whether the daemon is idle (no recording, transcription or output).
    pub idle: Arc<AtomicBool>,
    /// Anything else that has the model while the daemon reads as idle (a
    /// meeting, a queued take's final pass): any one set declines a file.
    pub busy: Vec<Arc<AtomicBool>>,
    /// The engine the daemon transcribes with.
    pub engine: String,
    /// A file is being transcribed.
    working: AtomicBool,
}

impl Service {
    pub fn new(
        model: Arc<Mutex<Option<Arc<dyn Transcriber>>>>,
        idle: Arc<AtomicBool>,
        busy: Vec<Arc<AtomicBool>>,
        engine: String,
    ) -> Arc<Self> {
        Arc::new(Self {
            model,
            idle,
            busy,
            engine,
            working: AtomicBool::new(false),
        })
    }

    /// Bind `socket` (readable by this user only) and serve requests until
    /// the runtime ends.
    pub fn start(self: Arc<Self>, socket: &Path) -> std::io::Result<()> {
        use std::os::unix::fs::PermissionsExt;
        if socket.exists() {
            let _ = std::fs::remove_file(socket);
        }
        let listener = tokio::net::UnixListener::bind(socket)?;
        std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
        tokio::spawn(async move {
            loop {
                match listener.accept().await {
                    Ok((stream, _)) => {
                        let service = self.clone();
                        tokio::spawn(async move { service.handle(stream).await });
                    }
                    Err(e) => {
                        tracing::warn!("File transcription socket: accept failed: {}", e);
                        tokio::time::sleep(Duration::from_millis(200)).await;
                    }
                }
            }
        });
        Ok(())
    }

    async fn handle(self: Arc<Self>, stream: tokio::net::UnixStream) {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
        let same_user = stream
            .peer_cred()
            .is_ok_and(|c| c.uid() == nix::unistd::getuid().as_raw());
        let (read, mut write) = stream.into_split();
        if !same_user {
            return;
        }
        let mut line = String::new();
        let mut reader = tokio::io::BufReader::new(read.take(MAX_REQUEST_BYTES));
        let read = tokio::time::timeout(HANDSHAKE_TIMEOUT, reader.read_line(&mut line)).await;
        let reply = match read {
            Ok(Ok(n)) if n > 0 => self.admit(&line),
            _ => return,
        };
        let job = match reply {
            Ok(job) => job,
            Err(reply) => {
                let _ = write.write_all(&reply_line(&reply)).await;
                return;
            }
        };
        if write
            .write_all(&reply_line(&Reply::Accepted))
            .await
            .is_err()
        {
            job.service.working.store(false, Ordering::Release);
            return;
        }
        let reply = job.run().await;
        let _ = write.write_all(&reply_line(&reply)).await;
    }

    /// Decide on a request: a job to run, or the reply that declines it.
    fn admit(self: &Arc<Self>, line: &str) -> Result<Job, Reply> {
        let request: Request =
            serde_json::from_str(line.trim_end()).map_err(|e| Reply::Unsupported {
                message: format!("not a request: {e}"),
            })?;
        if request.v != PROTOCOL_VERSION {
            return Err(Reply::Unsupported {
                message: format!(
                    "protocol {} (this daemon speaks {})",
                    request.v, PROTOCOL_VERSION
                ),
            });
        }
        if !request.engine.eq_ignore_ascii_case(&self.engine) {
            return Err(Reply::Rejected {
                message: format!(
                    "the daemon transcribes with {}, not {}",
                    self.engine, request.engine
                ),
            });
        }
        if !self.idle.load(Ordering::Acquire) || self.busy.iter().any(|b| b.load(Ordering::Acquire))
        {
            return Err(Reply::Busy {
                message: "dictating or in a meeting".into(),
            });
        }
        let model = self
            .model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| Reply::Unavailable {
                message: "no model loaded".into(),
            })?;
        let file = open_audio(&request.path).map_err(|message| Reply::Rejected { message })?;
        if self
            .working
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Reply::Busy {
                message: "already transcribing a file".into(),
            });
        }
        Ok(Job {
            service: self.clone(),
            model,
            file,
        })
    }
}

/// One admitted file.
struct Job {
    service: Arc<Service>,
    model: Arc<dyn Transcriber>,
    file: std::fs::File,
}

impl Job {
    /// Decode and transcribe on a thread of its own at low priority, so a
    /// dictation that starts meanwhile is not slowed by it on the CPU.
    async fn run(self) -> Reply {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let Job {
            service,
            model,
            file,
        } = self;
        let spawned = std::thread::Builder::new()
            .name("voxtype-file".into())
            .spawn(move || {
                lower_priority();
                let _ = tx.send(transcribe_file(model.as_ref(), file));
            });
        let reply = match spawned {
            Ok(_) => rx.await.unwrap_or_else(|_| Reply::Failed {
                message: "the transcription thread stopped".into(),
            }),
            Err(e) => Reply::Failed {
                message: e.to_string(),
            },
        };
        service.working.store(false, Ordering::Release);
        reply
    }
}

fn transcribe_file(model: &dyn Transcriber, file: std::fs::File) -> Reply {
    let reader = match hound::WavReader::new(BufReader::new(file)) {
        Ok(r) => r,
        Err(e) => {
            return Reply::Failed {
                message: format!("not a readable WAV file: {e}"),
            }
        }
    };
    let secs = crate::transcribe::file::header_secs(&reader);
    if secs > MAX_AUDIO_SECS {
        return Reply::Failed {
            message: format!(
                "{secs:.0} s of audio is more than the daemon takes ({MAX_AUDIO_SECS:.0} s)"
            ),
        };
    }
    let samples = crate::transcribe::file::read_16k_mono(reader);
    if samples.is_empty() {
        return Reply::Done {
            transcript: WordTranscript::estimated(String::new(), 0),
        };
    }
    match model.transcribe_words(&samples) {
        Ok(transcript) => Reply::Done { transcript },
        Err(e) => Reply::Failed {
            message: e.to_string(),
        },
    }
}

/// Open `path` for the daemon to read: absolute, a regular file (never a
/// FIFO or device that could block it), at most [`MAX_FILE_BYTES`]. The
/// checks are made on the opened descriptor, so the file cannot be swapped
/// between check and read.
pub fn open_audio(path: &Path) -> Result<std::fs::File, String> {
    use std::os::unix::fs::OpenOptionsExt;
    if !path.is_absolute() {
        return Err("the path is not absolute".into());
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY | libc::O_CLOEXEC)
        .open(path)
        .map_err(|e| format!("cannot open the file: {e}"))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("cannot read the file's metadata: {e}"))?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    if meta.len() > MAX_FILE_BYTES {
        return Err(format!(
            "{} bytes is more than the daemon takes ({MAX_FILE_BYTES})",
            meta.len()
        ));
    }
    Ok(file)
}

fn reply_line(reply: &Reply) -> Vec<u8> {
    let mut line = serde_json::to_vec(reply)
        .unwrap_or_else(|_| br#"{"status":"failed","message":"unserializable reply"}"#.to_vec());
    line.push(b'\n');
    line
}

/// Nice 10 for the calling thread only (Linux keeps a nice value per
/// thread).
fn lower_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: setpriority on this thread's own id.
    unsafe {
        let tid = libc::gettid();
        libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, 10);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TranscribeError;
    use crate::transcribe::words::{TimingSource, Word};
    use std::sync::atomic::AtomicUsize;

    /// Says how many samples it got, after `delay`.
    struct Fake {
        delay: Duration,
        calls: AtomicUsize,
    }

    impl Transcriber for Fake {
        fn transcribe(&self, samples: &[f32]) -> Result<String, TranscribeError> {
            Ok(format!("{} samples", samples.len()))
        }

        fn transcribe_words(&self, samples: &[f32]) -> Result<WordTranscript, TranscribeError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            Ok(WordTranscript {
                text: "hello there".into(),
                words: vec![
                    Word {
                        word: "hello".into(),
                        start_ms: 0,
                        end_ms: 400,
                    },
                    Word {
                        word: "there".into(),
                        start_ms: 400,
                        end_ms: crate::transcribe::words::duration_ms(samples.len()),
                    },
                ],
                timing_source: TimingSource::Tdt,
            })
        }
    }

    struct Rig {
        dir: tempfile::TempDir,
        socket: PathBuf,
        wav: PathBuf,
        service: Arc<Service>,
        fake: Arc<Fake>,
    }

    fn rig(delay: Duration) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("t.sock");
        let wav = dir.path().join("take.wav");
        crate::transcribe::file::write_test_wav(&wav, 16_000, 1, 1.0);
        let fake = Arc::new(Fake {
            delay,
            calls: AtomicUsize::new(0),
        });
        let model: Arc<dyn Transcriber> = fake.clone();
        let service = Service::new(
            Arc::new(Mutex::new(Some(model))),
            Arc::new(AtomicBool::new(true)),
            vec![Arc::new(AtomicBool::new(false))],
            "parakeet".into(),
        );
        service.clone().start(&socket).unwrap();
        Rig {
            dir,
            socket,
            wav,
            service,
            fake,
        }
    }

    async fn ask(socket: &Path, path: &Path, engine: &str) -> Routed {
        let (socket, path, engine) = (socket.to_owned(), path.to_owned(), engine.to_owned());
        tokio::task::spawn_blocking(move || {
            transcribe_via_daemon(&socket, &path, &engine, Duration::from_secs(10))
        })
        .await
        .unwrap()
    }

    fn declined(routed: Routed, want: &str) {
        match routed {
            Routed::Declined(why) => assert!(why.contains(want), "{why:?} lacks {want:?}"),
            Routed::Done(t) => panic!("expected a decline ({want}), got {t:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_idle_daemon_transcribes_the_file_on_its_loaded_model() {
        let rig = rig(Duration::ZERO);
        let Routed::Done(t) = ask(&rig.socket, &rig.wav, "parakeet").await else {
            panic!("not transcribed");
        };
        assert_eq!(t.text, "hello there");
        assert_eq!(t.timing_source, TimingSource::Tdt);
        assert_eq!(t.words[1].end_ms, 1000);
        assert_eq!(rig.fake.calls.load(Ordering::SeqCst), 1);
        assert!(!rig.service.working.load(Ordering::SeqCst));
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&rig.socket).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_relative_path_is_resolved_by_the_command() {
        let rig = rig(Duration::ZERO);
        let cwd = std::env::current_dir().unwrap();
        let relative = pathdiff(&rig.wav, &cwd);
        assert!(matches!(
            ask(&rig.socket, &relative, "parakeet").await,
            Routed::Done(_)
        ));
    }

    fn pathdiff(path: &Path, base: &Path) -> PathBuf {
        let mut up = PathBuf::new();
        let mut base = base.to_path_buf();
        loop {
            if let Ok(rest) = path.strip_prefix(&base) {
                return up.join(rest);
            }
            up.push("..");
            if !base.pop() {
                return path.to_path_buf();
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_daemon_that_is_dictating_or_in_a_meeting_is_busy() {
        let rig = rig(Duration::ZERO);
        rig.service.idle.store(false, Ordering::SeqCst);
        declined(ask(&rig.socket, &rig.wav, "parakeet").await, "busy");
        rig.service.idle.store(true, Ordering::SeqCst);
        rig.service.busy[0].store(true, Ordering::SeqCst);
        declined(ask(&rig.socket, &rig.wav, "parakeet").await, "busy");
        assert_eq!(rig.fake.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_second_file_waits_for_no_one_it_is_declined() {
        let rig = rig(Duration::from_millis(600));
        let first = {
            let (socket, wav) = (rig.socket.clone(), rig.wav.clone());
            tokio::spawn(async move { ask(&socket, &wav, "parakeet").await })
        };
        tokio::time::sleep(Duration::from_millis(200)).await;
        declined(ask(&rig.socket, &rig.wav, "parakeet").await, "already");
        assert!(matches!(first.await.unwrap(), Routed::Done(_)));
        assert!(matches!(
            ask(&rig.socket, &rig.wav, "parakeet").await,
            Routed::Done(_)
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn no_model_another_engine_or_another_protocol_falls_back() {
        let rig = rig(Duration::ZERO);
        declined(ask(&rig.socket, &rig.wav, "whisper").await, "rejected");
        *rig.service.model.lock().unwrap() = None;
        declined(ask(&rig.socket, &rig.wav, "parakeet").await, "unavailable");

        let socket = rig.socket.clone();
        let reply = tokio::task::spawn_blocking(move || {
            let stream = std::os::unix::net::UnixStream::connect(&socket).unwrap();
            (&stream)
                .write_all(b"{\"v\":99,\"path\":\"/x.wav\",\"engine\":\"parakeet\"}\n")
                .unwrap();
            read_reply(&mut BufReader::new(&stream)).unwrap()
        })
        .await
        .unwrap();
        assert!(matches!(reply, Reply::Unsupported { .. }), "{reply:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_daemon_opens_only_regular_files() {
        let rig = rig(Duration::ZERO);
        declined(
            ask(&rig.socket, rig.dir.path(), "parakeet").await,
            "regular",
        );
        let fifo = rig.dir.path().join("fifo.wav");
        nix::unistd::mkfifo(&fifo, nix::sys::stat::Mode::S_IRWXU).unwrap();
        declined(ask(&rig.socket, &fifo, "parakeet").await, "regular");
        let junk = rig.dir.path().join("junk.wav");
        std::fs::write(&junk, b"not a wav").unwrap();
        declined(ask(&rig.socket, &junk, "parakeet").await, "WAV");
        assert_eq!(rig.fake.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn open_audio_checks_the_path_and_size() {
        assert!(open_audio(Path::new("relative.wav"))
            .unwrap_err()
            .contains("absolute"));
        let dir = tempfile::tempdir().unwrap();
        let big = dir.path().join("big.wav");
        let file = std::fs::File::create(&big).unwrap();
        file.set_len(MAX_FILE_BYTES + 1).unwrap();
        assert!(open_audio(&big).unwrap_err().contains("more than"));
        file.set_len(MAX_FILE_BYTES).unwrap();
        assert!(open_audio(&big).is_ok());
    }

    #[test]
    fn audio_longer_than_the_cap_is_not_decoded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("long.wav");
        // A header that claims an hour of 8 kHz 8-bit mono, and no data:
        // the cap is decided from the header alone.
        let data_len: u32 = 8_000 * 3600;
        let mut header = Vec::new();
        header.extend_from_slice(b"RIFF");
        header.extend_from_slice(&(36 + data_len).to_le_bytes());
        header.extend_from_slice(b"WAVEfmt ");
        header.extend_from_slice(&16u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&8_000u32.to_le_bytes());
        header.extend_from_slice(&8_000u32.to_le_bytes());
        header.extend_from_slice(&1u16.to_le_bytes());
        header.extend_from_slice(&8u16.to_le_bytes());
        header.extend_from_slice(b"data");
        header.extend_from_slice(&data_len.to_le_bytes());
        std::fs::write(&path, header).unwrap();
        let fake = Fake {
            delay: Duration::ZERO,
            calls: AtomicUsize::new(0),
        };
        let reply = transcribe_file(&fake, open_audio(&path).unwrap());
        assert!(
            matches!(&reply, Reply::Failed { message } if message.contains("more than")),
            "{reply:?}"
        );
        assert_eq!(fake.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn no_socket_is_a_decline_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("a.wav");
        crate::transcribe::file::write_test_wav(&wav, 16_000, 1, 0.1);
        declined(
            transcribe_via_daemon(
                &dir.path().join("missing.sock"),
                &wav,
                "parakeet",
                Duration::from_secs(1),
            ),
            "no daemon",
        );
    }

    #[test]
    fn replies_are_tagged_lines() {
        let line = reply_line(&Reply::Busy {
            message: "x".into(),
        });
        assert_eq!(line, b"{\"status\":\"busy\",\"message\":\"x\"}\n");
        assert_eq!(
            serde_json::from_str::<Reply>("{\"status\":\"accepted\"}").unwrap(),
            Reply::Accepted
        );
    }
}
