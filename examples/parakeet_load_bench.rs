//! Benchmark Parakeet streaming model cold-load latency, first-decode latency,
//! and process VRAM on the execution configuration the daemon uses.
//!
//! Safety guards enforced automatically on every GPU run:
//! 1. Single-instance flock (`/tmp/parakeet_load_bench.lock`) — never runs in parallel.
//! 2. Checks `$XDG_RUNTIME_DIR/voxtype/state` == `idle` continuously for 30s before
//!    loading the model (exits with code 75 immediately if `--abort-on-busy` and non-idle).
//! 3. Caps CUDA EP `gpu_mem_limit` to 1.5 GB with `kSameAsRequested` in this bench only.
//! 4. Checks `nvidia-smi --query-gpu=memory.used,memory.total` and skips (exit 75)
//!    if more than 3.5 GB (3500 MiB) is already in use.
//! 5. Supports `--cpu` so cache/transcript checks never touch the GPU.

use std::fs::{self, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(feature = "parakeet-cuda")]
const BENCH_CUDA_MEM_LIMIT_BYTES: usize = 1_500_000_000;
const GPU_MAX_USED_MIB: u64 = 3500;
const IDLE_REQUIRED_SECS: u64 = 30;
const EXIT_SKIPPED: i32 = 75;

fn read_wav(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).expect("open wav");
    let spec = r.spec();
    assert_eq!(spec.sample_rate, 16000, "{path}: need 16 kHz");
    assert_eq!(spec.channels, 1, "{path}: need mono");
    r.samples::<i16>()
        .map(|s| s.expect("sample") as f32 / 32768.0)
        .collect()
}

fn acquire_single_instance_lock() -> std::fs::File {
    let lock_path = "/tmp/parakeet_load_bench.lock";
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)
        .expect("open single-instance lock file");
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        eprintln!("SKIP: another parakeet_load_bench process is already running");
        std::process::exit(EXIT_SKIPPED);
    }
    file
}

fn voxtype_state_path() -> PathBuf {
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR")
        .unwrap_or_else(|_| format!("/run/user/{}", unsafe { libc::geteuid() }));
    PathBuf::from(runtime_dir).join("voxtype").join("state")
}

fn read_voxtype_state() -> Option<String> {
    fs::read_to_string(voxtype_state_path())
        .ok()
        .map(|s| s.trim().to_string())
}

fn wait_for_voxtype_idle(required_secs: u64, abort_on_busy: bool) {
    let mut idle_since: Option<Instant> = None;
    loop {
        let state = read_voxtype_state();
        match state.as_deref() {
            Some("idle") => {
                let start = *idle_since.get_or_insert_with(Instant::now);
                if start.elapsed() >= Duration::from_secs(required_secs) {
                    return;
                }
            }
            Some(other) => {
                if abort_on_busy {
                    eprintln!("SKIP: voxtype state is '{other}' (not idle); stopping series");
                    std::process::exit(EXIT_SKIPPED);
                }
                if idle_since.take().is_some() {
                    eprintln!("voxtype state changed to '{other}'; resetting 30s idle wait");
                }
            }
            None => {
                eprintln!(
                    "SKIP: cannot read voxtype state at {}",
                    voxtype_state_path().display()
                );
                std::process::exit(EXIT_SKIPPED);
            }
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn check_gpu_memory_headroom() {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .expect("run nvidia-smi");
    if !out.status.success() {
        eprintln!("SKIP: nvidia-smi failed");
        std::process::exit(EXIT_SKIPPED);
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let line = stdout.lines().next().unwrap_or("");
    let mut parts = line.split(',').map(str::trim);
    let used: u64 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(u64::MAX);
    let total: u64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    if used > GPU_MAX_USED_MIB {
        eprintln!(
            "SKIP: GPU memory used is {used} MiB / {total} MiB (limit {GPU_MAX_USED_MIB} MiB)"
        );
        std::process::exit(EXIT_SKIPPED);
    }
}

fn process_vram_mib() -> Option<u64> {
    let my_pid = std::process::id().to_string();
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut total = 0u64;
    for line in stdout.lines() {
        let mut parts = line.split(',').map(str::trim);
        if let (Some(pid), Some(mem)) = (parts.next(), parts.next()) {
            if pid == my_pid {
                if let Ok(mib) = mem.parse::<u64>() {
                    total += mib;
                }
            }
        }
    }
    Some(total)
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

#[derive(Default)]
struct BenchArgs {
    use_cpu: bool,
    do_reload: bool,
    ort_verbose: bool,
    abort_on_busy: bool,
    idle_wait_secs: u64,
    cache_dir: Option<PathBuf>,
    opt_level: Option<ort::session::builder::GraphOptimizationLevel>,
    #[cfg(feature = "parakeet-cuda")]
    cuda_options: parakeet_rs::CudaOptions,
}

fn parse_opt_level(s: &str) -> ort::session::builder::GraphOptimizationLevel {
    use ort::session::builder::GraphOptimizationLevel;
    match s {
        "disable" | "0" => GraphOptimizationLevel::Disable,
        "1" | "basic" => GraphOptimizationLevel::Level1,
        "2" | "extended" => GraphOptimizationLevel::Level2,
        "3" | "layout" => GraphOptimizationLevel::Level3,
        "all" => GraphOptimizationLevel::All,
        other => panic!("unknown --opt-level {other}"),
    }
}

fn build_exec(cfg: &BenchArgs) -> parakeet_rs::ExecutionConfig {
    let mut exec = parakeet_rs::ExecutionConfig::new().with_custom_configure(|builder| {
        builder
            .with_intra_op_spinning(false)
            .and_then(|b| b.with_inter_op_spinning(false))
            .map_err(Into::into)
    });

    if !cfg.use_cpu {
        #[cfg(feature = "parakeet-cuda")]
        {
            let mut cuda = cfg.cuda_options.clone();
            // Bench-only GPU safety cap: never exceed 1.5 GB or power-of-two jump.
            cuda.memory_limit_bytes = Some(BENCH_CUDA_MEM_LIMIT_BYTES);
            cuda.arena_extend_same_as_requested = true;
            exec = exec
                .with_execution_provider(parakeet_rs::ExecutionProvider::Cuda)
                .with_cuda_options(cuda);
        }
    }

    if let Some(level) = cfg.opt_level {
        exec = exec.with_optimization_level(level);
    }
    if let Some(dir) = &cfg.cache_dir {
        exec = exec.with_graph_cache_dir(dir);
    }
    exec
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: parakeet_load_bench MODEL_DIR WAV_FILE [--cpu] [--reload] [--ort-verbose] \
             [--abort-on-busy] [--cache-dir DIR] [--opt-level disable|1|2|3|all] \
             [--conv-algo exhaustive|heuristic|default]"
        );
        std::process::exit(2);
    }

    let model_dir = &args[1];
    let wav_path = &args[2];
    let mut cfg = BenchArgs {
        idle_wait_secs: IDLE_REQUIRED_SECS,
        ..BenchArgs::default()
    };

    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--cpu" => cfg.use_cpu = true,
            "--reload" => cfg.do_reload = true,
            "--ort-verbose" => cfg.ort_verbose = true,
            "--abort-on-busy" => cfg.abort_on_busy = true,
            "--cache-dir" => {
                i += 1;
                cfg.cache_dir = Some(PathBuf::from(&args[i]));
            }
            "--opt-level" => {
                i += 1;
                cfg.opt_level = Some(parse_opt_level(&args[i]));
            }
            #[cfg(feature = "parakeet-cuda")]
            "--conv-algo" => {
                i += 1;
                cfg.cuda_options.conv_algorithm_search = match args[i].as_str() {
                    "exhaustive" => parakeet_rs::CudaConvAlgorithmSearch::Exhaustive,
                    "heuristic" => parakeet_rs::CudaConvAlgorithmSearch::Heuristic,
                    "default" => parakeet_rs::CudaConvAlgorithmSearch::Default,
                    other => panic!("unknown --conv-algo {other}"),
                };
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    // Never enable `ort::lifetime`: ort's `.fini_array` ReleaseEnv hook logs a
    // trace event after Rust TLS teardown, which panics and aborts the process.
    let filter = if cfg.ort_verbose {
        tracing_subscriber::EnvFilter::new(
            "ort::logging=trace,ort::ep=info,ort::lifetime=off,parakeet_rs=debug,voxtype=debug,warn",
        )
    } else {
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,ort::lifetime=off"))
    };
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(filter)
        .init();

    let _lock = acquire_single_instance_lock();

    if !cfg.use_cpu {
        wait_for_voxtype_idle(cfg.idle_wait_secs, cfg.abort_on_busy);
        check_gpu_memory_headroom();
        // Final state check immediately before touching CUDA.
        if read_voxtype_state().as_deref() != Some("idle") {
            eprintln!("SKIP: voxtype became active right before load");
            std::process::exit(EXIT_SKIPPED);
        }
    }

    if cfg.ort_verbose {
        if let Ok(env) = ort::environment::Environment::current() {
            env.set_log_level(ort::logging::LogLevel::Verbose);
        }
    }

    let samples = read_wav(wav_path);
    let audio_secs = samples.len() as f64 / 16000.0;
    let backend = if cfg.use_cpu { "CPU" } else { "GPU (CUDA)" };

    let t_load = Instant::now();
    let handle = parakeet_rs::ParakeetUnifiedHandle::load(model_dir, Some(build_exec(&cfg)))
        .expect("load handle");
    let mut unified = parakeet_rs::ParakeetUnified::from_shared(&handle);
    let session_ready_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let vram_load_mib = if cfg.use_cpu {
        0
    } else {
        process_vram_mib().unwrap_or(0)
    };

    let t_first = Instant::now();
    let transcript = unified
        .transcribe_audio(samples.to_vec(), 16000, 1)
        .expect("first decode")
        .trim()
        .to_string();
    let first_decode_ms = t_first.elapsed().as_secs_f64() * 1000.0;
    let vram_decode_mib = if cfg.use_cpu {
        0
    } else {
        process_vram_mib().unwrap_or(0)
    };

    let t_second = Instant::now();
    let transcript2 = unified
        .transcribe_audio(samples.to_vec(), 16000, 1)
        .expect("second decode")
        .trim()
        .to_string();
    let second_decode_ms = t_second.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(transcript, transcript2);

    if cfg.do_reload {
        drop(unified);
        drop(handle);
        #[cfg(target_env = "gnu")]
        unsafe {
            libc::malloc_trim(0);
        }
        let vram_unloaded_mib = if cfg.use_cpu {
            0
        } else {
            process_vram_mib().unwrap_or(0)
        };

        if !cfg.use_cpu {
            check_gpu_memory_headroom();
            if read_voxtype_state().as_deref() != Some("idle") {
                eprintln!("SKIP: voxtype became active before reload");
                std::process::exit(EXIT_SKIPPED);
            }
        }

        let t_reload = Instant::now();
        let handle2 = parakeet_rs::ParakeetUnifiedHandle::load(model_dir, Some(build_exec(&cfg)))
            .expect("reload handle");
        let mut unified2 = parakeet_rs::ParakeetUnified::from_shared(&handle2);
        let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;
        let vram_reloaded_mib = if cfg.use_cpu {
            0
        } else {
            process_vram_mib().unwrap_or(0)
        };

        let t_reload_decode = Instant::now();
        let transcript3 = unified2
            .transcribe_audio(samples.to_vec(), 16000, 1)
            .expect("reload decode")
            .trim()
            .to_string();
        let reload_first_decode_ms = t_reload_decode.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(transcript, transcript3);

        println!(
            "{{\"backend\":{},\"audio_secs\":{audio_secs:.2},\"session_ready_ms\":{session_ready_ms:.1},\"first_decode_ms\":{first_decode_ms:.1},\"second_decode_ms\":{second_decode_ms:.1},\"vram_load_mib\":{vram_load_mib},\"vram_decode_mib\":{vram_decode_mib},\"vram_unloaded_mib\":{vram_unloaded_mib},\"reload_ms\":{reload_ms:.1},\"reload_first_decode_ms\":{reload_first_decode_ms:.1},\"vram_reloaded_mib\":{vram_reloaded_mib},\"transcript\":{}}}",
            json_str(backend),
            json_str(&transcript),
        );
    } else {
        println!(
            "{{\"backend\":{},\"audio_secs\":{audio_secs:.2},\"session_ready_ms\":{session_ready_ms:.1},\"first_decode_ms\":{first_decode_ms:.1},\"second_decode_ms\":{second_decode_ms:.1},\"vram_load_mib\":{vram_load_mib},\"vram_decode_mib\":{vram_decode_mib},\"transcript\":{}}}",
            json_str(backend),
            json_str(&transcript),
        );
    }
}
