use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use std::{fmt, rc::Rc};

use crate::error::Result;
use crate::graph_cache;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;

// Hardware acceleration options. CPU is default and most reliable.
// GPU providers (CUDA, TensorRT, MIGraphX) offer 5-10x speedup but require specific hardware.
// All GPU providers automatically fall back to CPU if they fail.
//
// Note: CoreML EP currently runs slower than CPU for Sortformer/Parakeet models because
// the ONNX graphs have dynamic input shapes, preventing CoreML from building optimised
// execution plans for ANE/GPU. CoreML claims nodes but runs them on CPU with overhead.
//
// WebGPU is experimental and may produce incorrect results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProvider {
    #[default]
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "tensorrt")]
    TensorRT,
    #[cfg(feature = "coreml")]
    CoreML,
    #[cfg(feature = "directml")]
    DirectML,
    #[cfg(feature = "migraphx")]
    MIGraphX,
    #[cfg(feature = "openvino")]
    OpenVINO,
    #[cfg(feature = "webgpu")]
    WebGPU,
    #[cfg(feature = "nnapi")]
    NNAPI,
}

#[derive(Clone)]
pub struct ModelConfig {
    pub execution_provider: ExecutionProvider,
    pub intra_threads: usize,
    pub inter_threads: usize,
    pub optimization_level: GraphOptimizationLevel,
    pub configure: Option<Rc<dyn Fn(SessionBuilder) -> ort::Result<SessionBuilder>>>,
    /// Optional cache directory for compiled CoreML models. When set, avoids
    /// recompiling the ONNX-to-CoreML conversion on each session load (~5s).
    /// Only used when execution_provider is CoreML.
    pub coreml_cache_dir: Option<PathBuf>,
    /// Optional cache directory for ONNX Runtime optimized graphs. When set,
    /// first load writes the optimized graph via `with_optimized_model_path`
    /// keyed by source metadata + ORT version + EP + optimization level, and
    /// subsequent loads open the cached graph with optimization disabled.
    pub graph_cache_dir: Option<PathBuf>,
    /// Optional CUDA EP tuning options.
    #[cfg(feature = "cuda")]
    pub cuda_options: CudaOptions,
}

/// CUDA execution provider tuning knobs.
///
/// Defaults are tuned for variable-length dictation workloads on consumer GPUs:
/// - `conv_algorithm_search = Heuristic`: avoids per-shape `EXHAUSTIVE` cuDNN
///   benchmarking on every new recording length without hurting steady-state
///   decode speed.
/// - `arena_extend_same_as_requested = true`: avoids `kNextPowerOfTwo` doubling
///   the 1.2 GB weight arena to 2+ GB (~910 MiB VRAM saved on a 0.6B FP16 model).
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaOptions {
    pub conv_algorithm_search: CudaConvAlgorithmSearch,
    pub arena_extend_same_as_requested: bool,
    pub memory_limit_bytes: Option<usize>,
}

#[cfg(feature = "cuda")]
impl Default for CudaOptions {
    fn default() -> Self {
        Self {
            conv_algorithm_search: CudaConvAlgorithmSearch::Heuristic,
            arena_extend_same_as_requested: true,
            memory_limit_bytes: None,
        }
    }
}

/// Mirror of `ort::ep::cuda::ConvAlgorithmSearch` with `Eq`.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaConvAlgorithmSearch {
    Exhaustive,
    Heuristic,
    Default,
}

impl fmt::Debug for ModelConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("ModelConfig");
        s.field("execution_provider", &self.execution_provider)
            .field("intra_threads", &self.intra_threads)
            .field("inter_threads", &self.inter_threads)
            .field("optimization_level", &self.optimization_level)
            .field(
                "configure",
                &if self.configure.is_some() {
                    "<fn>"
                } else {
                    "None"
                },
            )
            .field("coreml_cache_dir", &self.coreml_cache_dir)
            .field("graph_cache_dir", &self.graph_cache_dir);
        #[cfg(feature = "cuda")]
        s.field("cuda_options", &self.cuda_options);
        s.finish()
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            execution_provider: ExecutionProvider::default(),
            intra_threads: 4,
            inter_threads: 1,
            optimization_level: GraphOptimizationLevel::Level3,
            configure: None,
            coreml_cache_dir: None,
            graph_cache_dir: None,
            #[cfg(feature = "cuda")]
            cuda_options: CudaOptions::default(),
        }
    }
}

impl ModelConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_execution_provider(mut self, provider: ExecutionProvider) -> Self {
        self.execution_provider = provider;
        self
    }

    pub fn with_intra_threads(mut self, threads: usize) -> Self {
        self.intra_threads = threads;
        self
    }

    pub fn with_inter_threads(mut self, threads: usize) -> Self {
        self.inter_threads = threads;
        self
    }

    pub fn with_optimization_level(mut self, level: GraphOptimizationLevel) -> Self {
        self.optimization_level = level;
        self
    }

    pub fn with_custom_configure(
        mut self,
        configure: impl Fn(SessionBuilder) -> ort::Result<SessionBuilder> + 'static,
    ) -> Self {
        self.configure = Some(Rc::new(configure));
        self
    }

    /// Set cache directory for ONNX Runtime optimized graphs.
    pub fn with_graph_cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.graph_cache_dir = Some(path.into());
        self
    }

    #[cfg(feature = "cuda")]
    pub fn with_cuda_options(mut self, options: CudaOptions) -> Self {
        self.cuda_options = options;
        self
    }

    /// Set cache directory for compiled CoreML models.
    /// Avoids ~5s recompilation on each session load.
    /// Whether sessions built from this config allocate on a GPU memory
    /// arena (see [`Self::apply_to_session_builder`]).
    fn gpu_arena(&self) -> bool {
        match self.execution_provider {
            #[cfg(feature = "cuda")]
            ExecutionProvider::Cuda => true,
            #[cfg(feature = "tensorrt")]
            ExecutionProvider::TensorRT => true,
            _ => false,
        }
    }

    pub fn with_coreml_cache_dir(mut self, path: impl Into<PathBuf>) -> Self {
        self.coreml_cache_dir = Some(path.into());
        self
    }

    pub(crate) fn apply_to_session_builder(
        &self,
        builder: SessionBuilder,
    ) -> Result<SessionBuilder> {
        self.apply_to_session_builder_with_level(builder, self.optimization_level)
    }

    fn apply_to_session_builder_with_level(
        &self,
        builder: SessionBuilder,
        opt_level: GraphOptimizationLevel,
    ) -> Result<SessionBuilder> {
        #[cfg(any(
            feature = "cuda",
            feature = "tensorrt",
            feature = "coreml",
            feature = "directml",
            feature = "migraphx",
            feature = "openvino",
            feature = "webgpu",
            feature = "nnapi"
        ))]
        use ort::ep::CPU as CPUExecutionProvider;

        let mut builder = builder
            .with_optimization_level(opt_level)?
            .with_intra_threads(self.intra_threads)?
            .with_inter_threads(self.inter_threads)?;

        // ONNX Runtime plans each new input shape's memory as one block and
        // keeps the plan. Every recording is a new length, so on a GPU the
        // arena fills with blocks no later run can reuse: after one run that
        // fails for want of device memory, every run fails, even a short
        // one, until the process restarts (36 s and 60 s takes under a
        // 1.4 GB arena; with the plans off they decode every time, and no
        // slower when memory is free).
        if self.gpu_arena() {
            builder = builder.with_memory_pattern(false)?;
        }

        builder = match self.execution_provider {
            ExecutionProvider::Cpu => builder,

            #[cfg(feature = "cuda")]
            ExecutionProvider::Cuda => {
                use ort::ep::cuda::ConvAlgorithmSearch;
                let mut cuda = ort::ep::CUDA::default().with_conv_algorithm_search(
                    match self.cuda_options.conv_algorithm_search {
                        CudaConvAlgorithmSearch::Exhaustive => ConvAlgorithmSearch::Exhaustive,
                        CudaConvAlgorithmSearch::Heuristic => ConvAlgorithmSearch::Heuristic,
                        CudaConvAlgorithmSearch::Default => ConvAlgorithmSearch::Default,
                    },
                );
                if self.cuda_options.arena_extend_same_as_requested {
                    cuda = cuda.with_arena_extend_strategy(
                        ort::ep::ArenaExtendStrategy::SameAsRequested,
                    );
                }
                if let Some(limit) = self.cuda_options.memory_limit_bytes {
                    cuda = cuda.with_memory_limit(limit);
                }
                builder.with_execution_providers([
                    cuda.build(),
                    CPUExecutionProvider::default().build().error_on_failure(),
                ])?
            }

            #[cfg(feature = "tensorrt")]
            ExecutionProvider::TensorRT => builder.with_execution_providers([
                ort::ep::TensorRT::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,

            #[cfg(feature = "coreml")]
            ExecutionProvider::CoreML => {
                use ort::ep::coreml::{ComputeUnits, CoreML};
                let mut coreml = CoreML::default().with_compute_units(ComputeUnits::CPUAndGPU);

                if let Some(cache_dir) = &self.coreml_cache_dir {
                    coreml = coreml.with_model_cache_dir(cache_dir.to_string_lossy());
                }

                builder.with_execution_providers([
                    coreml.build(),
                    CPUExecutionProvider::default().build().error_on_failure(),
                ])?
            }

            #[cfg(feature = "directml")]
            ExecutionProvider::DirectML => builder.with_execution_providers([
                ort::ep::DirectML::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,

            #[cfg(feature = "migraphx")]
            ExecutionProvider::MIGraphX => builder.with_execution_providers([
                ort::ep::MIGraphX::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,

            #[cfg(feature = "openvino")]
            ExecutionProvider::OpenVINO => builder.with_execution_providers([
                ort::ep::OpenVINO::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,

            #[cfg(feature = "webgpu")]
            ExecutionProvider::WebGPU => builder.with_execution_providers([
                ort::ep::WebGPU::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,

            #[cfg(feature = "nnapi")]
            ExecutionProvider::NNAPI => builder.with_execution_providers([
                ort::ep::NNAPI::default().build(),
                CPUExecutionProvider::default().build().error_on_failure(),
            ])?,
        };

        if let Some(configure) = self.configure.as_ref() {
            builder = configure(builder)?;
        }

        Ok(builder)
    }

    fn ep_cache_tag(&self) -> &'static str {
        match self.execution_provider {
            ExecutionProvider::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            ExecutionProvider::Cuda => "cuda",
            #[cfg(feature = "tensorrt")]
            ExecutionProvider::TensorRT => "tensorrt",
            #[cfg(feature = "coreml")]
            ExecutionProvider::CoreML => "coreml",
            #[cfg(feature = "directml")]
            ExecutionProvider::DirectML => "directml",
            #[cfg(feature = "migraphx")]
            ExecutionProvider::MIGraphX => "migraphx",
            #[cfg(feature = "openvino")]
            ExecutionProvider::OpenVINO => "openvino",
            #[cfg(feature = "webgpu")]
            ExecutionProvider::WebGPU => "webgpu",
            #[cfg(feature = "nnapi")]
            ExecutionProvider::NNAPI => "nnapi",
        }
    }

    /// Build and commit an ONNX Runtime session from `model_path`, using the
    /// on-disk optimized graph cache when `graph_cache_dir` is configured.
    ///
    /// - Cache hit: opens the cached optimized graph with
    ///   `GraphOptimizationLevel::Disable`. If loading fails for any reason,
    ///   removes the broken entry and falls back to the source model.
    /// - Cache miss: optimizes the source model and writes the optimized graph
    ///   via `with_optimized_model_path` to a temp file before atomically
    ///   renaming it into place. If caching fails, falls back to loading the
    ///   source model directly without saving a cache file.
    pub(crate) fn commit_session_from_file(&self, model_path: &Path) -> Result<Session> {
        let Some(cache_dir) = self.graph_cache_dir.as_deref() else {
            return self.commit_uncached(model_path);
        };
        if self.optimization_level == GraphOptimizationLevel::Disable {
            return self.commit_uncached(model_path);
        }

        let ort_version = ort::info();
        let ep_tag = self.ep_cache_tag();
        let opt_tag = opt_level_tag(self.optimization_level);

        let Ok(cached_path) =
            graph_cache::cached_model_path(cache_dir, model_path, ort_version, ep_tag, opt_tag)
        else {
            return self.commit_uncached(model_path);
        };

        // Cache hit: load pre-optimized graph with optimizations disabled.
        if cached_path.is_file() {
            let has_external_data = graph_cache::companion_data_paths(model_path)
                .into_iter()
                .any(|p| p.is_file());
            if let Ok(session) =
                self.commit_from_cached(&cached_path, model_path.parent(), has_external_data)
            {
                return Ok(session);
            }
            // Corrupt or incompatible cache entry: remove and rebuild.
            let _ = fs::remove_file(&cached_path);
        }

        // Cache miss: optimize and write to a unique temp file, then atomically rename.
        if fs::create_dir_all(cache_dir).is_ok() {
            let unique = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let stem = cached_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model");
            let tmp_path = cache_dir.join(format!(".{stem}.{}.{unique}.tmp.onnx", std::process::id()));

            let build_res = (|| -> Result<Session> {
                let builder = Session::builder()?;
                let mut builder =
                    self.apply_to_session_builder_with_level(builder, self.optimization_level)?;
                builder = builder.with_optimized_model_path(&tmp_path)?;
                Ok(builder.commit_from_file(model_path)?)
            })();

            match build_res {
                Ok(session) => {
                    if tmp_path.is_file() {
                        if fs::rename(&tmp_path, &cached_path).is_ok() {
                            graph_cache::prune_stale_entries(cache_dir, &cached_path);
                        } else {
                            let _ = fs::remove_file(&tmp_path);
                        }
                    }
                    return Ok(session);
                }
                Err(_) => {
                    let _ = fs::remove_file(&tmp_path);
                    // Fall back to normal uncached load so cache errors never break startup.
                }
            }
        }

        self.commit_uncached(model_path)
    }

    fn commit_from_cached(
        &self,
        cached_path: &Path,
        source_model_dir: Option<&Path>,
        has_external_data: bool,
    ) -> Result<Session> {
        let builder = Session::builder()?;
        let mut builder =
            self.apply_to_session_builder_with_level(builder, GraphOptimizationLevel::Disable)?;
        // Optimized models saved by ORT keep relative references to untouched
        // external-data weight files (e.g. `encoder.onnx.data`, 1.2 GB) rather
        // than duplicating them into the cache directory. ORT only honors
        // `session.model_external_initializers_file_folder_path` when loading
        // from memory, so read the small graph proto (~21 MB) and point ORT
        // directly at the source directory for its external weights.
        if has_external_data {
            if let Some(dir) = source_model_dir {
                let resolved = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
                builder = builder.with_config_entry(
                    "session.model_external_initializers_file_folder_path",
                    resolved.to_string_lossy(),
                )?;
                let bytes = fs::read(cached_path)?;
                return Ok(builder.commit_from_memory(&bytes)?);
            }
        }
        Ok(builder.commit_from_file(cached_path)?)
    }

    fn commit_uncached(&self, model_path: &Path) -> Result<Session> {
        let builder = Session::builder()?;
        let mut builder = self.apply_to_session_builder(builder)?;
        Ok(builder.commit_from_file(model_path)?)
    }
}

fn opt_level_tag(level: GraphOptimizationLevel) -> &'static str {
    match level {
        GraphOptimizationLevel::Disable => "disable",
        GraphOptimizationLevel::Level1 => "level1",
        GraphOptimizationLevel::Level2 => "level2",
        GraphOptimizationLevel::Level3 => "level3",
        GraphOptimizationLevel::All => "all",
    }
}
