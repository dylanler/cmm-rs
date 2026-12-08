//! Compute device selection (`Auto`, `Cpu`, `Gpu`) and optional cross-platform
//! `wgpu` GPU compute backend (Vulkan / Metal / DirectX 12 / WebGPU).
//!
//! Compile with `--features gpu` to enable hardware GPU acceleration via WGSL
//! compute shaders. When `ComputeDevice::Auto` is used, large batched matrix
//! multiplications and large-scale memory recall automatically dispatch to the
//! GPU while tiny sub-microsecond operations stay on AVX2+FMA/NEON CPU to avoid
//! PCIe launch overhead.

use std::fmt;
#[cfg(feature = "gpu")]
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::math;

/// Requested compute execution device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ComputeDevice {
    /// Automatically use GPU for large batched workloads when compiled with `--features gpu`
    /// and a hardware adapter is available; otherwise use SIMD CPU.
    #[default]
    Auto,
    /// Force SIMD-optimized CPU execution.
    Cpu,
    /// Request GPU execution (requires `--features gpu`; falls back cleanly to CPU if no adapter).
    Gpu,
}

impl ComputeDevice {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "gpu" | "cuda" | "metal" | "vulkan" | "wgpu" => Self::Gpu,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

impl fmt::Display for ComputeDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cpu => write!(f, "cpu"),
            Self::Gpu => write!(f, "gpu"),
        }
    }
}

/// Runtime report of the active compute backend.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub requested: ComputeDevice,
    pub active_backend: String,
    pub gpu_feature_compiled: bool,
    pub gpu_active: bool,
    pub simd_instruction_set: String,
}

/// Shared compute runtime used by neural cells and `ContinuousMemoryEngine`.
#[derive(Clone)]
pub struct ComputeRuntime {
    requested: ComputeDevice,
    #[cfg(feature = "gpu")]
    gpu: Option<Arc<wgpu_backend::WgpuContext>>,
    info: DeviceInfo,
}

impl fmt::Debug for ComputeRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputeRuntime")
            .field("info", &self.info)
            .finish()
    }
}

impl Default for ComputeRuntime {
    fn default() -> Self {
        Self::new(ComputeDevice::Auto)
    }
}

impl ComputeRuntime {
    pub fn new(requested: ComputeDevice) -> Self {
        let simd = detected_simd_label().to_string();

        #[cfg(feature = "gpu")]
        {
            if matches!(requested, ComputeDevice::Gpu | ComputeDevice::Auto) {
                let allow_software = requested == ComputeDevice::Gpu;
                if let Some(ctx) = wgpu_backend::WgpuContext::try_init(allow_software) {
                    let adapter_desc = ctx.adapter_label.clone();
                    let info = DeviceInfo {
                        requested,
                        active_backend: format!("GPU ({adapter_desc}) + CPU ({simd})"),
                        gpu_feature_compiled: true,
                        gpu_active: true,
                        simd_instruction_set: simd,
                    };
                    return Self {
                        requested,
                        gpu: Some(Arc::new(ctx)),
                        info,
                    };
                }
            }
            let info = DeviceInfo {
                requested,
                active_backend: format!("CPU ({simd})"),
                gpu_feature_compiled: true,
                gpu_active: false,
                simd_instruction_set: simd,
            };
            Self {
                requested,
                gpu: None,
                info,
            }
        }

        #[cfg(not(feature = "gpu"))]
        {
            let info = DeviceInfo {
                requested,
                active_backend: format!("CPU ({simd})"),
                gpu_feature_compiled: false,
                gpu_active: false,
                simd_instruction_set: simd,
            };
            Self { requested, info }
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub fn is_gpu_active(&self) -> bool {
        self.info.gpu_active
    }

    /// Batched linear projection `out[t] = W * x[t] + bias` (`x: (seq, in)`, `w: (out, in)`).
    /// Dispatches to GPU WGSL shader when GPU is active and workload exceeds launch threshold.
    #[inline]
    pub fn linear_seq(
        &self,
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        seq_len: usize,
        in_dim: usize,
        out_dim: usize,
    ) {
        #[cfg(feature = "gpu")]
        if let Some(ref gpu) = self.gpu {
            let flops = seq_len * in_dim * out_dim;
            let threshold = if self.requested == ComputeDevice::Gpu {
                16_384
            } else {
                131_072
            };
            if flops >= threshold {
                if gpu.linear_seq(x, w, bias, out, seq_len, in_dim, out_dim) {
                    return;
                }
            }
        }
        let _ = self.requested;
        math::linear_seq(x, w, bias, out, seq_len, in_dim, out_dim);
    }

    /// Batched dot product `out[r] = dot(matrix[r], query)` across `rows` contiguous vectors of length `cols`.
    /// Dispatches to GPU WGSL shader for large memory stores when GPU is active.
    #[inline]
    pub fn batch_dot(
        &self,
        matrix: &[f32],
        query: &[f32],
        out: &mut [f32],
        rows: usize,
        cols: usize,
    ) {
        #[cfg(feature = "gpu")]
        if let Some(ref gpu) = self.gpu {
            let elems = rows * cols;
            let threshold = if self.requested == ComputeDevice::Gpu {
                16_384
            } else {
                65_536
            };
            if elems >= threshold {
                if gpu.batch_dot(matrix, query, out, rows, cols) {
                    return;
                }
            }
        }
        math::batch_dot(matrix, query, out, rows, cols);
    }
}

pub fn detected_simd_label() -> &'static str {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        "x86_64 AVX2+FMA"
    }
    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        "x86_64 SSE2/unrolled"
    }
    #[cfg(target_arch = "aarch64")]
    {
        "aarch64 NEON"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "portable scalar"
    }
}

#[cfg(feature = "gpu")]
mod wgpu_backend {
    use bytemuck::{Pod, Zeroable};
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct LinearParams {
        seq_len: u32,
        in_dim: u32,
        out_dim: u32,
        has_bias: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct BatchDotParams {
        rows: u32,
        cols: u32,
        _pad0: u32,
        _pad1: u32,
    }

    const LINEAR_WGSL: &str = r#"
struct Params {
    seq_len: u32,
    in_dim: u32,
    out_dim: u32,
    has_bias: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> w_buf: array<f32>;
@group(0) @binding(3) var<storage, read> b_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    let t = gid.y;
    if (o >= params.out_dim || t >= params.seq_len) {
        return;
    }
    var acc: f32 = 0.0;
    if (params.has_bias != 0u) {
        acc = b_buf[o];
    }
    let x_off = t * params.in_dim;
    let w_off = o * params.in_dim;
    for (var k: u32 = 0u; k < params.in_dim; k = k + 1u) {
        acc = fma(x_buf[x_off + k], w_buf[w_off + k], acc);
    }
    out_buf[t * params.out_dim + o] = acc;
}
"#;

    const BATCH_DOT_WGSL: &str = r#"
struct Params {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mat_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if (r >= params.rows) {
        return;
    }
    var acc: f32 = 0.0;
    let off = r * params.cols;
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        acc = fma(mat_buf[off + c], q_buf[c], acc);
    }
    out_buf[r] = acc;
}
"#;

    pub struct WgpuContext {
        pub adapter_label: String,
        device: wgpu::Device,
        queue: wgpu::Queue,
        linear_pipeline: wgpu::ComputePipeline,
        batch_dot_pipeline: wgpu::ComputePipeline,
    }

    impl WgpuContext {
        pub fn try_init(allow_software: bool) -> Option<Self> {
            pollster::block_on(Self::try_init_async(allow_software))
        }

        async fn try_init_async(allow_software: bool) -> Option<Self> {
            let backends = if allow_software {
                wgpu::Backends::all()
            } else {
                wgpu::Backends::PRIMARY
            };
            let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
                backends,
                ..Default::default()
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await?;

            let info = adapter.get_info();
            if !allow_software
                && matches!(
                    info.device_type,
                    wgpu::DeviceType::Cpu | wgpu::DeviceType::Other
                )
            {
                return None;
            }
            let adapter_label = format!("{} [{:?}]", info.name, info.backend);

            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor::default(), None)
                .await
                .ok()?;

            let linear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cmm_linear_seq"),
                source: wgpu::ShaderSource::Wgsl(LINEAR_WGSL.into()),
            });
            let linear_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("cmm_linear_pipeline"),
                    layout: None,
                    module: &linear_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            let dot_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("cmm_batch_dot"),
                source: wgpu::ShaderSource::Wgsl(BATCH_DOT_WGSL.into()),
            });
            let batch_dot_pipeline =
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("cmm_batch_dot_pipeline"),
                    layout: None,
                    module: &dot_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });

            Some(Self {
                adapter_label,
                device,
                queue,
                linear_pipeline,
                batch_dot_pipeline,
            })
        }

        pub fn linear_seq(
            &self,
            x: &[f32],
            w: &[f32],
            bias: Option<&[f32]>,
            out: &mut [f32],
            seq_len: usize,
            in_dim: usize,
            out_dim: usize,
        ) -> bool {
            let params = LinearParams {
                seq_len: seq_len as u32,
                in_dim: in_dim as u32,
                out_dim: out_dim as u32,
                has_bias: if bias.is_some() { 1 } else { 0 },
            };
            let dummy_bias = [0.0f32; 1];
            let bias_slice = bias.unwrap_or(&dummy_bias);
            let out_bytes = (seq_len * out_dim * std::mem::size_of::<f32>()) as u64;

            let p_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let x_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("x"),
                    contents: bytemuck::cast_slice(x),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let w_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("w"),
                    contents: bytemuck::cast_slice(w),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let b_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("b"),
                    contents: bytemuck::cast_slice(bias_slice),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let o_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bind_group_layout = self.linear_pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: w_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: b_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: o_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.linear_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(
                    ((out_dim + 15) / 16) as u32,
                    ((seq_len + 15) / 16) as u32,
                    1,
                );
            }
            encoder.copy_buffer_to_buffer(&o_buf, 0, &staging, 0, out_bytes);
            self.queue.submit(Some(encoder.finish()));

            self.read_back(&staging, out)
        }

        pub fn batch_dot(
            &self,
            matrix: &[f32],
            query: &[f32],
            out: &mut [f32],
            rows: usize,
            cols: usize,
        ) -> bool {
            let params = BatchDotParams {
                rows: rows as u32,
                cols: cols as u32,
                _pad0: 0,
                _pad1: 0,
            };
            let out_bytes = (rows * std::mem::size_of::<f32>()) as u64;

            let p_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let m_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("mat"),
                    contents: bytemuck::cast_slice(matrix),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let q_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("q"),
                    contents: bytemuck::cast_slice(query),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let o_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bind_group_layout = self.batch_dot_pipeline.get_bind_group_layout(0);
            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: p_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: m_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: o_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.batch_dot_pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(((rows + 63) / 64) as u32, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&o_buf, 0, &staging, 0, out_bytes);
            self.queue.submit(Some(encoder.finish()));

            self.read_back(&staging, out)
        }

        fn read_back(&self, staging: &wgpu::Buffer, out: &mut [f32]) -> bool {
            let slice = staging.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            if rx.recv().ok().and_then(|r| r.ok()).is_none() {
                return false;
            }
            let view = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&view);
            out.copy_from_slice(&floats[..out.len()]);
            drop(view);
            staging.unmap();
            true
        }
    }
}
