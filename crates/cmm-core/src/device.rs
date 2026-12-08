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
                if let Some(ctx) = wgpu_backend::shared_context(allow_software) {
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
                        gpu: Some(ctx),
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
            let flops = (seq_len as u64) * (in_dim as u64) * (out_dim as u64);
            // Only offload to GPU in `Auto` mode when compute outweighs PCIe upload/readback
            // (calibrated on NVIDIA L4 vs AVX2+FMA CPU).
            let threshold: u64 = if self.requested == ComputeDevice::Gpu {
                16_384
            } else {
                64_000_000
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
            // Host-uploaded `batch_dot` is O(N) FLOPs / O(N) bytes (PCIe-bound), so `Auto` keeps
            // it on AVX2+FMA/NEON CPU; explicit `ComputeDevice::Gpu` dispatches to GPU.
            if self.requested == ComputeDevice::Gpu && rows * cols >= 16_384 {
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
    use std::sync::{Arc, OnceLock};

    use bytemuck::{Pod, Zeroable};
    use wgpu::util::DeviceExt;

    static HW_CONTEXT: OnceLock<Option<Arc<WgpuContext>>> = OnceLock::new();
    static ANY_CONTEXT: OnceLock<Option<Arc<WgpuContext>>> = OnceLock::new();

    /// Process-wide shared `wgpu` context so creating many `CmmCell` / `PlasticCmmCell`
    /// instances reuses the compiled Vulkan/Metal/DX12 device & compute pipelines.
    pub fn shared_context(allow_software: bool) -> Option<Arc<WgpuContext>> {
        if !allow_software {
            HW_CONTEXT
                .get_or_init(|| WgpuContext::try_init(false).map(Arc::new))
                .clone()
        } else {
            if let Some(Some(hw)) = HW_CONTEXT.get() {
                return Some(hw.clone());
            }
            ANY_CONTEXT
                .get_or_init(|| WgpuContext::try_init(true).map(Arc::new))
                .clone()
        }
    }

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

var<workgroup> tile_x: array<f32, 256>;
var<workgroup> tile_w: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let o = gid.x;
    let t = gid.y;
    let lx = lid.x;
    let ly = lid.y;
    let valid_o = o < params.out_dim;
    let valid_t = t < params.seq_len;

    var acc: f32 = 0.0;
    if (valid_o && valid_t && params.has_bias != 0u) {
        acc = b_buf[o];
    }

    let num_tiles = (params.in_dim + 15u) / 16u;
    let w_row = wid.x * 16u + ly;
    let valid_w_row = w_row < params.out_dim;

    for (var tile: u32 = 0u; tile < num_tiles; tile = tile + 1u) {
        let k_x = tile * 16u + lx;
        if (valid_t && k_x < params.in_dim) {
            tile_x[ly * 16u + lx] = x_buf[t * params.in_dim + k_x];
        } else {
            tile_x[ly * 16u + lx] = 0.0;
        }

        let k_w = tile * 16u + lx;
        if (valid_w_row && k_w < params.in_dim) {
            tile_w[ly * 16u + lx] = w_buf[w_row * params.in_dim + k_w];
        } else {
            tile_w[ly * 16u + lx] = 0.0;
        }

        workgroupBarrier();

        let x_base = ly * 16u;
        let w_base = lx * 16u;
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = fma(tile_x[x_base + k], tile_w[w_base + k], acc);
        }

        workgroupBarrier();
    }

    if (valid_o && valid_t) {
        out_buf[t * params.out_dim + o] = acc;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_runtime_linear_and_batch_dot_match_cpu() {
        let cpu = ComputeRuntime::new(ComputeDevice::Cpu);
        let auto = ComputeRuntime::new(ComputeDevice::Gpu);

        let (seq_len, in_dim, out_dim) = (64usize, 128usize, 64usize);
        let x: Vec<f32> = (0..seq_len * in_dim)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let w: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.03)
            .collect();
        let b: Vec<f32> = (0..out_dim).map(|i| (i as f32) * 0.01).collect();
        let mut out_cpu = vec![0.0f32; seq_len * out_dim];
        let mut out_auto = vec![0.0f32; seq_len * out_dim];
        cpu.linear_seq(&x, &w, Some(&b), &mut out_cpu, seq_len, in_dim, out_dim);
        auto.linear_seq(&x, &w, Some(&b), &mut out_auto, seq_len, in_dim, out_dim);
        let max_diff = out_cpu
            .iter()
            .zip(out_auto.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "linear_seq max_diff={max_diff}");

        let (rows, cols) = (2048usize, 128usize);
        let mat: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let q: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let mut dot_cpu = vec![0.0f32; rows];
        let mut dot_auto = vec![0.0f32; rows];
        cpu.batch_dot(&mat, &q, &mut dot_cpu, rows, cols);
        auto.batch_dot(&mat, &q, &mut dot_auto, rows, cols);
        let dot_diff = dot_cpu
            .iter()
            .zip(dot_auto.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dot_diff < 1e-3, "batch_dot max_diff={dot_diff}");
    }
}
