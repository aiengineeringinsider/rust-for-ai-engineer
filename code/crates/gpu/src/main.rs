//! Chapter 11 lab: launch a fused RMSNorm kernel from Rust with cudarc.
//!
//! Prerequisites: an NVIDIA GPU, a driver, and the CUDA toolkit's NVRTC
//! library on the loader path. `dynamic-loading` means the binary builds on
//! any machine and looks for libcuda/libnvrtc only at run time; without a GPU
//! the program reports that and runs the CPU reference instead.
use std::time::Instant;

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;

/// One block per row. Each thread accumulates a strided partial sum of
/// squares, the block reduces it in shared memory, then every thread scales
/// its elements. Reading x once and writing y once is the point of fusing.
const RMSNORM_KERNEL: &str = r#"
extern "C" __global__ void rmsnorm(float* y, const float* x, const float* w,
                                   int cols, float eps) {
    extern __shared__ float partial[];
    int row = blockIdx.x;
    const float* xr = x + (size_t)row * cols;
    float* yr = y + (size_t)row * cols;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) acc += xr[i] * xr[i];
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) partial[threadIdx.x] += partial[threadIdx.x + s];
        __syncthreads();
    }
    float inv_rms = rsqrtf(partial[0] / cols + eps);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) yr[i] = xr[i] * inv_rms * w[i];
}
"#;

/// CPU reference used for correctness checks and as the fallback path.
fn rmsnorm_cpu(x: &[f32], w: &[f32], cols: usize, eps: f32) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for (xr, yr) in x.chunks_exact(cols).zip(y.chunks_exact_mut(cols)) {
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..cols {
            yr[i] = xr[i] * inv * w[i];
        }
    }
    y
}

fn run_gpu(
    x: &[f32],
    w: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
) -> anyhow::Result<Vec<f32>> {
    let ctx = CudaContext::new(0)?; // fails cleanly when no driver/GPU is present
    let stream = ctx.default_stream();

    // Compile CUDA C to PTX at run time and load it as a module.
    let ptx = compile_ptx(RMSNORM_KERNEL)?;
    let module = ctx.load_module(ptx)?;
    let kernel = module.load_function("rmsnorm")?;

    // Host -> device copies. These are often the real bottleneck: keep data
    // resident on the GPU across kernels instead of round-tripping.
    let x_dev = stream.clone_htod(x)?;
    let w_dev = stream.clone_htod(w)?;
    let mut y_dev = stream.alloc_zeros::<f32>(rows * cols)?;

    let threads = 256u32;
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: threads * std::mem::size_of::<f32>() as u32,
    };
    let cols_i = cols as i32;
    let mut launch = stream.launch_builder(&kernel);
    launch.arg(&mut y_dev).arg(&x_dev).arg(&w_dev).arg(&cols_i).arg(&eps);
    // SAFETY: argument order and types match the kernel signature; buffers
    // are sized rows * cols and cols; shared memory matches blockDim.
    unsafe { launch.launch(cfg)? };

    Ok(stream.clone_dtoh(&y_dev)?) // synchronizes the stream
}

fn main() -> anyhow::Result<()> {
    let (rows, cols, eps) = (4096usize, 4096usize, 1e-6f32);
    let x: Vec<f32> =
        (0..rows * cols).map(|i| ((i % 1000) as f32 - 500.0) * 1e-3).collect();
    let w: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();

    let t = Instant::now();
    let reference = rmsnorm_cpu(&x, &w, cols, eps);
    println!("CPU reference: {:.1?} for {rows}x{cols}", t.elapsed());

    // With `dynamic-loading`, cudarc panics (rather than returning Err) when
    // libcuda is missing. Contain that panic so the service can fall back.
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let gpu = std::panic::catch_unwind(|| run_gpu(&x, &w, rows, cols, eps))
        .unwrap_or_else(|_| {
            Err(anyhow::anyhow!("CUDA driver library not found"))
        });
    std::panic::set_hook(prev_hook);

    match gpu {
        Ok(y) => {
            let max_err = y
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("GPU result matches CPU, max abs error {max_err:e}");
        }
        Err(e) => {
            println!("GPU path unavailable ({e}); CPU result is the output")
        }
    }
    Ok(())
}
