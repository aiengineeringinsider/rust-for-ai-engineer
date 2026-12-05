//! Chapter 8 lab: classical ML with Linfa and a neural network with Candle.
//!
//! Run with: cargo run --release -p ml
use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};
use candle_nn::{
    AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap, linear,
};
use linfa::prelude::*;
use linfa_clustering::KMeans;
use ndarray::Array2;

/// Deterministic pseudo-random generator so the lab is reproducible without
/// extra dependencies (xorshift64*).
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32)
            / (1u64 << 24) as f32
    }
    fn normal(&mut self) -> f32 {
        // Box-Muller transform
        let (u1, u2) = (self.next_f32().max(1e-7), self.next_f32());
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Two interleaved half-moons: a classic non-linearly-separable dataset.
fn two_moons(n: usize, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
    let mut xs = Vec::with_capacity(n * 2);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let t = std::f32::consts::PI * rng.next_f32();
        let label = (i % 2) as f32;
        let (x, y) = if label == 0.0 {
            (t.cos(), t.sin())
        } else {
            (1.0 - t.cos(), 0.5 - t.sin())
        };
        xs.push(x + 0.1 * rng.normal());
        xs.push(y + 0.1 * rng.normal());
        ys.push(label);
    }
    (xs, ys)
}

/// A two-hidden-layer MLP. `Linear` holds its weights as `Var`s registered in
/// the `VarMap`, so the optimizer and the checkpoint see the same tensors.
struct Mlp {
    l1: Linear,
    l2: Linear,
    out: Linear,
}

impl Mlp {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            l1: linear(2, 32, vb.pp("l1"))?,
            l2: linear(32, 32, vb.pp("l2"))?,
            out: linear(32, 1, vb.pp("out"))?,
        })
    }
}

impl Module for Mlp {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.l1.forward(x)?.relu()?;
        let h = self.l2.forward(&h)?.relu()?;
        self.out.forward(&h) // logits, shape (batch, 1)
    }
}

/// Numerically stable binary cross-entropy on logits:
/// max(z, 0) - z * y + ln(1 + exp(-|z|)).
/// Computing ln(sigmoid(z)) directly underflows to -inf once the model is
/// confident, and the loss becomes NaN. This form never exponentiates a large
/// positive number.
fn stable_bce_with_logits(
    z: &Tensor,
    y: &Tensor,
) -> candle_core::Result<Tensor> {
    let relu_z = z.relu()?;
    let log_term = z.abs()?.neg()?.exp()?.affine(1.0, 1.0)?.log()?;
    (relu_z - (z * y)?)?.add(&log_term)?.mean_all()
}

fn accuracy(model: &Mlp, x: &Tensor, y: &Tensor) -> Result<f32> {
    let pred = model.forward(x)?.ge(0.0)?.to_dtype(DType::F32)?;
    let correct =
        pred.eq(y)?.to_dtype(DType::F32)?.mean_all()?.to_scalar::<f32>()?;
    Ok(correct)
}

fn kmeans_demo() -> Result<()> {
    // Three Gaussian blobs, clustered with Linfa's K-Means.
    let mut rng = Rng(42);
    let centers = [(0.0f32, 0.0f32), (5.0, 5.0), (-5.0, 5.0)];
    let mut data = Vec::new();
    for &(cx, cy) in &centers {
        for _ in 0..100 {
            data.push(cx + rng.normal());
            data.push(cy + rng.normal());
        }
    }
    let records = Array2::from_shape_vec(
        (300, 2),
        data.iter().map(|&v| v as f64).collect(),
    )?;
    let dataset = DatasetBase::from(records);
    let model = KMeans::params(3)
        .max_n_iterations(100)
        .tolerance(1e-5)
        .fit(&dataset)?;
    println!("k-means centroids:\n{:.2}", model.centroids());
    Ok(())
}

fn main() -> Result<()> {
    kmeans_demo()?;

    // Use the GPU when built with `--features cuda` and one is present.
    let device = Device::cuda_if_available(0)?;
    let mut rng = Rng(7);
    let (xs, ys) = two_moons(2_000, &mut rng);
    let x = Tensor::from_vec(xs, (2_000, 2), &device)?;
    let y = Tensor::from_vec(ys, (2_000, 1), &device)?;
    let (x_train, x_test) = (x.narrow(0, 0, 1_600)?, x.narrow(0, 1_600, 400)?);
    let (y_train, y_test) = (y.narrow(0, 0, 1_600)?, y.narrow(0, 1_600, 400)?);

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = Mlp::new(vb)?;
    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW { lr: 5e-3, ..Default::default() },
    )?;

    for epoch in 1..=300 {
        let logits = model.forward(&x_train)?;
        let l = stable_bce_with_logits(&logits, &y_train)?;
        opt.backward_step(&l)?; // autograd: backward pass + AdamW update
        if epoch % 100 == 0 {
            println!(
                "epoch {epoch:3}  loss {:.4}  test acc {:.3}",
                l.to_scalar::<f32>()?,
                accuracy(&model, &x_test, &y_test)?
            );
        }
    }

    // Checkpoint: weights go to a safetensors file, keyed by layer path.
    let path = std::env::temp_dir().join("mlp.safetensors");
    varmap.save(&path)?;
    let mut restored = VarMap::new();
    let model2 =
        Mlp::new(VarBuilder::from_varmap(&restored, DType::F32, &device))?;
    restored.load(&path)?;
    println!(
        "restored model test acc {:.3}",
        accuracy(&model2, &x_test, &y_test)?
    );

    // Inference on new points: probability via sigmoid on the logit.
    let probe = Tensor::new(&[[0.0f32, 1.0], [1.0, -0.5]], &device)?;
    let probs = candle_nn::ops::sigmoid(&model2.forward(&probe)?)?
        .squeeze(D::Minus1)?;
    println!("P(class=1) for probe points: {:?}", probs.to_vec1::<f32>()?);
    Ok(())
}
