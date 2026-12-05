//! Burn 0.22: backend-agnostic training. The device (not a type parameter)
//! selects the backend; `.autodiff()` turns on gradient tracking.
use burn::module::Module;
use burn::nn::{Linear, LinearConfig, Relu};
use burn::optim::{AdamConfig, GradientsParams};
use burn::tensor::{Device, Tensor};

#[derive(Module, Debug)]
pub struct Mlp {
    l1: Linear,
    l2: Linear,
    act: Relu,
}

impl Mlp {
    pub fn new(device: &Device) -> Self {
        Self {
            l1: LinearConfig::new(1, 32).init(device),
            l2: LinearConfig::new(32, 1).init(device),
            act: Relu::new(),
        }
    }
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        self.l2.forward(self.act.forward(self.l1.forward(x)))
    }
}

fn main() {
    // Pure-Rust CPU backend (Flex); swap for a CUDA or WGPU device with the matching feature.
    let device = Device::flex().autodiff();
    let mut model = Mlp::new(&device);
    let mut optim = AdamConfig::new().init();

    // Fit y = x^2 on [-1, 1].
    let xs: Vec<f32> =
        (0..256).map(|i| -1.0 + 2.0 * i as f32 / 255.0).collect();
    let ys: Vec<f32> = xs.iter().map(|x| x * x).collect();
    let x = Tensor::<1>::from_floats(xs.as_slice(), &device).reshape([256, 1]);
    let y = Tensor::<1>::from_floats(ys.as_slice(), &device).reshape([256, 1]);

    for step in 1..=500 {
        let pred = model.forward(x.clone());
        let loss = (pred - y.clone()).powf_scalar(2.0).mean();
        if step % 100 == 0 {
            println!(
                "step {step:3}  mse {:.5}",
                loss.clone().into_scalar::<f32>()
            );
        }
        let grads = GradientsParams::from_grads(loss.backward(), &model);
        model = optim.step(1e-2, model, grads);
    }
}
