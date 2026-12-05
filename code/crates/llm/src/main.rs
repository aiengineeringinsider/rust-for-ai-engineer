//! Chapter 9 lab: run a quantized GGUF LLM with Candle and stream tokens.
//!
//! Prerequisites (not bundled): a GGUF Llama-family model and its tokenizer.json,
//! e.g. a Q4_K_M build of a small instruct model.
//!   cargo run --release -p llm -- --model model.gguf --tokenizer tokenizer.json \
//!       --prompt "Explain the KV cache in one sentence."
//!   cargo run --release -p llm -- --kv-report      (no model needed)
//! GPU: add --features cuda (NVIDIA) or --features metal (Apple silicon).
mod kv;
#[allow(dead_code)]
// taught in the chapter; the CLI uses Candle's LogitsProcessor
mod sampling;

use std::io::Write;
use std::time::Instant;

use anyhow::{Result, anyhow};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::quantized_llama::ModelWeights;
use clap::Parser;
use tokenizers::Tokenizer;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: Option<String>,
    #[arg(long)]
    tokenizer: Option<String>,
    #[arg(long, default_value = "Explain the KV cache in one sentence.")]
    prompt: String,
    #[arg(long, default_value_t = 128)]
    max_new_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f64,
    #[arg(long, default_value_t = 0.9)]
    top_p: f64,
    #[arg(long)]
    kv_report: bool,
}

fn kv_report() {
    use kv::{ModelShape, gib};
    // Shapes from the public model configs (layers, KV heads, head dim).
    let models = [
        (
            "Llama-2-7B (MHA, 32 KV heads)",
            ModelShape {
                layers: 32,
                kv_heads: 32,
                head_dim: 128,
                bytes_per_elem: 2,
            },
        ),
        (
            "Llama-3-8B (GQA, 8 KV heads)",
            ModelShape {
                layers: 32,
                kv_heads: 8,
                head_dim: 128,
                bytes_per_elem: 2,
            },
        ),
        (
            "Llama-3-70B (GQA, 8 KV heads)",
            ModelShape {
                layers: 80,
                kv_heads: 8,
                head_dim: 128,
                bytes_per_elem: 2,
            },
        ),
    ];
    println!(
        "{:<32} {:>12} {:>16} {:>18}",
        "model (FP16 KV)", "KiB/token", "1 x 8K ctx GiB", "32 x 8K ctx GiB"
    );
    for (name, m) in models {
        println!(
            "{:<32} {:>12.0} {:>16.2} {:>18.1}",
            name,
            m.kv_bytes_per_token() as f64 / 1024.0,
            gib(m.kv_bytes(1, 8192)),
            gib(m.kv_bytes(32, 8192))
        );
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.kv_report {
        kv_report();
        return Ok(());
    }
    let model_path =
        args.model.ok_or_else(|| anyhow!("--model <file.gguf> is required"))?;
    let tok_path = args
        .tokenizer
        .ok_or_else(|| anyhow!("--tokenizer <tokenizer.json> is required"))?;

    let device = if candle_core::utils::cuda_is_available() {
        Device::new_cuda(0)?
    } else if candle_core::utils::metal_is_available() {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };

    // 1. Load weights. GGUF stores quantized tensors plus metadata (layers,
    //    heads, rope settings); Candle reads them without dequantizing everything.
    let started = Instant::now();
    let mut file = std::fs::File::open(&model_path)?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut model = ModelWeights::from_gguf(content, &mut file, &device)?;
    println!("loaded {model_path} in {:.2?}", started.elapsed());

    // 2. Tokenize the prompt.
    let tokenizer =
        Tokenizer::from_file(&tok_path).map_err(anyhow::Error::msg)?;
    let prompt_ids = tokenizer
        .encode(args.prompt.as_str(), true)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();
    let eos = tokenizer
        .token_to_id("</s>")
        .or_else(|| tokenizer.token_to_id("<|eot_id|>"));

    let mut sampler = LogitsProcessor::from_sampling(
        299_792_458,
        Sampling::TopP { p: args.top_p, temperature: args.temperature },
    );

    // 3. Prefill: one forward pass over the whole prompt fills the KV cache.
    let t_prefill = Instant::now();
    let input = Tensor::new(prompt_ids.as_slice(), &device)?.unsqueeze(0)?;
    let logits = model.forward(&input, 0)?.squeeze(0)?;
    let mut next = sampler.sample(&logits)?;
    let ttft = t_prefill.elapsed();

    // 4. Decode: one token per step; the model reuses cached K/V for the past.
    let mut generated = vec![next];
    let mut printed = 0; // bytes of decoded text already streamed
    let t_decode = Instant::now();
    for step in 0..args.max_new_tokens {
        if Some(next) == eos {
            break;
        }
        // Decode the whole suffix and print only the new characters: decoding
        // token by token breaks words, because many tokens are word pieces.
        let text =
            tokenizer.decode(&generated, true).map_err(anyhow::Error::msg)?;
        if text.len() > printed && text.is_char_boundary(printed) {
            print!("{}", &text[printed..]);
            std::io::stdout().flush()?;
            printed = text.len();
        }
        let input = Tensor::new(&[next], &device)?.unsqueeze(0)?;
        let logits =
            model.forward(&input, prompt_ids.len() + step)?.squeeze(0)?;
        next = sampler.sample(&logits)?;
        generated.push(next);
    }
    let decode = t_decode.elapsed();
    println!(
        "\n\nprompt tokens {}  TTFT {} ms  decode {:.1} tok/s",
        prompt_ids.len(),
        ttft.as_millis(),
        generated.len() as f64 / decode.as_secs_f64()
    );
    Ok(())
}
