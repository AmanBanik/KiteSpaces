//! Dev-only CLI & live JSON-lines server exercising the exact Rust `tract-onnx`
//! `32x32` Snappy 2D-CNN pipeline (`M6.5-D` parity check + interactive scribble sandbox).

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use kite_ml::{
    rasterize_strokes_into, Snappy2dCalibration, Snappy2dEngine, DEFAULT_STROKE_WIDTH_PX,
    RASTER_PIXELS,
};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct MetaJson {
    temperature: f32,
    reject_index: usize,
    min_prob: f32,
    min_margin: f32,
}

#[derive(Deserialize)]
struct ParityFixture {
    samples: Vec<ParitySample>,
}

#[derive(Deserialize)]
struct ParitySample {
    input: Vec<f32>,
    expected_logits: Vec<f32>,
    label: usize,
}

#[derive(Deserialize)]
struct PredictReq {
    strokes: Vec<Vec<[f32; 2]>>,
}

#[derive(Serialize)]
struct PredictResp {
    accepted: bool,
    reject_reason: Option<&'static str>,
    margin: f32,
    raster_us: f32,
    infer_ms: f32,
    top_k: Vec<CandidateOut>,
    bitmap: Vec<f32>,
}

#[derive(Serialize)]
struct CandidateOut {
    index: usize,
    id: String,
    symbol: String,
    latex: String,
    probability: f32,
}

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn run_parity(
    engine: &Snappy2dEngine,
    parity_path: &str,
    load_ms: f32,
    model_bytes_len: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let fixture: ParityFixture = serde_json::from_str(&std::fs::read_to_string(parity_path)?)?;
    let mut out = io::stdout();
    let mut err_out = io::stderr();
    let mut worst_diff = 0.0_f32;
    let mut argmax_ok = 0_usize;

    for sample in &fixture.samples {
        let mut bm = [0.0_f32; RASTER_PIXELS];
        for (dst, &src) in bm.iter_mut().zip(sample.input.iter()) {
            *dst = src;
        }
        let got = engine.infer_logits(&bm)?;
        for (&g, &e) in got.iter().zip(sample.expected_logits.iter()) {
            worst_diff = worst_diff.max((g - e).abs());
        }
        let g_arg = got
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let e_arg = sample
            .expected_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        if g_arg == e_arg {
            argmax_ok += 1;
        } else {
            writeln!(
                err_out,
                "MISMATCH label={} rust={g_arg} ort={e_arg}",
                sample.label
            )?;
        }
    }

    let bench_strokes = vec![
        vec![(0.0_f32, 5.0), (10.0, 5.0), (20.0, 5.0)],
        vec![(10.0, 0.0), (10.0, 10.0), (10.0, 18.0)],
    ];
    let mut bm = [0.0_f32; RASTER_PIXELS];
    for _ in 0..20 {
        rasterize_strokes_into(&bench_strokes, DEFAULT_STROKE_WIDTH_PX, &mut bm);
        let _ = engine.infer_logits(&bm)?;
    }
    let t_raster = Instant::now();
    for _ in 0..200 {
        rasterize_strokes_into(&bench_strokes, DEFAULT_STROKE_WIDTH_PX, &mut bm);
    }
    let raster_ms = t_raster.elapsed().as_secs_f32() * 1_000.0 / 200.0;
    let t_infer = Instant::now();
    for _ in 0..200 {
        let _ = engine.infer_logits(&bm)?;
    }
    let infer_ms = t_infer.elapsed().as_secs_f32() * 1_000.0 / 200.0;

    writeln!(
        out,
        "tract-onnx load_ms={load_ms:.2} model_bytes={model_bytes_len}"
    )?;
    writeln!(
        out,
        "parity: argmax={argmax_ok}/{} max_abs_logit_diff={worst_diff:.6}",
        fixture.samples.len()
    )?;
    writeln!(
        out,
        "latency: raster_ms={raster_ms:.4} (<0.05) infer_ms={infer_ms:.4} (<1.0)"
    )?;
    if argmax_ok != fixture.samples.len() || worst_diff > 1.0e-3 {
        return Err("parity check failed".into());
    }
    Ok(())
}

fn run_serve(engine: &mut Snappy2dEngine) -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: PredictReq = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                writeln!(
                    stdout,
                    "{{\"error\":{}}}",
                    serde_json::to_string(&e.to_string())?
                )?;
                stdout.flush()?;
                continue;
            }
        };
        let strokes: Vec<Vec<(f32, f32)>> = req
            .strokes
            .into_iter()
            .map(|s| s.into_iter().map(|p| (p[0], p[1])).collect())
            .collect();
        let res = engine.predict(&strokes)?;
        let resp = PredictResp {
            accepted: res.accepted,
            reject_reason: res.reject_reason,
            margin: res.margin,
            raster_us: res.raster_us,
            infer_ms: res.infer_ms,
            top_k: res
                .top_k
                .into_iter()
                .map(|c| CandidateOut {
                    index: c.index,
                    id: c.id,
                    symbol: c.symbol,
                    latex: c.latex,
                    probability: c.probability,
                })
                .collect(),
            bitmap: res.bitmap.to_vec(),
        };
        writeln!(stdout, "{}", serde_json::to_string(&resp)?)?;
        stdout.flush()?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let model_path = PathBuf::from(
        parse_arg(&args, "--model")
            .unwrap_or_else(|| "../ml-datasets/exported/snappy_2d_int8.onnx".to_owned()),
    );
    let classes_path = PathBuf::from(
        parse_arg(&args, "--classes").unwrap_or_else(|| "ml-lab/classes.json".to_owned()),
    );
    let meta_path = PathBuf::from(
        parse_arg(&args, "--meta")
            .unwrap_or_else(|| "../ml-datasets/exported/snappy_2d_meta.json".to_owned()),
    );

    let model_bytes = std::fs::read(&model_path)?;
    let classes_json = std::fs::read_to_string(&classes_path)?;
    let meta: MetaJson = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;

    let cal = Snappy2dCalibration {
        temperature: meta.temperature,
        reject_index: meta.reject_index,
        min_prob: meta.min_prob,
        min_margin: meta.min_margin,
    };

    let t_load = Instant::now();
    let mut engine = Snappy2dEngine::from_bytes(&model_bytes, &classes_json, cal)?;
    let load_ms = t_load.elapsed().as_secs_f32() * 1_000.0;

    if let Some(parity_path) = parse_arg(&args, "--parity") {
        return run_parity(&engine, &parity_path, load_ms, model_bytes.len());
    }
    if args.iter().any(|a| a == "--serve") {
        return run_serve(&mut engine);
    }

    let mut err_out = io::stderr();
    writeln!(
        err_out,
        "Usage: snappy_eval_cli --model ... --classes ... --meta ... [--parity fixture.json | --serve]"
    )?;
    Ok(())
}
