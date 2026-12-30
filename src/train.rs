//! Trains the evaluation network on self-play samples, on the CPU.
//!
//! Learns to predict a blend of the search score and the game result, with Adam.

use crate::attacks::Rng;
use crate::datagen::Sample;
use crate::nnue::{feature, HIDDEN, INPUTS, QA, QB, SCALE};
use std::time::Instant;

const BATCH: usize = 16_384;
const MAX_RATE: f32 = 1e-3;
const MIN_RATE: f32 = 1e-5;
/// Weight of the search score in the target; the rest is the game result.
const SCORE_WEIGHT: f32 = 0.9;
/// Keeps quantized weights within the range the engine's integer code assumes.
const MAX_WEIGHT: f32 = 127.0 / QB as f32;

// All parameters in one vector: input weights, hidden biases, output weights, output bias.
const HIDDEN_BIAS: usize = INPUTS * HIDDEN;
const OUTPUT: usize = HIDDEN_BIAS + HIDDEN;
const OUTPUT_BIAS: usize = OUTPUT + 2 * HIDDEN;
const PARAMS: usize = OUTPUT_BIAS + 1;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Set on a sample's index to train on it with the files reversed. Nothing the network sees
/// tells left from right, so this doubles the data.
const MIRROR: u32 = 1 << 31;

/// Returns the squared error, adding its gradient to `grad` if given.
fn run_sample(p: &[f32], s: &Sample, mirror: bool, grad: Option<&mut [f32]>) -> f32 {
    let mut active = [[0usize; 32]; 2];
    let mut n = 0;
    let flip = if mirror { 7 } else { 0 };
    s.for_each(|enemy, piece, sq| {
        let sq = sq ^ flip;
        active[0][n] = feature(0, enemy, piece, sq) * HIDDEN;
        active[1][n] = feature(1, enemy, piece, sq) * HIDDEN;
        n += 1;
    });
    let mut acc = [[0f32; HIDDEN]; 2];
    let mut y = p[OUTPUT_BIAS];
    for side in 0..2 {
        acc[side].copy_from_slice(&p[HIDDEN_BIAS..OUTPUT]);
        for &f in &active[side][..n] {
            for (a, w) in acc[side].iter_mut().zip(&p[f..f + HIDDEN]) {
                *a += w;
            }
        }
        let weights = &p[OUTPUT + side * HIDDEN..OUTPUT + (side + 1) * HIDDEN];
        for (a, w) in acc[side].iter_mut().zip(weights) {
            *a = a.clamp(0.0, 1.0);
            y += *a * *a * w;
        }
    }
    let target = SCORE_WEIGHT * sigmoid(s.score as f32 / SCALE as f32)
        + (1.0 - SCORE_WEIGHT) * s.result as f32 / 2.0;
    let out = sigmoid(y);
    let error = out - target;
    if let Some(grad) = grad {
        let g = 2.0 * error * out * (1.0 - out);
        grad[OUTPUT_BIAS] += g;
        for side in 0..2 {
            let mut back = [0f32; HIDDEN];
            for i in 0..HIDDEN {
                let a = acc[side][i];
                let w = OUTPUT + side * HIDDEN + i;
                grad[w] += g * a * a;
                // Clamped activations pass no gradient.
                back[i] = if a < 1.0 { g * p[w] * 2.0 * a } else { 0.0 };
            }
            let mut add = |at: usize| {
                for (d, b) in grad[at..at + HIDDEN].iter_mut().zip(&back) {
                    *d += b;
                }
            };
            add(HIDDEN_BIAS);
            active[side][..n].iter().for_each(|&f| add(f));
        }
    }
    error * error
}

/// Mean error over `samples`, with the summed gradient left in `grads` when training.
fn run_batch(p: &[f32], samples: &[Sample], order: &[u32], grads: Option<&mut [Vec<f32>]>) -> f32 {
    let threads = grads.as_ref().map_or(4, |g| g.len());
    let chunk = order.len().div_ceil(threads);
    let work = |part: &[u32], mut grad: Option<&mut Vec<f32>>| -> f32 {
        if let Some(g) = &mut grad {
            g.fill(0.0);
        }
        part.iter()
            .map(|&i| {
                let sample = &samples[(i & !MIRROR) as usize];
                run_sample(p, sample, i & MIRROR != 0, grad.as_mut().map(|g| &mut g[..]))
            })
            .sum()
    };
    let work = &work;
    let total: f32 = std::thread::scope(|s| {
        let handles: Vec<_> = match grads {
            Some(grads) => order
                .chunks(chunk)
                .zip(grads)
                .map(|(part, g)| s.spawn(move || work(part, Some(g))))
                .collect(),
            None => order.chunks(chunk).map(|part| s.spawn(move || work(part, None))).collect(),
        };
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    total / order.len() as f32
}

fn shuffle(order: &mut [u32], rng: &mut Rng) {
    for i in (1..order.len()).rev() {
        order.swap(i, (rng.next() >> 20) as usize % (i + 1));
    }
}

pub fn run(out: &str, epochs: usize, threads: usize, files: &[&str]) {
    let (mut samples, mut train, mut held_out) = (Vec::new(), Vec::new(), Vec::new());
    for file in files {
        let bytes = std::fs::read(file).expect("cannot read samples");
        let count = bytes.len() / Sample::SIZE;
        for (i, b) in bytes.chunks_exact(Sample::SIZE).enumerate() {
            // The end of each file is kept aside, so no game is on both sides.
            if i < count - count / 40 { &mut train } else { &mut held_out }
                .push(samples.len() as u32);
            samples.push(Sample::from_bytes(b));
        }
    }
    println!("{} training positions, {} held out", train.len(), held_out.len());

    let mut rng = Rng(0x5EED);
    let mut p: Vec<f32> = (0..PARAMS)
        .map(|i| {
            let r = (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            match i {
                _ if i < HIDDEN_BIAS => r * 0.1,
                _ if i < OUTPUT => 0.1,
                OUTPUT_BIAS => 0.0,
                _ => r * 0.1,
            }
        })
        .collect();
    let (mut m, mut v) = (vec![0f32; PARAMS], vec![0f32; PARAMS]);
    let mut grads = vec![vec![0f32; PARAMS]; threads];
    let steps = epochs * train.len().div_ceil(BATCH);
    let (mut step, mut best) = (0, f32::MAX);
    let start = Instant::now();
    for epoch in 1..=epochs {
        shuffle(&mut train, &mut rng);
        for i in &mut train {
            *i ^= (rng.next() >> 63) as u32 * MIRROR;
        }
        let mut loss = 0.0;
        for order in train.chunks(BATCH) {
            loss += run_batch(&p, &samples, order, Some(&mut grads)) * order.len() as f32;
            step += 1;
            let progress = step as f32 / steps as f32;
            let rate = MIN_RATE
                + (MAX_RATE - MIN_RATE) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            let (c1, c2) = (1.0 - 0.9f32.powi(step as i32), 1.0 - 0.999f32.powi(step as i32));
            let (first, rest) = grads.split_first_mut().unwrap();
            for g in rest.iter().take(order.len().div_ceil(order.len().div_ceil(threads)) - 1) {
                first.iter_mut().zip(g).for_each(|(a, b)| *a += b);
            }
            for i in 0..PARAMS {
                let g = first[i] / order.len() as f32;
                m[i] = 0.9 * m[i] + 0.1 * g;
                v[i] = 0.999 * v[i] + 0.001 * g * g;
                p[i] -= rate * (m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8);
                p[i] = p[i].clamp(-MAX_WEIGHT, MAX_WEIGHT);
            }
        }
        let check = run_batch(&p, &samples, &held_out, None);
        println!(
            "epoch {epoch:3}  loss {:.6}  held out {check:.6}  {:.0}s",
            loss / train.len() as f32,
            start.elapsed().as_secs_f32()
        );
        if check < best {
            best = check;
            std::fs::write(out, quantize(&p)).expect("cannot write the network");
        }
    }
    println!("best held-out loss {best:.6}, saved to {out}");
}

/// The engine's integer format: `Network` in `nnue.rs`, little-endian.
fn quantize(p: &[f32]) -> Vec<u8> {
    let mut out: Vec<u8> = p
        .iter()
        .enumerate()
        .flat_map(|(i, w)| {
            let scale = match i {
                _ if i < OUTPUT => QA,
                OUTPUT_BIAS => QA * QB,
                _ => QB,
            };
            ((w * scale as f32).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()
        })
        .collect();
    out.resize(std::mem::size_of::<crate::nnue::Network>(), 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    #[test]
    fn gradient_matches_finite_differences() {
        let mut rng = Rng(3);
        let mut p: Vec<f32> =
            (0..PARAMS).map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 0.1).collect();
        let sample = Sample::new(&Board::from_fen(crate::board::ALIEN_FEN).unwrap(), 300, 0);
        let mut grad = vec![0f32; PARAMS];
        run_sample(&p, &sample, false, Some(&mut grad));
        let first = feature(0, 0, 5, 4) * HIDDEN + 5;
        for i in [first, HIDDEN_BIAS + 3, OUTPUT + 7, OUTPUT + HIDDEN + 9, OUTPUT_BIAS] {
            let (old, h) = (p[i], 0.01);
            p[i] = old + h;
            let up = run_sample(&p, &sample, false, None);
            p[i] = old - h;
            let down = run_sample(&p, &sample, false, None);
            p[i] = old;
            let numeric = (up - down) / (2.0 * h);
            assert!((numeric - grad[i]).abs() <= 1e-3 + 0.05 * numeric.abs(), "{i}: {numeric} {}", grad[i]);
        }
    }
}
