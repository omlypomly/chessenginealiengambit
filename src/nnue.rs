//! The evaluation network: 768 inputs, one hidden layer seen from both sides, one output.
//!
//! Every (color, piece, square) is an input. The hidden layer, called the accumulator,
//! is kept up to date as pieces move instead of being recomputed.

use crate::board::{BLACK, WHITE};

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = 128;
/// Quantization of the accumulator and of the output weights.
pub const QA: i32 = 255;
pub const QB: i32 = 64;
/// Centipawns per unit of output.
pub const SCALE: i32 = 400;

#[repr(C, align(64))]
pub struct Network {
    input: [[i16; HIDDEN]; INPUTS],
    hidden_bias: [i16; HIDDEN],
    output: [[i16; HIDDEN]; 2],
    output_bias: i16,
}

#[cfg(target_endian = "big")]
compile_error!("the network file is little-endian");

// SAFETY: the file has exactly the size of `Network`, checked by `transmute`, and any
// bytes are valid `i16`s. `alien train` writes it in this layout.
static NET: Network = unsafe { std::mem::transmute(*include_bytes!("../data/alien.nnue")) };

/// Input index of a piece, from the view of one side. Each side sees itself as White.
#[inline]
pub fn feature(view: usize, color: usize, piece: usize, sq: usize) -> usize {
    (view ^ color) * 384 + piece * 64 + (sq ^ (56 * view))
}

#[derive(Clone, Copy, PartialEq, Debug)]
#[repr(align(64))]
pub struct Accumulator([[i16; HIDDEN]; 2]);

impl Accumulator {
    pub fn empty() -> Self {
        Accumulator([NET.hidden_bias; 2])
    }

    #[inline]
    pub fn add(&mut self, color: usize, piece: usize, sq: usize) {
        for view in [WHITE, BLACK] {
            let weights = &NET.input[feature(view, color, piece, sq)];
            self.0[view].iter_mut().zip(weights).for_each(|(a, w)| *a += w);
        }
    }

    #[inline]
    pub fn sub(&mut self, color: usize, piece: usize, sq: usize) {
        for view in [WHITE, BLACK] {
            let weights = &NET.input[feature(view, color, piece, sq)];
            self.0[view].iter_mut().zip(weights).for_each(|(a, w)| *a -= w);
        }
    }

    /// Centipawns from the point of view of `stm`.
    pub fn evaluate(&self, stm: usize) -> i32 {
        let sum = activate(&self.0[stm], &NET.output[0]) + activate(&self.0[stm ^ 1], &NET.output[1]);
        (sum / QA + NET.output_bias as i32) * SCALE / (QA * QB)
    }
}

/// Sum of clamp(a, 0, QA)² · w. Training keeps |w| ≤ 127, so clamp(a) · w fits an `i16`.
#[inline]
fn activate(acc: &[i16; HIDDEN], weights: &[i16; HIDDEN]) -> i32 {
    acc.iter()
        .zip(weights)
        .map(|(&a, &w)| {
            let a = a.clamp(0, QA as i16);
            a.wrapping_mul(w) as i32 * a as i32
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_weights_fit_the_integer_code() {
        assert!(NET.output.iter().flatten().all(|w| w.abs() <= 127));
    }
}
