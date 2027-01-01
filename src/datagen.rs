//! Self-play games that produce training positions for the network.
//!
//! Half the games start from the Alien Gambit, in positions from real games or from the
//! opening book. The rest start from random openings, so the network also learns
//! ordinary chess.

use crate::attacks::Rng;
use crate::board::*;
use crate::search::{Limits, Searcher};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ALIEN_POSITIONS: &str = include_str!("../data/alien_positions.txt");
const SOFT_NODES: u64 = 1_200;
const HARD_NODES: u64 = 12_000;

/// One training position, always seen from the side to move (which plays "up" the board).
/// Pieces follow the set bits of `occupied`, four bits each: piece, plus 8 for the enemy.
#[derive(Clone, Copy)]
pub struct Sample {
    pub occupied: u64,
    pub pieces: [u8; 16],
    pub score: i16,
    /// 0 loss, 1 draw, 2 win.
    pub result: u8,
}

impl Sample {
    pub const SIZE: usize = 27;

    pub fn new(b: &Board, score: i32, result: u8) -> Self {
        let flip = b.stm * 56;
        let (mut occupied, mut pieces, mut n) = (0u64, [0u8; 16], 0);
        for sq in 0..64 {
            if let Some(p) = b.piece_at(sq ^ flip) {
                occupied |= 1 << sq;
                let enemy = b.colors[b.stm ^ 1] >> (sq ^ flip) & 1;
                pieces[n / 2] |= (p as u8 | (enemy as u8) << 3) << (4 * (n % 2));
                n += 1;
            }
        }
        Sample { occupied, pieces, score: score as i16, result }
    }

    /// Calls `f(enemy, piece, square)` for every piece.
    pub fn for_each(&self, mut f: impl FnMut(usize, usize, usize)) {
        let mut occ = self.occupied;
        let mut n = 0;
        while occ != 0 {
            let code = self.pieces[n / 2] >> (4 * (n % 2)) & 15;
            f((code >> 3) as usize, (code & 7) as usize, occ.trailing_zeros() as usize);
            occ &= occ - 1;
            n += 1;
        }
    }

    pub fn to_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0; Self::SIZE];
        out[..8].copy_from_slice(&self.occupied.to_le_bytes());
        out[8..24].copy_from_slice(&self.pieces);
        out[24..26].copy_from_slice(&self.score.to_le_bytes());
        out[26] = self.result;
        out
    }

    pub fn from_bytes(b: &[u8]) -> Self {
        Sample {
            occupied: u64::from_le_bytes(b[..8].try_into().unwrap()),
            pieces: b[8..24].try_into().unwrap(),
            score: i16::from_le_bytes(b[24..26].try_into().unwrap()),
            result: b[26],
        }
    }
}

fn opening(alien: &[Board], rng: &mut Rng) -> Option<Board> {
    let below = |rng: &mut Rng, n: usize| (rng.next() >> 33) as usize % n;
    let (mut board, plies) = if below(rng, 2) == 0 {
        (alien[below(rng, alien.len())].clone(), 1 + below(rng, 3))
    } else {
        (Board::start(), 7 + below(rng, 3))
    };
    for _ in 0..plies {
        let moves = board.legal_moves();
        if moves.is_empty() {
            return None;
        }
        board = board.make(moves[below(rng, moves.len())])?;
    }
    (!board.legal_moves().is_empty()).then_some(board)
}

/// Plays one game and returns its quiet positions with the final result filled in.
fn play(searcher: &mut Searcher, mut board: Board) -> Vec<Sample> {
    let mut past: Vec<u64> = Vec::new();
    let mut seen: Vec<(Board, i32)> = Vec::new();
    let (mut decided, mut level) = (0, 0);
    searcher.new_game();
    // White's result: 0 loss, 1 draw, 2 win.
    let result = loop {
        if board.legal_moves().is_empty() {
            break if !board.in_check() { 1 } else { 2 * board.stm as u8 };
        }
        let repeats = past.iter().filter(|&&h| h == board.hash).count();
        if repeats >= 2 || board.halfmove >= 100 || board.insufficient_material() || past.len() > 300
        {
            break 1;
        }
        let limits =
            Limits { nodes: Some(HARD_NODES), soft_nodes: Some(SOFT_NODES), ..Limits::default() };
        let r = searcher.search(&board, &past, limits, Arc::default());
        if past.is_empty() && r.score.abs() > 700 {
            return Vec::new(); // The opening already decided the game.
        }
        decided = if r.score.abs() > 2_000 { decided + 1 } else { 0 };
        level = if past.len() > 80 && r.score.abs() <= 8 { level + 1 } else { 0 };
        if decided >= 4 || r.score.abs() > 20_000 {
            break if (r.score > 0) == (board.stm == WHITE) { 2 } else { 0 };
        }
        if level >= 12 {
            break 1;
        }
        if r.best.is_quiet() && !board.in_check() {
            seen.push((board.clone(), r.score));
        }
        past.push(board.hash);
        board = board.make(r.best).unwrap();
    };
    seen.iter()
        .map(|(b, score)| Sample::new(b, *score, if b.stm == WHITE { result } else { 2 - result }))
        .collect()
}

/// Writes `prefix.N.bin` from each thread until time runs out.
pub fn run(prefix: &str, seconds: u64, threads: u64, seed: u64) {
    crate::attacks::init();
    let end = Instant::now() + Duration::from_secs(seconds);
    let mut alien: Vec<Board> =
        ALIEN_POSITIONS.lines().map(|l| Board::from_fen(l).expect("bad position list")).collect();
    alien.extend(crate::book::gambit_positions());
    let totals: Vec<(u64, u64)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|t| {
                let alien = &alien;
                s.spawn(move || {
                    let file = File::create(format!("{prefix}.{t}.bin")).expect("cannot write");
                    let mut out = BufWriter::new(file);
                    let mut rng = Rng((seed * 1000 + t + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut searcher = Searcher::new(2);
                    searcher.verbose = false;
                    let (mut games, mut positions) = (0, 0);
                    while Instant::now() < end {
                        let Some(board) = opening(alien, &mut rng) else { continue };
                        let samples = play(&mut searcher, board);
                        games += !samples.is_empty() as u64;
                        positions += samples.len() as u64;
                        for sample in samples {
                            out.write_all(&sample.to_bytes()).expect("cannot write");
                        }
                    }
                    out.flush().expect("cannot write");
                    (games, positions)
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let (games, positions) = totals.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!("{games} games, {positions} positions");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_survive_a_round_trip_and_ignore_color() {
        let white = Board::from_fen("4k3/3q4/8/8/8/2N5/8/4K2R w - - 0 1").unwrap();
        let black = Board::from_fen("4k2r/8/2n5/8/8/8/3Q4/4K3 b - - 0 1").unwrap();
        let a = Sample::new(&white, -35, 2).to_bytes();
        assert_eq!(a, Sample::new(&black, -35, 2).to_bytes());
        let mut pieces = Vec::new();
        Sample::from_bytes(&a).for_each(|e, p, s| pieces.push((e, p, s)));
        assert_eq!(pieces, [(0, KING, 4), (0, ROOK, 7), (0, KNIGHT, 18), (1, QUEEN, 51), (1, KING, 60)]);
    }
}
