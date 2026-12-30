//! Attack tables. Sliding pieces use magic bitboards, found once at startup.

use std::sync::LazyLock;

pub type Bitboard = u64;

struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

struct Tables {
    pawn: [[u64; 64]; 2],
    knight: [u64; 64],
    king: [u64; 64],
    bishop: Vec<Magic>,
    rook: Vec<Magic>,
    sliders: Vec<u64>,
}

const DIAGONALS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const STRAIGHTS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

/// Small xorshift generator: deterministic, so startup and hashing never vary.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn step(sq: usize, df: i32, dr: i32) -> Option<usize> {
    let (f, r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
    ((0..8).contains(&f) && (0..8).contains(&r)).then_some((r * 8 + f) as usize)
}

fn leaper(sq: usize, deltas: &[(i32, i32)]) -> u64 {
    deltas
        .iter()
        .filter_map(|&(f, r)| step(sq, f, r))
        .fold(0, |bb, s| bb | 1 << s)
}

fn ray_attacks(sq: usize, occ: u64, dirs: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &(f, r) in dirs {
        let mut cur = sq;
        while let Some(next) = step(cur, f, r) {
            out |= 1 << next;
            if occ >> next & 1 != 0 {
                break;
            }
            cur = next;
        }
    }
    out
}

/// Squares whose occupancy matters: every ray square except the last one.
fn relevant_mask(sq: usize, dirs: &[(i32, i32)]) -> u64 {
    let mut out = 0;
    for &(f, r) in dirs {
        let mut cur = sq;
        while let Some(next) = step(cur, f, r) {
            if step(next, f, r).is_some() {
                out |= 1 << next;
            }
            cur = next;
        }
    }
    out
}

fn find_magics(dirs: &[(i32, i32)], sliders: &mut Vec<u64>, rng: &mut Rng) -> Vec<Magic> {
    let mut out = Vec::with_capacity(64);
    for sq in 0..64 {
        let mask = relevant_mask(sq, dirs);
        let bits = mask.count_ones();
        let shift = 64 - bits;
        let mut cases = Vec::with_capacity(1 << bits);
        let mut occ = 0u64;
        loop {
            cases.push((occ, ray_attacks(sq, occ, dirs)));
            occ = occ.wrapping_sub(mask) & mask;
            if occ == 0 {
                break;
            }
        }
        // `epoch` avoids clearing the table between attempts.
        let mut table = vec![0u64; 1 << bits];
        let mut epoch = vec![0u32; 1 << bits];
        let mut attempt = 0;
        let magic = loop {
            let magic = rng.next() & rng.next() & rng.next();
            if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
                continue;
            }
            attempt += 1;
            let fits = cases.iter().all(|&(occ, attacks)| {
                let i = (occ.wrapping_mul(magic) >> shift) as usize;
                if epoch[i] != attempt {
                    epoch[i] = attempt;
                    table[i] = attacks;
                }
                table[i] == attacks
            });
            if fits {
                break magic;
            }
        };
        out.push(Magic { mask, magic, shift, offset: sliders.len() });
        sliders.extend(table);
    }
    out
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    const KNIGHT: [(i32, i32); 8] =
        [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
    let king: Vec<_> = DIAGONALS.iter().chain(&STRAIGHTS).copied().collect();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut sliders = Vec::new();
    let bishop = find_magics(&DIAGONALS, &mut sliders, &mut rng);
    let rook = find_magics(&STRAIGHTS, &mut sliders, &mut rng);
    Tables {
        pawn: [
            std::array::from_fn(|s| leaper(s, &[(1, 1), (-1, 1)])),
            std::array::from_fn(|s| leaper(s, &[(1, -1), (-1, -1)])),
        ],
        knight: std::array::from_fn(|s| leaper(s, &KNIGHT)),
        king: std::array::from_fn(|s| leaper(s, &king)),
        bishop,
        rook,
        sliders,
    }
});

/// Builds the tables now, so the cost is not paid on the first move.
pub fn init() {
    LazyLock::force(&TABLES);
}

#[inline]
fn slide(m: &Magic, occ: u64) -> u64 {
    TABLES.sliders[m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize]
}

/// Squares attacked by a pawn of `color` standing on `sq`.
#[inline]
pub fn pawn(color: usize, sq: usize) -> Bitboard {
    TABLES.pawn[color][sq]
}
#[inline]
pub fn knight(sq: usize) -> Bitboard {
    TABLES.knight[sq]
}
#[inline]
pub fn king(sq: usize) -> Bitboard {
    TABLES.king[sq]
}
#[inline]
pub fn bishop(sq: usize, occ: u64) -> Bitboard {
    slide(&TABLES.bishop[sq], occ)
}
#[inline]
pub fn rook(sq: usize, occ: u64) -> Bitboard {
    slide(&TABLES.rook[sq], occ)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magics_match_ray_walks() {
        let mut rng = Rng(7);
        for _ in 0..2000 {
            let occ = rng.next() & rng.next();
            for sq in 0..64 {
                assert_eq!(bishop(sq, occ), ray_attacks(sq, occ, &DIAGONALS));
                assert_eq!(rook(sq, occ), ray_attacks(sq, occ, &STRAIGHTS));
            }
        }
    }
}
