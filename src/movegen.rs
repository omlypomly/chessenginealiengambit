//! Pseudo-legal move generation. `Board::make` rejects moves that expose the king.

use crate::attacks;
use crate::board::*;

#[inline]
fn bits(mut bb: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (bb != 0).then(|| {
            let sq = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            sq
        })
    })
}

impl Board {
    /// Appends pseudo-legal moves. With `noisy`, only captures and queen promotions.
    pub fn generate(&self, noisy: bool, out: &mut Vec<Move>) {
        let us = self.stm;
        let (own, enemy, occ) = (self.colors[us], self.colors[us ^ 1], self.occupied());
        let mut add_promotions = |from, to, capture: u16| {
            for p in (KNIGHT..=QUEEN).rev() {
                if p == QUEEN || !noisy {
                    out.push(Move::new(from, to, PROMOTION | capture | (p - KNIGHT) as u16));
                }
            }
        };

        let up = |sq: usize| if us == WHITE { sq + 8 } else { sq - 8 };
        let (start, last) = if us == WHITE { (1, 6) } else { (6, 1) };
        let pawns = self.pieces[PAWN] & own;
        for from in bits(pawns) {
            if from / 8 != last {
                continue;
            }
            for to in bits(attacks::pawn(us, from) & enemy) {
                add_promotions(from, to, CAPTURE);
            }
            if occ >> up(from) & 1 == 0 {
                add_promotions(from, up(from), 0);
            }
        }
        for from in bits(pawns) {
            if from / 8 == last {
                continue;
            }
            for to in bits(attacks::pawn(us, from) & enemy) {
                out.push(Move::new(from, to, CAPTURE));
            }
            if let Some(ep) = self.ep {
                if attacks::pawn(us, from) >> ep & 1 != 0 {
                    out.push(Move::new(from, ep as usize, EN_PASSANT));
                }
            }
            let one = up(from);
            if !noisy && occ >> one & 1 == 0 {
                out.push(Move::new(from, one, QUIET));
                if from / 8 == start && occ >> up(one) & 1 == 0 {
                    out.push(Move::new(from, up(one), DOUBLE_PUSH));
                }
            }
        }

        for piece in KNIGHT..=KING {
            for from in bits(self.pieces[piece] & own) {
                let targets = match piece {
                    KNIGHT => attacks::knight(from),
                    BISHOP => attacks::bishop(from, occ),
                    ROOK => attacks::rook(from, occ),
                    QUEEN => attacks::bishop(from, occ) | attacks::rook(from, occ),
                    _ => attacks::king(from),
                };
                for to in bits(targets & enemy) {
                    out.push(Move::new(from, to, CAPTURE));
                }
                if !noisy {
                    for to in bits(targets & !occ) {
                        out.push(Move::new(from, to, QUIET));
                    }
                }
            }
        }

        if !noisy {
            let king = self.king(us);
            if self.can_castle(true) {
                out.push(Move::new(king, king + 2, CASTLE_K));
            }
            if self.can_castle(false) {
                out.push(Move::new(king, king - 2, CASTLE_Q));
            }
        }
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut moves = Vec::with_capacity(64);
        self.generate(false, &mut moves);
        moves.retain(|&m| self.make(m).is_some());
        moves
    }

    /// Counts leaf positions at `depth`, the standard check of move generation.
    pub fn perft(&self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::with_capacity(64);
        self.generate(false, &mut moves);
        moves.iter().filter_map(|&m| self.make(m)).map(|b| b.perft(depth - 1)).sum()
    }

    /// Whether the exchange started by `m` nets at least `threshold` centipawns.
    pub fn see_ge(&self, m: Move, threshold: i32) -> bool {
        const VALUE: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
        let (from, to) = (m.from(), m.to());
        let mut occ = (self.occupied() ^ 1 << from) | 1 << to;
        let mut standing = self.piece_at(from).unwrap();
        // `balance` is seen from the side that just captured, relative to the threshold.
        let mut balance = -threshold;
        if m.flag() == EN_PASSANT {
            occ ^= 1 << (to ^ 8);
            balance += VALUE[PAWN];
        } else if let Some(victim) = self.piece_at(to) {
            balance += VALUE[victim];
        }
        if let Some(p) = m.promotion() {
            balance += VALUE[p] - VALUE[PAWN];
            standing = p;
        }
        if balance < 0 {
            return false;
        }
        // Good enough even if the piece is lost for nothing.
        balance -= VALUE[standing];
        if balance >= 0 {
            return true;
        }
        // Take turns capturing with the least valuable piece. Whoever is to move at the
        // end could not capture profitably, and loses the exchange.
        let mut side = self.stm ^ 1;
        loop {
            let own = self.attackers(to, occ) & occ & self.colors[side];
            let Some(piece) = (PAWN..=KING).find(|&p| own & self.pieces[p] != 0) else {
                break;
            };
            occ ^= 1 << (own & self.pieces[piece]).trailing_zeros();
            side ^= 1;
            balance = -balance - 1 - VALUE[piece];
            if balance >= 0 {
                // A king may not capture into an attack.
                if piece == KING && self.attackers(to, occ) & occ & self.colors[side] != 0 {
                    side ^= 1;
                }
                break;
            }
        }
        side != self.stm
    }
}
