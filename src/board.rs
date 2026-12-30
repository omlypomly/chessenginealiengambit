//! Position, move encoding, FEN and making moves (copy-make).
//! Squares run a1 = 0 to h8 = 63. White is 0, Black is 1.

use crate::attacks::{self, Rng};
use crate::nnue::Accumulator;
use std::fmt;
use std::sync::LazyLock;

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;

pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
const NONE: u8 = 6;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
/// The Alien Gambit, one move before 6.Nxf7.
pub const ALIEN_FEN: &str = "rnbqkb1r/pp2ppp1/2p2n1p/6N1/3P4/8/PPP2PPP/R1BQKBNR w KQkq - 0 6";

const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

/// 6 bits from, 6 bits to, 4 bits flag.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move(pub u16);

pub const QUIET: u16 = 0;
pub const DOUBLE_PUSH: u16 = 1;
pub const CASTLE_K: u16 = 2;
pub const CASTLE_Q: u16 = 3;
pub const CAPTURE: u16 = 4;
pub const EN_PASSANT: u16 = 5;
pub const PROMOTION: u16 = 8; // + piece - KNIGHT, + CAPTURE when capturing

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub fn new(from: usize, to: usize, flag: u16) -> Self {
        Move(from as u16 | (to as u16) << 6 | flag << 12)
    }
    #[inline]
    pub fn from(self) -> usize {
        (self.0 & 63) as usize
    }
    #[inline]
    pub fn to(self) -> usize {
        (self.0 >> 6 & 63) as usize
    }
    #[inline]
    pub fn flag(self) -> u16 {
        self.0 >> 12
    }
    #[inline]
    pub fn is_capture(self) -> bool {
        self.flag() & CAPTURE != 0
    }
    #[inline]
    pub fn promotion(self) -> Option<usize> {
        (self.flag() & PROMOTION != 0).then_some((self.flag() & 3) as usize + KNIGHT)
    }
    #[inline]
    pub fn is_quiet(self) -> bool {
        self.flag() < CAPTURE
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        if *self == Move::NULL {
            return f.write_str("0000");
        }
        write!(f, "{}{}", square_name(self.from()), square_name(self.to()))?;
        if let Some(p) = self.promotion() {
            write!(f, "{}", b"pnbrqk"[p] as char)?;
        }
        Ok(())
    }
}

pub fn square_name(sq: usize) -> String {
    format!("{}{}", (b'a' + (sq % 8) as u8) as char, sq / 8 + 1)
}

fn parse_square(s: &str) -> Option<usize> {
    match s.as_bytes() {
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some((r - b'1') as usize * 8 + (f - b'a') as usize),
        _ => None,
    }
}

struct Zobrist {
    piece: [[[u64; 64]; 6]; 2],
    castling: [u64; 16],
    ep: [u64; 8],
    side: u64,
}

static ZOBRIST: LazyLock<Zobrist> = LazyLock::new(|| {
    let mut rng = Rng(0xA11E_46A3_B175_0F77);
    Zobrist {
        piece: std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| rng.next()))
        }),
        castling: std::array::from_fn(|_| rng.next()),
        ep: std::array::from_fn(|_| rng.next()),
        side: rng.next(),
    }
});

/// Castling rights that survive a move touching each square.
const CASTLE_MASK: [u8; 64] = {
    let mut m = [15u8; 64];
    m[0] = !WQ & 15;
    m[7] = !WK & 15;
    m[4] = !(WK | WQ) & 15;
    m[56] = !BQ & 15;
    m[63] = !BK & 15;
    m[60] = !(BK | BQ) & 15;
    m
};

#[derive(Clone)]
pub struct Board {
    pub pieces: [u64; 6],
    pub colors: [u64; 2],
    mailbox: [u8; 64],
    pub stm: usize,
    castling: u8,
    /// Set only when a pawn stands ready to capture, so equal positions hash equally.
    pub ep: Option<u8>,
    pub halfmove: u32,
    fullmove: u32,
    pub hash: u64,
    /// The network's hidden layer for this position.
    pub accumulator: Accumulator,
}

impl Board {
    fn empty() -> Self {
        Board {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [NONE; 64],
            stm: WHITE,
            castling: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            accumulator: Accumulator::empty(),
        }
    }

    pub fn start() -> Self {
        Self::from_fen(START_FEN).unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 2 {
            return Err("FEN needs at least a board and a side to move".into());
        }
        let mut b = Board::empty();
        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return Err("FEN board needs 8 ranks".into());
        }
        for (i, row) in rows.iter().enumerate() {
            let mut file = 0;
            for c in row.chars() {
                if let Some(d @ 1..=8) = c.to_digit(10) {
                    file += d as usize;
                } else {
                    let piece = "pnbrqk"
                        .find(c.to_ascii_lowercase())
                        .ok_or_else(|| format!("bad FEN piece '{c}'"))?;
                    if file > 7 {
                        return Err("FEN rank is too long".into());
                    }
                    let color = if c.is_ascii_uppercase() { WHITE } else { BLACK };
                    b.put(color, piece, (7 - i) * 8 + file);
                    b.accumulator.add(color, piece, (7 - i) * 8 + file);
                    file += 1;
                }
            }
            if file != 8 {
                return Err("FEN rank does not have 8 files".into());
            }
        }
        if (0..2).any(|c| (b.pieces[KING] & b.colors[c]).count_ones() != 1) {
            return Err("each side needs exactly one king".into());
        }
        if b.pieces[PAWN] & 0xFF00_0000_0000_00FF != 0 {
            return Err("pawn on the first or last rank".into());
        }
        b.stm = match parts[1] {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("bad side to move '{s}'")),
        };
        if b.stm == BLACK {
            b.hash ^= ZOBRIST.side;
        }
        for (c, right, color, king, rook) in
            [('K', WK, 0, 4, 7), ('Q', WQ, 0, 4, 0), ('k', BK, 1, 60, 63), ('q', BQ, 1, 60, 56)]
        {
            // Ignore rights the pieces on the board contradict.
            if parts.get(2).is_some_and(|s| s.contains(c))
                && b.pieces[KING] & b.colors[color] & 1 << king != 0
                && b.pieces[ROOK] & b.colors[color] & 1 << rook != 0
            {
                b.castling |= right;
            }
        }
        b.hash ^= ZOBRIST.castling[b.castling as usize];
        if let Some(sq) = parts.get(3).and_then(|s| parse_square(s)) {
            let (rank, pushed) = if b.stm == WHITE { (5, sq.wrapping_sub(8)) } else { (2, sq + 8) };
            if sq / 8 == rank && b.pieces[PAWN] & b.colors[b.stm ^ 1] & 1 << pushed != 0 {
                b.set_ep(sq);
            }
        }
        b.halfmove = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        b.fullmove = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        if b.attacked(b.king(b.stm ^ 1), b.stm) {
            return Err("the side not to move is in check".into());
        }
        Ok(b)
    }

    #[inline]
    fn put(&mut self, color: usize, piece: usize, sq: usize) {
        self.pieces[piece] |= 1 << sq;
        self.colors[color] |= 1 << sq;
        self.mailbox[sq] = piece as u8;
        self.hash ^= ZOBRIST.piece[color][piece][sq];
    }

    #[inline]
    fn remove(&mut self, color: usize, piece: usize, sq: usize) {
        self.pieces[piece] ^= 1 << sq;
        self.colors[color] ^= 1 << sq;
        self.mailbox[sq] = NONE;
        self.hash ^= ZOBRIST.piece[color][piece][sq];
    }

    /// Records an en passant square if the side to move has a pawn beside it.
    fn set_ep(&mut self, sq: usize) {
        if attacks::pawn(self.stm ^ 1, sq) & self.pieces[PAWN] & self.colors[self.stm] != 0 {
            self.ep = Some(sq as u8);
            self.hash ^= ZOBRIST.ep[sq % 8];
        }
    }

    #[inline]
    pub fn occupied(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline]
    pub fn piece_at(&self, sq: usize) -> Option<usize> {
        let p = self.mailbox[sq];
        (p != NONE).then_some(p as usize)
    }
    #[inline]
    pub fn king(&self, color: usize) -> usize {
        (self.pieces[KING] & self.colors[color]).trailing_zeros() as usize
    }

    /// Every piece of either color attacking `sq`, given an occupancy.
    pub fn attackers(&self, sq: usize, occ: u64) -> u64 {
        let p = &self.pieces;
        attacks::pawn(BLACK, sq) & p[PAWN] & self.colors[WHITE]
            | attacks::pawn(WHITE, sq) & p[PAWN] & self.colors[BLACK]
            | attacks::knight(sq) & p[KNIGHT]
            | attacks::king(sq) & p[KING]
            | attacks::bishop(sq, occ) & (p[BISHOP] | p[QUEEN])
            | attacks::rook(sq, occ) & (p[ROOK] | p[QUEEN])
    }

    #[inline]
    pub fn attacked(&self, sq: usize, by: usize) -> bool {
        self.attackers(sq, self.occupied()) & self.colors[by] != 0
    }
    #[inline]
    pub fn in_check(&self) -> bool {
        self.attacked(self.king(self.stm), self.stm ^ 1)
    }

    /// Whether the side to move may castle that way, checks through the king's path included.
    pub fn can_castle(&self, kingside: bool) -> bool {
        let base = self.stm * 56;
        let (right, empty, path) = if kingside {
            (WK, 0x60u64, [4, 5, 6])
        } else {
            (WQ, 0x0Eu64, [4, 3, 2])
        };
        self.castling & right << (2 * self.stm) != 0
            && self.occupied() & empty << base == 0
            && path.iter().all(|sq| !self.attacked(sq + base, self.stm ^ 1))
    }

    /// Plays a pseudo-legal move. Returns `None` if it leaves the own king in check.
    pub fn make(&self, m: Move) -> Option<Board> {
        let mut b = self.clone();
        let (us, them) = (self.stm, self.stm ^ 1);
        let (from, to, flag) = (m.from(), m.to(), m.flag());
        let piece = self.mailbox[from] as usize;

        if let Some(ep) = b.ep.take() {
            b.hash ^= ZOBRIST.ep[ep as usize % 8];
        }
        b.halfmove += 1;
        if flag == EN_PASSANT {
            b.remove(them, PAWN, to ^ 8);
        } else if m.is_capture() {
            b.remove(them, self.mailbox[to] as usize, to);
        }
        if m.is_capture() || piece == PAWN {
            b.halfmove = 0;
        }
        b.remove(us, piece, from);
        b.put(us, m.promotion().unwrap_or(piece), to);
        if flag == CASTLE_K {
            b.remove(us, ROOK, to + 1);
            b.put(us, ROOK, to - 1);
        } else if flag == CASTLE_Q {
            b.remove(us, ROOK, to - 2);
            b.put(us, ROOK, to + 1);
        }
        if b.attacked(b.king(us), them) {
            return None;
        }

        // Only now that the move is known to be legal, as this is the costly part.
        let acc = &mut b.accumulator;
        acc.sub(us, piece, from);
        acc.add(us, m.promotion().unwrap_or(piece), to);
        match flag {
            EN_PASSANT => acc.sub(them, PAWN, to ^ 8),
            CASTLE_K => {
                acc.sub(us, ROOK, to + 1);
                acc.add(us, ROOK, to - 1);
            }
            CASTLE_Q => {
                acc.sub(us, ROOK, to - 2);
                acc.add(us, ROOK, to + 1);
            }
            _ if m.is_capture() => acc.sub(them, self.mailbox[to] as usize, to),
            _ => {}
        }

        b.hash ^= ZOBRIST.castling[b.castling as usize];
        b.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        b.hash ^= ZOBRIST.castling[b.castling as usize];
        b.stm = them;
        b.hash ^= ZOBRIST.side;
        if flag == DOUBLE_PUSH {
            b.set_ep(to ^ 8);
        }
        b.fullmove += us as u32;
        Some(b)
    }

    /// Passes the turn, for null-move pruning.
    pub fn make_null(&self) -> Board {
        let mut b = self.clone();
        if let Some(ep) = b.ep.take() {
            b.hash ^= ZOBRIST.ep[ep as usize % 8];
        }
        b.stm ^= 1;
        b.hash ^= ZOBRIST.side;
        b.halfmove += 1;
        b
    }

    pub fn has_non_pawns(&self) -> bool {
        self.colors[self.stm] & !(self.pieces[PAWN] | self.pieces[KING]) != 0
    }

    /// Neither side can possibly mate: bare kings, or one minor piece in total.
    pub fn insufficient_material(&self) -> bool {
        self.pieces[PAWN] | self.pieces[ROOK] | self.pieces[QUEEN] == 0
            && (self.pieces[KNIGHT] | self.pieces[BISHOP]).count_ones() <= 1
    }

    /// Finds the legal move written in UCI form, such as `e2e4` or `a7a8q`.
    pub fn parse_move(&self, text: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.to_string() == text)
    }
}

impl fmt::Display for Board {
    /// Writes the FEN.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            let mut gap = 0;
            for sq in rank * 8..rank * 8 + 8 {
                let Some(p) = self.piece_at(sq) else {
                    gap += 1;
                    continue;
                };
                if gap > 0 {
                    write!(f, "{gap}")?;
                    gap = 0;
                }
                let white = self.colors[WHITE] >> sq & 1 != 0;
                write!(f, "{}", if white { b"PNBRQK"[p] } else { b"pnbrqk"[p] } as char)?;
            }
            if gap > 0 {
                write!(f, "{gap}")?;
            }
            if rank > 0 {
                f.write_str("/")?;
            }
        }
        f.write_str(if self.stm == WHITE { " w " } else { " b " })?;
        if self.castling == 0 {
            f.write_str("-")?;
        }
        for (i, c) in "KQkq".chars().enumerate() {
            if self.castling >> i & 1 != 0 {
                write!(f, "{c}")?;
            }
        }
        let ep = self.ep.map_or("-".into(), |s| square_name(s as usize));
        write!(f, " {ep} {} {}", self.halfmove, self.fullmove)
    }
}
