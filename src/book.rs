//! Opening book that steers White into the Alien Gambit and through its main lines.
//! `tools/make_book.py` writes the lines. Black has no book.

use crate::board::*;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

const TEXT: &str = include_str!("../data/book.txt");

static BOOK: LazyLock<HashMap<u64, Move>> =
    LazyLock::new(|| parse(TEXT).expect("bad opening book"));

/// Maps every position with White to move onto the move the lines play there.
fn parse(text: &str) -> Result<HashMap<u64, Move>, String> {
    let mut book = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut board = Board::start();
        for word in line.split_whitespace() {
            let m = board.parse_move(word).ok_or_else(|| format!("illegal {word} in: {line}"))?;
            if board.stm == WHITE && *book.entry(board.hash).or_insert(m) != m {
                return Err(format!("two moves in one position, {word} in: {line}"));
            }
            board = board.make(m).unwrap();
        }
    }
    Ok(book)
}

/// Every position in the book's lines from 6.Nxf7 on, without repeats.
pub fn gambit_positions() -> Vec<Board> {
    const PLIES_BEFORE: usize = 11;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for line in TEXT.lines().filter(|l| !l.starts_with('#')) {
        let mut board = Board::start();
        for (ply, word) in line.split_whitespace().enumerate() {
            board = board.make(board.parse_move(word).expect("bad opening book")).unwrap();
            if ply + 1 >= PLIES_BEFORE && seen.insert(board.hash) {
                out.push(board.clone());
            }
        }
    }
    out
}

pub fn lookup(board: &Board) -> Option<Move> {
    BOOK.get(&board.hash).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steers_into_the_alien_gambit() {
        let mut board = Board::start();
        let line = "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 g8f6 e4g5 h7h6 g5f7 e8f7 g1f3";
        for word in line.split_whitespace() {
            let m = board.parse_move(word).unwrap();
            if board.stm == WHITE {
                assert_eq!(lookup(&board), Some(m), "{board}");
            }
            board = board.make(m).unwrap();
        }
        // Out of book once Black declines the Caro-Kann.
        let other = Board::start();
        let other = other.make(other.parse_move("e2e4").unwrap()).unwrap();
        let other = other.make(other.parse_move("e7e5").unwrap()).unwrap();
        assert_eq!(lookup(&other), None);
    }
}
