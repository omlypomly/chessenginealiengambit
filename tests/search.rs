use alien::board::*;
use alien::search::{Limits, Searcher};
use std::sync::Arc;

fn best(fen: &str, depth: i32) -> (String, i32) {
    let mut s = Searcher::new(8);
    s.verbose = false;
    let limits = Limits { depth: Some(depth), ..Limits::default() };
    let r = s.search(&Board::from_fen(fen).unwrap(), &[], limits, Arc::default());
    (r.best.to_string(), r.score)
}

#[test]
fn finds_mates() {
    // Back rank mate in one, then a two-rook ladder mate in two.
    assert_eq!(best("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", 3), ("a1a8".into(), 29_999));
    assert_eq!(best("7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", 6).1, 29_997);
}

#[test]
fn knows_the_alien_gambit_mate() {
    // 6.Nxf7 Kxf7 7.Nf3 Bd7 8.Ne5+ Ke8 9.Bd3 Na6 10.Bg6#
    let fen = "r2qkb1r/pp1bp1p1/n1p2n1p/4N3/3P4/3B4/PPP2PPP/R1BQK2R w KQkq - 4 10";
    assert_eq!(best(fen, 4), ("d3g6".into(), 29_999));
}

#[test]
fn handles_games_that_are_over() {
    let mate = "R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1";
    let stalemate = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";
    assert_eq!(best(mate, 3).0, "0000");
    assert_eq!(best(stalemate, 3).0, "0000");
}

#[test]
fn takes_a_repetition_when_losing() {
    // White is far behind, but Qe8+ Kh7 Qh5+ Kg8 repeats forever.
    let fen = "6k1/6p1/8/7Q/8/8/qr4PP/7K w - - 0 1";
    let (m, score) = best(fen, 10);
    assert_eq!((m.as_str(), score), ("h5e8", 0));
}

#[test]
fn exchange_evaluation() {
    let see = |fen: &str, m: &str, t| {
        let b = Board::from_fen(fen).unwrap();
        b.see_ge(b.parse_move(m).unwrap(), t)
    };
    // Undefended pawn: wins exactly 100.
    let free = "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1";
    assert!(see(free, "e1e5", 100) && !see(free, "e1e5", 101));
    // Knight takes a defended pawn: loses 320 - 100.
    let bad = "1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1";
    assert!(!see(bad, "d3e5", 0) && see(bad, "d3e5", -220));
}
