//! Move counts published at https://www.chessprogramming.org/Perft_Results

use alien::board::*;

fn check(fen: &str, expected: &[u64]) {
    let board = Board::from_fen(fen).unwrap();
    for (i, &n) in expected.iter().enumerate() {
        assert_eq!(board.perft(i as u32 + 1), n, "{fen} at depth {}", i + 1);
    }
}

#[test]
fn start_position() {
    check(START_FEN, &[20, 400, 8_902, 197_281, 4_865_609]);
}

#[test]
fn kiwipete() {
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    check(fen, &[48, 2_039, 97_862, 4_085_603]);
}

#[test]
fn en_passant_pins() {
    check("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", &[14, 191, 2_812, 43_238, 674_624]);
}

#[test]
fn promotions() {
    let fen = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    check(fen, &[6, 264, 9_467, 422_333]);
    let fen = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    check(fen, &[44, 1_486, 62_379, 2_103_487]);
}

#[test]
fn incremental_state_matches_a_fresh_board() {
    fn walk(b: &Board, depth: u32) {
        let fresh = Board::from_fen(&b.to_string()).unwrap();
        assert_eq!((b.hash, b.mg, b.eg, b.phase), (fresh.hash, fresh.mg, fresh.eg, fresh.phase));
        assert_eq!(b.to_string(), fresh.to_string());
        if depth > 0 {
            b.legal_moves().iter().for_each(|&m| walk(&b.make(m).unwrap(), depth - 1));
        }
    }
    for fen in [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ALIEN_FEN,
    ] {
        walk(&Board::from_fen(fen).unwrap(), 3);
    }
}
