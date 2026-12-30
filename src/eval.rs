//! Evaluation of a position by the neural network.

use crate::board::*;

/// Keeps evaluations clear of mate scores.
const LIMIT: i32 = 20_000;

/// Centipawns from the side to move's point of view.
pub fn evaluate(b: &Board) -> i32 {
    b.accumulator.evaluate(b.stm).clamp(-LIMIT, LIMIT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirrored_positions_score_the_same() {
        // The same position with colors swapped and the board flipped.
        let a = Board::from_fen(ALIEN_FEN).unwrap();
        let b = Board::from_fen("r1bqkbnr/ppp2ppp/8/3p4/6n1/2P2N1P/PP2PPP1/RNBQKB1R b KQkq - 0 6");
        assert_eq!(evaluate(&a), evaluate(&b.unwrap()));
    }

    #[test]
    fn knows_what_pieces_are_worth() {
        let eval = |fen| evaluate(&Board::from_fen(fen).unwrap());
        assert!(eval(START_FEN).abs() < 100);
        assert!(eval("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1") > 500);
        assert!(eval("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1") < -200);
    }
}
