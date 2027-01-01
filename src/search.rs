//! Iterative deepening alpha-beta search.

use crate::board::*;
use crate::eval::evaluate;
use crate::tt::{Bound, Table};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
const INF: i32 = 31_000;
const MATE: i32 = 30_000;
/// Scores beyond this are forced mates.
const MATE_BOUND: i32 = MATE - 1_000;
const HISTORY_MAX: i32 = 16_384;

/// What stops a search. The default never stops by itself.
#[derive(Clone, Default)]
pub struct Limits {
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    /// Do not start another iteration after this many nodes.
    pub soft_nodes: Option<u64>,
    /// Do not start another iteration after this long.
    pub soft: Option<Duration>,
    /// Abandon the current iteration after this long.
    pub hard: Option<Duration>,
}

pub struct SearchResult {
    pub best: Move,
    pub score: i32,
    pub nodes: u64,
}

static REDUCTIONS: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    std::array::from_fn(|d| {
        std::array::from_fn(|m| {
            if d == 0 || m == 0 {
                0
            } else {
                (0.8 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32
            }
        })
    })
});

pub struct Searcher {
    tt: Arc<Table>,
    /// Print UCI `info` lines while searching.
    pub verbose: bool,
    stop: Arc<AtomicBool>,
    limits: Limits,
    started: Instant,
    nodes: u64,
    /// Nodes of all threads, added in batches.
    total: Arc<AtomicU64>,
    stopped: bool,
    completed: i32,
    seldepth: usize,
    /// Hashes of the game so far and of the current line, for repetitions.
    path: Vec<u64>,
    killers: [[Move; 2]; MAX_PLY + 1],
    history: Box<[[[i32; 64]; 64]; 2]>,
    pv: Box<[[Move; MAX_PLY + 1]; MAX_PLY + 1]>,
    pv_len: [usize; MAX_PLY + 1],
}

/// Several searchers on the same position. They share what they learn through the
/// transposition table, and the first one's answer counts.
pub struct Team(Vec<Searcher>);

impl Team {
    pub fn new(hash_mb: usize, threads: usize) -> Self {
        let first = Searcher::new(hash_mb);
        let mut all = vec![first];
        for _ in 1..threads {
            let mut helper = Searcher::sharing(all[0].tt.clone());
            helper.total = all[0].total.clone();
            helper.verbose = false;
            all.push(helper);
        }
        Team(all)
    }

    pub fn new_game(&mut self) {
        self.0[0].tt.clear();
        self.0.iter_mut().for_each(Searcher::forget);
    }

    pub fn search(
        &mut self,
        board: &Board,
        past: &[u64],
        limits: Limits,
        stop: Arc<AtomicBool>,
    ) -> SearchResult {
        let (first, helpers) = self.0.split_first_mut().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        std::thread::scope(|s| {
            for helper in helpers {
                let done = done.clone();
                s.spawn(move || helper.iterate(board, past, Limits::default(), done));
            }
            let result = first.search(board, past, limits, stop);
            done.store(true, Ordering::Relaxed);
            result
        })
    }
}

impl Searcher {
    pub fn new(hash_mb: usize) -> Self {
        Self::sharing(Arc::new(Table::new(hash_mb)))
    }

    fn sharing(tt: Arc<Table>) -> Self {
        Searcher {
            tt,
            verbose: true,
            stop: Arc::default(),
            limits: Limits::default(),
            started: Instant::now(),
            nodes: 0,
            total: Arc::default(),
            stopped: false,
            completed: 0,
            seldepth: 0,
            path: Vec::new(),
            killers: [[Move::NULL; 2]; MAX_PLY + 1],
            history: Box::new([[[0; 64]; 64]; 2]),
            pv: Box::new([[Move::NULL; MAX_PLY + 1]; MAX_PLY + 1]),
            pv_len: [0; MAX_PLY + 1],
        }
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        self.forget();
    }

    fn forget(&mut self) {
        *self.history = [[[0; 64]; 64]; 2];
    }

    /// Finds the best move. `past` holds the hashes of earlier positions in the game.
    pub fn search(
        &mut self,
        board: &Board,
        past: &[u64],
        limits: Limits,
        stop: Arc<AtomicBool>,
    ) -> SearchResult {
        self.total.store(0, Ordering::Relaxed);
        self.tt.new_search();
        self.iterate(board, past, limits, stop)
    }

    fn iterate(
        &mut self,
        board: &Board,
        past: &[u64],
        limits: Limits,
        stop: Arc<AtomicBool>,
    ) -> SearchResult {
        self.started = Instant::now();
        self.stop = stop;
        self.nodes = 0;
        self.stopped = false;
        self.completed = 0;
        self.killers = [[Move::NULL; 2]; MAX_PLY + 1];
        self.path = past.to_vec();
        self.path.push(board.hash);
        let max_depth = limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1);
        self.limits = limits;

        let Some(&fallback) = board.legal_moves().first() else {
            return SearchResult { best: Move::NULL, score: 0, nodes: 0 };
        };
        let mut result = SearchResult { best: fallback, score: 0, nodes: 0 };
        for depth in 1..=max_depth {
            self.seldepth = 0;
            let score = self.aspiration(board, depth, result.score);
            if self.stopped {
                break;
            }
            self.completed = depth;
            result.score = score;
            result.best = self.pv[0][0];
            if self.verbose {
                self.report(depth, score);
            }
            if self.limits.soft.is_some_and(|t| self.started.elapsed() >= t)
                || self.limits.soft_nodes.is_some_and(|n| self.nodes >= n)
            {
                break;
            }
        }
        result.nodes = self.nodes;
        result
    }

    /// Searches a narrow window around the last score, widening it on failure.
    fn aspiration(&mut self, board: &Board, depth: i32, last: i32) -> i32 {
        let mut delta = 25;
        let (mut alpha, mut beta) =
            if depth >= 5 { ((last - delta).max(-INF), (last + delta).min(INF)) } else { (-INF, INF) };
        loop {
            let score = self.negamax(board, alpha, beta, depth, 0, false);
            if self.stopped {
                return score;
            }
            delta *= 3;
            if delta > 1000 {
                delta = 2 * INF;
            }
            if score <= alpha {
                alpha = (alpha - delta).max(-INF);
            } else if score >= beta {
                beta = (beta + delta).min(INF);
            } else {
                return score;
            }
        }
    }

    fn report(&self, depth: i32, score: i32) {
        let elapsed = self.started.elapsed();
        let nodes = self.total.load(Ordering::Relaxed) + self.nodes % 1024;
        let score = if score.abs() > MATE_BOUND {
            let moves = (MATE - score.abs() + 1) / 2;
            format!("mate {}", if score > 0 { moves } else { -moves })
        } else {
            format!("cp {score}")
        };
        let pv: Vec<String> =
            self.pv[0][..self.pv_len[0]].iter().map(|m| m.to_string()).collect();
        crate::uci::say(&format!(
            "info depth {depth} seldepth {} score {score} nodes {} nps {} hashfull {} time {} pv {}",
            self.seldepth,
            nodes,
            (nodes as f64 / elapsed.as_secs_f64().max(1e-6)) as u64,
            self.tt.permille(),
            elapsed.as_millis(),
            pv.join(" ")
        ));
    }

    /// Counts a node and checks the limits. Depth 1 always completes, so a move exists.
    fn should_stop(&mut self) -> bool {
        self.nodes += 1;
        if self.completed == 0 {
            return false;
        }
        if self.limits.nodes.is_some_and(|n| self.nodes >= n) {
            self.stopped = true;
        }
        if self.nodes % 1024 != 0 {
            return self.stopped;
        }
        self.total.fetch_add(1024, Ordering::Relaxed);
        if self.stop.load(Ordering::Relaxed)
            || self.limits.hard.is_some_and(|t| self.started.elapsed() >= t)
        {
            self.stopped = true;
        }
        self.stopped
    }

    /// Fifty-move rule, bare material, or a position already seen in this line or game.
    fn is_draw(&self, b: &Board) -> bool {
        if b.insufficient_material() {
            return true;
        }
        if b.halfmove >= 100 {
            // Checkmate on the last move takes precedence.
            return !b.in_check() || !b.legal_moves().is_empty();
        }
        // The last entry is this position. Only same-side positions since the last
        // irreversible move can match.
        self.path
            .iter()
            .rev()
            .take(b.halfmove as usize + 1)
            .skip(4)
            .step_by(2)
            .any(|&h| h == b.hash)
    }

    fn negamax(
        &mut self,
        b: &Board,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        after_null: bool,
    ) -> i32 {
        self.pv_len[ply] = 0;
        let root = ply == 0;
        let in_check = b.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.quiescence(b, alpha, beta, ply);
        }
        if self.should_stop() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if !root {
            if self.is_draw(b) {
                return 0;
            }
            if ply >= MAX_PLY - 1 {
                return evaluate(b);
            }
            // A shorter mate elsewhere makes this line irrelevant.
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        let pv_node = beta - alpha > 1;

        let entry = self.tt.probe(b.hash);
        let mut tt_move = Move::NULL;
        if let Some(e) = entry {
            tt_move = e.mv;
            let score = from_tt(e.score as i32, ply);
            if !pv_node
                && e.depth as i32 >= depth
                && match e.bound {
                    Bound::Exact => true,
                    Bound::Lower => score >= beta,
                    Bound::Upper => score <= alpha,
                    Bound::None => false,
                }
            {
                return score;
            }
        }

        let eval = evaluate(b);
        if !pv_node && !in_check && beta.abs() < MATE_BOUND {
            // Reverse futility: far enough ahead that a shallow search will not matter.
            if depth <= 7 && eval - 80 * depth >= beta {
                return eval;
            }
            // Null move: if passing still beats beta, a real move will too.
            if depth >= 3 && !after_null && eval >= beta && b.has_non_pawns() {
                let r = 3 + depth / 4 + ((eval - beta) / 200).min(3);
                let next = b.make_null();
                self.path.push(next.hash);
                let score = -self.negamax(&next, -beta, -beta + 1, depth - r, ply + 1, true);
                self.path.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score > MATE_BOUND { beta } else { score };
                }
            }
        }
        // Without a remembered move, ordering is poor: search less and fill the table.
        if tt_move == Move::NULL && depth >= 5 {
            depth -= 1;
        }

        let mut moves = Vec::with_capacity(64);
        b.generate(false, &mut moves);
        let mut scored = self.order(b, moves, tt_move, ply);
        let original_alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NULL;
        let mut played = 0;
        let mut quiets: Vec<Move> = Vec::new();

        for i in 0..scored.len() {
            let (m, order) = pick(&mut scored, i);
            let quiet = m.is_quiet();
            if !root && !in_check && best_score > -MATE_BOUND {
                if quiet && !pv_node && depth <= 7 {
                    // Late quiet moves, or any when far behind, rarely help near the leaves.
                    if played > 3 + depth * depth || eval + 100 + 90 * depth <= alpha {
                        continue;
                    }
                }
                if !quiet && order < 0 && depth <= 5 && !b.see_ge(m, -90 * depth) {
                    continue;
                }
            }
            let Some(next) = b.make(m) else { continue };
            played += 1;
            self.path.push(next.hash);
            let mut score;
            if played == 1 {
                score = -self.negamax(&next, -beta, -alpha, depth - 1, ply + 1, false);
            } else {
                let mut r = 0;
                if depth >= 3 && played > 3 && quiet {
                    r = REDUCTIONS[depth.min(63) as usize][played.min(63) as usize];
                    r -= pv_node as i32 + in_check as i32;
                    r -= self.history[b.stm][m.from()][m.to()] / 8192;
                    r = r.clamp(0, depth - 2);
                }
                score = -self.negamax(&next, -alpha - 1, -alpha, depth - 1 - r, ply + 1, false);
                if score > alpha && r > 0 {
                    score = -self.negamax(&next, -alpha - 1, -alpha, depth - 1, ply + 1, false);
                }
                if score > alpha && score < beta {
                    score = -self.negamax(&next, -beta, -alpha, depth - 1, ply + 1, false);
                }
            }
            self.path.pop();
            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    self.update_pv(m, ply);
                    if score >= beta {
                        if quiet {
                            self.reward(b.stm, m, &quiets, depth, ply);
                        }
                        break;
                    }
                }
            }
            if quiet {
                quiets.push(m);
            }
        }

        if played == 0 {
            // Nothing is pruned before a legal move is found, so this is mate or stalemate.
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let bound = if best_score >= beta {
            Bound::Lower
        } else if alpha > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(b.hash, best_move, to_tt(best_score, ply), depth, bound);
        best_score
    }

    /// Resolves captures (and checks against us) so the evaluation sees a calm position.
    fn quiescence(&mut self, b: &Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.pv_len[ply] = 0;
        if self.should_stop() {
            return 0;
        }
        self.seldepth = self.seldepth.max(ply);
        if self.is_draw(b) {
            return 0;
        }
        if ply >= MAX_PLY - 1 {
            return evaluate(b);
        }
        let mut tt_move = Move::NULL;
        if let Some(e) = self.tt.probe(b.hash) {
            tt_move = e.mv;
            let score = from_tt(e.score as i32, ply);
            if match e.bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
                Bound::None => false,
            } {
                return score;
            }
        }
        let in_check = b.in_check();
        let mut best_score = -MATE + ply as i32;
        if !in_check {
            best_score = evaluate(b);
            if best_score >= beta {
                return best_score;
            }
            alpha = alpha.max(best_score);
        }
        let stand_pat = best_score;
        let original_alpha = alpha;
        let mut best_move = Move::NULL;
        let mut moves = Vec::with_capacity(32);
        b.generate(!in_check, &mut moves);
        let mut scored = self.order(b, moves, tt_move, ply);
        for i in 0..scored.len() {
            let (m, _) = pick(&mut scored, i);
            if !in_check {
                // Skip captures that lose material or cannot reach alpha.
                let futile = m.promotion().is_none()
                    && stand_pat + 200 <= alpha
                    && !b.see_ge(m, alpha - stand_pat - 200);
                if futile || !b.see_ge(m, 0) {
                    continue;
                }
            }
            let Some(next) = b.make(m) else { continue };
            self.path.push(next.hash);
            let score = -self.quiescence(&next, -beta, -alpha, ply + 1);
            self.path.pop();
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                if score > alpha {
                    alpha = score;
                    best_move = m;
                    self.update_pv(m, ply);
                    if score >= beta {
                        break;
                    }
                }
            }
        }
        let bound = if best_score >= beta {
            Bound::Lower
        } else if alpha > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(b.hash, best_move, to_tt(best_score, ply), 0, bound);
        best_score
    }

    /// Scores moves: remembered move, winning captures, killers, quiets, losing captures.
    fn order(&self, b: &Board, moves: Vec<Move>, tt_move: Move, ply: usize) -> Vec<(Move, i32)> {
        moves
            .into_iter()
            .map(|m| {
                let score = if m == tt_move {
                    1_000_000
                } else if !m.is_quiet() {
                    let victim = b.piece_at(m.to()).unwrap_or(PAWN) as i32;
                    let attacker = b.piece_at(m.from()).unwrap() as i32;
                    let promoted = m.promotion().map_or(0, |p| p as i32 * 10);
                    let base = if b.see_ge(m, 0) { 100_000 } else { -100_000 };
                    base + victim * 10 - attacker + promoted
                } else if m == self.killers[ply][0] {
                    90_000
                } else if m == self.killers[ply][1] {
                    80_000
                } else {
                    self.history[b.stm][m.from()][m.to()]
                };
                (m, score)
            })
            .collect()
    }

    /// Remembers a quiet move that refuted the opponent, and marks down those tried first.
    fn reward(&mut self, side: usize, m: Move, failed: &[Move], depth: i32, ply: usize) {
        if self.killers[ply][0] != m {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = m;
        }
        let bonus = (16 * depth * depth).min(1600);
        let mut adjust = |m: Move, bonus: i32| {
            let h = &mut self.history[side][m.from()][m.to()];
            *h += bonus - *h * bonus.abs() / HISTORY_MAX;
        };
        adjust(m, bonus);
        for &q in failed {
            adjust(q, -bonus);
        }
    }

    fn update_pv(&mut self, m: Move, ply: usize) {
        let n = self.pv_len[ply + 1];
        let (upper, lower) = self.pv.split_at_mut(ply + 1);
        upper[ply][0] = m;
        upper[ply][1..=n].copy_from_slice(&lower[0][..n]);
        self.pv_len[ply] = n + 1;
    }
}

/// Brings the best remaining move to position `i`.
fn pick(moves: &mut [(Move, i32)], i: usize) -> (Move, i32) {
    let best = (i..moves.len()).max_by_key(|&j| (moves[j].1, usize::MAX - j)).unwrap();
    moves.swap(i, best);
    moves[i]
}

/// Mate scores are stored as distance from the position, not from the root.
fn to_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score + ply as i32
    } else if score < -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

fn from_tt(score: i32, ply: usize) -> i32 {
    if score > MATE_BOUND {
        score - ply as i32
    } else if score < -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}
