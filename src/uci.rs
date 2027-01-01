//! The UCI protocol. One thread reads commands, another searches.

use crate::board::*;
use crate::search::{Limits, Searcher, Team};
use std::io::{BufRead, Write};
use std::str::SplitWhitespace;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_HASH: usize = 64;
const MAX_HASH: usize = 4096;
const MAX_THREADS: usize = 256;
const DEFAULT_OVERHEAD: u64 = 30;

enum Job {
    Line(String),
    Go { args: String, stop: Arc<AtomicBool>, received: Instant },
}

/// Prints one line at once. Errors are ignored: the GUI has gone away.
pub fn say(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

pub fn run() {
    crate::attacks::init();
    let (jobs, queue) = mpsc::channel::<Job>();
    let searching = Arc::new(AtomicUsize::new(0));
    let busy = searching.clone();
    let worker = thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(move || {
            let mut engine = Engine::new();
            for job in queue {
                match job {
                    Job::Line(line) => engine.handle(&line),
                    Job::Go { args, stop, received } => {
                        let best = engine.go(&args, stop, received);
                        // Before the reply, so the GUI's next command sees us idle.
                        busy.fetch_sub(1, Ordering::SeqCst);
                        say(&format!("bestmove {best}"));
                    }
                }
            }
        })
        .expect("cannot start the search thread");

    let mut stop = Arc::new(AtomicBool::new(false));
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        let (command, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let job = match command {
            "quit" => break,
            "stop" => {
                stop.store(true, Ordering::SeqCst);
                continue;
            }
            // Must be answered even while searching.
            "isready" if searching.load(Ordering::SeqCst) > 0 => {
                say("readyok");
                continue;
            }
            "go" => {
                stop = Arc::new(AtomicBool::new(false));
                searching.fetch_add(1, Ordering::SeqCst);
                Job::Go { args: rest.into(), stop: stop.clone(), received: Instant::now() }
            }
            _ => Job::Line(line.into()),
        };
        if jobs.send(job).is_err() {
            break;
        }
    }
    stop.store(true, Ordering::SeqCst);
    drop(jobs);
    let _ = worker.join();
}

struct Engine {
    board: Board,
    past: Vec<u64>,
    team: Team,
    hash: usize,
    threads: usize,
    overhead: u64,
    own_book: bool,
}

impl Engine {
    fn new() -> Self {
        Engine {
            board: Board::start(),
            past: Vec::new(),
            team: Team::new(DEFAULT_HASH, 1),
            hash: DEFAULT_HASH,
            threads: 1,
            overhead: DEFAULT_OVERHEAD,
            own_book: true,
        }
    }

    fn handle(&mut self, line: &str) {
        let mut words = line.split_whitespace();
        match words.next().unwrap_or("") {
            "uci" => {
                say(&format!("id name Alien {}", env!("CARGO_PKG_VERSION")));
                say("id author omlypomly");
                say(&format!(
                    "option name Hash type spin default {DEFAULT_HASH} min 1 max {MAX_HASH}"
                ));
                say(&format!(
                    "option name Move Overhead type spin default {DEFAULT_OVERHEAD} min 0 max 5000"
                ));
                say(&format!("option name Threads type spin default 1 min 1 max {MAX_THREADS}"));
                say("option name OwnBook type check default true");
                say("uciok");
            }
            "isready" => say("readyok"),
            "ucinewgame" => self.team.new_game(),
            "setoption" => self.set_option(line),
            "position" => {
                if let Err(e) = self.position(words) {
                    say(&format!("info string {e}"));
                }
            }
            "perft" => {
                let depth = words.next().and_then(|d| d.parse().ok()).unwrap_or(5);
                let start = Instant::now();
                let nodes = self.board.perft(depth);
                say(&format!("nodes {nodes} time {} ms", start.elapsed().as_millis()));
            }
            "d" => say(&self.board.to_string()),
            _ => {}
        }
    }

    fn set_option(&mut self, line: &str) {
        let Some((name, value)) =
            line.split_once("name ").and_then(|(_, rest)| rest.split_once(" value "))
        else {
            return;
        };
        if name.trim().eq_ignore_ascii_case("ownbook") {
            self.own_book = value.trim().eq_ignore_ascii_case("true");
            return;
        }
        let Ok(value) = value.trim().parse::<usize>() else { return };
        match name.trim().to_ascii_lowercase().as_str() {
            "hash" => {
                self.hash = value.clamp(1, MAX_HASH);
                self.team = Team::new(self.hash, self.threads);
            }
            "threads" => {
                self.threads = value.clamp(1, MAX_THREADS);
                self.team = Team::new(self.hash, self.threads);
            }
            "move overhead" => self.overhead = value.min(5000) as u64,
            _ => {}
        }
    }

    fn position(&mut self, mut words: SplitWhitespace) -> Result<(), String> {
        let mut board = match words.next() {
            Some("startpos") => {
                words.next(); // "moves"
                Board::start()
            }
            Some("fen") => {
                let fen: Vec<&str> = words.by_ref().take_while(|w| *w != "moves").collect();
                Board::from_fen(&fen.join(" "))?
            }
            _ => return Err("position needs startpos or fen".into()),
        };
        let mut past = Vec::new();
        for text in words {
            let m = board.parse_move(text).ok_or_else(|| format!("illegal move {text}"))?;
            past.push(board.hash);
            board = board.make(m).unwrap();
        }
        self.board = board;
        self.past = past;
        Ok(())
    }

    fn go(&mut self, args: &str, stop: Arc<AtomicBool>, received: Instant) -> Move {
        let words: Vec<&str> = args.split_whitespace().collect();
        // `go infinite` asks for analysis, not for a move to play.
        if self.own_book && !words.contains(&"infinite") {
            if let Some(m) = crate::book::lookup(&self.board) {
                say(&format!("info string book move {m}"));
                return m;
            }
        }
        let value = |name: &str| -> Option<i64> {
            let i = words.iter().position(|w| *w == name)?;
            words.get(i + 1)?.parse().ok()
        };
        let mut limits = Limits {
            depth: value("depth").map(|d| d.clamp(1, 1000) as i32),
            nodes: value("nodes").map(|n| n.max(1) as u64),
            ..Limits::default()
        };
        let (time, inc) =
            if self.board.stm == WHITE { ("wtime", "winc") } else { ("btime", "binc") };
        let overhead = self.overhead as i64;
        if let Some(ms) = value("movetime") {
            let ms = Duration::from_millis((ms - overhead).max(1) as u64);
            limits.soft = Some(ms);
            limits.hard = Some(ms);
        } else if let Some(left) = value(time) {
            let (soft, hard) =
                budget(left - overhead, value(inc).unwrap_or(0), value("movestogo"));
            limits.soft = Some(soft);
            limits.hard = Some(hard);
        }
        let waited = received.elapsed();
        limits.hard = limits.hard.map(|t| t.saturating_sub(waited));
        let result = self.team.search(&self.board, &self.past, limits, stop.clone());
        // UCI forbids answering `go infinite` before `stop`.
        while words.contains(&"infinite") && !stop.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_millis(5));
        }
        result.best
    }
}

/// Splits the clock into a target and a limit for this move, in milliseconds.
fn budget(left: i64, inc: i64, moves_to_go: Option<i64>) -> (Duration, Duration) {
    let left = left.max(1);
    let moves = moves_to_go.unwrap_or(25).clamp(1, 40);
    let target = left / moves + inc * 3 / 4;
    let hard = (target * 3).min(if moves == 1 { left * 9 / 10 } else { left / 2 }).max(1);
    // An iteration usually costs more than all before it, so stop starting them early.
    let soft = (target * 6 / 10).clamp(1, hard);
    (Duration::from_millis(soft as u64), Duration::from_millis(hard as u64))
}

/// Fixed-depth searches: the node count shows whether a change altered the search.
pub fn bench() {
    const POSITIONS: [&str; 5] = [
        START_FEN,
        ALIEN_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];
    crate::attacks::init();
    let mut searcher = Searcher::new(16);
    searcher.verbose = false;
    let start = Instant::now();
    let mut nodes = 0;
    for fen in POSITIONS {
        searcher.new_game();
        let limits = Limits { depth: Some(12), ..Limits::default() };
        let r = searcher.search(&Board::from_fen(fen).unwrap(), &[], limits, Arc::default());
        say(&format!("{:6} {:6} {fen}", r.best.to_string(), r.score));
        nodes += r.nodes;
    }
    let secs = start.elapsed().as_secs_f64();
    say(&format!("{nodes} nodes {} nps", (nodes as f64 / secs) as u64));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_never_exceeds_the_clock() {
        for left in [-50, 0, 1, 20, 100, 1_000, 60_000, 3_600_000] {
            for inc in [0, 1_000, 30_000] {
                for mtg in [None, Some(0), Some(1), Some(2), Some(40)] {
                    let (soft, hard) = budget(left, inc, mtg);
                    assert!(soft <= hard);
                    assert!(hard <= Duration::from_millis(left.max(1) as u64));
                }
            }
        }
    }
}
