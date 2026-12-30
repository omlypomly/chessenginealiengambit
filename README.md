# Alien

A UCI chess engine, written in Rust from scratch, built to play the Alien Gambit:

`1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7`

It has no opening book yet, so it does not steer for the gambit by itself.

## Build and run

```sh
cargo build --release
```

Add `target/release/alien` as a UCI engine in any chess app, such as Cute Chess, En Croissant or Arena.
Options: `Hash` (MB) and `Move Overhead` (ms kept back on every move).

## Test

```sh
cargo test --release                # move generation counts, search, time management
target/release/alien bench          # fixed searches; the node count shows if a change altered the search
pip install chess
tools/match.py --opponent stockfish --elo 2500 --games 60
tools/match.py --alien-gambit       # self-play from the accepted gambit, White's score
```

## Layout

| File | Purpose |
| --- | --- |
| `src/attacks.rs` | Attack tables and magic bitboards |
| `src/board.rs` | Position, FEN, making moves |
| `src/movegen.rs` | Move generation, exchange evaluation |
| `src/eval.rs` | Evaluation: PeSTO piece-square tables, to be replaced by a small neural network |
| `src/search.rs`, `src/tt.rs` | Alpha-beta search and transposition table |
| `src/uci.rs` | UCI protocol and time management |
