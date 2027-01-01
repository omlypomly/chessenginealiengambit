# Alien

A UCI chess engine, written in Rust from scratch, built to play the Alien Gambit:

`1.e4 c6 2.d4 d5 3.Nc3 dxe4 4.Nxe4 Nf6 5.Ng5 h6 6.Nxf7`

As White it opens 1.e4 and plays the gambit whenever Black allows it, using a built-in book. Black can avoid it,
and objectively it favors Black, so set `OwnBook` to false for the strongest play.

## Build and run

```sh
cargo build --release
```

Add `target/release/alien` as a UCI engine in any chess app, such as Cute Chess, En Croissant or Arena.
Options: `Hash` (MB), `Threads` (1 by default; set it to your number of CPU cores), `Move Overhead` (ms kept back on every move) and `OwnBook` (on by default).

## Test

```sh
cargo test --release                # move generation counts, search, time management
target/release/alien bench          # fixed searches; the node count shows if a change altered the search
pip install chess
tools/match.py --opponent stockfish --elo 2500 --games 60
tools/match.py --alien-gambit       # self-play from the accepted gambit, White's score
```

## Train the network

```sh
target/release/alien datagen /tmp/games 1200 4 1            # output prefix, seconds, threads, seed
target/release/alien train data/alien.nnue 24 4 /tmp/games.*.bin   # output, epochs, threads, samples
cargo build --release                                       # compiles the new network in
```

Use a new seed for every `datagen` run. Half the games start from the gambit: `data/alien_positions.txt` and the opening book.
Always check a new network with `tools/match.py --opponent <old binary>` before keeping it.

## Layout

| File | Purpose |
| --- | --- |
| `src/attacks.rs` | Attack tables and magic bitboards |
| `src/board.rs` | Position, FEN, making moves |
| `src/movegen.rs` | Move generation, exchange evaluation |
| `src/nnue.rs`, `src/eval.rs` | Neural network evaluation (768 inputs, 128 hidden units per side) |
| `src/datagen.rs` | Self-play games that produce training positions |
| `src/train.rs` | Network trainer, runs on the CPU |
| `data/alien.nnue` | The trained network, compiled into the engine |
| `data/alien_positions.txt` | Positions from real Alien Gambit games, used to start self-play |
| `src/book.rs`, `data/book.txt` | Alien Gambit opening book, made by `tools/make_book.py` |
| `src/search.rs`, `src/tt.rs` | Alpha-beta search and transposition table |
| `src/uci.rs` | UCI protocol and time management |
