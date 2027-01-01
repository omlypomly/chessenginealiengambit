#!/usr/bin/env python3
"""Play Alien against another UCI engine, or itself, and estimate the rating gap.

Needs `pip install chess`. Examples:
  tools/match.py --opponent stockfish --elo 2500 --games 60
  tools/match.py --alien-gambit --games 40        # self-play, reports White's score
"""
import argparse
import collections
import math
import pathlib
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import chess.pgn

ENGINE = str(pathlib.Path(__file__).resolve().parent.parent / "target/release/alien")
# The gambit accepted, with Black to choose the seventh move.
ALIEN = "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7 Kxf7 Nf3"
OPENINGS = [
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6", "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6", "e4 e5 Nf3 Nf6 Nxe5 d6 Nf3 Nxe4",
    "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 g6", "e4 c5 Nc3 Nc6 g3 g6",
    "e4 e6 d4 d5 Nc3 Bb4", "e4 e6 d4 d5 Nd2 c5", "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5",
    "e4 c6 d4 d5 e5 Bf5", "e4 d5 exd5 Qxd5 Nc3 Qa5", "e4 d6 d4 Nf6 Nc3 g6",
    "d4 d5 c4 e6 Nc3 Nf6", "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4", "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6",
    "d4 Nf6 c4 e6 Nc3 Bb4", "d4 Nf6 c4 g6 Nc3 d5", "d4 Nf6 c4 e6 Nf3 b6",
    "d4 f5 g3 Nf6 Bg2 e6", "c4 e5 Nc3 Nf6 Nf3 Nc6", "Nf3 d5 g3 Nf6 Bg2 c6",
]
REPLIES = ["Bf5", "c5", "Nbd7", "e6", "Bg4", "g6"]


def play(args, n):
    """Plays game `n` and returns (Alien's points, PGN, reason)."""
    if args.alien_gambit:
        line = f"{ALIEN} {REPLIES[n // 2 % len(REPLIES)]}"
    else:
        line = OPENINGS[n // 2 % len(OPENINGS)]
    board = chess.Board()
    for san in line.split():
        board.push_san(san)
    ours = chess.WHITE if n % 2 == 0 or args.white or (args.alien_gambit and not args.opponent) else chess.BLACK
    engines = [chess.engine.SimpleEngine.popen_uci(c) for c in (args.engine, args.opponent or args.engine)]
    try:
        for e in engines:
            e.configure({"Hash": 16})
            if "Move Overhead" in e.options:
                e.configure({"Move Overhead": 5})  # no network or slow GUI here
            if "OwnBook" in e.options:
                e.configure({"OwnBook": e is engines[0] and args.book})
        if args.threads > 1:
            engines[0].configure({"Threads": args.threads})
        if args.elo:
            engines[1].configure({"UCI_LimitStrength": True, "UCI_Elo": args.elo})
        clock = {chess.WHITE: args.time, chess.BLACK: args.time}
        reason = None
        loop = engines[0].protocol.loop
        while not (outcome := board.outcome(claim_draw=True)):
            side = board.turn
            limit = chess.engine.Limit(white_clock=clock[True], black_clock=clock[False],
                                       white_inc=args.inc, black_inc=args.inc)
            start = loop.time()
            move = engines[side != ours].play(board, limit, game=n).move
            clock[side] -= loop.time() - start
            if clock[side] < 0:
                reason, winner = "time forfeit", not side
                break
            clock[side] += args.inc
            board.push(move)
        else:
            reason, winner = outcome.termination.name.lower(), outcome.winner
    finally:
        for e in engines:
            e.quit()
    game = chess.pgn.Game.from_board(board)
    names = ("Alien", f"{args.opponent or 'Alien'} {args.elo or ''}".strip())
    game.headers["White"], game.headers["Black"] = names if ours else names[::-1]
    game.headers["Result"] = "1/2-1/2" if winner is None else "1-0" if winner else "0-1"
    game.headers["Termination"] = reason
    return (0.5 if winner is None else float(winner == ours)), str(game), reason


def elo(score):
    score = min(max(score, 0.001), 0.999)
    return -400 * math.log10(1 / score - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", default=ENGINE, help="Alien binary")
    p.add_argument("--opponent", help="UCI engine; Alien itself if left out")
    p.add_argument("--elo", type=int, help="limit the opponent with UCI_Elo")
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--time", type=float, default=1.0, help="seconds per side")
    p.add_argument("--inc", type=float, default=0.01, help="seconds added per move")
    p.add_argument("--jobs", type=int, default=4, help="games at once; at most one per CPU core")
    p.add_argument("--alien-gambit", action="store_true", help="start from the accepted gambit")
    p.add_argument("--threads", type=int, default=1, help="search threads for Alien; lower --jobs to match")
    p.add_argument("--book", action="store_true", help="let Alien use its opening book")
    p.add_argument("--white", action="store_true", help="Alien plays White in every game")
    p.add_argument("--pgn", help="write the games here")
    args = p.parse_args()

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda n: play(args, n), range(args.games)))
    points = [r[0] for r in results]
    mean = sum(points) / len(points)
    error = 1.96 * math.sqrt(sum((x - mean) ** 2 for x in points)) / len(points)
    print(f"+{points.count(1.0)} ={points.count(0.5)} -{points.count(0.0)}  score {mean:.1%}")
    print(f"Elo difference {elo(mean):+.0f} (95%: {elo(mean - error):+.0f} to {elo(mean + error):+.0f})")
    print(dict(collections.Counter(r[2] for r in results)))
    if args.pgn:
        pathlib.Path(args.pgn).write_text("\n\n".join(r[1] for r in results) + "\n")


if __name__ == "__main__":
    main()
