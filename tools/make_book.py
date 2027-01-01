#!/usr/bin/env python3
"""Build data/book.txt: White's moves in the Alien Gambit, chosen with a strong engine.

Needs `pip install chess` and Stockfish. White plays the move seen in the given games when
it is within MARGIN of the best one, otherwise the best one. Black's sensible replies, and
any reply seen in the games, are followed.

  tools/make_book.py games.pgn --engine stockfish --plies 9 --seconds 1.5
"""
import argparse
import collections
import pathlib
import queue
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import chess.pgn

GAMBIT = "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Nf6 Ng5 h6 Nxf7"
MARGIN = 30  # centipawns White may give up to follow the games
REPLY_MARGIN = 70  # how far below the best a Black reply may be and still be covered
REPLIES = 3
OUT = pathlib.Path(__file__).resolve().parent.parent / "data/book.txt"


def games_moves(path):
    """Position -> how often each move was played there."""
    seen = collections.defaultdict(collections.Counter)
    with open(path) as f:
        while game := chess.pgn.read_game(f):
            board = game.board()
            for move in game.mainline_moves():
                seen[board.epd()][move] += 1
                board.push(move)
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("games")
    p.add_argument("--engine", default="stockfish")
    p.add_argument("--plies", type=int, default=9, help="plies to cover after 6.Nxf7; odd to end on Black")
    p.add_argument("--seconds", type=float, default=1.5, help="thinking time per position")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    seen = games_moves(args.games)
    engines = queue.Queue()
    for _ in range(args.jobs):
        e = chess.engine.SimpleEngine.popen_uci(args.engine)
        e.configure({"Hash": 128})
        engines.put(e)

    def think(board):
        engine = engines.get()
        try:
            infos = engine.analyse(board, chess.engine.Limit(time=args.seconds), multipv=5)
            scores = [(i["pv"][0], i["score"].relative.score(mate_score=10_000)) for i in infos]
            played = seen[board.epd()]
            best = scores[0][1]
            if board.turn == chess.BLACK:
                moves = [m for m, s in scores[:REPLIES] if s >= best - REPLY_MARGIN]
                return moves + [m for m in played if m not in moves], None
            ranked = dict(scores)
            for move, _ in played.most_common():
                if move not in ranked:
                    info = engine.analyse(board, chess.engine.Limit(time=args.seconds), root_moves=[move])
                    ranked[move] = info["score"].relative.score(mate_score=10_000)
                if ranked[move] >= best - MARGIN:
                    return [move], (ranked[move], "games")
            return [scores[0][0]], (best, "engine")
        finally:
            engines.put(engine)

    root = chess.Board()
    for san in GAMBIT.split():
        root.push_san(san)
    lines, level, known, sources = [], [root], {root.epd()}, collections.Counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        for ply in range(args.plies):
            following = []
            for board, (moves, choice) in zip(level, pool.map(think, level)):
                if choice:
                    sources[choice[1]] += 1
                    if ply == 1 or len(level) == 1:
                        print(f"{board.epd()}: {board.san(moves[0])} {choice}")
                extended = False
                for move in moves:
                    after = board.copy()
                    after.push(move)
                    # A transposition is already covered, unless the line would lose its last move.
                    if after.is_game_over() or after.epd() in known:
                        if board.turn == chess.WHITE:
                            lines.append(after)
                            extended = True
                        continue
                    known.add(after.epd())
                    following.append(after)
                    extended = True
                if not extended:
                    lines.append(board)
            level = following
            print(f"ply {ply + 1}: {len(level)} positions", flush=True)
    lines += level
    while not engines.empty():
        engines.get().quit()

    text = sorted({" ".join(m.uci() for m in b.move_stack) for b in lines})
    header = "# White's moves in the Alien Gambit, one line of play per row. Made by tools/make_book.py.\n"
    OUT.write_text(header + "\n".join(text) + "\n")
    print(f"{len(text)} lines; White's moves from: {dict(sources)}")


if __name__ == "__main__":
    main()
