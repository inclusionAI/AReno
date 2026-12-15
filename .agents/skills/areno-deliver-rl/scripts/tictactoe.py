"""Generate single-move tasks, score AReno rollouts and evaluate held-out predictions."""

from __future__ import annotations

import argparse
import json
import random
from functools import cache
from pathlib import Path

LINES = ("012", "345", "678", "036", "147", "258", "048", "246")


def won(board: str) -> bool:
    return any(board[int(line[0])] != "." and len({board[int(i)] for i in line}) == 1 for line in LINES)


def moves(board: str) -> dict[str, str]:
    player = "X" if board.count("X") == board.count("O") else "O"
    return {str(i + 1): board[:i] + player + board[i + 1 :] for i, cell in enumerate(board) if cell == "."}


@cache
def value(board: str) -> int:
    if won(board):
        return -1
    return max((-value(child) for child in moves(board).values()), default=0)


def optimal(board: str) -> set[str]:
    return {move for move, child in moves(board).items() if -value(child) == value(board)}


def reward_fn(record) -> float:
    board = record.source_record["board"]
    move = record.completion.strip()
    if move not in moves(board):
        return -1.0
    return float(move in optimal(board))


def canonical(board: str) -> str:
    variants = []
    for _ in range(4):
        variants.extend((board, board[2::-1] + board[5:2:-1] + board[8:5:-1]))
        board = "".join(board[i] for i in (6, 3, 0, 7, 4, 1, 8, 5, 2))
    return min(variants)


def positions() -> list[str]:
    pending = ["." * 9]
    seen = set()
    tasks = []
    while pending:
        board = pending.pop()
        if board in seen or won(board):
            continue
        seen.add(board)
        children = moves(board)
        pending.extend(canonical(child) for child in children.values())
        if board.count("X") == board.count("O") and 0 < len(optimal(board)) < len(children):
            tasks.append(board)
    return sorted(tasks)


def generate(directory: Path, seed: int, held_out: int) -> None:
    boards = positions()
    if not 0 < held_out < len(boards):
        raise ValueError(f"held-out count must be between 1 and {len(boards) - 1}")
    random.Random(seed).shuffle(boards)
    directory.mkdir(parents=True, exist_ok=False)
    for name, split in (("train", boards[held_out:]), ("eval", boards[:held_out])):
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for board in split:
                prompt = (
                    "Tic-tac-toe. Play X against optimal O. Choose the best empty square (.). "
                    "Positions are 123 / 456 / 789. Reply with one digit only.\n"
                    + "\n".join(board[i : i + 3] for i in (0, 3, 6))
                )
                handle.write(json.dumps({"board": board, "prompt": prompt}) + "\n")
    print(json.dumps({"seed": seed, "train": len(boards) - held_out, "eval": held_out}))


def evaluate(directory: Path, predictions: Path) -> dict:
    boards = {json.loads(line)["board"] for line in (directory / "eval.jsonl").read_text().splitlines()}
    remaining = boards.copy()
    legal = best = 0
    for line in predictions.read_text().splitlines():
        row = json.loads(line)
        board, move = row["board"], row["completion"].strip()
        if board not in remaining:
            raise ValueError(f"unknown or duplicate board {board}")
        remaining.remove(board)
        legal += move in moves(board)
        best += move in optimal(board)
    if remaining or not boards:
        raise ValueError("expected one prediction for every held-out board")
    return {"count": len(boards), "legal_rate": legal / len(boards), "optimal_rate": best / len(boards)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--held-out", type=int, default=32)
    parser.add_argument("--predictions", type=Path, help="Score board/completion JSONL against eval.jsonl")
    args = parser.parse_args()
    if args.predictions:
        print(json.dumps(evaluate(args.directory, args.predictions)))
    else:
        generate(args.directory, args.seed, args.held_out)
