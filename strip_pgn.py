import argparse
import re
from pathlib import Path


OUTCOMES = {"1-0": "1", "0-1": "-1", "1/2-1/2": "0", "*": "*"}
PGN_ANNOTATIONS = re.compile(r"\{[^}]*\}|\b[0-9]+\.(?:\.\.)?|\$[0-9]+|[!?]+")


def main():
    parser = argparse.ArgumentParser(
        description="Print the outcome and moves for each game in a Lichess PGN dump."
    )
    parser.add_argument("pgn", type=Path)
    args = parser.parse_args()

    # This dump stores each game's moves and any comments on a single line.
    with args.pgn.open(encoding="utf-8") as source:
        for line in source:
            line = line.strip()
            if not line or line.startswith("["):
                continue

            moves = PGN_ANNOTATIONS.sub(" ", line).split()
            if not moves:
                continue

            outcome = OUTCOMES.get(moves[-1])
            if outcome is not None:
                moves.pop()
            if moves:
                print(f"{outcome or '*'}: {' '.join(moves)}")


if __name__ == "__main__":
    main()
