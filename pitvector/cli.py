"""Command-line ingestion and historical replay."""

import argparse
import json
import os

from .backtest import aggregate, replay
from .data import catalog, ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="pitvector")
    parser.add_argument("--db", default=os.getenv("PITVECTOR_DB", "data/pitvector.sqlite"))
    sub = parser.add_subparsers(dest="command", required=True)
    load = sub.add_parser("ingest", help="Import one or more rounds from a season")
    load.add_argument("year", type=int)
    load.add_argument("events", nargs="+", help="Round numbers or quoted event names")
    sub.add_parser("races", help="List imported races")
    bt = sub.add_parser("backtest", help="Replay held-out races with observed stop plans")
    bt.add_argument("races", nargs="+")
    bt.add_argument("--driver", required=True)
    bt.add_argument("--lap", type=int, default=18)
    bt.add_argument("--draws", type=int, default=2000)
    bt.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "ingest":
            for event in args.events:
                print(
                    ingest(args.db, args.year, int(event) if event.isdecimal() else event),
                    flush=True,
                )
        elif args.command == "races":
            print(catalog(args.db).to_string(index=False))
        else:
            reports = [
                replay(args.db, race_id, args.driver.upper(), args.lap, args.draws, args.seed)
                for race_id in args.races
            ]
            print(
                json.dumps(
                    {"aggregate": aggregate(reports), "races": reports}, indent=2, allow_nan=False
                )
            )
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"PitVector: {error}\n")


if __name__ == "__main__":
    main()
