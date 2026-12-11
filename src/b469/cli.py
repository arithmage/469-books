"""Command line: b469 next | status | summary | rebuild | run N | calculator | search | assembly."""

import argparse
import json
import sys

from . import corpus, library, stages, summary
from .paths import WRITTEN
from .stages import experiments, reading


def main(argv=None):
    p = argparse.ArgumentParser(prog="b469", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("next", help="do the next step and print its PR (title, body, branch) as JSON")
    sub.add_parser("status", help="show progress")
    sub.add_parser("summary", help="regenerate results/SUMMARY.md")
    sub.add_parser("rebuild", help="redo every step done so far from scratch")
    r = sub.add_parser("run", help="redo one stage-2 run and print its score, without recording it")
    r.add_argument("index", type=int, help="1-based run number in the plan")
    sub.add_parser("calculator", help="run the calculator test (stage 3) and regenerate the summary")
    s = sub.add_parser("search", help="run the calculator search (stage 4) and regenerate the summary")
    s.add_argument("tests", nargs="*", default=["pieces", "edits", "forward"],
                   help="which tests: pieces, edits, forward (needs --extra search)")
    sub.add_parser("assembly", help="run the assembly tests (stage 5) and regenerate the summary")
    args = p.parse_args(argv)

    if args.cmd == "next":
        step = stages.next_step()
        if step is None:
            print("Every step is done.", file=sys.stderr)
            return 1
        print(json.dumps(step))
    elif args.cmd == "status":
        print(f"stage 1, reading:     {len(library.books_read())}/{len(corpus.hellgate())} books")
        print(f"stage 2, experiments: {len(library.runs())}/{len(experiments.plan())} runs")
        print(f"books written:        {len(library.written())}")
    elif args.cmd == "summary":
        summary.write()
    elif args.cmd == "rebuild":
        n_read, n_runs = len(library.books_read()), len(library.runs())
        WRITTEN.unlink(missing_ok=True)
        reading.rebuild(n_read)
        experiments.rebuild(n_runs)
        summary.write()
    elif args.cmd == "calculator":
        test = stages.calculator.run()
        summary.write()
        print(json.dumps(test, indent=2))
    elif args.cmd == "search":
        result = stages.search.run(tuple(args.tests))
        summary.write()
        print(json.dumps(result, indent=2))
    elif args.cmd == "assembly":
        result = stages.assembly.run()
        summary.write()
        print(json.dumps({k: v for k, v in result.items() if k != "tails"}, indent=2))
    elif args.cmd == "run":
        row, _ = experiments.execute(experiments.plan()[args.index - 1])
        print(f"run {args.index}: {row['name']} on {row['corpus']}, fold {row['fold'] + 1}: "
              f"{row['bits_per_digit']:.4f} bits per digit over {row['test_digits']} digits")
    return 0
