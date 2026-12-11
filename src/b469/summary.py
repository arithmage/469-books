"""results/SUMMARY.md, always regenerated from the results files."""

from . import corpus, library
from .models import CHANCE
from .paths import ASSEMBLY, CALC_TEST, SEARCH_EDITS, SEARCH_FORWARD, SEARCH_PIECES, SUMMARY


def _reading(curve):
    last = curve[-1]
    lines = ["## Stage 1: reading", "",
             f"Books read: {last['book']}/70. Each book is scored by `{last['model']}` "
             "before the model reads it.", "",
             "| book | digits | real | shuffled | real, cumulative | shuffled, cumulative |",
             "|---|---|---|---|---|---|"]
    for r in curve:
        lines.append(f"| {r['book']} | {r['digits']} | {r['real']['bits_per_digit']:.4f} | "
                     f"{r['shuffled']['bits_per_digit']:.4f} | "
                     f"{r['real']['cumulative_bits_per_digit']:.4f} | "
                     f"{r['shuffled']['cumulative_bits_per_digit']:.4f} |")
    return lines + [""]


def _experiments(runs):
    from .stages.experiments import plan
    table = {}
    for r in runs:
        cell = table.setdefault(r["name"], {}).setdefault(r["corpus"], [0.0, 0, 0])
        cell[0] += r["bits"]
        cell[1] += r["test_digits"]
        cell[2] += 1
    lines = ["## Stage 2: experiments", "",
             f"Runs done: {len(runs)}/{len(plan())}. Bits per digit on held-out folds, "
             "pooled over the folds done so far (count in brackets).", "",
             "| model | " + " | ".join(corpus.CORPORA) + " |",
             "|---|" + "---|" * len(corpus.CORPORA)]
    for name, cells in table.items():
        row = []
        for c in corpus.CORPORA:
            bits, digits, k = cells.get(c, (0, 0, 0))
            row.append(f"{bits / digits:.4f} ({k})" if k else "")
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    return lines + [""]


def _calculator(test):
    hyp = test["hypothesis"]
    metrics = [("covered_4", "covered, 4+", "%"), ("covered_6", "covered, 6+", "%"),
               ("covered_8", "covered, 8+", "%"), ("bits_per_digit", "bits per digit", "")]
    fmt = lambda v, unit: f"{v:.1%}" if unit else f"{v:.4f}"
    lines = ["## Stage 3: the calculator test", "",
             "Share of the 70 books covered by pieces of the four numbers of 1, tan, sin, dms, "
             "ln, and bits per digit of an order-6 n-gram trained only on them, against rivals "
             "(see `docs/method.md`). Best rival and p-value in each cell.", "",
             "| | hypothesis | " + " | ".join(
                 f"{k} ({e['n']})" for k, e in test["rivals"].items()) + " |",
             "|---|---|" + "---|" * len(test["rivals"])]
    for m, label, unit in metrics:
        cells = [f"{fmt(e[m]['best'], unit)} (p = {e[m]['p']:.4f})" for e in test["rivals"].values()]
        lines.append(f"| {label} | {fmt(hyp[m], unit)} | " + " | ".join(cells) + " |")
    lines += ["", "Closest key recipes (covered, 8+): " + "; ".join(
        f"`{r['label']}` {r['covered_8']:.1%}" for r in test["rivals"]["keys"]["top"]) + ".", ""]
    return lines


def _search(forward, edits, pieces):
    lines = ["## Stage 4: searching the calculator for the rest", "",
             "Rules and predictions in `docs/method.md`, written before the search.", ""]
    if forward:
        c = forward["control"]
        lines += [f"Test A: {forward['numbers']:,} numbers shown along chains of keys; "
                  f"{forward['distinct_hits']} of them find uncovered digits with a piece of 12+ "
                  f"(the best finds {forward['top'][0]['uncovered_found'] if forward['top'] else 0}). "
                  f"Random control: {c['numbers']:,} random numbers, of which {c['hits']} find "
                  f"uncovered digits (the best finds {c['best']}). Numbers passing every rule: {len(forward['sources'])}.", ""]
    if edits:
        r, sh = edits["controls"]["random"], edits["controls"]["shuffled"]
        lines += [f"Test B: {edits['near']} of {edits['blocks']} blocks within 4 changes of the "
                  f"four numbers (random sets: mean {r['mean']}, p = {r['p']}; shuffles: mean "
                  f"{sh['mean']}, p = {sh['p']}).", ""]
    if pieces:
        r, sh = pieces["controls"]["random"], pieces["controls"]["shuffled"]
        lines += [f"Test C: {pieces['share']:.1%} of the {pieces['digits']} uncovered digits in "
                  f"3-digit pieces of the four numbers (random sets: best {r['best']:.1%}, "
                  f"p = {r['p']}; shuffles: best {sh['best']:.1%}, p = {sh['p']}).", ""]
    return lines


def _assembly(a):
    o, inv, v, pos = a["order"], a["inventory"], a["vocabulary"], a["position"]
    thirds = ", ".join(f"{x:.1%}" for x in pos["share_by_third"])
    return ["## Stage 5: how the books are assembled", "",
            "Rules and predictions in `docs/method.md`, written before the tests.", "",
            f"Test A: bits per token, unigram {o['books']['order_1']} and bigram "
            f"{o['books']['order_2']} (gain {o['books']['gain']}); tokens shuffled inside each "
            f"book: gain {o['control']['gain']}.", "",
            f"Test B: {inv['tokens']} tokens, {inv['distinct']} distinct "
            f"({inv['calculator_distinct']} calculator pieces); {inv['distinct_for_90_percent']} "
            f"cover 90% of the stream; {inv['entropy_bits']} bits per token.", "",
            f"Test C: {v['share']:.1%} of the uncovered digits in pieces repeated across books "
            f"(shuffled control: best {v['control']['best']:.1%}, mean {v['control']['mean']:.1%}).",
            "",
            f"Test D: calculator share against reading order, rho = {pos['rho_reading_order']}; "
            f"by third of the book: {thirds}.", ""]


def write():
    curve, runs = library.curve(), library.runs()
    lines = ["# Summary", "",
             "Generated by `b469 summary` from `results/reading/curve.jsonl` and "
             f"`results/runs/runs.jsonl`. Random guessing is {CHANCE} bits per digit; "
             "lower is better.", ""]
    if curve:
        lines += _reading(curve)
    if runs:
        lines += _experiments(runs)
    if CALC_TEST.exists():
        lines += _calculator(library.read_json(CALC_TEST, {}))
    if SEARCH_EDITS.exists() or SEARCH_FORWARD.exists() or SEARCH_PIECES.exists():
        lines += _search(*(library.read_json(f, {}) for f in
                           (SEARCH_FORWARD, SEARCH_EDITS, SEARCH_PIECES)))
    if ASSEMBLY.exists():
        lines += _assembly(library.read_json(ASSEMBLY, {}))
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text("\n".join(lines))
