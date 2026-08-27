"""What a gold set can resolve — answerable from the labels alone, before anything runs.

Every other part of this package tells you what a system scored. This tells you what your
gold set is capable of telling you, which is a property of the judgements and is knowable
before the retriever is even up. It exists because the most expensive mistake in retrieval
work is shipping a change on a measurement that could never have detected it.
"""
from __future__ import annotations

from . import stats
from .goldset import GoldQuery, shape

__all__ = ["analyse", "render"]

ALPHA = 0.05
POWER = 0.80
TARGET_EFFECTS = (0.01, 0.02, 0.05, 0.10, 0.20)
ASSUMED_SPREADS = (0.20, 0.30, 0.40)
ILLUSTRATIVE_RATES = (1.00, 0.95, 0.90, 0.80, 0.70)


def p_floor_ladder(n: int) -> list[dict]:
    """Floor p-value as a function of how many queries actually differ."""
    return [{"differing": k, "floor_p": stats.min_attainable_p(k),
             "can_reach_significance": stats.min_attainable_p(k) < ALPHA}
            for k in range(1, n + 1)]


def interval_ladder(n: int) -> list[dict]:
    """One row per attainable success count — a small n cannot express every rate.

    At n = 10 there is no 0.95: it rounds onto the same 10/10 as a perfect score, which is
    itself part of the point being made about resolution.
    """
    rows = []
    for successes in sorted({round(rate * n) for rate in ILLUSTRATIVE_RATES}, reverse=True):
        if not 0 <= successes <= n:
            continue
        lo, hi = stats.clopper_pearson(successes, n, ALPHA)
        rows.append({"observed": successes / n, "successes": successes,
                     "lo": lo, "hi": hi, "width": hi - lo})
    return rows


def analyse(queries: list[GoldQuery]) -> dict:
    n = len(queries)
    ladder = p_floor_ladder(n)
    first = next((row for row in ladder if row["can_reach_significance"]), None)
    return {
        "shape": shape(queries),
        "p_floor_ladder": ladder,
        "first_resolvable_k": first["differing"] if first else None,
        "interval_ladder": interval_ladder(n),
        "sample_sizes": [{"sd": sd, "effect": effect,
                          "queries": stats.required_queries(effect, sd, ALPHA, POWER)}
                         for sd in ASSUMED_SPREADS for effect in TARGET_EFFECTS],
    }


def render(result: dict, markdown: bool = False) -> str:
    s = result["shape"]
    n = s["n"]
    h1, h2 = ("# ", "## ") if markdown else ("", "")
    out: list[str] = []
    add = out.append

    add(f"{h1}Gold-set design analysis")
    add("")
    add(f"- queries: **{n}**" if markdown else f"queries: {n}")
    relevant = (f"relevant documents per query: {s['mean_relevant']:.2f} "
                f"(min {s['min_relevant']}, max {s['max_relevant']})")
    add(f"- {relevant}" if markdown else relevant)
    binomial = ("Recall@k is a binomial proportion here, so it gets the exact interval"
                if s["recall_is_binomial"] else
                "queries have multiple relevant documents, so Recall@k is graded and gets "
                "the bootstrap interval")
    add(f"- {binomial}" if markdown else binomial)
    add("")

    add(f"{h2}1. The p-value floor")
    add("")
    add("A paired randomization test on k differing queries cannot return a two-sided p "
        f"below 2 / 2^k. Ties are what bind: queries scoring identically under both systems "
        f"carry no signal, so k, not {n}, is the sample size that counts.")
    add("")
    ladder = result["p_floor_ladder"]
    first = result["first_resolvable_k"]
    # The ladder only matters where it crosses; past that every row is "yes" and tiny.
    cutoff = min(len(ladder), (first + 1) if first else len(ladder))
    shown, rest = ladder[:cutoff], ladder[cutoff:]
    if markdown:
        add("| differing queries | floor p | can reach p < 0.05 |")
        add("|:---:|:---:|:---:|")
        for row in shown:
            add(f"| {row['differing']} | {row['floor_p']:.4f} | "
                f"{'yes' if row['can_reach_significance'] else '**no**'} |")
        if rest:
            add(f"| {rest[0]['differing']}–{rest[-1]['differing']} | "
                f"{rest[-1]['floor_p']:.2e} … | yes |")
    else:
        for row in shown:
            mark = "" if row["can_reach_significance"] else "   <- cannot reach significance"
            add(f"  k={row['differing']:>4}  floor p = {row['floor_p']:.4f}{mark}")
        if rest:
            add(f"  k={rest[0]['differing']:>4}..{rest[-1]['differing']}  "
                f"floor p down to {rest[-1]['floor_p']:.2e}")
    add("")
    if first:
        k = f"**{first}**" if markdown else str(first)
        add(f"At least {k} of {n} queries must differ before any outcome can be significant.")
    else:
        add(f"No number of differing queries reaches p < 0.05 at n = {n}. This gold set "
            "cannot support a significance claim at all.")
    add("")

    add(f"{h2}2. The interval you are stuck with")
    add("")
    add(f"Exact binomial (Clopper-Pearson) 95% intervals at n = {n}. These widths are a "
        "property of the sample size, not of the system — they are known before it runs.")
    add("")
    if markdown:
        add("| observed | 95% interval | width |")
        add("|:---:|:---:|:---:|")
        for row in result["interval_ladder"]:
            add(f"| {row['observed']:.2f} ({row['successes']}/{n}) "
                f"| [{row['lo']:.3f}, {row['hi']:.3f}] | {row['width']:.3f} |")
    else:
        add(f"  {'observed':>14}  {'95% interval':>16}  {'width':>6}")
        for row in result["interval_ladder"]:
            label = f"{row['observed']:.2f} ({row['successes']}/{n})"
            add(f"  {label:>14}  [{row['lo']:.3f}, {row['hi']:.3f}]  {row['width']:>6.3f}")
    add("")

    add(f"{h2}3. The queries you would need")
    add("")
    add("Paired sample size at 80% power, bracketed across plausible per-query spreads.")
    add("")
    rows = result["sample_sizes"]
    if markdown:
        add("| per-query sd | " + " | ".join(f"Δ = {e:.2f}" for e in TARGET_EFFECTS) + " |")
        add("|:---:|" + ":---:|" * len(TARGET_EFFECTS))
        for sd in ASSUMED_SPREADS:
            cells = [f"{r['queries']:,}" for r in rows if r["sd"] == sd]
            add(f"| {sd:.2f} | " + " | ".join(cells) + " |")
    else:
        add("  " + f"{'sd':>6}" + "".join(f"{'d=' + format(e, '.2f'):>12}"
                                          for e in TARGET_EFFECTS))
        for sd in ASSUMED_SPREADS:
            cells = "".join(f"{r['queries']:>12,}" for r in rows if r["sd"] == sd)
            add(f"  {sd:>6.2f}{cells}")
    add("")
    add("A tuning loop that acts on a difference smaller than the smallest detectable "
        "effect is not tuning — it is resampling noise.")
    return "\n".join(out) + "\n"
