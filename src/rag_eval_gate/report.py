"""Rendering — a console view for a terminal, a markdown view for a CI step summary.

Both say the same things in the same order, and both put the uncertainty next to the number
rather than in a footnote. A reader who only looks at the table should still come away
knowing what the sample can support.
"""
from __future__ import annotations

from .harness import ALPHA, EvalRun, verdict_of
from .metrics import METRICS

__all__ = ["render_console", "render_markdown"]

MAX_LISTED_MISSES = 15


def render_console(run: EvalRun) -> str:
    lines: list[str] = []
    add = lines.append
    queries = len(next(iter(run.modes.values())).scores) if run.modes else 0
    add(f"queries={queries}  depth=10  intervals={int((1 - ALPHA) * 100)}%\n")

    header = f"{'mode':<12}" + "".join(f"{m:>22}" for m in METRICS)
    add(header)
    add("-" * len(header))
    for name, result in run.modes.items():
        cells = ""
        for metric in METRICS:
            ci = result.intervals.get(metric)
            cells += (f"{result.means[metric]:>9.3f} [{ci['lo']:.2f},{ci['hi']:.2f}]"
                      if ci else f"{result.means[metric]:>22.3f}")
        add(f"{name:<12}{cells}")
    add("")

    if run.comparison:
        add(f"paired randomization test vs {run.comparison['baseline']} "
            "(Holm-corrected within each metric)")
        for metric, rows in run.comparison["metrics"].items():
            for row in rows:
                add(f"  {metric:<10} {row['mode']:<12} delta={row['observed_diff']:+.3f} "
                    f"p={row['p_value']:.4f} holm={row['holm_p']:.4f}  {verdict_of(row)}")
        add("")

    if run.design:
        d = run.design
        add(f"resolution of this gold set ({d['mode']} vs {d['baseline']}, {d['metric']}):")
        add(f"  n = {d['n']} queries, per-query difference sd = {d['sd_of_differences']:.3f}")
        add(f"  smallest detectable effect at 80% power: {d['min_detectable_effect']:+.3f}")
        if d.get("queries_for_target"):
            add(f"  queries needed to resolve {d['target_effect']:+.3f}: "
                f"{d['queries_for_target']:,}")
        add("")

    if run.sequential:
        s = run.sequential["summary"]
        add(f"sequential gate: scored {s['queries_used']}/{s['queries_available']} queries, "
            f"{s['saved_fraction']:.0%} of the budget unspent "
            f"({s['stop_reason']}; alpha={s['alpha']}, seed={s['seed']})")
        add("")

    for name, result in run.modes.items():
        misses = [s for s in result.scores if s.first_hit_rank != 1]
        for score in misses[:MAX_LISTED_MISSES]:
            add(f"  [{name}] first hit @{score.first_hit_rank or 'miss'}: {score.query[:70]}")
        if len(misses) > MAX_LISTED_MISSES:
            add(f"  [{name}] ... and {len(misses) - MAX_LISTED_MISSES} more (full list in --json)")

    if run.gate is not None:
        add("")
        for check in run.gate:
            add(f"gate[{run.gate_mode}/{run.gate_policy}] {check['metric']}: "
                f"{check['measured']:.3f} >= {check['threshold']:.2f} "
                f"({check['detail']}) ... {'PASS' if check['pass'] else 'FAIL'}")
    return "\n".join(lines) + "\n"


def render_markdown(run: EvalRun) -> str:
    names = list(run.modes)
    queries = len(next(iter(run.modes.values())).scores) if run.modes else 0
    lines = [f"## Retrieval eval — {' vs '.join(names)}", "",
             f"{queries} queries · ranking depth 10", "",
             f"Point estimate with its {int((1 - ALPHA) * 100)}% interval — exact binomial "
             "where the per-query metric is 0/1, BCa bootstrap otherwise.", "",
             "| mode | " + " | ".join(m.replace("@", "@") for m in METRICS) + " |",
             "|---|" + ":---:|" * len(METRICS)]
    for name, result in run.modes.items():
        cells = []
        for metric in METRICS:
            ci = result.intervals.get(metric)
            cells.append(f"{result.means[metric]:.3f}<br><sub>[{ci['lo']:.2f}, {ci['hi']:.2f}]</sub>"
                         if ci else f"{result.means[metric]:.3f}")
        label = f"**{name}**" if name == run.gate_mode and run.gate is not None else name
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")

    if run.comparison:
        lines += [f"### Significance vs `{run.comparison['baseline']}`", "",
                  "Paired randomization test on per-query scores, Holm-corrected across the "
                  "modes compared within each metric. `unresolvable` means the queries that "
                  "differ are too few for *any* outcome to reach p < 0.05 — a sample-size "
                  "fact, not a result.", "",
                  "| metric | mode | Δ | p | Holm p | verdict |",
                  "|---|---|:---:|:---:|:---:|---|"]
        for metric, rows in run.comparison["metrics"].items():
            for row in rows:
                mark = "✅ " if row["significant"] else ""
                lines.append(f"| {metric} | `{row['mode']}` | {row['observed_diff']:+.3f} "
                             f"| {row['p_value']:.4f} | {row['holm_p']:.4f} "
                             f"| {mark}{verdict_of(row)} |")
        lines.append("")

    if run.design:
        d = run.design
        lines += ["### What this gold set can resolve", "",
                  f"`{d['mode']}` vs `{d['baseline']}` on **{d['metric']}**, n = {d['n']} "
                  f"queries, per-query difference sd = {d['sd_of_differences']:.3f}.", "",
                  f"- Smallest effect detectable at 80% power: "
                  f"**{d['min_detectable_effect']:+.3f}**",
                  f"- Smallest two-sided p this comparison can return: "
                  f"**{d['min_attainable_p']:.4f}**"]
        if d.get("queries_for_target"):
            lines.append(f"- Queries needed to resolve a {d['target_effect']:+.3f} change: "
                         f"**{d['queries_for_target']:,}**")
        lines.append("")

    if run.sequential:
        s = run.sequential["summary"]
        lines += ["### Stopped early", "",
                  f"Scored **{s['queries_used']} of {s['queries_available']}** queries and "
                  f"stopped once the verdict was settled — **{s['saved_fraction']:.0%}** of "
                  f"the query budget left unspent. The interval this stopped on is valid at "
                  f"every sample size, which is what makes stopping early a decision rather "
                  f"than a peek.", "",
                  f"α = {s['alpha']}, shuffle seed = {s['seed']}.", ""]

    if run.gate is not None:
        verdict = "✅ **PASS**" if run.passed else "❌ **FAIL**"
        lines += [f"### Gate ({run.gate_mode}, policy `{run.gate_policy}`): {verdict}", "",
                  "| metric | measured | threshold | detail | |",
                  "|---|:---:|:---:|---|:---:|"]
        for check in run.gate:
            measured = f"{check['measured']:.3f}"
            if "ci_lower" in check:
                measured += f" <sub>(lo {check['ci_lower']:.3f})</sub>"
            if "delta" in check:
                measured += f" <sub>({check['delta']:+.3f})</sub>"
            lines.append(f"| {check['metric']} | {measured} | ≥ {check['threshold']:.2f} "
                         f"| {check['detail']} | {'✅' if check['pass'] else '❌'} |")
        lines.append("")

    first = next(iter(run.modes.values()))
    lines += ["<details><summary>First relevant rank per query</summary>", "",
              "| query | " + " | ".join(names) + " |",
              "|---|" + ":---:|" * len(names)]
    for index, score in enumerate(first.scores):
        ranks = [str(run.modes[name].scores[index].first_hit_rank or "—") for name in names]
        text = score.query if len(score.query) <= 48 else score.query[:47] + "…"
        lines.append(f"| {text} | " + " | ".join(ranks) + " |")
    lines += ["", "</details>"]
    return "\n".join(lines) + "\n"
