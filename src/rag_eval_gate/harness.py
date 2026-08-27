"""Evaluate, compare, and decide — the orchestration the CLI and the action both drive.

Every score here is an estimate from a finite query sample, so nothing is reported as a
bare number: metrics carry intervals, mode comparisons carry p-values corrected for having
asked several questions at once, and the gate says which policy produced its verdict.

Four gate policies, in increasing order of how much they ask of the evidence:

    point       the mean clears the threshold                (absolute floor)
    ci-lower    the 95% lower bound clears it                (stricter)
    regression  no significant paired drop against a recorded run  (sensitive)
    sequential  an anytime-valid verdict, stopping as soon as it is settled  (cheap)
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import sequential as seq
from . import stats
from .backends import Backend
from .goldset import GoldQuery
from .metrics import METRICS, QueryScore, aggregate, score_query, values_of

__all__ = ["ModeResult", "EvalRun", "evaluate", "evaluate_sequential", "compare_modes",
           "design_of", "gate", "ALPHA", "SEQUENTIAL_SEED"]

ALPHA = 0.05
# Fixed so a sequential gate reads the gold set in the same order on every run: the shuffle
# exists to make the prefix representative, not to add variance between builds.
SEQUENTIAL_SEED = 1337
# The improvement worth shipping — used only for the sample-size advice, never as a gate.
TARGET_EFFECT = 0.02


@dataclass
class ModeResult:
    mode: str
    scores: list[QueryScore]
    means: dict[str, float] = field(default_factory=dict)
    intervals: dict[str, dict] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"mode": self.mode, **self.means, "ci": self.intervals,
                "per_query": [s.as_dict() for s in self.scores]}


@dataclass
class EvalRun:
    modes: dict[str, ModeResult]
    baseline: str
    comparison: dict | None = None
    design: dict | None = None
    sequential: dict | None = None
    gate: list[dict] | None = None
    gate_mode: str = ""
    gate_policy: str = ""

    @property
    def passed(self) -> bool:
        return self.gate is None or all(check["pass"] for check in self.gate)

    def as_dict(self) -> dict:
        return {
            "alpha": ALPHA,
            "queries": len(next(iter(self.modes.values())).scores) if self.modes else 0,
            "baseline": self.baseline,
            "modes": {name: result.as_dict() for name, result in self.modes.items()},
            "comparison": self.comparison,
            "design": self.design,
            "sequential": self.sequential,
            "gate": None if self.gate is None else {
                "mode": self.gate_mode, "policy": self.gate_policy,
                "checks": self.gate, "pass": self.passed,
            },
        }


# --------------------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------------------

def evaluate(backend: Backend, queries: list[GoldQuery], mode: str,
             progress=None) -> ModeResult:
    scores = []
    for index, gold in enumerate(queries, start=1):
        scores.append(score_query(gold, backend.search(gold.key, mode)))
        if progress:
            progress(mode, index, len(queries))
    return ModeResult(mode, scores, aggregate(scores))


def evaluate_sequential(backend: Backend, queries: list[GoldQuery], mode: str,
                        thresholds: dict[str, float], alpha: float = ALPHA,
                        seed: int = SEQUENTIAL_SEED,
                        progress=None) -> tuple[ModeResult, dict]:
    """Score query by query and stop as soon as the gate's verdict is settled.

    This is where the saving is actually taken: the loop exits before the remaining queries
    are ever sent, so what goes unspent is real requests, LLM-judge calls and wall-clock.

    Two exits. All metrics decided is the normal one; *any* metric deciding `fail` is the
    other, and it short-circuits — the build is already red, and confirming the rest costs
    queries to learn nothing that changes the outcome.
    """
    ordered = seq.shuffled(list(queries), seed)
    gates = {metric: seq.SequentialGate(threshold, metric, alpha)
             for metric, threshold in thresholds.items()}
    scores: list[QueryScore] = []
    stop_reason = "budget exhausted"

    for gold in ordered:
        scored = score_query(gold, backend.search(gold.key, mode))
        scores.append(scored)
        if progress:
            progress(mode, len(scores), len(ordered))
        for metric, book in gates.items():
            book.update(getattr(scored, METRICS[metric]))
        failed = [m for m, book in gates.items() if book.decision == "fail"]
        if failed:
            stop_reason = f"{failed[0]} failed"
            break
        if all(book.decided for book in gates.values()):
            stop_reason = "all metrics decided"
            break

    result = ModeResult(mode, scores, aggregate(scores))
    run = {
        "verdicts": {metric: {
            "metric": metric, "threshold": book.threshold, "decision": book.decision,
            "measured": result.means[metric], "pass": book.decision == "pass",
        } for metric, book in gates.items()},
        "summary": {
            "queries_used": len(scores), "queries_available": len(ordered),
            "saved": len(ordered) - len(scores),
            "saved_fraction": (len(ordered) - len(scores)) / len(ordered) if ordered else 0.0,
            "stopped_early": stop_reason != "budget exhausted",
            "stop_reason": stop_reason, "alpha": alpha, "seed": seed,
        },
    }
    return result, run


# --------------------------------------------------------------------------------------
# inference
# --------------------------------------------------------------------------------------

def interval(values: list[float], iters: int) -> dict:
    """A 95% interval, by the method the metric's support allows.

    A metric that is 0/1 on every query is a binomial proportion, and the exact interval is
    both correct at the 0/n and n/n boundaries and honest in a way a bootstrap cannot be:
    resampling a constant returns a point, which reads as certainty.
    """
    if values and all(value in (0.0, 1.0) for value in values):
        successes = sum(1 for value in values if value == 1.0)
        lo, hi = stats.clopper_pearson(successes, len(values), ALPHA)
        return {"lo": lo, "hi": hi, "method": "exact-binomial",
                "successes": successes, "n": len(values)}
    lo, hi = stats.bootstrap_ci(values, ALPHA, iters)
    return {"lo": lo, "hi": hi, "method": "bca-bootstrap", "n": len(values)}


def add_intervals(results: dict[str, ModeResult], iters: int) -> None:
    for result in results.values():
        result.intervals = {metric: interval(values_of(result.scores, metric), iters)
                            for metric in METRICS}


def compare_modes(results: dict[str, ModeResult], baseline: str, iters: int) -> dict:
    """Paired randomization test of every other mode against the baseline, Holm-corrected.

    Correction is applied within each metric across the modes compared: sweeping four
    challengers on nDCG@10 is four chances to see a win, and an uncorrected 0.05 is not one.
    """
    challengers = [name for name in results if name != baseline]
    comparisons: dict[str, list[dict]] = {}
    for metric in METRICS:
        base_values = values_of(results[baseline].scores, metric)
        rows = []
        for name in challengers:
            test = stats.paired_permutation_test(
                values_of(results[name].scores, metric), base_values, iters=iters)
            rows.append({"mode": name, **test.as_dict()})
        for row, adjusted in zip(rows, stats.holm([r["p_value"] for r in rows])):
            row["holm_p"] = adjusted
            row["significant"] = adjusted < ALPHA and not row["underpowered"]
        comparisons[metric] = rows
    return {"baseline": baseline, "metrics": comparisons}


def verdict_of(row: dict) -> str:
    if row["underpowered"]:
        return (f"unresolvable ({row['effective_n']}/{row['n_pairs']} queries differ; "
                f"floor p = {row['min_attainable_p']:.3f})")
    return "significant" if row["significant"] else "not significant"


def design_of(results: dict[str, ModeResult], mode: str, baseline: str,
              metric: str = "mrr@10") -> dict:
    analysis = stats.design_analysis(values_of(results[mode].scores, metric),
                                     values_of(results[baseline].scores, metric),
                                     alpha=ALPHA, target_effect=TARGET_EFFECT)
    return {"metric": metric, "mode": mode, "baseline": baseline, **analysis.as_dict()}


# --------------------------------------------------------------------------------------
# gate policies
# --------------------------------------------------------------------------------------

def gate_point(result: ModeResult, thresholds: dict[str, float]) -> list[dict]:
    return [{"metric": metric, "measured": round(result.means[metric], 4),
             "threshold": minimum, "pass": result.means[metric] >= minimum,
             "detail": "point estimate"}
            for metric, minimum in thresholds.items()]


def gate_ci_lower(result: ModeResult, thresholds: dict[str, float]) -> list[dict]:
    checks = []
    for metric, minimum in thresholds.items():
        lo = result.intervals[metric]["lo"]
        checks.append({"metric": metric, "measured": round(result.means[metric], 4),
                       "ci_lower": round(lo, 4), "threshold": minimum, "pass": lo >= minimum,
                       "detail": f"95% lower bound ({result.intervals[metric]['method']})"})
    return checks


def gate_regression(result: ModeResult, baseline_scores: list[dict],
                    thresholds: dict[str, float], iters: int) -> list[dict]:
    """Fail on a statistically significant paired drop against a recorded run.

    Absolute thresholds still apply — a gate should notice a collapse with no baseline to
    compare against — but the sensitive half is the paired test: the same queries, scored
    before and after, so a regression that leaves the mean above the line is still caught.
    """
    checks = gate_point(result, thresholds)
    by_metric = {row["metric"]: row for row in checks}
    for metric in thresholds:
        current = values_of(result.scores, metric)
        previous = [float(row[_json_key(metric)]) for row in baseline_scores]
        row = by_metric[metric]
        if len(current) != len(previous):
            row["detail"] = (f"baseline has {len(previous)} queries, this run has "
                             f"{len(current)} — paired test skipped")
            continue
        test = stats.paired_permutation_test(current, previous, iters=iters)
        regressed = test.observed_diff < 0 and test.p_value < ALPHA
        row.update({
            "baseline_measured": round(stats.mean(previous), 4),
            "delta": round(test.observed_diff, 4), "p_value": round(test.p_value, 4),
            "effective_n": test.effective_n, "pass": row["pass"] and not regressed,
            "detail": ("significant drop vs baseline" if regressed
                       else f"no significant drop (p = {test.p_value:.3f})"),
        })
    return checks


def _json_key(metric: str) -> str:
    """The key a serialised per-query row uses for this metric."""
    return {"mrr@10": "rr", "ndcg@10": "ndcg"}.get(metric, metric)


def gate_sequential(run: dict) -> list[dict]:
    """Turn the sequential verdicts into gate rows.

    `undecided` fails. The budget ran out before the evidence arrived, which is a fact about
    the gold set rather than a clean bill of health — and a gate that treats "we could not
    tell" as a pass has quietly stopped gating.
    """
    summary = run["summary"]
    used, available = summary["queries_used"], summary["queries_available"]

    def detail(verdict: dict) -> str:
        if verdict["decision"] != "undecided":
            return f"{verdict['decision']} after {used}/{available} queries"
        if summary["stop_reason"] == "budget exhausted":
            return f"undecided after all {available} queries — gold set too small to tell"
        return f"not settled — stopped at {used}/{available} once {summary['stop_reason']}"

    return [{"metric": v["metric"], "measured": round(v["measured"], 4),
             "threshold": v["threshold"], "pass": v["pass"], "detail": detail(v)}
            for v in run["verdicts"].values()]
