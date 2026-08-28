"""Command line entry point: `rag-eval-gate audit | eval | power | calibrate`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import audit as audit_module
from . import conformal as cf
from . import power as power_module
from . import report
from .backends import BackendError, RunFileBackend, build_backend
from .goldset import GoldSetError, load_gold
from .harness import (ALPHA, SEQUENTIAL_SEED, EvalRun, add_intervals, compare_modes,
                      design_of, evaluate, evaluate_sequential, gate_ci_lower, gate_point,
                      gate_regression, gate_sequential)
from .metrics import METRICS
from .version import __version__

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")

DEFAULT_MODES = "hybrid"
BOOTSTRAP_ITERS = 10_000
# Abstention thresholds to search, most conservative first — the fixed sequence the risk
# certificate depends on.
RISK_GRID = [round(1.0 - 0.02 * i, 2) for i in range(46)]
TEMPERATURE_GRID = (0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0)


# --------------------------------------------------------------------------------------
# shared arguments
# --------------------------------------------------------------------------------------

def add_gold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("gold", help="gold set: JSONL, or a TREC qrels .tsv")
    parser.add_argument("--queries-file", metavar="PATH",
                        help="JSONL of query texts, when the gold set is qrels")
    parser.add_argument("--min-relevance", type=int, default=1,
                        help="qrels score at or above which a document counts as relevant")


def add_backend_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("backend")
    group.add_argument("--backend", default="http", choices=["http", "command", "run-file"])
    group.add_argument("--url-template",
                       default="http://localhost:8080/api/search?q={query}&mode={mode}",
                       help="HTTP backend: {query} is percent-encoded, {mode} is literal")
    group.add_argument("--command", metavar="TEMPLATE",
                       help="command backend: prints JSON to stdout; {query} and {mode} "
                            "are substituted as shell-quoted arguments")
    group.add_argument("--run-file", metavar="PATH",
                       help="run-file backend: TREC run, addressed by query id")
    group.add_argument("--results-path", default="results",
                       help="dotted path to the hit list in the response body")
    group.add_argument("--id-field", default="docId")
    group.add_argument("--score-field", default="score",
                       help="omit with '' if hits carry no score")
    group.add_argument("--timeout", type=float, default=120.0)


def make_backend(args):
    return build_backend(args.backend, url_template=args.url_template,
                         command=args.command, run_file=args.run_file,
                         results_path=args.results_path, id_field=args.id_field,
                         score_field=args.score_field or None, timeout=args.timeout)


def progress_printer(quiet: bool):
    if quiet:
        return None

    def report_progress(mode: str, done: int, total: int) -> None:
        end = "\n" if done == total else ""
        print(f"\r  {mode}: {done}/{total}", end=end, flush=True)

    return report_progress


# --------------------------------------------------------------------------------------
# eval
# --------------------------------------------------------------------------------------

def command_eval(args) -> int:
    queries = load_gold(args.gold, args.queries_file, args.min_relevance)
    backend = make_backend(args)
    if isinstance(backend, RunFileBackend):
        # A run file is keyed by query id, so a gold set whose ids do not appear in it will
        # fail one query at a time. Say so once, up front, instead.
        missing = [q.query_id for q in queries if q.key not in backend.query_ids]
        if missing:
            raise BackendError(f"{len(missing)} gold queries are absent from the run file "
                               f"(first: {missing[:3]}). Do the ids match?")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    thresholds = {"recall@5": args.min_recall5, "mrr@10": args.min_mrr10,
                  "ndcg@10": args.min_ndcg10}
    progress = progress_printer(args.quiet)

    sequential_run = None
    if args.gate and args.gate_policy == "sequential":
        if modes != [args.gate_mode]:
            print(f"note: sequential gating evaluates only '{args.gate_mode}' — a sweep "
                  f"would spend the queries it exists to save\n")
        modes = [args.gate_mode]
        result, sequential_run = evaluate_sequential(
            backend, queries, args.gate_mode, thresholds, ALPHA, args.sequential_seed,
            progress)
        results = {args.gate_mode: result}
    else:
        results = {mode: evaluate(backend, queries, mode, progress) for mode in modes}

    baseline = args.baseline_mode or modes[0]
    run = EvalRun(modes=results, baseline=baseline, sequential=sequential_run,
                  gate_mode=args.gate_mode, gate_policy=args.gate_policy)

    if not args.no_stats:
        add_intervals(results, args.bootstrap_iters)
        if len(modes) > 1:
            run.comparison = compare_modes(results, baseline, args.bootstrap_iters)
            run.design = design_of(results, args.gate_mode if args.gate else modes[-1],
                                   baseline)

    if args.gate:
        if args.gate_mode not in results:
            raise SystemExit(f"--gate-mode {args.gate_mode} is not among --modes {modes}")
        if args.gate_policy == "sequential":
            run.gate = gate_sequential(sequential_run)
        elif args.gate_policy == "point":
            run.gate = gate_point(results[args.gate_mode], thresholds)
        elif args.gate_policy == "ci-lower":
            run.gate = gate_ci_lower(results[args.gate_mode], thresholds)
        else:
            if not args.baseline_json:
                raise SystemExit("--gate-policy regression requires --baseline-json")
            recorded = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
            previous = recorded.get("modes", {}).get(args.gate_mode)
            if not previous:
                raise SystemExit(f"--baseline-json has no '{args.gate_mode}' mode")
            run.gate = gate_regression(results[args.gate_mode], previous["per_query"],
                                       thresholds, args.bootstrap_iters)

    print(report.render_console(run))
    if args.json:
        Path(args.json).write_text(json.dumps(run.as_dict(), ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(report.render_markdown(run), encoding="utf-8")
    return 0 if run.passed else 1


# --------------------------------------------------------------------------------------
# power
# --------------------------------------------------------------------------------------

def command_power(args) -> int:
    queries = load_gold(args.gold, args.queries_file, args.min_relevance)
    result = power_module.analyse(queries)
    print(power_module.render(result, markdown=False))
    if args.markdown:
        Path(args.markdown).write_text(power_module.render(result, markdown=True),
                                       encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------
# calibrate
# --------------------------------------------------------------------------------------

def command_calibrate(args) -> int:
    import random

    queries = load_gold(args.gold, args.queries_file, args.min_relevance)
    backend = make_backend(args)
    progress = progress_printer(args.quiet)

    records = []
    for index, gold in enumerate(queries, start=1):
        hits = backend.search(gold.key, args.mode)
        scores = [h.score for h in hits if h.score is not None]
        if len(scores) != len(hits):
            raise SystemExit("this backend returns hits without scores — calibration needs "
                             "them. Set --score-field to the right key.")
        relevant = next((i for i, h in enumerate(hits) if h.doc_id in gold.relevant), None)
        records.append({"scores": scores, "relevant_index": relevant})
        if progress:
            progress("calibrate", index, len(queries))

    shuffled = list(records)
    random.Random(args.split_seed).shuffle(shuffled)
    cut = round(len(shuffled) * args.fit_fraction)
    fitting, held_out = shuffled[:cut], shuffled[cut:]
    tune_cut = round(len(fitting) * args.temperature_fraction)
    tuning, calibration = fitting[:tune_cut], fitting[tune_cut:]

    def pairs(rows):
        return [(r["scores"], r["relevant_index"]) for r in rows
                if r["scores"] and r["relevant_index"] is not None]

    if args.temperature is None:
        # Coverage holds for any temperature fixed in advance, so choosing one costs no
        # validity — but only if the choice is made on data the quantile is not then fitted
        # on. Sharing a split breaks exchangeability, invisibly.
        sweep = []
        for temperature in TEMPERATURE_GRID:
            sizer = cf.AdaptiveSetSizer(args.alpha, temperature, args.max_k)
            fit = sizer.calibrate(pairs(tuning))
            sweep.append((temperature, fit.certified, fit.mean_k_on_calibration))
        viable = [row for row in sweep if row[1]]
        temperature = min(viable, key=lambda r: r[2])[0] if viable else 1.0
    else:
        temperature = args.temperature

    sizer = cf.AdaptiveSetSizer(args.alpha, temperature, args.max_k)
    coverage = sizer.calibrate(pairs(calibration))

    held = [r for r in held_out if r["scores"] and r["relevant_index"] is not None]
    sizes = [sizer.size(r["scores"]) for r in held]
    covered = sum(1 for r, k in zip(held, sizes) if r["relevant_index"] < k)

    def answerable(row):
        return (row["scores"] and row["relevant_index"] is not None
                and row["relevant_index"] < sizer.size(row["scores"]))

    def risk_at(rows, threshold):
        if not rows:
            return 0.0, 0
        bad = sum(1 for r in rows
                  if r["scores"] and r["scores"][0] >= threshold and not answerable(r))
        return bad / len(rows), len(rows)

    certificate = cf.risk_controlling_threshold(
        RISK_GRID, lambda t: risk_at(calibration, t), args.risk_alpha, args.delta,
        abstention_fn=lambda t: sum(1 for r in calibration
                                    if not r["scores"] or r["scores"][0] < t) / len(calibration))

    print()
    print("Calibration certificate")
    print()
    print(f"  splits                tune {len(tuning)} / calibrate {len(calibration)} "
          f"/ held out {len(held_out)}")
    print(f"  temperature           {temperature}")
    if coverage.certified:
        print(f"  coverage threshold    {coverage.threshold:.6f} "
              f"(promise: relevant passage present >= {1 - args.alpha:.0%})")
        if held:
            print(f"  held-out coverage     {covered / len(held):.1%} on {len(held)} queries")
            print(f"  held-out mean K       {sum(sizes) / len(sizes):.2f} passages")
    else:
        print(f"  NOT CERTIFIED         {coverage.n_calibration} calibration queries cannot "
              f"support alpha = {args.alpha}")
    print()
    print(f"  {certificate.statement()}")
    if certificate.degenerate:
        print("  This certificate answers nothing — valid, useless, and not worth shipping.")
    if certificate.blocked_by and certificate.blocked_by.get("queries_needed"):
        blocked = certificate.blocked_by
        print(f"  The walk stopped at {blocked['threshold']} (observed risk "
              f"{blocked['empirical_risk']:.1%}); proving it needs about "
              f"{blocked['queries_needed']:,} calibration queries.")
    print()

    if args.json:
        Path(args.json).write_text(json.dumps({
            "temperature": temperature,
            "splits": {"tuning": len(tuning), "calibration": len(calibration),
                       "held_out": len(held_out)},
            "coverage": coverage.as_dict(),
            "coverage_held_out": {"n": len(held),
                                  "coverage": covered / len(held) if held else None,
                                  "mean_k": sum(sizes) / len(sizes) if sizes else None},
            "risk": certificate.as_dict(),
        }, indent=2), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------
# audit
# --------------------------------------------------------------------------------------

def command_audit(args) -> int:
    metric_audit = audit_module.audit_metric(args.metric, args.value, args.queries,
                                             binary=args.binary)
    comparison = None
    if args.baseline is not None:
        comparison = audit_module.audit_comparison(args.metric, args.value, args.baseline,
                                                   args.queries, binary=args.binary)
    print()
    print(audit_module.render(metric_audit, comparison))
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"metric": metric_audit.as_dict(),
             "comparison": comparison.as_dict() if comparison else None},
            indent=2), encoding="utf-8")
    # Exit 1 when the reported comparison could not have been significant, so this is
    # usable as a check rather than only as a thing to read.
    return 1 if comparison is not None and not comparison.resolvable else 0


# --------------------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-eval-gate",
        description="Retrieval evaluation that reports what it can and cannot resolve.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser(
        "audit", help="what a published number supports — from the number alone")
    audit_parser.add_argument("-n", "--queries", type=int, required=True,
                              help="queries the reported figure was averaged over")
    audit_parser.add_argument("-m", "--metric", default="recall@5",
                              help="metric name; recall@k is inferred to be 0/1 per query")
    audit_parser.add_argument("-v", "--value", type=float, required=True,
                              help="the reported figure, in [0, 1]")
    audit_parser.add_argument("-b", "--baseline", type=float, default=None,
                              help="a baseline figure to audit the claimed lift against")
    binary_group = audit_parser.add_mutually_exclusive_group()
    binary_group.add_argument("--binary", dest="binary", action="store_true", default=None,
                              help="force per-query 0/1 treatment (exact binomial interval)")
    binary_group.add_argument("--graded", dest="binary", action="store_false",
                              help="force graded treatment (maximum-variance bound)")
    audit_parser.add_argument("--json", metavar="PATH")
    audit_parser.set_defaults(handler=command_audit)

    evaluate_parser = subparsers.add_parser(
        "eval", help="score a gold set, compare modes, and optionally gate")
    add_gold_args(evaluate_parser)
    add_backend_args(evaluate_parser)
    evaluate_parser.add_argument("--modes", default=DEFAULT_MODES,
                                 help="comma-separated retrieval modes to sweep")
    evaluate_parser.add_argument("--baseline-mode",
                                 help="mode the significance tests compare against")
    evaluate_parser.add_argument("--gate", action="store_true", help="exit 1 on breach")
    evaluate_parser.add_argument("--gate-mode", default=None)
    evaluate_parser.add_argument(
        "--gate-policy", default="point",
        choices=["point", "ci-lower", "regression", "sequential"])
    evaluate_parser.add_argument("--baseline-json", metavar="PATH",
                                 help="a previous --json result, for the regression policy")
    evaluate_parser.add_argument("--min-recall5", type=float, default=0.90)
    evaluate_parser.add_argument("--min-mrr10", type=float, default=0.85)
    evaluate_parser.add_argument("--min-ndcg10", type=float, default=0.85)
    evaluate_parser.add_argument("--bootstrap-iters", type=int, default=BOOTSTRAP_ITERS)
    evaluate_parser.add_argument("--sequential-seed", type=int, default=SEQUENTIAL_SEED)
    evaluate_parser.add_argument("--no-stats", action="store_true",
                                 help="point estimates only; skip intervals and tests")
    evaluate_parser.add_argument("--json", metavar="PATH")
    evaluate_parser.add_argument("--markdown", metavar="PATH")
    evaluate_parser.add_argument("--quiet", action="store_true")
    evaluate_parser.set_defaults(handler=command_eval)

    power_parser = subparsers.add_parser(
        "power", help="what this gold set can resolve, before anything runs")
    add_gold_args(power_parser)
    power_parser.add_argument("--json", metavar="PATH")
    power_parser.add_argument("--markdown", metavar="PATH")
    power_parser.set_defaults(handler=command_power)

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="certify an adaptive context size and an abstention threshold")
    add_gold_args(calibrate_parser)
    add_backend_args(calibrate_parser)
    calibrate_parser.add_argument("--mode", default="hybrid")
    calibrate_parser.add_argument("--alpha", type=float, default=0.10)
    calibrate_parser.add_argument("--risk-alpha", type=float, default=0.05)
    calibrate_parser.add_argument("--delta", type=float, default=0.05)
    calibrate_parser.add_argument("--temperature", type=float, default=None)
    calibrate_parser.add_argument("--max-k", type=int, default=12)
    calibrate_parser.add_argument("--fit-fraction", type=float, default=0.6)
    calibrate_parser.add_argument("--temperature-fraction", type=float, default=0.4)
    calibrate_parser.add_argument("--split-seed", type=int, default=20240917)
    calibrate_parser.add_argument("--json", metavar="PATH")
    calibrate_parser.add_argument("--quiet", action="store_true")
    calibrate_parser.set_defaults(handler=command_calibrate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "gate_mode", None) is None and hasattr(args, "modes"):
        args.gate_mode = [m.strip() for m in args.modes.split(",") if m.strip()][0]
    # Exit 1 means the gate found a problem with the system under test; exit 2 means the
    # tool could not run at all. A CI job should be able to tell those apart.
    try:
        return args.handler(args)
    except (BackendError, GoldSetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
