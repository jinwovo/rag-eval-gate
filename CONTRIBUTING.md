# Contributing

The one rule: **a guarantee ships with the test that counts how often it breaks.** This
package exists because evaluation numbers are routinely quoted without what makes them
claims. Code that adds a number has to meet that standard too.

## Checks

```bash
pip install -e ".[dev]"
pytest                          # 220 tests; SciPy cross-checks are skipped when it is absent
node docs/audit-math.test.mjs   # the browser page's arithmetic
```

CI runs the suite on Python 3.10 to 3.13.

## Adding a statistic

- Test it against a **closed form** where one exists, or against an **independent
  implementation** written inside the test (see the brute-force permutation reference).
- For anything that promises coverage or error control, add a **simulation** of the full
  calibrate-then-use cycle that counts violations. Include a **negative control** that
  shows the naive method failing, since that is what makes the guarantee worth having.
- **Zero dependencies** at runtime. If it needs SciPy, it is implemented here and
  cross-checked against SciPy in a test that skips without it.

## Commits and releases

Commit subjects follow `type(scope): what changed, and why it matters`, as in `git log`.
Releases are cut from full version tags. See [RELEASING.md](RELEASING.md).

## Issues

For a number you think is wrong, the most useful report gives the exact command, its
output, and why you expected something else: a closed form, a paper, or another tool.
