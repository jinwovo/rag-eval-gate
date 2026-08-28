/* Checks the browser arithmetic against the values the Python implementation produces.
 *
 * The page makes claims about someone else's published numbers, so its own numbers had
 * better be right. Every expected value below is either a closed form or an output of
 * `rag_eval_gate`, not a figure this file made up to agree with itself.
 *
 * Run: node docs/audit-math.test.mjs
 */
import assert from "node:assert/strict";
import { betainc, clopperPearson, normInv, floorP, looksBinary,
         differingBounds, requiredQueries, Z95, Z80 } from "./audit-math.js";

let passed = 0;
const check = (name, fn) => {
  try { fn(); passed++; }
  catch (error) {
    console.error(`FAIL  ${name}\n      ${error.message}`);
    process.exitCode = 1;
  }
};
const close = (got, want, tol, what) =>
  assert.ok(Math.abs(got - want) <= tol, `${what}: got ${got}, want ${want} (+/-${tol})`);

// --- special functions ------------------------------------------------------------------

check("betainc is the Beta CDF, and Beta(1,1) is uniform", () => {
  for (const x of [0.01, 0.25, 0.5, 0.9, 0.999]) close(betainc(1, 1, x), x, 1e-12, `I_${x}(1,1)`);
  assert.equal(betainc(2, 3, 0), 0);
  assert.equal(betainc(2, 3, 1), 1);
});

check("betainc obeys the reflection identity", () => {
  for (const [a, b, x] of [[0.5, 0.5, 0.3], [2, 3, 0.7], [12, 4, 0.55], [1, 30, 0.02]])
    close(betainc(a, b, x), 1 - betainc(b, a, 1 - x), 1e-11, `I_${x}(${a},${b})`);
});

check("normInv matches the standard quantiles", () => {
  close(normInv(0.975), 1.959963985, 1e-6, "z_0.975");
  close(normInv(0.80), 0.841621234, 1e-6, "z_0.80");
  close(normInv(0.5), 0, 1e-9, "z_0.5");
  close(Z95, 1.959963985, 1e-6, "Z95");
  close(Z80, 0.841621234, 1e-6, "Z80");
});

// --- exact binomial interval --------------------------------------------------------------

check("clopperPearson at k = n matches the closed form (alpha/2)^(1/n)", () => {
  // The number the whole page exists to show: a perfect score on ten queries is [0.69, 1].
  const [lo, hi] = clopperPearson(10, 10);
  close(lo, Math.pow(0.025, 1 / 10), 1e-9, "lower at 10/10");
  close(lo, 0.69150, 1e-4, "lower at 10/10");
  assert.equal(hi, 1);
});

check("clopperPearson matches scipy's binomtest values", () => {
  // From scipy.stats.binomtest(k, n).proportion_ci(method="exact"), via rag_eval_gate.
  const cases = [
    [7, 10, 0.347547, 0.933260],
    [9, 10, 0.554984, 0.997471],
    [0, 5, 0.0, 0.521824],
    [300, 1000, 0.271721, 0.329462],
  ];
  for (const [k, n, wantLo, wantHi] of cases) {
    const [lo, hi] = clopperPearson(k, n);
    close(lo, wantLo, 1e-5, `lower at ${k}/${n}`);
    close(hi, wantHi, 1e-5, `upper at ${k}/${n}`);
  }
});

check("clopperPearson is mirrored at the boundaries", () => {
  const [lo, hi] = clopperPearson(0, 10);
  assert.equal(lo, 0);
  close(hi, 1 - Math.pow(0.025, 1 / 10), 1e-9, "upper at 0/10");
});

check("the interval narrows as the sample grows", () => {
  const small = clopperPearson(7, 10), large = clopperPearson(700, 1000);
  assert.ok(large[1] - large[0] < small[1] - small[0]);
});

// --- p-value floor -------------------------------------------------------------------------

check("floorP is 2 / 2^k", () => {
  assert.equal(floorP(0), 1);
  assert.equal(floorP(1), 1);
  close(floorP(2), 0.5, 1e-12, "k=2");
  close(floorP(3), 0.25, 1e-12, "k=3");
  close(floorP(6), 0.03125, 1e-12, "k=6");
  close(floorP(10), 2 / 1024, 1e-12, "k=10");
});

check("six differing queries is the first that can clear 0.05", () => {
  assert.ok(floorP(5) >= 0.05);
  assert.ok(floorP(6) < 0.05);
});

// --- how many queries differ ----------------------------------------------------------------

check("a perfect score pins the differing count exactly", () => {
  // 10/10 against 7/10: the three the baseline missed, and nothing else can vary.
  const { kMin, kMax, determined } = differingBounds(1.0, 0.7, 10, true);
  assert.equal(kMin, 3);
  assert.equal(kMax, 3);
  assert.equal(determined, true);
  close(floorP(kMax), 0.25, 1e-12, "floor at k=3");
});

check("without a perfect score the count is only bounded", () => {
  // 8/10 against 7/10: the winner can be ahead on 1, 3 or 5 queries.
  const { kMin, kMax, determined } = differingBounds(0.8, 0.7, 10, true);
  assert.equal(kMin, 1);
  assert.equal(kMax, 5);
  assert.equal(determined, false);
});

check("identical means still allow disagreement", () => {
  const { kMin, kMax } = differingBounds(0.5, 0.5, 10, true);
  assert.equal(kMin, 0);
  assert.equal(kMax, 10);
});

check("a graded metric bounds the count from the delta alone", () => {
  // Each differing query moves the mean by at most 1/n.
  const { kMin, kMax, determined } = differingBounds(0.523, 0.498, 300, false);
  assert.equal(kMin, Math.ceil(0.025 * 300));   // 8
  assert.equal(kMax, 300);
  assert.equal(determined, false);
});

check("the bounds are symmetric under swapping the two systems", () => {
  const forward = differingBounds(0.9, 0.6, 20, true);
  const backward = differingBounds(0.6, 0.9, 20, true);
  assert.equal(forward.kMin, backward.kMin);
  assert.equal(forward.kMax, backward.kMax);
});

// --- inference about the sample size ---------------------------------------------------------

check("looksBinary recognises a clean success count", () => {
  assert.equal(looksBinary(0.7, 10), true);
  assert.equal(looksBinary(1.0, 10), true);
  assert.equal(looksBinary(0.523, 300), false);
  assert.equal(looksBinary(0.95, 10), false);   // 9.5 successes is not a thing
});

check("requiredQueries matches the closed form", () => {
  const want = Math.ceil(Math.pow((Z95 + Z80) * 0.3 / 0.05, 2));
  assert.equal(requiredQueries(0.05, 0.3), want);
  assert.ok(requiredQueries(0.2, 0.3) < requiredQueries(0.05, 0.3));
  assert.equal(requiredQueries(0, 0.3), null);
  assert.equal(requiredQueries(0.1, 0), null);
});

check("the headline example reproduces end to end", () => {
  // Recall@5 = 1.00 on 10 queries against a 0.70 baseline — the audit the README leads with.
  const [lo, hi] = clopperPearson(10, 10);
  close(lo, 0.6915, 1e-4, "interval lower bound");
  assert.equal(hi, 1);
  const { kMax, determined } = differingBounds(1.0, 0.7, 10, true);
  assert.equal(determined, true);
  close(floorP(kMax), 0.25, 1e-12, "p-value floor");
  assert.ok(floorP(kMax) >= 0.05, "the comparison must be unresolvable");
  // Paired 0/1 differences: Var(d) = k/n - delta^2 = 3/10 - 0.09.
  const sd = Math.sqrt(3 / 10 - 0.3 * 0.3);
  assert.equal(requiredQueries(0.3, sd), 19);
});

console.log(`${passed} checks passed`);
