/* Statistics for the audit page, ported from rag_eval_gate/stats.py and audit.py.
 *
 * Kept in its own file so it can be tested: `node audit-math.test.mjs` checks it against the
 * values the Python implementation produces. A browser page whose arithmetic nobody verified
 * would be a poor advertisement for a tool whose whole argument is that arithmetic should be
 * verified.
 */
// ---------------------------------------------------------------------------------------
// The statistics. Ported from rag_eval_gate/stats.py so the page and the tool agree.
// ---------------------------------------------------------------------------------------

// Regularized incomplete beta, via the modified Lentz continued fraction.
function betacf(a, b, x) {
  const tiny = 1e-30, eps = 3e-16, maxIter = 300;
  const qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < tiny) d = tiny;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let num = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + num * d; c = 1 + num / c;
    if (Math.abs(d) < tiny) d = tiny;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d; h *= d * c;
    num = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + num * d; c = 1 + num / c;
    if (Math.abs(d) < tiny) d = tiny;
    if (Math.abs(c) < tiny) c = tiny;
    d = 1 / d;
    const delta = d * c;
    h *= delta;
    if (Math.abs(delta - 1) < eps) break;
  }
  return h;
}

// Lanczos log-gamma, needed by the beta front factor.
function lgamma(z) {
  const g = [676.5203681218851, -1259.1392167224028, 771.32342877765313,
             -176.61502916214059, 12.507343278686905, -0.13857109526572012,
             9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < g.length; i++) x += g[i] / (z + i + 1);
  const t = z + g.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betainc(a, b, x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const front = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b)
                         + a * Math.log(x) + b * Math.log1p(-x));
  return x < (a + 1) / (a + b + 2)
    ? front * betacf(a, b, x) / a
    : 1 - front * betacf(b, a, 1 - x) / b;
}

function betaPpf(p, a, b) {
  if (p <= 0) return 0;
  if (p >= 1) return 1;
  let lo = 0, hi = 1;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (betainc(a, b, mid) < p) lo = mid; else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return (lo + hi) / 2;
}

// Exact binomial interval. At k = n the lower bound is (alpha/2)^(1/n).
function clopperPearson(k, n, alpha = 0.05) {
  const lo = k === 0 ? 0 : betaPpf(alpha / 2, k, n - k + 1);
  const hi = k === n ? 1 : betaPpf(1 - alpha / 2, k + 1, n - k);
  return [lo, hi];
}

// Acklam's rational approximation to the standard normal quantile.
function normInv(p) {
  const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
  const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01];
  const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
  const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00];
  const pLow = 0.02425, pHigh = 1 - pLow;
  let q, r;
  if (p < pLow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
           ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
  }
  if (p > pHigh) {
    q = Math.sqrt(-2 * Math.log(1 - p));
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
            ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1);
  }
  q = p - 0.5; r = q * q;
  return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
         (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1);
}

const Z95 = normInv(0.975), Z80 = normInv(0.80);

// Smallest two-sided p a sign-flip test on k differing pairs can return.
const floorP = k => (k <= 0 ? 1 : Math.min(1, Math.pow(2, 1 - k)));

const looksBinary = (v, n) => Math.abs(v * n - Math.round(v * n)) < 1e-6 * Math.max(1, n);

// How many queries must differ, from the two means alone.
function differingBounds(value, baseline, n, binary) {
  if (binary) {
    const a = Math.round(value * n), b = Math.round(baseline * n);
    const lowD1 = Math.max(0, a - b), highD1 = Math.min(a, n - b);
    const kMin = 2 * lowD1 - (a - b), kMax = 2 * highD1 - (a - b);
    return { kMin, kMax, determined: kMin === kMax };
  }
  return { kMin: Math.ceil(Math.abs(value - baseline) * n), kMax: n, determined: false };
}

function requiredQueries(effect, sd) {
  if (!(effect > 0) || !(sd > 0)) return null;
  return Math.max(2, Math.ceil(Math.pow((Z95 + Z80) * sd / effect, 2)));
}

// Both a browser global and a module export, so the page can use a plain <script> tag and
// the test can import it without a build step.
const AuditMath = { betacf, lgamma, betainc, betaPpf, clopperPearson, normInv,
                    floorP, looksBinary, differingBounds, requiredQueries, Z95, Z80 };
if (typeof window !== "undefined") window.AuditMath = AuditMath;
export default AuditMath;
export { betainc, betaPpf, clopperPearson, normInv, floorP, looksBinary,
         differingBounds, requiredQueries, Z95, Z80 };
