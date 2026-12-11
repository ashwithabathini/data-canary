"""Sequential Probability Ratio Test (Wald) for a Bernoulli defect rate.

Netflix's constraint was decision speed: traditional canary analysis
needs 30-60 minutes, they had one ~10-minute data cycle. SPRT is the
classic answer -- it stops as soon as evidence crosses a boundary, so
clear-cut regressions are caught on far fewer samples than a
fixed-horizon test with the same error rates.
"""
import numpy as np
from scipy import stats


class BernoulliSPRT:
    """H0: defect rate = p0 (healthy) vs H1: defect rate = p1 (regressed)."""

    def __init__(self, p0, p1, alpha=0.05, beta=0.05):
        assert 0 < p0 < p1 < 1
        self.p0, self.p1, self.alpha, self.beta = p0, p1, alpha, beta
        self.upper = np.log((1 - beta) / alpha)   # accept H1 above this
        self.lower = np.log(beta / (1 - alpha))   # accept H0 below this
        self.llr = 0.0
        self.n = 0
        self.decision = None  # "H0" | "H1" | None

    def update(self, defect: bool):
        if self.decision:
            return self.decision
        self.n += 1
        self.llr += (np.log(self.p1 / self.p0) if defect
                     else np.log((1 - self.p1) / (1 - self.p0)))
        if self.llr >= self.upper:
            self.decision = "H1"
        elif self.llr <= self.lower:
            self.decision = "H0"
        return self.decision

    def run_stream(self, defects, max_n=100000):
        for d in defects[:max_n]:
            if self.update(bool(d)):
                break
        return self.decision, self.n


def fixed_horizon_n(p0, p1, alpha=0.05, beta=0.05):
    """Sample size for a one-sided fixed-horizon proportion test (normal approx),
    matching the SPRT's alpha/beta."""
    z_a = stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(1 - beta)
    num = (z_a * np.sqrt(p0 * (1 - p0)) + z_b * np.sqrt(p1 * (1 - p1))) ** 2
    return int(np.ceil(num / (p1 - p0) ** 2))


def simulate(p_true, p0=0.01, p1=0.02, alpha=0.05, beta=0.05,
             trials=2000, seed=42):
    """Monte-Carlo ASN (average sample number) and error rates at p_true."""
    rng = np.random.default_rng(seed)
    ns, decisions = [], []
    for _ in range(trials):
        sprt = BernoulliSPRT(p0, p1, alpha, beta)
        # generate in chunks; defect streams are cheap
        while sprt.decision is None and sprt.n < 200000:
            chunk = rng.random(512) < p_true
            sprt.run_stream(chunk)
        ns.append(sprt.n)
        decisions.append(sprt.decision)
    ns = np.array(ns)
    return {
        "p_true": p_true, "trials": trials,
        "asn_mean": float(ns.mean()), "asn_median": float(np.median(ns)),
        "asn_p90": float(np.percentile(ns, 90)),
        "frac_H1": float(np.mean([d == "H1" for d in decisions])),
        "fixed_n": fixed_horizon_n(p0, p1, alpha, beta),
    }
