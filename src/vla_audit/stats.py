"""Statistics for policy evaluation.

Everything here is pure numpy/scipy so it can be unit-tested without a simulator.

Conventions
-----------
* Success counts are (k successes out of n episodes).
* A confusion matrix ``C`` has rows = instructed task, columns = achieved outcome.
  Outcome columns are the task goals plus two extra columns, "none" and "multiple".
* Episodes are clustered by initial state (LIBERO uses 50 fixed init states per task),
  so the bootstrap resamples *init states*, not individual episodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats as sps

# ---------------------------------------------------------------------------
# Binomial intervals
# ---------------------------------------------------------------------------


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal (Wald) interval because success rates in LIBERO
    sit near 0 or 1, where Wald intervals are badly miscalibrated.
    """
    if n == 0:
        return (0.0, 1.0)
    z = sps.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (float(lo), float(hi))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (conservative) binomial interval. Reported alongside Wilson as a check."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else sps.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else sps.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return (float(lo), float(hi))


# ---------------------------------------------------------------------------
# Power analysis
# ---------------------------------------------------------------------------


def min_detectable_difference(
    p_base: float, n_per_arm: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest improvement over ``p_base`` an unpaired two-proportion z-test
    detects with the given power, at ``n_per_arm`` episodes per policy.

    Solved numerically because the variance depends on the unknown second rate.
    """
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)

    def required_n(delta: float) -> float:
        p2 = min(p_base + delta, 1 - 1e-9)
        pbar = (p_base + p2) / 2
        num = z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(
            p_base * (1 - p_base) + p2 * (1 - p2)
        )
        return (num / delta) ** 2

    lo, hi = 1e-6, 1 - p_base - 1e-9
    if hi <= lo or required_n(hi) > n_per_arm:
        return float("nan")  # not detectable even at the ceiling
    for _ in range(100):
        mid = (lo + hi) / 2
        if required_n(mid) > n_per_arm:
            lo = mid
        else:
            hi = mid
    return hi


def required_episodes(
    p1: float, p2: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Episodes per policy needed to tell success rates p1 and p2 apart (unpaired)."""
    z_a = sps.norm.ppf(1 - alpha / 2)
    z_b = sps.norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = z_a * np.sqrt(2 * pbar * (1 - pbar)) + z_b * np.sqrt(
        p1 * (1 - p1) + p2 * (1 - p2)
    )
    return int(np.ceil((num / abs(p1 - p2)) ** 2))


# ---------------------------------------------------------------------------
# Paired comparison (same init states, two conditions)
# ---------------------------------------------------------------------------


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact McNemar test for paired binary outcomes.

    ``a`` and ``b`` are success vectors over the *same* episodes (same init
    state and seed), e.g. original vs. paraphrased instruction.
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired vectors must have equal shape")
    n10 = int(np.sum(a & ~b))  # a succeeds, b fails
    n01 = int(np.sum(~a & b))
    m = n10 + n01
    p = 1.0 if m == 0 else float(sps.binomtest(n10, m, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "delta": (n01 - n10) / len(a), "p_value": p}


# ---------------------------------------------------------------------------
# Information-theoretic language-sensitivity
# ---------------------------------------------------------------------------


def _entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mutual_information(counts: np.ndarray, miller_madow: bool = True) -> float:
    """I(instruction; outcome) in bits from a count matrix (rows=instruction).

    Uses the plug-in estimator with an optional Miller-Madow bias correction.
    The plug-in estimate is biased upward for small samples, which matters
    because a language-blind policy should score ~0 and we must not
    manufacture spurious sensitivity.
    """
    c = np.asarray(counts, dtype=float)
    n = c.sum()
    if n == 0:
        return 0.0
    pxy = c / n
    px = pxy.sum(1)
    py = pxy.sum(0)
    mi = _entropy_bits(px) + _entropy_bits(py) - _entropy_bits(pxy.ravel())
    if miller_madow:
        kx = int((px > 0).sum())
        ky = int((py > 0).sum())
        kxy = int((pxy > 0).sum())
        # Plug-in entropy underestimates H by ~(k-1)/(2n ln2), so each
        # corrected H adds that term. MI = Hx + Hy - Hxy, hence:
        mi += ((kx - 1) + (ky - 1) - (kxy - 1)) / (2 * n * np.log(2))
    return max(0.0, float(mi))


def normalized_mi(counts: np.ndarray, miller_madow: bool = True) -> float:
    """MI divided by H(instruction): 1 = outcome fully determined by instruction,
    0 = outcome independent of instruction. With uniform instructions over 10
    tasks the denominator is log2(10)."""
    c = np.asarray(counts, dtype=float)
    px = c.sum(1) / c.sum()
    hx = _entropy_bits(px)
    return 0.0 if hx == 0 else mutual_information(c, miller_madow) / hx


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------


@dataclass
class BootstrapResult:
    estimate: float
    lo: float
    hi: float
    samples: np.ndarray


def cluster_bootstrap(
    clusters: list,
    statistic,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap resampling whole clusters (e.g. init states).

    ``clusters`` is a list of per-cluster records; ``statistic`` maps a list
    of clusters to a float.
    """
    rng = np.random.default_rng(seed)
    est = float(statistic(clusters))
    m = len(clusters)
    samples = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        samples[b] = statistic([clusters[i] for i in idx])
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(est, float(lo), float(hi), samples)


# ---------------------------------------------------------------------------
# Action divergence
# ---------------------------------------------------------------------------


def first_divergence_step(
    actions_a: np.ndarray, actions_b: np.ndarray, threshold: float
) -> int | None:
    """First timestep where ||a_t - b_t||_2 exceeds ``threshold``.

    Both rollouts must start from the same init state with the same policy
    noise seed, so before divergence the simulator states are identical and
    the only difference is the instruction. Returns None if they never
    diverge within the shorter rollout.
    """
    a = np.asarray(actions_a, dtype=float)
    b = np.asarray(actions_b, dtype=float)
    t = min(len(a), len(b))
    d = np.linalg.norm(a[:t] - b[:t], axis=-1)
    idx = np.flatnonzero(d > threshold)
    return int(idx[0]) if idx.size else None


def noise_floor_threshold(
    pairs_same_instruction: list[tuple[np.ndarray, np.ndarray]], q: float = 0.99
) -> float:
    """Calibrate the divergence threshold from pairs that share the instruction
    but use different policy noise seeds: the q-quantile of the per-step action
    distance over the first few steps. A step counts as a 'language-driven'
    divergence only if it exceeds what sampling noise alone produces.
    """
    ds = []
    for a, b in pairs_same_instruction:
        t = min(len(a), len(b))
        ds.append(np.linalg.norm(np.asarray(a[:t]) - np.asarray(b[:t]), axis=-1))
    return float(np.quantile(np.concatenate(ds), q))


# ---------------------------------------------------------------------------
# Inter-rater agreement for the failure taxonomy
# ---------------------------------------------------------------------------


def cohens_kappa(r1: list, r2: list) -> float:
    r1 = np.asarray(r1)
    r2 = np.asarray(r2)
    labels = np.union1d(r1, r2)
    po = float(np.mean(r1 == r2))
    pe = sum(float(np.mean(r1 == lab)) * float(np.mean(r2 == lab)) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
