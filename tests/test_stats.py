import numpy as np
import pytest

from vla_audit import stats


def test_wilson_matches_known_value():
    # 485/500 = 0.97 -> Wilson 95% approx (0.951, 0.982)
    lo, hi = stats.wilson_ci(485, 500)
    assert lo == pytest.approx(0.9510, abs=1e-3)
    assert hi == pytest.approx(0.9817, abs=1e-3)


def test_wilson_edges():
    assert stats.wilson_ci(0, 50)[0] == 0.0
    assert stats.wilson_ci(50, 50)[1] == 1.0
    assert stats.wilson_ci(0, 0) == (0.0, 1.0)


def test_clopper_pearson_contains_wilson_centre():
    lo, hi = stats.clopper_pearson_ci(10, 20)
    assert lo < 0.5 < hi


def test_power_round_trip():
    n = stats.required_episodes(0.90, 0.95)
    mdd = stats.min_detectable_difference(0.90, n)
    assert mdd == pytest.approx(0.05, abs=0.005)


def test_mcnemar_identical_vectors():
    a = np.array([1, 0, 1, 1, 0], bool)
    r = stats.mcnemar_exact(a, a)
    assert r["p_value"] == 1.0 and r["delta"] == 0.0


def test_mi_perfect_and_independent():
    perfect = np.eye(10) * 50
    assert stats.normalized_mi(perfect, miller_madow=False) == pytest.approx(1.0)
    # language-blind: every instruction yields the same outcome distribution
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(12))
    blind = np.tile(probs * 50, (10, 1))
    assert stats.normalized_mi(blind, miller_madow=False) == pytest.approx(0.0, abs=1e-9)


def test_miller_madow_reduces_small_sample_bias():
    rng = np.random.default_rng(1)
    # independent instruction/outcome, small n -> plug-in MI is biased upward
    est_plain, est_mm = [], []
    for _ in range(200):
        x = rng.integers(0, 10, 100)
        y = rng.integers(0, 12, 100)
        c = np.zeros((10, 12))
        np.add.at(c, (x, y), 1)
        est_plain.append(stats.mutual_information(c, miller_madow=False))
        est_mm.append(stats.mutual_information(c, miller_madow=True))
    assert np.mean(est_mm) < np.mean(est_plain)


def test_cluster_bootstrap_ci_contains_estimate():
    clusters = [np.array([1, 1, 0]), np.array([1, 0, 0]), np.array([1, 1, 1])] * 10
    res = stats.cluster_bootstrap(clusters, lambda cs: np.mean(np.concatenate(cs)), n_boot=500)
    assert res.lo <= res.estimate <= res.hi


def test_first_divergence_step():
    a = np.zeros((10, 7))
    b = np.zeros((10, 7))
    b[4:] = 1.0
    assert stats.first_divergence_step(a, b, threshold=0.5) == 4
    assert stats.first_divergence_step(a, a, threshold=0.5) is None


def test_noise_floor_threshold():
    rng = np.random.default_rng(0)
    pairs = [(rng.normal(0, 0.01, (20, 7)), rng.normal(0, 0.01, (20, 7))) for _ in range(5)]
    thr = stats.noise_floor_threshold(pairs)
    assert 0 < thr < 0.1


def test_cohens_kappa():
    assert stats.cohens_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert stats.cohens_kappa(list("abab"), list("baba")) < 0
