"""Checks every hand-written linear-algebra routine against a known answer or a library.

Run from the repository root:
    python -m pytest tests -v
"""
import os
import sys

import numpy as np
import pytest
from scipy.spatial import ConvexHull, Delaunay

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from geomtactics import (apply_homography, bowyer_watson, covariance, eig2x2_symmetric,  # noqa: E402
                         fit_homography, shape_metrics, shoelace_hull_area, triangle_area)

RNG = np.random.default_rng(2123)


def random_homography():
    H = np.eye(3) + RNG.normal(0, 0.2, (3, 3))
    H[2, :2] = RNG.normal(0, 0.002, 2)          # mild perspective
    return H / H[2, 2]


def test_homography_recovers_exact_matrix():
    H = random_homography()
    src = RNG.uniform(0, 100, (20, 2))
    dst = apply_homography(H, src)
    H_est, sv = fit_homography(src, dst)
    assert np.allclose(H_est, H, atol=1e-8)
    assert sv[-1] < 1e-8 * sv[0]               # exact data -> A has a null space


def test_homography_four_points_without_normalization():
    src = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], float)
    dst = src * np.array([1.05, 0.68])
    H, _ = fit_homography(src, dst, normalize=False)
    assert np.allclose(H, np.diag([1.05, 0.68, 1.0]), atol=1e-9)


def test_homography_least_squares_with_noise():
    H = random_homography()
    src = RNG.uniform(0, 100, (40, 2))
    dst = apply_homography(H, src) + RNG.normal(0, 0.05, (40, 2))
    H_est, _ = fit_homography(src, dst)
    err = np.linalg.norm(apply_homography(H_est, src) - apply_homography(H, src), axis=1)
    assert err.mean() < 0.05


@pytest.mark.parametrize("seed", range(20))
def test_eigen_matches_numpy(seed):
    P = np.random.default_rng(seed).normal(0, [15, 10], (10, 2))
    S = covariance(P)
    l1, l2, v1, v2 = eig2x2_symmetric(S)
    assert np.allclose([l1, l2], np.sort(np.linalg.eigvalsh(S))[::-1], atol=1e-10)
    assert np.allclose(S @ v1, l1 * v1, atol=1e-9)
    assert np.allclose(S @ v2, l2 * v2, atol=1e-9)
    assert np.isclose(l1 + l2, np.trace(S)) and np.isclose(l1 * l2, np.linalg.det(S))


def test_covariance_matches_numpy():
    P = RNG.normal(0, 5, (12, 2))
    assert np.allclose(covariance(P), np.cov(P.T, bias=True))


@pytest.mark.parametrize("seed", range(20))
def test_bowyer_watson_matches_scipy(seed):
    P = np.random.default_rng(seed).uniform(0, [105, 68], (10, 2))
    ours = {tuple(sorted(t)) for t in bowyer_watson(P)}
    ref = {tuple(sorted(t)) for t in Delaunay(P).simplices}
    assert ours == ref


@pytest.mark.parametrize("seed", range(10))
def test_triangle_areas_sum_to_hull(seed):
    P = np.random.default_rng(seed).uniform(0, [105, 68], (10, 2))
    tris = bowyer_watson(P)
    total = sum(triangle_area(*P[list(t)]) for t in tris)
    hull_area, hull = shoelace_hull_area(P)
    assert np.isclose(total, hull_area)
    assert np.isclose(hull_area, ConvexHull(P).volume)      # in 2-D, volume = area
    assert len(tris) == 2 * len(P) - 2 - len(hull)           # Euler count


def test_triangle_area_determinant():
    assert np.isclose(triangle_area((0, 0), (4, 0), (0, 3)), 6.0)


def test_worked_example_from_paper():
    """Mourinho's starters at Camp Nou, Section V-B of the paper."""
    P = np.array([[38.14, 13.00], [22.47, 22.65], [24.00, 44.11], [33.08, 57.13], [39.15, 41.96],
                  [43.82, 30.19], [58.10, 19.21], [50.57, 41.72], [51.34, 56.55], [65.67, 35.29]])
    m = shape_metrics(P)
    assert np.isclose(m["l1"], 204.02, atol=0.05) and np.isclose(m["l2"], 177.31, atol=0.05)
    assert m["ntri"] == 11
    assert np.isclose(m["tri_max"], 164.1, atol=0.2)
