import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from blend import Blender, bhattacharyya_score, blend_distribution, kl_to_blend  # noqa: E402
from preprocess import normalize  # noqa: E402


def test_normalize_merges_origin_variants():
    assert normalize("Madagascar Vanilla") == "vanilla"
    assert normalize("Bourbon vanilla absolute") == "vanilla"
    assert normalize("Cedarwood") == "cedar"
    assert normalize("Mandarin orange") == "mandarin"
    assert normalize("Tuberose") == "tuberose"          # not merged into rose


def test_bhattacharyya_identical_is_one_and_far_is_small():
    mu, var = np.zeros(4), np.ones(4)
    assert abs(bhattacharyya_score(mu, var, mu, var) - 1.0) < 1e-9
    assert bhattacharyya_score(mu, var, mu + 10, var) < 1e-3


def test_gaussian_product_is_precision_weighted():
    mu_a, var_a = np.array([0.0]), np.array([1.0])
    mu_b, var_b = np.array([1.0]), np.array([1.0])
    mu, var, score, mode = blend_distribution(mu_a, var_a, mu_b, var_b)
    assert mode == "overlap"
    assert np.allclose(mu, 0.5) and np.allclose(var, 0.5)


def test_bridge_mode_when_far_apart():
    mu, var, score, mode = blend_distribution(np.zeros(2), np.full(2, 0.01), np.full(2, 5.0), np.full(2, 0.01))
    assert mode == "bridge"
    assert np.allclose(mu, 2.5) and np.allclose(var, 0.01)


def test_kl_zero_for_same_distribution():
    MU, VAR = np.array([[0.3, -1.0]]), np.array([[0.2, 0.5]])
    assert abs(kl_to_blend(MU, VAR, MU[0], VAR[0])[0]) < 1e-9


def test_recommend_excludes_inputs_and_penalizes_disliked():
    rng = np.random.default_rng(0)
    MU = rng.normal(size=(50, 4))
    LV = np.full((50, 4), np.log(1.0))
    notes = [{"rose"} if i % 2 else {"oud"} for i in range(50)]
    b = Blender(MU, LV, note_sets=notes)
    r = b.recommend(0, 1, k=5)
    assert 0 not in r["indices"] and 1 not in r["indices"] and len(r["indices"]) == 5
    r2 = b.recommend(0, 1, k=5, disliked=["oud"])
    n_oud = lambda idx: sum(1 for i in idx if i % 2 == 0)
    assert n_oud(r2["indices"]) < n_oud(r["indices"]) or n_oud(r["indices"]) == 0
