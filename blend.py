"""Core blending logic shared by evaluation and the API server.

Each perfume i is a diagonal Gaussian q_i = N(mu_i, diag(var_i)) in the VAE latent space.

Overlap mode  : blend = normalized product q_A * q_B
                var* = 1 / (1/var_A + 1/var_B),  mu* = var* (mu_A/var_A + mu_B/var_B)
Bridge mode   : used when the two clouds barely overlap.
                mu* = (mu_A + mu_B) / 2,  var* = (var_A + var_B) / 2
Overlap score : per-dimension geometric mean of the Bhattacharyya coefficient, in [0, 1].
Ranking       : KL(q_c || blend) (lower is better), plus dislike penalty, then MMR re-ranking for diversity.
"""
from __future__ import annotations

import numpy as np

BRIDGE_THRESHOLD = 0.02     # overlap score below this -> bridge mode (~25th percentile of random pairs, see eval)
DISLIKE_PENALTY = 6.0       # added to KL per disliked note
MMR_LAMBDA = 0.85
POOL = 15


def bhattacharyya_score(mu_a, var_a, mu_b, var_b):
    """Geometric mean over dimensions of the per-dimension Bhattacharyya coefficient."""
    var_m = 0.5 * (var_a + var_b)
    db = 0.125 * (mu_a - mu_b) ** 2 / var_m + 0.5 * np.log(var_m / np.sqrt(var_a * var_b))
    return float(np.exp(-db.mean()))


def blend_distribution(mu_a, var_a, mu_b, var_b):
    score = bhattacharyya_score(mu_a, var_a, mu_b, var_b)
    if score >= BRIDGE_THRESHOLD:
        var = 1.0 / (1.0 / var_a + 1.0 / var_b)
        mu = var * (mu_a / var_a + mu_b / var_b)
        mode = "overlap"
    else:
        mu = 0.5 * (mu_a + mu_b)
        var = 0.5 * (var_a + var_b)
        mode = "bridge"
    return mu, var, score, mode


def kl_to_blend(MU, VAR, mu_b, var_b):
    """KL(q_c || blend) for every candidate c. MU, VAR: (n, d)."""
    return 0.5 * np.sum(np.log(var_b / VAR) + (VAR + (MU - mu_b) ** 2) / var_b - 1.0, axis=1)


def match_percent(kl, d):
    return np.clip(100.0 * np.exp(-kl / (6.0 * d)), 0, 100)   # display heuristic


def mmr_select(cand_idx, relevance, MU, k, lam=MMR_LAMBDA, group_keys=None):
    """Maximal Marginal Relevance on latent means. relevance: higher is better."""
    chosen = []
    cand = list(cand_idx)
    rel = dict(zip(cand_idx, relevance))
    M = MU[cand]
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    pos = {c: i for i, c in enumerate(cand)}
    used_groups = set()
    while cand and len(chosen) < k:
        best, best_val = None, -np.inf
        for c in cand:
            sim = 0.0
            if chosen:
                sim = max(float(M[pos[c]] @ M[pos[s]]) for s in chosen)
            val = lam * rel[c] - (1 - lam) * sim
            if group_keys is not None and group_keys[c] in used_groups:
                val -= 1.0      # same brand + product line already shown
            if val > best_val:
                best, best_val = c, val
        chosen.append(best)
        if group_keys is not None:
            used_groups.add(group_keys[best])
        cand.remove(best)
    return chosen


class Blender:
    def __init__(self, MU, LOGVAR, note_sets=None, group_keys=None):
        self.MU = MU.astype(np.float64)
        self.VAR = np.exp(LOGVAR.astype(np.float64))
        self.d = MU.shape[1]
        self.note_sets = note_sets          # list[set[str]] per perfume, for dislike filter
        self.group_keys = group_keys

    def recommend(self, a, b, k=5, disliked=(), candidate_mask=None, diversify=True, exclude=()):
        mu, var, score, mode = blend_distribution(self.MU[a], self.VAR[a], self.MU[b], self.VAR[b])
        kl = kl_to_blend(self.MU, self.VAR, mu, var)
        if disliked and self.note_sets is not None:
            dis = set(disliked)
            pen = np.array([len(s & dis) for s in self.note_sets], dtype=np.float64)
            kl = kl + DISLIKE_PENALTY * pen
        kl[[a, b]] = np.inf
        if len(exclude):
            kl[list(exclude)] = np.inf     # other editions of the input perfumes
        if candidate_mask is not None:
            kl = np.where(candidate_mask, kl, np.inf)
        pool = np.argsort(kl)[:POOL if diversify else k]
        if diversify:
            rel = -kl[pool]
            rel = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
            top = mmr_select(list(pool), rel, self.MU, k, group_keys=self.group_keys)
        else:
            top = list(pool[:k])
        return {
            "mode": mode, "overlapScore": score, "blendedMean": mu, "blendedVariance": var,
            "indices": top, "kl": [float(kl[i]) for i in top],
            "matchPercent": [float(match_percent(kl[i], self.d)) for i in top],
        }
