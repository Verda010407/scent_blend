"""Step 3. Offline evaluation.

Main accords are NOT used for training, so they serve as independent labels.
For random pairs (A, B) that share at least one of their top-3 accords, each method recommends 5 perfumes.

Metrics (over recommendations that have accords):
  Hit@5       share of recommended perfumes whose top-3 accords include >= 1 accord shared by A and B
  Coverage@5  average share of the A-and-B shared accords that appear in a recommendation's top-3 accords
  Both@5      share of recommended perfumes that share >= 1 note with A AND >= 1 note with B

Methods:
  random            random perfumes
  note_intersection count of notes shared with (notes(A) & notes(B)), tie-break by union overlap
  jaccard_min       min(Jaccard(c, A), Jaccard(c, B))  (similar to both)
  vae_mean_midpoint Euclidean distance to the midpoint of the two latent means (point, not distribution)
  vae_blend         Gaussian-product blend + KL ranking (proposed, no diversity re-ranking)
  vae_blend_mmr     proposed + MMR diversity re-ranking (what the app uses)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import Blender, bhattacharyya_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RES = ROOT / "results"
N_PAIRS = 1500
K = 5
SEED = 7


def load():
    perf = pd.read_parquet(PROC / "perfumes.parquet")
    X = np.load(PROC / "X.npy")
    V = X.shape[1] // 3
    notes_bin = (X[:, :V] + X[:, V:2 * V] + X[:, 2 * V:]) > 0
    top3 = perf["mainAccords"].map(lambda L: set(list(L)[:3]))
    return perf, notes_bin, top3


def make_pairs(top3, has_acc, rng):
    idx = np.where(has_acc)[0]
    pairs = []
    while len(pairs) < N_PAIRS:
        a, b = rng.choice(idx, 2, replace=False)
        if top3[a] & top3[b]:
            pairs.append((a, b))
    return pairs


def metrics(recs, a, b, top3, notes_bin):
    shared = top3[a] & top3[b]
    hits, cov, both = [], [], []
    for c in recs:
        acc = top3[c]
        hits.append(len(acc & shared) > 0)
        cov.append(len(acc & shared) / len(shared))
        both.append(bool((notes_bin[c] & notes_bin[a]).any() and (notes_bin[c] & notes_bin[b]).any()))
    return np.mean(hits), np.mean(cov), np.mean(both)


def run_methods(perf, notes_bin, top3, mu, logvar, pairs, has_acc, methods=None):
    rng = np.random.default_rng(SEED)
    N = notes_bin.astype(np.float32)
    sizes = N.sum(1)
    group = (perf["brand"].str.lower() + "|" + perf["name"].str.lower().str.split().str[0]).tolist()
    blender = Blender(mu, logvar, group_keys=group)
    cand_mask = has_acc
    out = {}
    all_methods = methods or ["random", "note_intersection", "jaccard_min", "vae_mean_midpoint",
                              "vae_blend", "vae_blend_mmr"]
    for m in all_methods:
        scores = []
        for a, b in pairs:
            if m == "random":
                pool = np.where(cand_mask)[0]
                recs = rng.choice(pool[(pool != a) & (pool != b)], K, replace=False)
            elif m in ("note_intersection", "jaccard_min"):
                ia, ib = N @ N[a], N @ N[b]
                if m == "note_intersection":
                    inter_ab = N[a] * N[b]
                    s = (N @ inter_ab) * 100 + ia + ib
                else:
                    ja = ia / (sizes + sizes[a] - ia + 1e-9)
                    jb = ib / (sizes + sizes[b] - ib + 1e-9)
                    s = np.minimum(ja, jb) + 1e-3 * (ja + jb)
                s = np.where(cand_mask, s, -np.inf)
                s[[a, b]] = -np.inf
                recs = np.argsort(-s)[:K]
            elif m == "vae_mean_midpoint":
                mid = 0.5 * (mu[a] + mu[b])
                dist = np.linalg.norm(mu - mid, axis=1)
                dist = np.where(cand_mask, dist, np.inf)
                dist[[a, b]] = np.inf
                recs = np.argsort(dist)[:K]
            else:
                r = blender.recommend(a, b, k=K, candidate_mask=cand_mask, diversify=(m == "vae_blend_mmr"))
                recs = r["indices"]
            scores.append(metrics(recs, a, b, top3, notes_bin))
        s = np.array(scores)
        se = s.std(axis=0, ddof=1) / np.sqrt(len(s))
        out[m] = {"hit@5": float(s[:, 0].mean()), "coverage@5": float(s[:, 1].mean()),
                  "both@5": float(s[:, 2].mean()), "hit@5_se": float(se[0]), "coverage@5_se": float(se[1])}
        print(f"  {m:20s} hit@5={out[m]['hit@5']:.3f}±{out[m]['hit@5_se']:.3f} cov@5={out[m]['coverage@5']:.3f} both@5={out[m]['both@5']:.3f}")
    return out


def main():
    RES.mkdir(exist_ok=True)
    perf, notes_bin, top3 = load()
    has_acc = perf["mainAccords"].map(len).gt(0).values
    rng = np.random.default_rng(SEED)
    pairs = make_pairs(top3, has_acc, rng)

    report = {"n_pairs": N_PAIRS, "k": K}
    print("== Method comparison (latent_16_b025) ==")
    mu = np.load(MODELS / "latent_16_b025" / "mu.npy")
    lv = np.load(MODELS / "latent_16_b025" / "logvar.npy")
    report["methods"] = run_methods(perf, notes_bin, top3, mu, lv, pairs, has_acc)

    print("== Beta comparison (dim 16) ==")
    report["beta"] = {}
    for tag, beta in [("latent_16", 1.0), ("latent_16_b025", 0.25)]:
        if (MODELS / tag).exists():
            mu_t = np.load(MODELS / tag / "mu.npy")
            lv_t = np.load(MODELS / tag / "logvar.npy")
            tr = json.loads((MODELS / tag / "train_result.json").read_text())
            r = run_methods(perf, notes_bin, top3, mu_t, lv_t, pairs, has_acc, ["vae_blend"])["vae_blend"]
            r.update({"val_recall@10": tr["val_recall_at_10"], "val_kl": tr["final_val"]["val_kl"]})
            report["beta"][str(beta)] = r

    print("== Latent dimension study (beta 0.25, 30 epochs each) ==")
    report["latent_dims"] = {}
    for d in [2, 3, 8, 16, 32]:
        tag = MODELS / f"latent_{d}_b025"
        if d == 16 and (MODELS / "latent_16_b025_e30").exists():
            tag = MODELS / "latent_16_b025_e30"     # same 30-epoch budget as the other dims
        if not tag.exists():
            continue
        mu_d = np.load(tag / "mu.npy")
        lv_d = np.load(tag / "logvar.npy")
        tr = json.loads((tag / "train_result.json").read_text())
        r = run_methods(perf, notes_bin, top3, mu_d, lv_d, pairs, has_acc, ["vae_blend"])["vae_blend"]
        r.update({"val_recall@10": tr["val_recall_at_10"], "val_rec": tr["final_val"]["val_rec"]})
        report["latent_dims"][d] = r

    # Overlap score reference distribution (used to calibrate the bridge threshold and the UI percentile)
    var = np.exp(lv)
    rr = np.random.default_rng(0)
    ref = [bhattacharyya_score(mu[a], var[a], mu[b], var[b]) for a, b in rr.integers(0, len(mu), (5000, 2))]
    report["overlap_reference_percentiles"] = {str(p): float(np.percentile(ref, p)) for p in [5, 10, 25, 50, 75, 90, 95, 99]}
    np.save(MODELS / "overlap_reference.npy", np.sort(np.array(ref, dtype=np.float32)))

    (RES / "evaluation.json").write_text(json.dumps(report, indent=1))
    print("saved results/evaluation.json")


if __name__ == "__main__":
    main()
