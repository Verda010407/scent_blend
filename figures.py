"""Step 5. Figures and the note-neighbour check for the progress report."""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
MODELS = ROOT / "models"
PROC = ROOT / "data" / "processed"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def fig_methods(ev):
    names = {"random": "Random", "note_intersection": "Note\nintersection", "jaccard_min": "Jaccard\n(min)",
             "vae_mean_midpoint": "VAE mean\nmidpoint", "vae_blend": "VAE blend\n(KL)", "vae_blend_mmr": "VAE blend\n+ MMR (app)"}
    keys = list(names)
    hit = [ev["methods"][k]["hit@5"] for k in keys]
    se = [ev["methods"][k]["hit@5_se"] for k in keys]
    cov = [ev["methods"][k]["coverage@5"] for k in keys]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    c = ["#B0BEC5", "#90A4AE", "#78909C", "#9FA8DA", "#7E57C2", "#5E35B1"]
    ax.bar(x - 0.2, hit, 0.4, yerr=se, color=c, capsize=3, label="Hit@5")
    ax.bar(x + 0.2, cov, 0.4, color=c, alpha=0.45, label="Coverage@5")
    for i, h in enumerate(hit):
        ax.text(i - 0.2, h + 0.015, f"{h:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [names[k] for k in keys], fontsize=8)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("score (higher is better)")
    ax.set_title(f"Accord-based evaluation on {ev['n_pairs']} random pairs (accords unseen in training)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "method_comparison.png")
    plt.close(fig)


def fig_dims(ev):
    d = sorted(int(k) for k in ev["latent_dims"])
    hit = [ev["latent_dims"][str(k)]["hit@5"] for k in d]
    se = [ev["latent_dims"][str(k)]["hit@5_se"] for k in d]
    rec = [ev["latent_dims"][str(k)]["val_recall@10"] for k in d]
    fig, ax1 = plt.subplots(figsize=(6, 3.4))
    ax1.errorbar(d, hit, yerr=se, marker="o", color="#5E35B1", capsize=3, label="Hit@5 (recommendation)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(d, [str(k) for k in d])
    ax1.set_xlabel("latent dimension")
    ax1.set_ylabel("Hit@5", color="#5E35B1")
    ax2 = ax1.twinx()
    ax2.plot(d, rec, marker="s", color="#EF6C00", label="Recall@10 (reconstruction)")
    ax2.set_ylabel("validation Recall@10", color="#EF6C00")
    ax2.spines["right"].set_visible(True)
    ax1.set_title("Latent dimension study (beta = 0.25, 30 epochs each)")
    fig.tight_layout()
    fig.savefig(FIG / "latent_dim_study.png")
    plt.close(fig)


def fig_training():
    tr = json.loads((MODELS / "latent_16_b025" / "train_result.json").read_text())
    h = tr["history"]
    ep = np.arange(1, len(h["rec"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(ep, h["rec"], label="train"); ax[0].plot(ep, h["val_rec"], label="validation")
    ax[0].set_title("Reconstruction loss (BCE)"); ax[0].set_xlabel("epoch"); ax[0].legend(frameon=False)
    ax[1].plot(ep, h["kl"], label="train"); ax[1].plot(ep, h["val_kl"], label="validation")
    ax[1].axvspan(1, 20, color="#FFE0B2", alpha=0.5, label="beta annealing")
    ax[1].set_title("KL divergence"); ax[1].set_xlabel("epoch"); ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def fig_beta(ev):
    lines = []
    for b, r in ev["beta"].items():
        lines.append(f"beta={b}: Hit@5={r['hit@5']:.3f}  Both@5={r['both@5']:.3f}  val Recall@10={r['val_recall@10']:.3f}  val KL={r['val_kl']:.1f}")
    return lines


def note_neighbours():
    import keras
    enc = keras.models.load_model(MODELS / "encoder.keras", compile=False)
    vocab = json.loads((PROC / "vocab.json").read_text())
    V = len(vocab)
    X = np.zeros((V, 3 * V), dtype=np.float32)
    X[np.arange(V), V + np.arange(V)] = 1.0          # single note in the middle tier
    mu, _ = enc.predict(X, verbose=0)
    mu = mu / np.linalg.norm(mu, axis=1, keepdims=True)
    names = [v["canonicalName"] for v in vocab]
    idx = {n: i for i, n in enumerate(names)}
    freq = np.array([v["frequency"] for v in vocab])
    MIN_SHOW = 300
    out = {}
    for q in ["rose", "lemon", "vanilla", "oud", "lavender", "sea notes", "coffee", "peony"]:
        if q not in idx:
            continue
        s = mu @ mu[idx[q]]
        s[idx[q]] = -9
        s[freq < MIN_SHOW] = -9      # hide very rare notes (some are fictional/novelty notes)
        out[q] = [names[i] for i in np.argsort(-s)[:6]]
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    ev = json.loads((RES / "evaluation.json").read_text())
    fig_methods(ev); fig_dims(ev); fig_training()
    nn = note_neighbours()
    (RES / "note_neighbours.json").write_text(json.dumps(nn, indent=1))
    print("\n".join(fig_beta(ev)))
    for k, v in nn.items():
        print(f"{k:10s} -> {', '.join(v)}")


if __name__ == "__main__":
    main()
