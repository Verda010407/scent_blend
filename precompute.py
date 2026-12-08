"""Step 4. Precompute everything the app needs at runtime (no model inference at request time).

Outputs (models/app/):
  perfumes_app.parquet  perfume records + displayName, dominantAccord, cloudColor, projectedMean3D
  latent_mu.npy, latent_logvar.npy   (n, 16)
  pca.json              3D PCA projection fitted on all latent means (for visualization only)
  accord_colors.json    accord -> hex color palette
"""
import json
import re
import shutil
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
MAIN = MODELS / "latent_16_b025"
APP = MODELS / "app"
MODEL_VERSION = "vae16-b025-v1"

ACCORD_COLORS = {
    "Floral": "#F48FB1", "Sweet": "#FFB74D", "Spicy": "#E57373", "Fresh": "#81D4FA", "Fruity": "#FF8A65",
    "Woody": "#A1887F", "Citrus": "#FFF176", "Green": "#AED581", "Synthetic": "#B0BEC5", "Powdery": "#E1BEE7",
    "Oriental": "#D4A373", "Aquatic": "#4FC3F7", "Leathery": "#8D6E63", "Gourmand": "#FFCC80", "Smoky": "#90A4AE",
    "Animal": "#BCAAA4", "Chypre": "#9CCC65", "Resinous": "#FFD54F", "Creamy": "#FFF3E0", "Earthy": "#A5D6A7",
    "Fougère": "#80CBC4",
}
DEFAULT_COLOR = "#CFD8DC"


def display_name(r):
    n, c, b = r["name"], r["concentration"], r["brand"]
    if c and n.endswith(" " + c):
        n = n[: -len(c) - 1]
    n = re.sub(r"\s(19|20)\d\d$", "", n)
    if b and n.endswith(" " + b):
        n = n[: -len(b) - 1]
    return n.strip()


def norm_text(s):
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s.lower()).strip()


def main():
    APP.mkdir(parents=True, exist_ok=True)
    perf = pd.read_parquet(PROC / "perfumes.parquet")
    mu = np.load(MAIN / "mu.npy")
    lv = np.load(MAIN / "logvar.npy")

    perf["displayName"] = perf.apply(display_name, axis=1)
    perf["brandDisplay"] = perf["brand"].str.split(" / ").str[0]
    perf["normName"] = perf["displayName"].map(norm_text)
    perf["normBrand"] = perf["brandDisplay"].map(norm_text)
    perf["dominantAccord"] = perf["mainAccords"].map(lambda L: L[0] if len(L) else "")
    perf["cloudColor"] = perf["dominantAccord"].map(lambda a: ACCORD_COLORS.get(a, DEFAULT_COLOR))

    pca = PCA(n_components=3, random_state=0).fit(mu)
    proj = pca.transform(mu)
    scale = float(np.abs(proj).max())
    proj = proj / scale * 10.0           # scene units: roughly [-10, 10]
    perf["px"], perf["py"], perf["pz"] = proj[:, 0], proj[:, 1], proj[:, 2]

    perf.to_parquet(APP / "perfumes_app.parquet", index=False)
    np.save(APP / "latent_mu.npy", mu)
    np.save(APP / "latent_logvar.npy", lv)
    shutil.copy(MODELS / "overlap_reference.npy", APP / "overlap_reference.npy")
    (APP / "pca.json").write_text(json.dumps({
        "components": pca.components_.tolist(), "mean": pca.mean_.tolist(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        "scene_scale": 10.0 / scale, "model_version": MODEL_VERSION,
    }, indent=1))
    (APP / "accord_colors.json").write_text(json.dumps(ACCORD_COLORS, ensure_ascii=False, indent=1))
    shutil.copy(PROC / "vocab.json", APP / "vocab.json")
    print("perfumes:", len(perf), "| PCA explained:", np.round(pca.explained_variance_ratio_, 3))


if __name__ == "__main__":
    main()
