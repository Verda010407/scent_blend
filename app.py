"""Scent Blend API (FastAPI).

Endpoints
  GET  /api/search?q=          perfume autocomplete (max 8)
  GET  /api/notes?q=           note autocomplete for the dislike filter
  GET  /api/meta               accord palette, background dust points, model version
  GET  /api/perfume/{id}       perfume details
  POST /api/blend              blend two perfumes -> clouds + 5 recommendations
Static frontend (web/dist) is served at "/".
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
from blend import Blender  # noqa: E402

APP_DIR = ROOT / "models" / "app"
DIST = ROOT / "web" / "dist"
HANGUL = re.compile(r"[가-힣ㄱ-ㆎ]")
NEAR_IDENTICAL = 0.95


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s.lower()).strip()


# ---------- load precomputed artifacts ----------
P = pd.read_parquet(APP_DIR / "perfumes_app.parquet")
MU = np.load(APP_DIR / "latent_mu.npy")
LV = np.load(APP_DIR / "latent_logvar.npy")
PCA = json.loads((APP_DIR / "pca.json").read_text())
W = np.array(PCA["components"]) * PCA["scene_scale"]          # (3, 16) incl. scene scaling
PCA_MEAN = np.array(PCA["mean"])
COLORS = json.loads((APP_DIR / "accord_colors.json").read_text())
VOCAB = json.loads((APP_DIR / "vocab.json").read_text())
OVERLAP_REF = np.load(APP_DIR / "overlap_reference.npy")
MODEL_VERSION = PCA["model_version"]

NOTE_SETS = [set(t) | set(m) | set(b) for t, m, b in zip(P.topNotes, P.middleNotes, P.baseNotes)]
GROUP = (P["brand"].str.lower() + "|" + P["normName"].str.split().str[0]).tolist()
BLENDER = Blender(MU, LV, note_sets=NOTE_SETS, group_keys=GROUP)
NORM_NAMES = P["normName"].tolist()
NORM_BRANDS = P["normBrand"].tolist()
POPULARITY = P["ratingCount"].fillna(0).values

# perfumes that exist in the raw dataset but were excluded for missing notes
_raw = pd.read_csv(ROOT / "data" / "parfumo.csv", usecols=["Name", "Top_Notes", "Middle_Notes", "Base_Notes"])
_excl = _raw[_raw[["Top_Notes", "Middle_Notes", "Base_Notes"]].isna().any(axis=1)]["Name"].map(norm_text)
EXCLUDED_NAMES = _excl.tolist()

_rng = np.random.default_rng(0)
_dust_idx = _rng.choice(len(P), size=min(5000, len(P)), replace=False)


def perfume_summary(i: int) -> dict:
    r = P.iloc[i]
    return {
        "perfumeId": int(i),
        "name": r.displayName,
        "brand": r.brandDisplay,
        "releaseYear": None if pd.isna(r.releaseYear) else int(r.releaseYear),
        "concentration": r.concentration or None,
        "mainAccords": list(r.mainAccords),
        "dominantAccord": r.dominantAccord or None,
        "cloudColor": r.cloudColor,
    }


def perfume_detail(i: int) -> dict:
    r = P.iloc[i]
    d = perfume_summary(i)
    d.update({
        "topNotes": list(r.topNotes), "middleNotes": list(r.middleNotes), "baseNotes": list(r.baseNotes),
        "ratingValue": None if pd.isna(r.ratingValue) else float(r.ratingValue),
        "ratingCount": None if pd.isna(r.ratingCount) else int(r.ratingCount),
        "perfumers": r.perfumers or None, "url": r.url or None,
        "projectedPosition3D": [float(r.px), float(r.py), float(r.pz)],
    })
    return d


def cloud(mu: np.ndarray, var: np.ndarray, color: str) -> dict:
    mean3 = W @ (mu - PCA_MEAN)
    cov3 = W @ np.diag(var) @ W.T
    return {"mean3D": mean3.tolist(), "cov3D": cov3.tolist(), "color": color}


def mix_hex(c1: str, c2: str, t: float = 0.5) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * (1 - t) + y * t):02x}" for x, y in zip(a, b))


def explanation(shared_both: list, shared_a: list, shared_b: list) -> str:
    """Korean one-liner. Note names stay in English, so particles attach to Korean nouns only."""
    def j(xs):
        return " · ".join(xs[:2])
    if shared_both and shared_a and shared_b:
        return f"두 향수의 공통 노트({j(shared_both)})에 A의 {j(shared_a)} 요소와 B의 {j(shared_b)} 요소를 더한 향이에요."
    if shared_a and shared_b:
        return f"A의 {j(shared_a)} 요소와 B의 {j(shared_b)} 요소를 함께 가진 향이에요."
    if shared_both:
        return f"두 향수의 공통 노트({j(shared_both)})를 그대로 이어받은 향이에요."
    if shared_a or shared_b:
        side, xs = ("A", shared_a) if shared_a else ("B", shared_b)
        return f"{side}의 {j(xs)} 요소를 가지면서, 학습된 향 공간에서 겹침 영역에 가까운 향이에요."
    return "노트 이름은 다르지만, 학습된 향 공간에서 두 향수의 겹침 영역에 가까운 향이에요."


# ---------- API ----------
app = FastAPI(title="Scent Blend API", version=MODEL_VERSION)


@app.get("/api/search")
def search(q: str = "", limit: int = 8):
    q_raw = q
    q = norm_text(q)
    if not q:
        return {"query": q_raw, "items": [], "hint": None}
    if HANGUL.search(q_raw):
        return {"query": q_raw, "items": [], "hint": "hangul"}
    ranked: dict[int, tuple] = {}

    def add(i, tier, extra=0.0):
        key = (tier, -extra, -POPULARITY[i])
        if i not in ranked or key < ranked[i]:
            ranked[i] = key

    for i, (n, b) in enumerate(zip(NORM_NAMES, NORM_BRANDS)):
        if n.startswith(q):
            add(i, 0)
        elif (" " + q) in (" " + n):
            add(i, 1)
        elif b.startswith(q):
            add(i, 2)
    if len(ranked) < limit and len(q) >= 4:
        # typo tolerance: whole-name similarity, plus similarity to the name prefix of the same length
        for _, score, i in process.extract(q, NORM_NAMES, scorer=fuzz.ratio, limit=limit * 3, score_cutoff=82):
            add(i, 3, score)
        prefixes = [n[: len(q)] for n in NORM_NAMES]
        for _, score, i in process.extract(q, prefixes, scorer=fuzz.ratio, limit=limit * 3, score_cutoff=85):
            add(i, 3, score - 5)
    order = sorted(ranked, key=lambda i: ranked[i])[:limit]
    hint = None
    if not order:
        if any(n.startswith(q) or (" " + q) in (" " + n) for n in EXCLUDED_NAMES):
            hint = "insufficient_notes"
        else:
            hint = "no_match"
    return {"query": q_raw, "items": [perfume_summary(i) for i in order], "hint": hint}


@app.get("/api/notes")
def notes(q: str = "", limit: int = 8):
    q = norm_text(q)
    items = [v for v in VOCAB if v["canonicalName"].startswith(q)] if q else VOCAB[:limit]
    items = sorted(items, key=lambda v: -v["frequency"])[:limit]
    return {"items": [{"noteId": v["noteId"], "name": v["canonicalName"], "frequency": v["frequency"]} for v in items]}


@app.get("/api/meta")
def meta():
    dust = [[round(float(P.px.iat[i]), 3), round(float(P.py.iat[i]), 3), round(float(P.pz.iat[i]), 3),
             P.cloudColor.iat[i]] for i in _dust_idx]
    return {"modelVersion": MODEL_VERSION, "accordColors": COLORS, "dust": dust, "perfumeCount": int(len(P))}


@app.get("/api/perfume/{pid}")
def perfume(pid: int):
    if not 0 <= pid < len(P):
        raise HTTPException(404, "perfume not found")
    return perfume_detail(pid)


class BlendRequest(BaseModel):
    perfumeIdA: int
    perfumeIdB: int
    dislikedNotes: list[str] = Field(default_factory=list)


@app.post("/api/blend")
def blend(req: BlendRequest):
    a, b = req.perfumeIdA, req.perfumeIdB
    n = len(P)
    if not (0 <= a < n and 0 <= b < n):
        raise HTTPException(404, "perfume not found")
    if a == b:
        raise HTTPException(400, "Choose two different perfumes")
    # other editions of the inputs: same name+brand, or an identical note list (identical latent)
    same_product = [i for i in np.where(
        ((P.normName.values == P.normName.iat[a]) & (P.brand.values == P.brand.iat[a]))
        | ((P.normName.values == P.normName.iat[b]) & (P.brand.values == P.brand.iat[b]))
        | (np.abs(MU - MU[a]).max(axis=1) < 1e-5) | (np.abs(MU - MU[b]).max(axis=1) < 1e-5))[0]]
    res = BLENDER.recommend(a, b, k=5, disliked=[x.lower() for x in req.dislikedNotes], exclude=same_product)
    var_a, var_b = np.exp(LV[a]), np.exp(LV[b])
    na, nb = NOTE_SETS[a], NOTE_SETS[b]
    acc_ab = set(P.mainAccords.iat[a]) & set(P.mainAccords.iat[b])
    recs = []
    for rank, (i, kl, mp) in enumerate(zip(res["indices"], res["kl"], res["matchPercent"]), 1):
        nc = NOTE_SETS[i]
        both = sorted(nc & na & nb)
        only_a = sorted((nc & na) - nb)
        only_b = sorted((nc & nb) - na)
        d = perfume_detail(i)
        d.update({
            "rank": rank, "klScore": round(kl, 3), "matchPercent": round(mp, 1),
            "sharedNotesWithA": sorted(nc & na), "sharedNotesWithB": sorted(nc & nb),
            "sharedNotesWithBoth": both,
            "commonAccords": [x for x in P.mainAccords.iat[i] if x in acc_ab],
            "explanation": explanation(both, only_a, only_b),
            "dislikedNotesContained": sorted(nc & {x.lower() for x in req.dislikedNotes}),
        })
        recs.append(d)
    score = res["overlapScore"]
    color_a, color_b = P.cloudColor.iat[a], P.cloudColor.iat[b]
    if color_b == color_a:
        # same dominant accord: use B's next accord color so the two clouds stay distinguishable
        for acc in list(P.mainAccords.iat[b])[1:]:
            if COLORS.get(acc, color_a) != color_a:
                color_b = COLORS[acc]
                break
    return {
        "blendId": uuid4().hex[:12],
        "modelVersion": MODEL_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "perfumeA": perfume_detail(a), "perfumeB": perfume_detail(b),
        "mode": res["mode"],
        "overlapScore": round(score, 4),
        "overlapPercentile": round(float(np.searchsorted(OVERLAP_REF, score) / len(OVERLAP_REF) * 100), 1),
        "nearIdentical": bool(score > NEAR_IDENTICAL),
        "sharedNotesAB": sorted(na & nb),
        "commonAccordsAB": [x for x in P.mainAccords.iat[a] if x in acc_ab],
        "clouds": {
            "A": cloud(MU[a], var_a, color_a),
            "B": cloud(MU[b], var_b, color_b),
            "blend": cloud(res["blendedMean"], res["blendedVariance"], mix_hex(color_a, color_b)),
        },
        "recommendations": recs,
        "filterRestricting": bool(req.dislikedNotes) and sum(1 for r in recs if r["dislikedNotesContained"]) >= 3,
    }


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/favicon.svg")
    def favicon():
        return FileResponse(DIST / "favicon.svg")

    @app.get("/")
    def index():
        return FileResponse(DIST / "index.html")
