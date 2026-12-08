"""Step 1. Clean Parfumo data, build note vocabulary, and build 3-channel multi-hot input matrix.

Outputs (data/processed/):
  perfumes.parquet   one row per usable perfume (all 3 note tiers present)
  vocab.json         note vocabulary [{noteId, canonicalName, aliases, frequency}]
  X.npy              (n_perfumes, 3 * vocab_size) float32 multi-hot matrix
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "parfumo.csv"
OUT = ROOT / "data" / "processed"
MIN_FREQ = 50
TIERS = ["Top_Notes", "Middle_Notes", "Base_Notes"]

# Words that describe origin or processing, not the smell family itself.
STRIP_WORDS = {
    "absolute", "absolutes", "notes", "note", "accord", "accords", "essence", "oil", "extract",
    "co2", "infusion", "tincture", "resinoid", "natural", "fresh-cut",
    "bourbon", "tahitian", "madagascar", "madagascan", "mysore", "australian", "indian", "indonesian",
    "caledonian", "new", "ceylonese", "ceylon", "bulgarian", "turkish", "damask", "egyptian", "grasse",
    "italian", "sicilian", "amalfi", "calabrian", "florentine", "haitian", "virginia", "atlas", "texas",
    "lebanon", "lebanese", "cambodian", "laotian", "thai", "borneo", "assam", "kashmiri", "tonkin",
    "tibetan", "french", "singapore", "moroccan", "tunisian", "spanish", "chinese", "japanese",
    "african", "brazilian", "guatemalan", "mexican", "persian", "sri", "lankan", "russian", "siberian",
    "canadian", "provence", "provencal", "corsican", "calabria", "sicily", "egypt", "india",
    "madagascar's", "comoros", "javanese", "vietnamese", "himalayan", "arabian", "omani", "somali",
    "ethiopian", "jamaican", "peruvian", "colombian", "venezuelan", "paraguayan", "salvadorian",
    "hungarian", "austrian", "english", "scottish", "irish", "georgian", "ugandan", "kenyan",
}
DIRECT_MAP = {
    "cedarwood": "cedar",
    "musky": "musk",
    "mandarin orange": "mandarin",
    "lemon grass": "lemongrass",
    "rose petals": "rose",
    "tonka beans": "tonka bean",
    "woody": "woods",
    "woodsy": "woods",
    "oud wood": "oud",
    "agarwood": "oud",
    "agarwood (oud)": "oud",
    "jasmine sambac": "jasmine",
    "sambac": "jasmine",
}


def normalize(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"[™®]", "", s)
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s in DIRECT_MAP:
        return DIRECT_MAP[s]
    words = [w for w in s.split(" ") if w not in STRIP_WORDS]
    s = " ".join(words).strip() or s
    return DIRECT_MAP.get(s, s)


def split_notes(cell):
    if not isinstance(cell, str):
        return []
    out = []
    for x in cell.split(","):
        n = normalize(x)
        if n and n not in out:
            out.append(n)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    df = df[df[TIERS].notna().all(axis=1)].copy()

    raw_aliases = defaultdict(Counter)
    for col in TIERS:
        for cell in df[col]:
            for x in cell.split(","):
                raw_aliases[normalize(x)][x.strip().lower()] += 1
        df[col + "_list"] = df[col].map(split_notes)

    freq = Counter()
    for _, row in df.iterrows():
        notes = set(row["Top_Notes_list"]) | set(row["Middle_Notes_list"]) | set(row["Base_Notes_list"])
        freq.update(notes)
    vocab_names = sorted([n for n, c in freq.items() if c >= MIN_FREQ], key=lambda n: -freq[n])
    idx = {n: i for i, n in enumerate(vocab_names)}
    V = len(vocab_names)

    for col in TIERS:
        df[col + "_list"] = df[col + "_list"].map(lambda L: [n for n in L if n in idx])
    keep = df[[c + "_list" for c in TIERS]].apply(lambda r: sum(len(x) for x in r) >= 2, axis=1)
    df = df[keep].reset_index(drop=True)

    X = np.zeros((len(df), 3 * V), dtype=np.float32)
    for i, row in df.iterrows():
        for t, col in enumerate(TIERS):
            for n in row[col + "_list"]:
                X[i, t * V + idx[n]] = 1.0

    def accords(cell):
        return [a.strip() for a in cell.split(",")] if isinstance(cell, str) else []

    perf = pd.DataFrame({
        "perfumeId": np.arange(len(df)),
        "name": df["Name"].astype(str).str.strip(),
        "brand": df["Brand"].fillna("").astype(str).str.strip(),
        "releaseYear": df["Release_Year"],
        "concentration": df["Concentration"].fillna(""),
        "ratingValue": df["Rating_Value"],
        "ratingCount": df["Rating_Count"],
        "topNotes": df["Top_Notes_list"],
        "middleNotes": df["Middle_Notes_list"],
        "baseNotes": df["Base_Notes_list"],
        "mainAccords": df["Main_Accords"].map(accords),
        "perfumers": df["Perfumers"].fillna(""),
        "url": df["URL"].fillna(""),
    })
    perf.to_parquet(OUT / "perfumes.parquet", index=False)
    np.save(OUT / "X.npy", X)
    vocab = [{
        "noteId": i, "canonicalName": n, "frequency": int(freq[n]),
        "aliases": [a for a, _ in raw_aliases[n].most_common(10) if a != n],
    } for i, n in enumerate(vocab_names)]
    (OUT / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1))

    stats = {
        "raw_rows": int(pd.read_csv(RAW).shape[0]),
        "rows_with_all_tiers_and_2plus_vocab_notes": int(len(df)),
        "rows_with_accords": int(perf["mainAccords"].map(len).gt(0).sum()),
        "unique_normalized_notes": int(len(freq)),
        "vocab_size": V,
        "input_dim": 3 * V,
        "mean_notes_per_perfume": float(X.sum(1).mean()),
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    print("top 15 notes:", vocab_names[:15])


if __name__ == "__main__":
    main()
