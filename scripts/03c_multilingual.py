"""Step 8 (phase 2c) — TF-IDF vs embeddings on varied, multilingual (EN + DE) tickets.

Phase 2b left the TF-IDF vs embeddings verdict 'unknown' because the synthetic
English corpus used one canonical sentence per intent. This script tests the
practical recommendation from FINDINGS-PHASE2B.md on a real-style, free-text
bilingual corpus:

  Source: Tobi-Bueck/customer-support-tickets (61,765 EN + DE support tickets)
  Queues: top 10 core service-desk queues (both English and German)

Compares three representations:
  A) TF-IDF (1-2 grams) -> SVD(150)
  B) all-MiniLM-L6-v2 (English sentence embeddings)
  C) paraphrase-multilingual-MiniLM-L12-v2 (multilingual sentence embeddings)

Across three slices (English only, German only, Mixed EN+DE), measuring:
  1. Unsupervised clustering recovery (k=10): NMI, ARI, queue purity
  2. Language separation in Mixed EN+DE (0.50 = language-agnostic, 1.00 = split by language)
  3. Supervised routing accuracy (5-fold CV) + zero-shot cross-lingual routing (train EN -> test DE)

Produces:
  data/phase2c_multilingual.csv
  data/phase2c_metrics.json
  charts/phase2c_multilingual.png
"""
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "multilingual_tickets.parquet"
os.makedirs(ROOT / "data", exist_ok=True)
os.makedirs(ROOT / "charts", exist_ok=True)

CORE_QUEUES = [
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
    "Human Resources",
    "General Inquiry",
]

PER_LANG = 3000
SEED = 42


def purity_score(y_true, y_pred) -> float:
    df_p = pd.DataFrame({"t": y_true, "p": y_pred})
    return float(df_p.groupby("p")["t"].apply(lambda s: s.value_counts().iloc[0]).sum() / len(df_p))


def load_sample() -> pd.DataFrame:
    df = pd.read_parquet(PARQUET)
    df = df[df["queue"].isin(CORE_QUEUES) & df["language"].isin(["en", "de"])].copy()
    df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df["text"].str.len() >= 20].copy()

    # Stratified sample per language preserving queue proportions
    parts = []
    for lang in ["en", "de"]:
        sub = df[df["language"] == lang]
        n = min(PER_LANG, len(sub))
        q_parts = []
        for _, g in sub.groupby("queue"):
            k = max(1, int(round(len(g) / len(sub) * n)))
            q_parts.append(g.sample(min(k, len(g)), random_state=SEED))
        sampled = pd.concat(q_parts, ignore_index=True)
        if len(sampled) > n:
            sampled = sampled.sample(n, random_state=SEED)
        parts.append(sampled)
    out = pd.concat(parts, ignore_index=True)
    return out[["text", "queue", "language"]].reset_index(drop=True)


def represent_tfidf(texts: list[str]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=25000, min_df=3, sublinear_tf=True)
    X = vec.fit_transform(texts)
    svd = TruncatedSVD(n_components=150, random_state=SEED)
    Xr = normalize(svd.fit_transform(X))
    return Xr, time.perf_counter() - t0


def represent_st(model_name: str, texts: list[str]) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    model = SentenceTransformer(model_name)
    emb = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(emb, dtype=np.float32), time.perf_counter() - t0


def eval_slice(X: np.ndarray, y: np.ndarray, langs: np.ndarray | None = None) -> dict:
    km = KMeans(n_clusters=len(CORE_QUEUES), random_state=SEED, n_init=10)
    pred_c = km.fit_predict(X)
    nmi = float(normalized_mutual_info_score(y, pred_c))
    ari = float(adjusted_rand_score(y, pred_c))
    pur = purity_score(y, pred_c)
    lang_pur = purity_score(langs, pred_c) if langs is not None else None

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    clf = LogisticRegression(max_iter=1000, C=2.0)
    pred_s = cross_val_predict(clf, X, y, cv=cv)
    acc = float(accuracy_score(y, pred_s))
    f1 = float(f1_score(y, pred_s, average="macro"))

    return {
        "cluster_nmi": round(nmi, 3),
        "cluster_ari": round(ari, 3),
        "cluster_purity": round(pur, 3),
        "language_purity": round(lang_pur, 3) if lang_pur is not None else None,
        "routing_acc_5fold": round(acc, 3),
        "routing_f1_5fold": round(f1, 3),
    }


def eval_cross_lingual(X_en: np.ndarray, y_en: np.ndarray, X_de: np.ndarray, y_de: np.ndarray) -> dict:
    clf = LogisticRegression(max_iter=1000, C=2.0)
    clf.fit(X_en, y_en)
    pred_de = clf.predict(X_de)
    return {
        "en_to_de_acc": round(float(accuracy_score(y_de, pred_de)), 3),
        "en_to_de_f1": round(float(f1_score(y_de, pred_de, average="macro")), 3),
    }


def main():
    df = load_sample()
    en_mask = (df["language"] == "en").to_numpy()
    de_mask = (df["language"] == "de").to_numpy()
    texts = df["text"].tolist()
    y = df["queue"].to_numpy()
    langs = df["language"].to_numpy()

    print(f"Loaded {len(df):,} tickets ({en_mask.sum():,} EN, {de_mask.sum():,} DE) across {len(CORE_QUEUES)} queues")

    methods = [
        ("TF-IDF + SVD", lambda t: represent_tfidf(t)),
        ("MiniLM-EN", lambda t: represent_st("sentence-transformers/all-MiniLM-L6-v2", t)),
        ("MiniLM-Multilingual", lambda t: represent_st("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", t)),
    ]

    rows = []
    cross_results = {}
    timings = {}

    for name, fn in methods:
        print(f"Encoding with {name}...")
        X_all, secs = fn(texts)
        timings[name] = round(secs, 1)

        # Evaluate on EN, DE, and Mixed EN+DE
        # Note: for TF-IDF we fit on the full mixed corpus so EN and DE live in one vector space
        # (which is also required for cross-lingual EN->DE routing).
        for split_name, mask, pass_langs in [
            ("english", en_mask, None),
            ("german", de_mask, None),
            ("mixed_en_de", np.ones(len(df), dtype=bool), langs),
        ]:
            res = eval_slice(X_all[mask], y[mask], pass_langs)
            rows.append({
                "method": name,
                "slice": split_name,
                "tickets": int(mask.sum()),
                "represent_seconds": round(secs, 1),
                **res,
            })

        cross = eval_cross_lingual(X_all[en_mask], y[en_mask], X_all[de_mask], y[de_mask])
        cross_results[name] = cross
        print(f"  {name}: {secs:.1f}s | EN->DE zero-shot acc={cross['en_to_de_acc']:.3f}")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(ROOT / "data" / "phase2c_multilingual.csv", index=False)

    metrics = {
        "dataset": "Tobi-Bueck/customer-support-tickets",
        "queues": CORE_QUEUES,
        "sample_tickets": int(len(df)),
        "english_tickets": int(en_mask.sum()),
        "german_tickets": int(de_mask.sum()),
        "represent_seconds": timings,
        "cross_lingual_en_to_de": cross_results,
        "results": rows,
    }
    with open(ROOT / "data" / "phase2c_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(res_df.to_string(index=False))

    # Two-panel chart:
    # Left: Routing accuracy (Mixed EN+DE 5-fold CV vs Zero-shot Train EN -> Test DE)
    # Right: Language purity in Mixed EN+DE clusters (0.50 = mixes EN+DE by topic, 1.00 = splits by language)
    method_names = [m[0] for m in methods]
    mixed_df = res_df[res_df["slice"] == "mixed_en_de"].set_index("method")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))

    x = np.arange(len(method_names))
    w = 0.34
    mixed_acc = [mixed_df.loc[m, "routing_acc_5fold"] * 100 for m in method_names]
    cross_acc = [cross_results[m]["en_to_de_acc"] * 100 for m in method_names]

    b1 = ax1.bar(x - w / 2, mixed_acc, width=w, color="#2b6cb0", label="Mixed EN+DE (5-fold CV)")
    b2 = ax1.bar(x + w / 2, cross_acc, width=w, color="#2ca05a", label="Zero-shot (train EN → test DE)")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(method_names, fontsize=9.5)
    ax1.set_ylabel("Queue routing accuracy (%)")
    ax1.set_ylim(0, 80)
    ax1.set_title("Routing accuracy: mixed vs cross-lingual", fontsize=11)
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    lang_pur = [mixed_df.loc[m, "language_purity"] * 100 for m in method_names]
    bar_colors = ["#c0392b" if v > 80 else "#f39c12" if v > 65 else "#2ca05a" for v in lang_pur]
    b3 = ax2.bar(x, lang_pur, width=0.5, color=bar_colors)
    ax2.axhline(50, color="#555555", linestyle=":", linewidth=1.2, label="50% = language-agnostic")
    for bar, val in zip(b3, lang_pur):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(method_names, fontsize=9.5)
    ax2.set_ylabel("Cluster language purity (%)")
    ax2.set_ylim(0, 112)
    ax2.set_title("Mixed EN+DE clustering: splits by language?", fontsize=11)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Phase 2c: Varied English + German support tickets (6,000 tickets, 10 queues)", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ROOT / "charts" / "phase2c_multilingual.png", dpi=150)
    plt.close(fig)
    print("Saved charts/phase2c_multilingual.png")


if __name__ == "__main__":
    main()
