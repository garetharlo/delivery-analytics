# FINDINGS — phase 2b: does the method survive messier text?

**Question:** phase 2 recovered intents at NMI 1.0 — but that corpus writes one canonical sentence per issue type, so the score proved the pipeline runs, not that the method works on real tickets. Does a semantic representation do better when the wording varies?

**Setup:** same 20,000 English tickets, 100 known issue types, two representations:

- **A. TF-IDF (1–2 grams) → SVD(150)** — the phase-2 method
- **B. sentence embeddings (all-MiniLM-L6-v2, 384 dims)** — paraphrase-aware

Each evaluated under three text conditions: full cleaned text; **terse** (first 8 words only); **lexical variation** (drop 50% of words, shuffle the rest). Metric: NMI/ARI/purity against the known issue types.

| condition | TF-IDF NMI | embeddings NMI | TF-IDF purity | embeddings purity |
|---|---|---|---|---|
| full text | **1.000** | 0.998 | 1.000 | 0.992 |
| terse (8 words) | **1.000** | 0.994 | 1.000 | 0.982 |
| lexical variation | **0.867** | 0.723 | 0.825 | 0.578 |

![Intent recovery under degraded text](charts/phase2b_methods.png)

## What this shows

1. **On templated text, the corpus cannot rank the methods.** Both sit at the ceiling; TF-IDF is marginally ahead and far cheaper: about 1–2 s to build for 20k tickets, against 35 s to 150 s for the embeddings depending on the CPU (saved per run in `represent_seconds`). No GPU was needed — the whole comparison ran locally.
2. **Under word-level damage TF-IDF degrades more slowly** (0.867 vs 0.723). But read the cause before drawing a conclusion: the shuffle condition destroys **word order**, and a sentence model is trained on natural order, so this condition is out-of-distribution for embeddings and in-distribution for a bag-of-words model. TF-IDF losing bigrams still keeps the distinctive nouns — which is exactly what this generator encodes.
3. **So the honest answer is: unknown.** The test is biased against the semantic model, and it does not license "TF-IDF is better for real tickets". What it does show is that neither representation can be validated on a corpus where each intent has one canonical sentence.

## What would actually settle it

- **200–500 real tickets, hand-labelled with intent**, sampled to include near-duplicate phrasings ("can't log in", "password not accepted", "account locked out") — then both representations are compared on that set
- Or a paraphrase set: the same 100 intents, each written by two or three different people
- Cost: an afternoon of labelling, no GPU. This is the piece worth doing with real (permitted) data, not with more synthetic text

## Practical recommendation

- **Default to TF-IDF + SVD**: deterministic, milliseconds, no model download, no GPU, and explainable to a non-technical reader ("these are the words that define the group")
- **Reach for embeddings only when the lexicon genuinely differs** — if the same intent appears under unrelated vocabulary (German/English mix, product-specific jargon, spelling variants), bag-of-words will split it while embeddings merge it. Decide that by reading 50 tickets, not by benchmarking
- **Either way, the intent taxonomy matters more than the model.** A 20–30 family taxonomy over hundreds of imported categories (the phase-1 log alone has 245 subcategories) changes the analysis far more than choosing between two clustering representations

## Compute

The entire phase 2b runs on an ordinary CPU in three to six minutes (embeddings: 37 s for 20k texts on the two-thread machine it was first run on, about two minutes per condition on a laptop). **No Colab units were consumed, and none were needed** — which is the useful conclusion for the GPU-credits question: intent clustering is not a GPU workload. The credits are only justified by an actual training job.

---

## Follow-up (Phase 2c): varied English + German tickets

To test the practical recommendation above on **varied, free-text bilingual tickets** (the DACH / Basel service-desk reality), `scripts/03c_multilingual.py` runs the same comparison on **6,000 tickets** (3,000 English + 3,000 German) across the **10 core support queues** from `Tobi-Bueck/customer-support-tickets` (61,765 tickets total), adding a multilingual sentence model (`paraphrase-multilingual-MiniLM-L12-v2`).

| method | Mixed EN+DE clustering NMI | Cluster language purity (50% = language-agnostic) | Mixed EN+DE routing accuracy (5-fold CV) | Zero-shot routing (train EN → test DE) | Encode time (CPU) |
|---|---:|---:|---:|---:|---:|
| TF-IDF + SVD(150) | 0.022 | **86.8%** (splits by language) | 35.8% | 29.9% | 3.2 s |
| MiniLM-EN (`all-MiniLM-L6-v2`) | 0.021 | **86.2%** (splits by language) | 38.1% | 27.5% | 53.8 s |
| **MiniLM-Multilingual** | **0.077** | **52.1%** (groups by topic) | **39.8%** | **35.8%** | 76.4 s |

![Phase 2c: Varied English + German support tickets](charts/phase2c_multilingual.png)

### What this settles

1. **The multilingual prediction holds.** On mixed English + German tickets, both TF-IDF and English-only embeddings split clusters by language (86–87% language purity). Multilingual embeddings stay almost completely language-agnostic (**52.1%**, right beside the 50% ideal) and beat both on mixed and cross-lingual (train EN → test DE) routing.
2. **Real-world queues are far messier than synthetic intents.** Unsupervised clustering NMI drops from **1.000** (phase 2's templated corpus) to **0.02–0.08** here, and even supervised routing sits at ~40% across 10 overlapping org queues (`Technical Support`, `IT Support`, `Product Support`, `Customer Service`). That confirms the core operational lesson: **fixing overlapping queue definitions matters far more than swapping the text model**, and blind auto-routing on noisy queues is not safe without human-in-the-loop review.
3. **Still no GPU needed.** All three models encoded 6,000 bilingual tickets on a laptop CPU in ~2 minutes total.
