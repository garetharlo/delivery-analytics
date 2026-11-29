# delivery-analytics

Where do service desk hours actually go — and how much of that work is removable?

Two datasets, one question, answered in numbers: effort per contact driver, the volume-vs-effort gap, the cost of reassignment, and which intents are worth automating.

- **[`FINDINGS.md`](FINDINGS.md)** — phase 1: effort economics on a real ITSM event log
- **[`FINDINGS-PHASE2.md`](FINDINGS-PHASE2.md)** — phase 2: named intents, automation feasibility, savings range
- **[`FINDINGS-PHASE2B.md`](FINDINGS-PHASE2B.md)** — phase 2b: does the clustering method survive messier text?

## Headline results

**Phase 1 — real event log** (UCI 498, 24,918 incidents)

- Top 10 categories = **69% of volume but 79% of elapsed effort**
- **32% of tickets** close in under an hour but hold **~0% of the hours**; **35%** run ≥72 h and hold **96%**
- **49% of incidents** are reassigned; they contain **73% of all elapsed hours** (median 79.9 h vs 0.7 h) — and the gap holds inside identical `(category, priority)` pairs (**29 of 30 pairs slower**, weighted median 118.4 h vs 11.7 h; each extra hop adds time and drops SLA)
- **99% of contacts are phone**, 0.7% self-service
- **62% of resolved incidents met SLA** — but only **9% of Critical** and **1% of High**; 46% when reassigned vs 77% when not

![Where the hours go — top 12 categories](charts/pareto_effort_by_category.png)

**Phase 2 — named intents** (250,599 English tickets, 100 issue types)

- Top 10 intents = **11% of volume but 42.6% of effort**
- Two families — **security (17.7%)** and **refunds (15.7%)** — are **33% of effort from 17% of volume**, and are policy work, not technical
- Effort split: **automatable 9.6%** (from 31% of tickets), **assisted 65.6%**, **human-only 24.9%**
- Automating 40 / 60 / 80% of the automatable share removes **4% / 6% / 8%** of total elapsed effort — the automatable intents are the *fast* ones, so the real win there is contact volume, not hours

![Where automation could cut effort](charts/feasibility_split.png)

**Phase 2b / 2c — method check & multilingual tickets**

- On 20,000 templated English tickets, TF-IDF and sentence embeddings both hit NMI ≥ 0.99 — the corpus is too neat to rank them
- On **6,000 varied English + German tickets** across 10 support queues (`Tobi-Bueck/customer-support-tickets`), **TF-IDF (86.8%) and English-only MiniLM (86.2%) split clusters by language**, while **multilingual MiniLM stays language-agnostic (52.1%)** and leads on mixed (39.8%) and zero-shot EN→DE routing (35.8%)
- Unsupervised clustering NMI drops from 1.00 to 0.02–0.08 on overlapping real-world queues — confirming that cleaner queue definitions matter more than the model; the whole check runs on a laptop CPU in ~2 minutes

## Data

| Phase | Source | Rows |
|---|---|---|
| 1 | [UCI ML Repository 498](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) — real ITSM export, anonymised labels (CC BY 4.0) | 141,712 events / 24,918 incidents |
| 2 | [s2pidape/support-ticket-dataset](https://huggingface.co/datasets/s2pidape/support-ticket-dataset) — synthetic, English slice | 250,599 tickets |
| 2c | [Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) — varied English + German support tickets (CC BY-NC 4.0) | 61,765 tickets (6,000 sampled) |

No employer or client data is used, at any point, in any form.

## How to reproduce

```bash
# run from the repo root
pip install -r requirements.txt

# phase 1
curl -L -o uci498.zip "https://archive.ics.uci.edu/static/public/498/incident+management+process+enriched+event+log.zip"
python scripts/01_build_incidents.py
python scripts/02_economics.py
python scripts/02b_reassignment_check.py

# phase 2
curl -L -o tickets.parquet "https://huggingface.co/datasets/s2pidape/support-ticket-dataset/resolve/refs%2Fconvert%2Fparquet/humans_only/train/0000.parquet"
python scripts/03_intents.py

# phase 2b & 2c (downloads the MiniLM models on first run)
pip install sentence-transformers
python scripts/03b_embeddings.py
curl -L -o multilingual_tickets.parquet "https://huggingface.co/api/datasets/Tobi-Bueck/customer-support-tickets/parquet/default/train/0.parquet"
python scripts/03c_multilingual.py
```

## Outputs

```
data/incidents.csv                 # one row per incident (24,918)
data/effort_by_category.csv        # phase 1: volume, cycle time, effort share, SLA
data/effort_by_subcategory.csv
data/effort_by_group.csv
data/reassignment_matched.csv      # phase 1b: matched (category, priority) reassignment check
data/reassignment_check_metrics.json
data/intents_economics.csv         # phase 2: per-intent volume, effort, SLA, feasibility
data/effort_by_intent_family.csv
data/phase2_metrics.json           # validation + savings scenarios, machine-readable
data/phase2b_method_comparison.csv # phase 2b: NMI / ARI / purity and timings per method and condition
data/phase2b_metrics.json
data/phase2c_multilingual.csv      # phase 2c: EN / DE / mixed clustering, language purity, routing
data/phase2c_metrics.json
charts/pareto_effort_by_category.png
charts/pareto_curve.png
charts/sla_by_category.png
charts/reassignment_matched.png    # matched reassignment check + dose-response by hops
charts/intents_pareto.png          # top intents coloured by feasibility
charts/feasibility_split.png
charts/phase2b_methods.png         # TF-IDF vs embeddings under degraded text
charts/phase2c_multilingual.png    # TF-IDF vs EN vs multilingual embeddings on mixed EN+DE tickets
```

## Method notes

- **Cycle time, not handle time.** Elapsed = opened → resolved, which includes queue and waiting. It is the right measure for service cost, the wrong one for headcount; reassignment count is used as a second, touch-based proxy.
- **SLA = final state.** `made_sla` is read from each incident's last event, because the flag flips to False once the SLA is breached. (An earlier version took `max()` over events and reported 100% attainment — an aggregation bug.)
- **Feasibility is a documented judgement**, not model output: one explicit dict in `scripts/03_intents.py` gives each family a default, and any automatable-family intent with a median of 15 h or more or an SLA breach of 30% or more is moved to *assisted*. (An earlier version labelled whole families and reported 11–22% savings; 65% of those "automatable" hours were six slow, ~80%-escalated intents.)
- **Boilerplate stripping matters.** The synthetic corpus repeats stock phrases; without removing them, clusters form around "Hi team" rather than around the problem being reported.
- **Validation is flattering and flagged as such.** Text recovers the 100 issue types at NMI 1.0 *because* the generator writes one canonical sentence per type — evidence the pipeline works, not evidence about messy real text.

## Related project

- **[DeskScribe](https://github.com/garetharlo/deskscribe)** — a monthly reporting tool that turns client ticket exports into formatted Word and PDF service reviews; its "Where the hours go" and reassignment sections apply the method from this study.

## Licence

Code [MIT](LICENSE). Phase-1 data: CC BY 4.0 (UCI). Phase-2 data: see the Hugging Face dataset card.
