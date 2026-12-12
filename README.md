# SkillBridge

**An explainable job-posting and resume matcher.** Upload a resume and SkillBridge tells you which roles actually fit, *why* (requirement by requirement, with the line from your resume that proves it), what is missing, and how to present the experience you already have, without ever inventing new experience.

DADS 5250 Generative AI, Module 14 final project.
Team: Aditi Rao, Gqwetha Ncube, Satoshi Nakamura, Vinay Manikandan Nagarajan.

---

## Why

Applicant tracking systems screen resumes against the exact wording of a job description. In the Harvard Business School and Accenture *Hidden Workers* study, 88% of employers agreed that qualified high-skills candidates are screened out because they don't match those exact criteria. A single similarity score doesn't help a candidate: it says nothing about why they fit or what to fix. SkillBridge breaks every posting into its requirements and checks each one against evidence in the resume.

## What it does

| Tab | What you get |
|---|---|
| **Matches** | Top 10 postings ranked by weighted requirement coverage, and for each one a met / partial / missing table with the supporting resume line and a short explanation |
| **Tailor my resume** | Up to four rewritten bullets in the posting's vocabulary, each checked by a second model against the resume lines it cites; unsupported bullets are rejected and shown with the reason |
| **Ask SkillBridge** | A chat agent that can rank, search, explain and tailor using the same tools |
| **Guardrails** | A live log of every PII redaction, injection block and groundedness rejection |

## Course techniques

| Technique | Where | What it does here |
|---|---|---|
| Structured output | `skillbridge/schemas.py`, `extract.py` | Pydantic schemas turn postings and resumes into comparable fields; every model output that drives logic is validated |
| Embeddings + RAG | `store.py`, `matching.py` | ChromaDB shortlists postings; per-requirement retrieval feeds the judge only the three most relevant resume lines |
| Agents with tools | `agent.py` | OpenAI Agents SDK agent with four tools and blocking guardrails |
| Guardrails | `pii.py`, `injection.py`, `bullets.py` | PII redaction before any API call, layered prompt-injection screening, and an LLM-as-judge groundedness check on generated bullets |

![Architecture](docs/architecture.png)

## Quick start

Requires Python 3.11+ and an OpenAI API key.

```bash
git clone <your-repo-url> skillbridge && cd skillbridge
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your key in .env
streamlit run app/streamlit_app.py
```

The app starts on a small bundled sample (11 synthetic postings plus one deliberately poisoned posting that gets quarantined). Pick a sample resume in the sidebar and click **Analyze resume**.

## Using the real dataset

1. Download `postings.csv` from the free Kaggle dataset [LinkedIn Job Postings (2023-2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) (a Kaggle account is required) and put it in `data/raw/`.
2. Filter to data and analytics roles and extract structured profiles:

   ```bash
   python scripts/prepare_postings.py --csv data/raw/postings.csv --n 500
   ```

   This writes `data/processed/postings.jsonl`. The app uses it automatically from then on. Every model call is cached in `.cache/`, so re-runs are free.

## Evaluation

```bash
python scripts/evaluate.py            # 150 test pairs + 60 calibration pairs
python scripts/evaluate.py --per-class 20   # quicker run
```

Uses the Hugging Face dataset [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit) (downloaded automatically) and writes `results/metrics.json`, `results/pair_scores.csv` and two figures. It measures:

* **Matching**: SkillBridge vs a keyword-overlap baseline (ATS-style) and whole-document embedding similarity, on fit vs no fit. Thresholds are tuned on a calibration sample from the train split and applied unchanged to the test split.
* **Groundedness**: share of generated bullets the judge accepts, and the share of deliberately fabricated bullets it catches.
* **Injection screening**: detection of keyword-style and paraphrased attacks planted in real postings, and false positives on clean postings.
* **PII redaction**: share of planted contact details removed.

### Results (150 test pairs, course models)

| Method | ROC AUC (fit vs no fit) |
|---|---|
| Keyword overlap (ATS-style) | 0.432 |
| Whole-document embeddings | 0.559 |
| **SkillBridge** | **0.599** |

| Guardrail | Result |
|---|---|
| Paraphrased injections caught: keyword layer / LLM judge | 0 of 15 / **15 of 15** |
| Clean postings wrongly flagged | 0 of 30 |
| Drafted bullets accepted by the groundedness judge | 44 of 60 (73%) |
| Planted fabricated bullets rejected | 15 of 15 |
| Planted contact details removed | 60 of 60 in dataset resumes; 340 of 340 in the offline set |

The matching gain is modest (95% interval on each AUC about plus or minus 0.09), and thresholded accuracy is no better than always predicting fit; see the report for the full discussion. Full numbers are in `results/metrics.json`.

### Guardrail evaluation without an API key

```bash
python scripts/eval_guardrails_offline.py
```

Measures the model-free layers on test sets written for this project: PII redaction recall by type on 60 resumes with 340 planted items, false redactions on look-alike strings, held-out address formats, and the keyword injection layer on keyword-style, paraphrased and benign-but-tricky text. Writes `results/guardrails_offline.json`.

## Tests

```bash
pytest -q
```

The 17 tests run fully offline (no key, no network) using a deterministic fake model. They cover the guardrails (including regression tests for the issues found by the offline evaluation), the citation rule, the pipeline, the agent and its guardrails.

`SKILLBRIDGE_OFFLINE=1 streamlit run app/streamlit_app.py` runs the UI in the same offline mode for smoke testing. Offline output is keyword heuristics, not AI, and is never used for reported results.

## Project structure

```
app/streamlit_app.py        Streamlit UI
skillbridge/
  schemas.py                Pydantic models for all structured output
  llm.py                    OpenAI wrapper: structured output, embeddings, SQLite cache, usage tracking
  extract.py                Posting and resume extraction
  pii.py                    PII detection and redaction
  injection.py              Layered prompt-injection screening
  resume_io.py              PDF reading and evidence-line splitting
  store.py                  ChromaDB posting index
  matching.py               Requirement retrieval, judging, citation check, scoring
  bullets.py                Tailored bullets and groundedness judge
  pipeline.py               Facade used by the UI, agent and evaluation
  agent.py                  Agents SDK agent, tools and guardrails
  fake.py                   Offline fake model (tests only)
scripts/
  prepare_postings.py       Kaggle data preparation
  evaluate.py               Evaluation harness
  make_sample_data.py       Regenerates the bundled synthetic sample
tests/                      Offline pytest suite
docs/                       Architecture diagram, demo script
```

## Key design decisions

* **Score requirements, not documents.** A single similarity number can't explain itself. Requirement-level scoring gives users a reason for every point and makes gaps actionable.
* **Retrieve, then judge, then verify.** The judge sees only three candidate lines per requirement (cheaper, more focused), and code rejects any "met" verdict whose citation isn't one of those lines.
* **Redact before the model sees anything.** Contact details are removed before extraction, embedding or caching, so they never leave the machine.
* **Treat postings as untrusted.** Scraped postings are screened at ingestion by keywords plus a flag the extraction model sets at no extra cost; pasted postings and chat messages also go through an LLM judge.
* **Blocking guardrails on the agent.** The Agents SDK runs input guardrails in parallel with the model by default, which could let a tool fire before the guard finishes. SkillBridge uses `run_in_parallel=False`.
* **Cache every call.** A SQLite cache makes the demo responsive and the evaluation reproducible and cheap.

## Limitations

* Matching improves on both baselines but only modestly (AUC 0.60), and the dataset's Good Fit and Potential Fit pairs are indistinguishable, so we evaluate the binary task.
* Postings are from 2023 and 2024; the matcher is not a live job search.
* Regex PII redaction misses names written anywhere other than the first line, and address formats it was not written for (4 of 10 held-out formats were missed, for example "Granite Square" and "Fox Run").
* The keyword injection layer catches none of the paraphrased attacks in our test set; those depend on the LLM judge.
* The groundedness judge is itself a model and can be wrong; the citation check in code limits but doesn't remove this.

## Data and licenses

* LinkedIn Job Postings (2023-2024), Koneru and Zou, Kaggle. Check the license on the dataset page before redistribution; raw data is not committed to this repo.
* Resume-job description fit, cnamuangtoun, Hugging Face.
* Resume Dataset, Kaggle (optional extra test resumes).
* The bundled `data/sample/` files are synthetic and written for this project.

## Team

| Member | Lead area |
|---|---|
| Aditi Rao | Data pipeline and structured extraction |
| Gqwetha Ncube | Embeddings, retrieval and ranking |
| Satoshi Nakamura | Agent and tools |
| Vinay Manikandan Nagarajan | Guardrails, evaluation and interface |

All four members contributed to the report, demo and code review.
