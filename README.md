# 🎯 Resume ↔ job semantic matcher

An NLP app that ranks job descriptions against a CV by **semantic fit** — using
transformer sentence-embeddings, not keyword overlap — and shows the skill gap for each role.

> **Live demo:** _add your Streamlit Community Cloud / Hugging Face Spaces URL here after deploying_

![Semantic vs keyword similarity](figures/semantic_vs_keyword.png)

---

## The idea

Keyword matching (the engine behind most basic CV screeners) is blind to meaning: it can't tell
that *"built predictive models"* and *"machine learning"* are the same thing. **Sentence
embeddings can.** This project ranks jobs by embedding the CV and each job description into the
same vector space and comparing them — then proves the point by showing how a naive keyword
(TF-IDF) baseline ranks the *same* jobs.

Look at the chart: for the **Junior ML Engineer** role the semantic score is **~0.56** but the
keyword score is just **~0.08** — a strong match a keyword filter would throw away. Across the board
the navy (semantic) bars dwarf the grey (keyword) ones. That gap is the whole point.

## What it does

- **Ranks** every job by cosine similarity between CV and JD embeddings (`all-MiniLM-L6-v2`).
- **Skill-gap analysis** — extracts skills from each JD and the CV against a data-skills taxonomy,
  and shows what you *match* vs what you're *missing* per role.
- **Baseline comparison** — runs TF-IDF keyword similarity alongside, so you can see exactly where
  embeddings win.
- **Interactive** — edit the CV in the app and the ranking and gaps update live.

## How it works

```
CV text ─┐
         ├─► sentence-transformer embeddings ─► cosine similarity ─► ranked jobs
JD text ─┘                                                          + skill gaps
                 (TF-IDF cosine runs alongside as the keyword baseline)
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # first run downloads the ~80MB embedding model
```
Or just score the sample CV from the command line: `python src/matcher.py`.

## Deploy it (free)

Push to **Streamlit Community Cloud** or a Hugging Face **Streamlit Space**; the model downloads on
first boot. Paste the URL into the "Live demo" line above.

## Repo layout

```
resume-job-matcher/
├── app.py                    # Streamlit app  ← the product
├── src/matcher.py            # embeddings + TF-IDF baseline + skill-gap logic
├── data/
│   ├── jobs.json             # sample job-description corpus
│   └── sample_resume.txt     # example CV
├── figures/                  # README visual
└── requirements.txt
```

## Notes & limitations

- The job corpus here is a **bundled sample** so the app runs out of the box — the matcher works on
  any set of job descriptions (e.g. point it at live postings).
- Skill extraction is taxonomy-based; it catches the common data skills, not every niche tool.
- Semantic similarity measures *topical* fit, not seniority — the skill-gap panel adds that nuance.

## Tech

Python · sentence-transformers · scikit-learn · Streamlit · Plotly

---

*Built by Abas Ukanga. Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.*
