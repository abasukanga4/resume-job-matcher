"""
Core matching logic: rank jobs against a resume by *semantic* similarity
(transformer embeddings), with a TF-IDF keyword baseline for comparison, plus a
skill-gap analysis.

The headline idea: keyword overlap misses that "built predictive models" and
"machine learning" mean the same thing. Sentence embeddings capture that.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parents[1] / "data"
MODEL_NAME = "all-MiniLM-L6-v2"

# Canonical skill -> surface forms to look for (lower-case).
SKILLS: dict[str, list[str]] = {
    "Python": ["python", "pandas", "numpy"],
    "SQL": ["sql", "postgresql", "mysql", "sqlite", "bigquery"],
    "R": ["r"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Statistics": ["statistic", "hypothesis test", "regression", "confidence interval", "causal"],
    "A/B testing": ["a/b test", "experiment", "ab test"],
    "Machine learning": ["machine learning", "predictive model", "classification", "ml "],
    "Deep learning": ["deep learning", "pytorch", "tensorflow", "neural network"],
    "NLP": ["nlp", "natural language", "transformer"],
    "Power BI": ["power bi", "powerbi", "dax"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "spreadsheet"],
    "Data viz": ["dashboard", "matplotlib", "plotly", "looker", "visualis", "visualiz"],
    "ETL / pipelines": ["etl", "pipeline", "airflow"],
    "Big data": ["spark", "hadoop", "kafka"],
    "Cloud": ["aws", "azure", "gcp", "cloud"],
    "Warehouse": ["snowflake", "bigquery", "redshift", "warehouse"],
    "MLOps / deploy": ["docker", "kubernetes", "ci/cd", "fastapi", "streamlit", "mlops", "deploy"],
    "Git": ["git"],
    "C++": ["c++"],
    "Communication": ["stakeholder", "communicat", "present", "non-technical"],
}


def extract_skills(text: str) -> set[str]:
    """Return the canonical skills mentioned in a block of text."""
    t = text.lower()
    found = set()
    for canonical, forms in SKILLS.items():
        for form in forms:
            # short/ambiguous tokens need word boundaries; longer ones substring.
            if len(form.strip()) <= 2:
                if re.search(rf"(?<![a-z]){re.escape(form.strip())}(?![a-z])", t):
                    found.add(canonical)
                    break
            elif form in t:
                found.add(canonical)
                break
    return found


def load_jobs() -> list[dict]:
    return json.loads((DATA / "jobs.json").read_text())


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def semantic_scores(resume: str, job_texts: list[str]) -> np.ndarray:
    model = _model()
    emb = model.encode([resume] + job_texts, normalize_embeddings=True)
    return emb[0] @ emb[1:].T  # cosine, since normalized


def tfidf_scores(resume: str, job_texts: list[str]) -> np.ndarray:
    vec = TfidfVectorizer(stop_words="english")
    m = vec.fit_transform([resume] + job_texts)
    return cosine_similarity(m[0:1], m[1:]).ravel()


def rank_jobs(resume: str, jobs: list[dict] | None = None) -> list[dict]:
    """Score every job; return them sorted by semantic fit, with skill gaps."""
    jobs = jobs or load_jobs()
    texts = [f"{j['title']}. {j['description']}" for j in jobs]
    sem = semantic_scores(resume, texts)
    tf = tfidf_scores(resume, texts)
    resume_skills = extract_skills(resume)

    out = []
    for job, s, t in zip(jobs, sem, tf):
        job_skills = extract_skills(f"{job['title']}. {job['description']}")
        out.append({
            **job,
            "semantic": round(float(s), 4),
            "tfidf": round(float(t), 4),
            "matched_skills": sorted(job_skills & resume_skills),
            "missing_skills": sorted(job_skills - resume_skills),
        })
    return sorted(out, key=lambda r: r["semantic"], reverse=True)


if __name__ == "__main__":
    resume = (DATA / "sample_resume.txt").read_text()
    ranked = rank_jobs(resume)
    print(f"{'rank':<5}{'sem':>6}{'tfidf':>7}  {'title':<34} fit")
    for i, r in enumerate(ranked, 1):
        gap = f"missing: {', '.join(r['missing_skills'][:3])}" if r["missing_skills"] else "no gaps"
        print(f"{i:<5}{r['semantic']:>6.2f}{r['tfidf']:>7.2f}  {r['title'][:34]:<34} {gap}")
