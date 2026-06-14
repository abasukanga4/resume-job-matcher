"""
Resume ↔ job semantic matcher — Streamlit app.

Paste a CV; it ranks a set of job descriptions by *semantic* fit (transformer
embeddings), shows the skill gaps per role, and contrasts the ranking with a
naive keyword (TF-IDF) baseline to make the point that meaning beats keywords.

Run locally:
    streamlit run app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
import matcher  # noqa: E402

st.set_page_config(page_title="Resume ↔ job matcher", page_icon="🎯", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model…")
def warm_model():
    matcher._model()  # download + cache the transformer once


@st.cache_data(show_spinner="Scoring jobs…")
def rank(resume_text: str):
    return matcher.rank_jobs(resume_text)


warm_model()
sample = (Path(__file__).parent / "data" / "sample_resume.txt").read_text()

st.title("🎯 Resume ↔ job semantic matcher")
st.caption("Ranks jobs by how well a CV *means* the same as the job description — using "
           "sentence-transformer embeddings, not keyword overlap. Edit the CV and watch the ranking move.")

resume = st.text_area("Your CV / resume", value=sample, height=240)

if not resume.strip():
    st.warning("Paste a CV to see matches.")
    st.stop()

ranked = rank(resume)

st.subheader("Best-matching roles")
for i, r in enumerate(ranked, 1):
    fit_pct = int(r["semantic"] * 100)
    with st.container(border=True):
        c1, c2 = st.columns([4, 1])
        with c1:
            st.markdown(f"**{i}. {r['title']}** · {r['company']} · {r['location']}  \n"
                        f"<span style='color:#888'>{r['seniority']}</span>", unsafe_allow_html=True)
            if r["matched_skills"]:
                st.markdown("✅ **You match:** " + ", ".join(r["matched_skills"]))
            if r["missing_skills"]:
                st.markdown("⚠️ **Gaps:** " + ", ".join(r["missing_skills"]))
        with c2:
            st.metric("Semantic fit", f"{fit_pct}%")

with st.expander("Why semantic beats keywords (the point of this project)"):
    df = pd.DataFrame(ranked)[["title", "semantic", "tfidf"]]
    long = df.melt("title", var_name="method", value_name="score").replace(
        {"semantic": "Semantic (embeddings)", "tfidf": "Keyword (TF-IDF)"})
    fig = px.bar(long, x="score", y="title", color="method", barmode="group",
                 template="plotly_white", color_discrete_sequence=["#1f3a5f", "#95a5a6"],
                 title="Semantic vs keyword similarity, by job")
    fig.update_layout(yaxis_title=None, xaxis_title="similarity", height=460,
                      legend_title=None, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(
        "Notice roles where the **navy (semantic)** bar towers over the **grey (keyword)** one — "
        "those are matches a keyword filter would *miss*. Embeddings recognise that "
        "*'built predictive models'* and *'machine learning'* mean the same thing; TF-IDF only "
        "counts exact word overlap."
    )

st.caption("Embeddings: sentence-transformers `all-MiniLM-L6-v2`. Job corpus is a bundled sample — "
           "the matcher works on any set of job descriptions. Built by Abas Ukanga.")
