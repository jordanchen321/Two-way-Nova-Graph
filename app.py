"""
Streamlit UI: CSV → grouped mean±SEM plot (Treatment × Time) + two-way ANOVA (Type II).
Core logic lives in `analysis.py` (shared with the FastAPI + Next.js stack).
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from analysis import aggregate_cell, guess_columns, plot_grouped_prism_style, two_way_anova

import matplotlib.pyplot as plt


def main() -> None:
    st.set_page_config(page_title="Prism-style grouped plot", layout="centered")
    st.title("CSV → grouped graph + two-way ANOVA")
    st.caption(
        "Long-format data: each row is one replicate. Columns = treatment, time, and measured response."
    )

    uploaded = st.file_uploader("Import CSV", type=["csv"])
    if not uploaded:
        st.info("Upload a CSV to generate the graph and ANOVA table.")
        return

    raw = uploaded.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return

    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)

    gt, gti, gy = guess_columns(df)
    c1, c2, c3 = st.columns(3)
    with c1:
        treatment = st.selectbox(
            "Treatment column",
            options=list(df.columns),
            index=list(df.columns).index(gt) if gt in df.columns else 0,
        )
    with c2:
        time_col = st.selectbox(
            "Time column",
            options=list(df.columns),
            index=list(df.columns).index(gti) if gti in df.columns else min(1, len(df.columns) - 1),
        )
    with c3:
        value_col = st.selectbox(
            "Response (Y) column",
            options=list(df.columns),
            index=list(df.columns).index(gy) if gy in df.columns else min(2, len(df.columns) - 1),
        )

    if treatment == time_col or treatment == value_col or time_col == value_col:
        st.warning("Choose three different columns.")
        return

    agg = aggregate_cell(df, treatment, time_col, value_col)
    st.subheader("Cell means ± SEM")
    st.dataframe(agg.rename(columns={"mean": "Mean", "sem": "SEM", "_n": "N"}), use_container_width=True)

    title = st.text_input("Graph title (optional)", value="")
    fig = plot_grouped_prism_style(agg, treatment, time_col, title=title.strip())
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Two-way ANOVA (Type II)")
    try:
        anova_tbl = two_way_anova(df, treatment, time_col, value_col)
        st.dataframe(anova_tbl.style.format("{:.4g}"), use_container_width=True)
        st.caption("Interpretation: main effects of treatment and time, and their interaction.")
    except Exception as e:
        st.error(f"ANOVA failed (need ≥2 levels per factor and replicates): {e}")

    with st.expander("Next.js API (same analysis)"):
        st.code(
            "Terminal 1: uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000\n"
            "Terminal 2: cd web && npm install && npm run dev",
            language="bash",
        )
        st.caption("Use the web app at http://localhost:3000 — it calls this Python API.")


if __name__ == "__main__":
    main()
