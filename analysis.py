"""
Shared analysis: Prism-style grouped plot + two-way ANOVA (Type II).
Used by Streamlit, FastAPI, and any other entrypoint.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import transforms
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.formula.api import ols


def guess_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str], Optional[str]]:
    cols_lower = {c.lower(): c for c in df.columns}

    def pick(*candidates: str) -> Optional[str]:
        for name in candidates:
            if name in cols_lower:
                return cols_lower[name]
            for low, orig in cols_lower.items():
                if name in low:
                    return orig
        return None

    treatment = pick("treatment", "group", "condition", "drug", "dose", "well_name", "wellname")
    time = pick("time", "timepoint", "week", "day", "visit")
    value = pick("value", "response", "y", "measure", "score", "vertical")
    return treatment, time, value


def aggregate_cell(df: pd.DataFrame, tr: str, ti: str, y: str) -> pd.DataFrame:
    g = df.groupby([tr, ti], observed=True)[y]
    out = g.agg(mean="mean", sem=lambda s: s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0)
    out = out.reset_index()
    out["_n"] = df.groupby([tr, ti], observed=True).size().values
    return out


def plot_grouped_prism_style(
    agg: pd.DataFrame,
    treatment_col: str,
    time_col: str,
    *,
    title: str = "",
    raw: pd.DataFrame | None = None,
    value_col: str | None = None,
    subject_col: str | None = None,
    dark: bool = False,
    show_points: bool = True,
    show_significance: bool = True,
    sig_alpha: float = 0.05,
) -> plt.Figure:
    """Grouped columns: time on X, hue = treatment (Prism-style layout)."""
    times = sorted(agg[time_col].unique(), key=lambda x: (isinstance(x, (int, float, np.number)), str(x)))
    # Make treatment order deterministic to avoid bracket stacking/order changes across runs.
    treatments = sorted(agg[treatment_col].astype(str).unique().tolist())
    n_t = len(treatments)
    n_x = len(times)

    x = np.arange(n_x, dtype=float)
    width = 0.8 / max(n_t, 1)
    offsets = (np.arange(n_t) - (n_t - 1) / 2.0) * width

    # Prism-style layout: significance axis above plot (shared x).
    fig_w = max(7.0, n_x * 1.35)
    fig_h = 5.2 if show_significance else 4.8
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=180)
    if show_significance:
        gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[0.30, 0.70], hspace=0.03)
        sig_ax = fig.add_subplot(gs[0, 0])
        ax = fig.add_subplot(gs[1, 0], sharex=sig_ax)
        sig_ax.set_axis_off()
    else:
        sig_ax = None
        ax = fig.add_subplot(1, 1, 1)
    palette = plt.cm.tab10(np.linspace(0, 0.9, max(n_t, 1)))

    if dark:
        fig.patch.set_facecolor("black")
        ax.set_facecolor("black")
        tick = "white"
        spine = "white"
    else:
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        tick = "black"
        spine = "black"

    if sig_ax is not None:
        sig_ax.set_facecolor(fig.get_facecolor())

    # Track bar geometry for significance brackets.
    bar_pos: dict[tuple[str, str], float] = {}
    bar_top: dict[tuple[str, str], float] = {}

    for i, tr in enumerate(treatments):
        means, sems = [], []
        for t in times:
            row = agg[(agg[treatment_col] == tr) & (agg[time_col] == t)]
            if row.empty:
                means.append(np.nan)
                sems.append(0.0)
            else:
                means.append(float(row["mean"].iloc[0]))
                sems.append(float(row["sem"].iloc[0]))
        pos = x + offsets[i]
        ax.bar(
            pos,
            means,
            width=width * 0.92,
            yerr=sems,
            capsize=3,
            label=str(tr),
            color=palette[i],
            edgecolor="black" if not dark else "white",
            linewidth=0.9,
            ecolor="black" if not dark else "white",
        )

        for j, t in enumerate(times):
            key = (str(tr), str(t))
            bar_pos[key] = float(pos[j])
            m = means[j]
            s = sems[j]
            if m is None or (isinstance(m, float) and np.isnan(m)):
                bar_top[key] = 0.0
            else:
                bar_top[key] = float(m) + float(s)

        if show_points and raw is not None and value_col is not None:
            # Overlay raw replicates per Treatment × Time with slight jitter.
            for j, t in enumerate(times):
                d = raw[(raw[treatment_col] == tr) & (raw[time_col] == t)][value_col].dropna()
                if d.empty:
                    continue
                rng = np.random.default_rng(42 + i * 101 + j)
                jitter = (rng.random(len(d)) - 0.5) * (width * 0.45)
                ax.scatter(
                    np.full(len(d), x[j] + offsets[i]) + jitter,
                    d.to_numpy(dtype=float),
                    s=12,
                    marker="s",
                    color="black",
                    edgecolors="none",
                    alpha=0.95,
                    zorder=3,
                )

    # If everything is <= 0, cap the y-axis at 0 so we don't show unused positive ticks.
    # This matches Prism-style negative bar charts (bars extend downward from 0).
    if raw is not None and value_col is not None:
        try:
            vals = raw[value_col].dropna().to_numpy(dtype=float)
            if vals.size and float(np.nanmax(vals)) <= 0.0:
                vmin = float(np.nanmin(vals))
                span = max(0.0 - vmin, 1e-6)
                pad = max(span * 0.08, 0.15)
                ax.set_ylim(vmin - pad, 0.0)
                ax.margins(y=0)
        except Exception:
            pass

    # Prism-style star thresholds are typically based on alpha=0.05.
    # Allow user override for the "*" threshold via sig_alpha.
    # (Stricter thresholds remain the conventional 0.01/0.001/0.0001.)
    #
    # IMPORTANT: We apply NO multiple-comparisons correction here; stars are based
    # on the raw p-values from the tests.
    try:
        SIG_ALPHA = float(sig_alpha)
    except Exception:
        SIG_ALPHA = 0.05
    SIG_ALPHA = float(np.clip(SIG_ALPHA, 1e-12, 1.0))

    def _stars(p: float) -> str:
        if p < 0.0001:
            return "****"
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < SIG_ALPHA:
            return "*"
        return "ns"

    # Room on the right for the outside legend.
    fig.subplots_adjust(right=0.82, top=0.90)
    if title:
        fig.suptitle(str(title), fontsize=14, color=tick, y=0.97)

    # Significance brackets stored as (x1, x2, level).
    placed: list[tuple[float, float, int]] = []

    def _overlaps_level(x1: float, x2: float, level: int) -> bool:
        for px1, px2, pl in placed:
            if pl != level:
                continue
            x_overlap = not (x2 < px1 or x1 > px2)
            if x_overlap:
                return True
        return False

    def _add_bracket_top(x1: float, x2: float, *, level: int, text: str) -> None:
        if sig_ax is None:
            return
        if x2 < x1:
            x1, x2 = x2, x1
        # Stack levels upward if same-level overlap.
        lvl = int(level)
        while _overlaps_level(float(x1), float(x2), lvl):
            lvl += 1

        # Draw in sig_ax in data-x coordinates (perfect alignment with bars).
        # Keep stacking compact so many comparisons still fit.
        y = 0.16 + lvl * 0.20
        h = 0.14
        trans = transforms.blended_transform_factory(sig_ax.transData, sig_ax.transAxes)
        sig_ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], transform=trans, color=spine, linewidth=1.2, clip_on=False)
        sig_ax.text((x1 + x2) / 2, y + h * 1.05, text, transform=trans, ha="center", va="bottom", color=tick, fontsize=11, clip_on=False)

        placed.append((float(x1), float(x2), lvl))

    # Significance brackets:
    # - Between groups at each timepoint
    # - Across time within each group
    if show_significance and raw is not None and value_col is not None and len(treatments) >= 2:
        sig_records: list[dict[str, Any]] = []
        # Prism-style (RM two-way, matched values stacked into subcolumns):
        # compute comparison p-values from the RM ANOVA residual (MS/DF),
        # not from raw t-tests. This matches Prism's post-hoc "no correction"
        # behavior much more closely.
        ms_resid = None
        df_resid = None
        n_i: dict[str, int] | None = None
        mean_cell: dict[tuple[str, str], float] | None = None
        if subject_col and subject_col in raw.columns:
            try:
                d_rm = raw[[treatment_col, time_col, subject_col, value_col]].dropna().copy()
                d_rm[treatment_col] = d_rm[treatment_col].astype(str)
                d_rm[time_col] = d_rm[time_col].astype(str)
                d_rm[subject_col] = d_rm[subject_col].astype(str)
                rows_rm = sorted(d_rm[treatment_col].unique().tolist())
                cols_rm = sorted(d_rm[time_col].unique().tolist())
                a_rm = len(rows_rm)
                b_rm = len(cols_rm)
                # require balanced RM data for model-based residual
                subj_counts = d_rm.groupby(subject_col, observed=True)[time_col].nunique()
                if a_rm >= 2 and b_rm >= 2 and (subj_counts == b_rm).all():
                    grand = float(d_rm[value_col].mean())
                    mean_row_rm = d_rm.groupby(treatment_col, observed=True)[value_col].mean().to_dict()
                    mean_col_rm = d_rm.groupby(time_col, observed=True)[value_col].mean().to_dict()
                    mean_cell_rm = d_rm.groupby([treatment_col, time_col], observed=True)[value_col].mean().to_dict()
                    mean_subj_row_rm = d_rm.groupby([treatment_col, subject_col], observed=True)[value_col].mean().to_dict()
                    n_i_rm = d_rm.groupby(treatment_col, observed=True)[subject_col].nunique().to_dict()
                    subjects_rm = sorted(d_rm[subject_col].unique().tolist())
                    N_rm = len(subjects_rm)

                    ss_row_rm = float(b_rm * sum(n_i_rm[r] * (mean_row_rm[r] - grand) ** 2 for r in rows_rm))
                    ss_subject_rm = float(
                        b_rm
                        * sum(
                            (mean_subj_row_rm[(r, s)] - mean_row_rm[r]) ** 2
                            for r in rows_rm
                            for s in sorted(d_rm[d_rm[treatment_col] == r][subject_col].unique().tolist())
                        )
                    )
                    ss_col_rm = float(N_rm * sum((mean_col_rm[c] - grand) ** 2 for c in cols_rm))
                    ss_inter_rm = float(
                        sum(
                            n_i_rm[r] * (mean_cell_rm[(r, c)] - mean_row_rm[r] - mean_col_rm[c] + grand) ** 2
                            for r in rows_rm
                            for c in cols_rm
                        )
                    )
                    # Residual computed directly (same as RM ANOVA table)
                    ss_resid_rm = 0.0
                    for _, rr in d_rm.iterrows():
                        r = str(rr[treatment_col])
                        c = str(rr[time_col])
                        s = str(rr[subject_col])
                        yv = float(rr[value_col])
                        ss_resid_rm += (yv - mean_cell_rm[(r, c)] - mean_subj_row_rm[(r, s)] + mean_row_rm[r]) ** 2
                    df_resid_rm = (N_rm - a_rm) * (b_rm - 1)
                    if df_resid_rm > 0:
                        ms_resid = float(ss_resid_rm / df_resid_rm)
                        df_resid = int(df_resid_rm)
                        n_i = {str(k): int(v) for k, v in n_i_rm.items()}
                        mean_cell = {(str(r), str(c)): float(v) for (r, c), v in mean_cell_rm.items()}
            except Exception:
                ms_resid = None
                df_resid = None
                n_i = None
                mean_cell = None

        # Between-groups comparisons at each timepoint:
        # - 2 groups -> compare the pair
        # - >2 groups -> all pairwise comparisons
        trs = [str(t) for t in treatments]
        if len(trs) == 2:
            between_pairs: list[tuple[str, str]] = [(trs[0], trs[1])]
        else:
            between_pairs = []
            for i in range(len(trs)):
                for j in range(i + 1, len(trs)):
                    between_pairs.append((trs[i], trs[j]))

        # Across-time comparisons within each group:
        # - all pairwise time comparisons (more complete than "baseline vs later")
        ts = [str(t) for t in times]
        across_pairs: list[tuple[str, str, str]] = []  # (group, tA, tB)
        if len(ts) >= 2:
            for tr in trs:
                for i in range(len(ts)):
                    for j in range(i + 1, len(ts)):
                        across_pairs.append((tr, ts[i], ts[j]))

        # Place between-group brackets first (they are shorter spans).
        for t in times:
            t_str = str(t)
            m_between = max(1, len(between_pairs))
            for a, b in between_pairs:
                if ms_resid is not None and df_resid is not None and n_i is not None and mean_cell is not None:
                    # Model-based (Prism-like)
                    if (a, t_str) not in mean_cell or (b, t_str) not in mean_cell:
                        continue
                    na = n_i.get(str(a), 0)
                    nb = n_i.get(str(b), 0)
                    if na <= 0 or nb <= 0:
                        continue
                    diff = float(mean_cell[(a, t_str)] - mean_cell[(b, t_str)])
                    se = float(np.sqrt(ms_resid * (1.0 / na + 1.0 / nb)))
                    if not np.isfinite(se) or se == 0:
                        continue
                    tstat = diff / se
                    p = float(2.0 * stats.t.sf(abs(tstat), df=df_resid))
                    method = "rm_anova_residual"
                else:
                    # Fallback: unpaired Welch on raw values
                    da = raw[(raw[treatment_col].astype(str) == a) & (raw[time_col].astype(str) == t_str)][value_col].dropna()
                    db = raw[(raw[treatment_col].astype(str) == b) & (raw[time_col].astype(str) == t_str)][value_col].dropna()
                    if len(da) < 2 or len(db) < 2:
                        continue
                    _, p = stats.ttest_ind(da.to_numpy(dtype=float), db.to_numpy(dtype=float), equal_var=False)
                    tstat = None
                    method = "welch_t"
                x1 = bar_pos.get((a, t_str))
                x2 = bar_pos.get((b, t_str))
                if x1 is None or x2 is None:
                    continue
                sig_records.append(
                    {
                        "kind": "between_groups",
                        "time": t_str,
                        "a": str(a),
                        "b": str(b),
                        "t": (None if tstat is None else float(tstat)),
                        "df": (None if df_resid is None else int(df_resid)) if method == "rm_anova_residual" else None,
                        "p": float(p),
                        "method": method,
                    }
                )
                _add_bracket_top(x1, x2, level=0, text=_stars(float(p)))

        # Place across-time brackets (longer spans; will stack above existing).
        for tr, ta, tb in across_pairs:
            if ms_resid is not None and df_resid is not None and n_i is not None and mean_cell is not None:
                # Model-based (Prism-like): compare column means within a row
                if (tr, ta) not in mean_cell or (tr, tb) not in mean_cell:
                    continue
                nsub = n_i.get(str(tr), 0)
                if nsub <= 0:
                    continue
                diff = float(mean_cell[(tr, tb)] - mean_cell[(tr, ta)])
                se = float(np.sqrt(2.0 * ms_resid / nsub))
                if not np.isfinite(se) or se == 0:
                    continue
                tstat = diff / se
                p = float(2.0 * stats.t.sf(abs(tstat), df=df_resid))
                method = "rm_anova_residual"
            else:
                # Fallback: paired if possible, else Welch
                if subject_col and subject_col in raw.columns:
                    sub = raw[
                        (raw[treatment_col].astype(str) == tr)
                        & (raw[time_col].astype(str).isin([ta, tb]))
                    ][[subject_col, time_col, value_col]].dropna()
                    if sub.empty:
                        continue
                    piv = (
                        sub.assign(_t=sub[time_col].astype(str))
                        .pivot_table(index=subject_col, columns="_t", values=value_col, aggfunc="mean")
                    )
                    if ta not in piv.columns or tb not in piv.columns:
                        continue
                    a = piv[ta].to_numpy(dtype=float)
                    b = piv[tb].to_numpy(dtype=float)
                    mask = np.isfinite(a) & np.isfinite(b)
                    a = a[mask]
                    b = b[mask]
                    if a.size < 2:
                        continue
                    _, p = stats.ttest_rel(a, b)
                    tstat = None
                    method = "paired_t"
                else:
                    da = raw[(raw[treatment_col].astype(str) == tr) & (raw[time_col].astype(str) == ta)][value_col].dropna()
                    db = raw[(raw[treatment_col].astype(str) == tr) & (raw[time_col].astype(str) == tb)][value_col].dropna()
                    if len(da) < 2 or len(db) < 2:
                        continue
                    _, p = stats.ttest_ind(da.to_numpy(dtype=float), db.to_numpy(dtype=float), equal_var=False)
                    tstat = None
                    method = "welch_t"
            x1 = bar_pos.get((tr, ta))
            x2 = bar_pos.get((tr, tb))
            if x1 is None or x2 is None:
                continue
            sig_records.append(
                {
                    "kind": "across_time",
                    "group": str(tr),
                    "ta": str(ta),
                    "tb": str(tb),
                    "t": (None if tstat is None else float(tstat)),
                    "df": (None if df_resid is None else int(df_resid)) if method == "rm_anova_residual" else None,
                    "p": float(p),
                    "method": method,
                }
            )
            _add_bracket_top(x1, x2, level=1, text=_stars(float(p)))

        # Make sure sig axis has room (if many levels).
        if sig_ax is not None and placed:
            max_lvl = max(lvl for _, _, lvl in placed)
            need = 0.16 + max_lvl * 0.20 + 0.25
            if need > 0.98:
                # Increase header share by increasing figure height a bit.
                extra = (need - 0.98) * 3.0
                fig.set_size_inches(fig.get_size_inches()[0], fig.get_size_inches()[1] + extra, forward=True)

        # attach for API debugging
        try:
            setattr(fig, "_prism_sig_records", sig_records)
        except Exception:
            pass

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in times])
    # Keep x labels readable and avoid collisions
    if len(times) > 6:
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(30)
            lbl.set_ha("right")
    ax.set_xlabel(str(time_col))
    ax.set_ylabel("Mean ± SEM")
    # Avoid automatic padding that can create unused positive space.
    ax.margins(y=0)
    # Put legend outside to avoid overlapping bars/points.
    leg = ax.legend(
        title=str(treatment_col),
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        borderaxespad=0.0,
    )
    if leg is not None:
        plt.setp(leg.get_texts(), color=tick)
        plt.setp(leg.get_title(), color=tick)
    # Title handled via fig.suptitle to avoid bracket collisions.

    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("bottom", "left"):
        ax.spines[k].set_color(spine)
        ax.spines[k].set_linewidth(1.2)
    ax.tick_params(colors=tick)
    ax.xaxis.label.set_color(tick)
    ax.yaxis.label.set_color(tick)
    return fig


def two_way_anova(
    df: pd.DataFrame,
    row_factor: str,
    col_factor: str,
    y: str,
    *,
    subject: str | None = None,
    ss_type: int = 3,
) -> pd.DataFrame:
    cols = [row_factor, col_factor, y] + ([subject] if subject else [])
    d = df[cols].dropna().copy()
    if d.empty:
        raise ValueError("No rows available after dropping missing values.")
    if d[row_factor].nunique(dropna=True) < 2:
        raise ValueError(f"Two-way ANOVA needs >=2 row-factor levels in '{row_factor}'.")
    if d[col_factor].nunique(dropna=True) < 2:
        raise ValueError(f"Two-way ANOVA needs >=2 column-factor levels in '{col_factor}'.")

    rename_map = {row_factor: "_row", col_factor: "_col", y: "_y"}
    if subject:
        rename_map[subject] = "_subject"
    d = d.rename(columns=rename_map)
    d["_row"] = d["_row"].astype("category")
    d["_col"] = d["_col"].astype("category")
    if subject:
        d["_subject"] = d["_subject"].astype("category")
        # Prism-style "Repeated measures in columns": include Subject term explicitly.
        # This yields the Prism-like ANOVA rows: Row, Column, Row×Column, Subject, Residual.
        model = ols("_y ~ C(_subject, Sum) + C(_row, Sum) * C(_col, Sum)", data=d).fit()
        table = sm.stats.anova_lm(model, typ=3)
    else:
        # Standard two-way (between-subjects)
        if ss_type == 3:
            model = ols("_y ~ C(_row, Sum) * C(_col, Sum)", data=d).fit()
        else:
            model = ols("_y ~ C(_row) * C(_col)", data=d).fit()
        table = sm.stats.anova_lm(model, typ=ss_type)

    # Prism-style two-way ANOVA is closest to a Type III SS table.
    # Add mean squares to match Prism tables.
    if "sum_sq" in table.columns and "df" in table.columns:
        table.insert(2, "mean_sq", table["sum_sq"] / table["df"])
    table = table.rename(
        index={
            "C(_row)": f"{row_factor} (row factor)",
            "C(_col)": f"{col_factor} (column factor)",
            "C(_row):C(_col)": f"{row_factor} × {col_factor}",
            "C(_row, Sum)": f"{row_factor} (row factor)",
            "C(_col, Sum)": f"{col_factor} (column factor)",
            "C(_row, Sum):C(_col, Sum)": f"{row_factor} × {col_factor}",
            "C(_subject, Sum)": "Subject",
        }
    )
    # Clean up intercept label for Prism-like display.
    if "Intercept" in table.index:
        table = table.drop(index=["Intercept"])
    return table


def figure_to_png_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii")


def anova_to_records(table: pd.DataFrame) -> list[dict[str, Any]]:
    out = table.rename_axis("source").reset_index()
    return out.replace({np.nan: None}).to_dict(orient="records")


def prism_two_way_rm_anova_table(
    df: pd.DataFrame,
    *,
    row_factor: str,
    col_factor: str,
    subject: str,
    y: str,
) -> pd.DataFrame:
    """
    GraphPad Prism-style two-way ANOVA with matching (repeated measures in columns):

    Rows returned (like Prism):
      - Row factor
      - Column factor
      - Row factor x Column factor
      - Subject
      - Residual

    Error terms (split-plot / mixed ANOVA):
      - Row factor tested vs Subject (matching)
      - Column factor and Interaction tested vs Residual
    """
    d = df[[row_factor, col_factor, subject, y]].dropna().copy()
    if d.empty:
        raise ValueError("No rows available after dropping missing values.")

    d[row_factor] = d[row_factor].astype(str)
    d[col_factor] = d[col_factor].astype(str)
    d[subject] = d[subject].astype(str)

    # Ensure each subject belongs to exactly one row_factor level
    subj_groups = d.groupby(subject, observed=True)[row_factor].nunique()
    if (subj_groups > 1).any():
        bad = subj_groups[subj_groups > 1].index.tolist()[:10]
        raise ValueError(f"Some subjects appear in multiple groups (first 10): {bad}")

    rows = sorted(d[row_factor].unique().tolist())
    cols = sorted(d[col_factor].unique().tolist())
    a = len(rows)
    b = len(cols)
    if a < 2:
        raise ValueError(f"Need >=2 row-factor levels in '{row_factor}'.")
    if b < 2:
        raise ValueError(f"Need >=2 column-factor levels in '{col_factor}'.")

    # Balanced check: each subject should have all column levels
    subj_counts = d.groupby(subject, observed=True)[col_factor].nunique()
    if (subj_counts != b).any():
        raise ValueError(
            "Missing repeated-measures values: each subject must have all timepoints "
            f"({b} levels of '{col_factor}')."
        )

    # Counts
    subjects = sorted(d[subject].unique().tolist())
    N = len(subjects)

    # Means
    grand = float(d[y].mean())
    mean_row = d.groupby(row_factor, observed=True)[y].mean().to_dict()
    mean_col = d.groupby(col_factor, observed=True)[y].mean().to_dict()
    mean_cell = d.groupby([row_factor, col_factor], observed=True)[y].mean().to_dict()
    mean_subj = d.groupby(subject, observed=True)[y].mean().to_dict()
    mean_subj_row = d.groupby([row_factor, subject], observed=True)[y].mean().to_dict()

    # n_i subjects per row group
    n_i = d.groupby(row_factor, observed=True)[subject].nunique().to_dict()

    # Sums of squares (classic split-plot ANOVA)
    ss_total = float(((d[y] - grand) ** 2).sum())

    ss_row = float(b * sum(n_i[r] * (mean_row[r] - grand) ** 2 for r in rows))
    ss_subject = float(
        b
        * sum(
            (mean_subj_row[(r, s)] - mean_row[r]) ** 2
            for r in rows
            for s in sorted(d[d[row_factor] == r][subject].unique().tolist())
        )
    )
    ss_col = float(N * sum((mean_col[c] - grand) ** 2 for c in cols))
    ss_interaction = float(
        sum(
            n_i[r] * (mean_cell[(r, c)] - mean_row[r] - mean_col[c] + grand) ** 2
            for r in rows
            for c in cols
        )
    )

    # Residual (within-subject error) in a mixed RM ANOVA is the Subject×Column interaction within rows.
    # Compute directly rather than by subtraction to better match Prism and avoid drift/rounding issues:
    #   e = y_{r,s,c} - mean_{r,c} - mean_{r,s} + mean_r
    #   SS_resid = sum(e^2)
    ss_resid = 0.0
    for _, rr in d.iterrows():
        r = str(rr[row_factor])
        c = str(rr[col_factor])
        s = str(rr[subject])
        yv = float(rr[y])
        ss_resid += (yv - mean_cell[(r, c)] - mean_subj_row[(r, s)] + mean_row[r]) ** 2
    ss_resid = float(ss_resid)

    # Total SS identity check (allows tiny numeric differences).
    ss_total_calc = ss_row + ss_subject + ss_col + ss_interaction + ss_resid
    if np.isfinite(ss_total) and np.isfinite(ss_total_calc):
        # Clamp residual to fix tiny negative drift in other terms.
        # (Prism tables never show negative SS.)
        if ss_resid < 0 and abs(ss_resid) < 1e-9 * max(1.0, abs(ss_total)):
            ss_resid = 0.0

    # dfs
    df_row = a - 1
    df_subject = N - a
    df_col = b - 1
    df_inter = (a - 1) * (b - 1)
    df_resid = (N - a) * (b - 1)

    # mean squares
    ms_row = ss_row / df_row
    ms_subject = ss_subject / df_subject if df_subject > 0 else np.nan
    ms_col = ss_col / df_col
    ms_inter = ss_interaction / df_inter if df_inter > 0 else np.nan
    ms_resid = ss_resid / df_resid if df_resid > 0 else np.nan

    # F tests (Prism-style denominators)
    f_row = ms_row / ms_subject if np.isfinite(ms_subject) and ms_subject != 0 else np.nan
    p_row = stats.f.sf(f_row, df_row, df_subject) if np.isfinite(f_row) else np.nan

    f_col = ms_col / ms_resid if np.isfinite(ms_resid) and ms_resid != 0 else np.nan
    p_col = stats.f.sf(f_col, df_col, df_resid) if np.isfinite(f_col) else np.nan

    f_inter = ms_inter / ms_resid if np.isfinite(ms_resid) and ms_resid != 0 else np.nan
    p_inter = stats.f.sf(f_inter, df_inter, df_resid) if np.isfinite(f_inter) else np.nan

    # Prism also reports an F-test for "Subject" (do subjects differ overall?).
    # A common split-plot / RM ANOVA test uses Residual as the error term.
    f_subject = ms_subject / ms_resid if np.isfinite(ms_subject) and np.isfinite(ms_resid) and ms_resid != 0 else np.nan
    p_subject = stats.f.sf(f_subject, df_subject, df_resid) if np.isfinite(f_subject) else np.nan

    out = pd.DataFrame(
        [
            # Standard Prism-style naming for this function:
            # - row_factor = between-subject factor (e.g. group/treatment)
            # - col_factor = within-subject / repeated-measures factor (e.g. timepoint)
            [f"Row factor ({row_factor})", ss_row, df_row, ms_row, f_row, p_row],
            [f"Column factor ({col_factor})", ss_col, df_col, ms_col, f_col, p_col],
            [
                f"Row factor x Column factor ({row_factor} x {col_factor})",
                ss_interaction,
                df_inter,
                ms_inter,
                f_inter,
                p_inter,
            ],
            ["Subject", ss_subject, df_subject, ms_subject, f_subject, p_subject],
            ["Residual", ss_resid, df_resid, ms_resid, np.nan, np.nan],
        ],
        columns=["source", "SS", "DF", "MS", "F", "P value"],
    )
    return out

def analyze(
    df: pd.DataFrame,
    treatment: str,
    time_col: str,
    value_col: str,
    *,
    title: str = "",
    preview_rows: int = 20,
    cells: list[tuple[str, str]] | None = None,
    wells: list[str] | None = None,
    well_col: str | None = None,
    dark: bool = True,
    show_points: bool = True,
    show_significance: bool = True,
    sig_alpha: float = 0.05,
) -> dict[str, Any]:
    if treatment == time_col or treatment == value_col or time_col == value_col:
        raise ValueError("Treatment, time, and response columns must be distinct.")

    gt, gti, gy = guess_columns(df)

    df_use = df
    if wells:
        # If not provided, default to a common column name.
        wc = well_col or ("Well_name" if "Well_name" in df_use.columns else None)
        if wc is None:
            raise ValueError("Well filtering requested but no well column found. Pass well_col.")
        if wc not in df_use.columns:
            raise ValueError(f"Well column not found: {wc!r}")
        wanted = {str(w).strip().upper() for w in wells if str(w).strip()}
        df_use = df_use[df_use[wc].astype(str).str.upper().isin(wanted)]

    if cells:
        allowed = {(str(a), str(b)) for a, b in cells}
        df_use = df_use[df_use.apply(lambda r: (str(r[treatment]), str(r[time_col])) in allowed, axis=1)]

    agg = aggregate_cell(df_use, treatment, time_col, value_col)
    display_agg = agg.rename(columns={"mean": "Mean", "sem": "SEM", "_n": "N"})
    fig = plot_grouped_prism_style(
        agg,
        treatment,
        time_col,
        title=title.strip(),
        raw=df_use,
        value_col=value_col,
        subject_col=(well_col if well_col and well_col in df_use.columns else None),
        dark=dark,
        show_points=show_points,
        show_significance=show_significance,
        sig_alpha=sig_alpha,
    )
    sig_records = getattr(fig, "_prism_sig_records", None)
    plot_b64 = figure_to_png_base64(fig)

    anova_error: Optional[str] = None
    anova_records: list[dict[str, Any]] = []
    try:
        # Prism-style: treat `well_col` as the matched "Subject" when available.
        subj = well_col if well_col and well_col in df_use.columns else None
        anova_tbl = two_way_anova(df_use, treatment, time_col, value_col, subject=subj)
        anova_records = anova_to_records(anova_tbl)
    except Exception as e:
        anova_error = str(e)

    return {
        "columns": list(df.columns),
        "guess": {"treatment": gt, "time": gti, "value": gy},
        "preview": df.head(preview_rows).replace({np.nan: None}).to_dict(orient="records"),
        "cell_means": display_agg.replace({np.nan: None}).to_dict(orient="records"),
        "plot_png_base64": plot_b64,
        "anova": anova_records,
        "anova_error": anova_error,
        "sig_records": sig_records,
    }
