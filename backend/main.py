"""FastAPI server for Next.js: CSV in → Prism-style plot + two-way ANOVA JSON."""

from __future__ import annotations

import io
import json
import sys
import traceback
from pathlib import Path

# Allow importing shared `analysis` from repo root
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from analysis import analyze, guess_columns, prism_two_way_rm_anova_table

app = FastAPI(title="Prism-style analysis API")
API_VERSION = "2026-04-16-prism-anova-v2"

# Prism two-way RM ANOVA settings we mirror.
ANOVA_SETTINGS = {
    "include_interaction": True,
    "fit_full_model": True,
    "assume_sphericity": True,
    "sphericity_correction": "none",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def _unhandled_exc_handler(request: Request, exc: Exception):
    # Ensure we can see server-side tracebacks during development.
    print("UNHANDLED_EXCEPTION", request.method, request.url)
    traceback.print_exc()
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})


@app.on_event("startup")
def _startup_log() -> None:
    # Helps confirm which file/app uvicorn actually loaded
    import logging

    try:
        import backend.main as _m  # noqa: F401
        file_path = getattr(_m, "__file__", "unknown")
    except Exception:
        file_path = "import_failed"
    routes = []
    for r in getattr(app, "router", {}).routes if hasattr(app, "router") else []:
        p = getattr(r, "path", None)
        if p:
            routes.append(p)
    routes = sorted(set(routes))
    logging.getLogger("uvicorn.error").info(
        "[startup] api_version=%s file=%s routes=%s", API_VERSION, file_path, routes
    )


class GuessResponse(BaseModel):
    columns: list[str]
    treatment: str | None
    time: str | None
    value: str | None


class LevelsResponse(BaseModel):
    treatments: list[str]
    times: list[str]
    cells: list[dict]


class PrismGroupDef(BaseModel):
    name: str
    wells: str


class PrismAnalyzeResult(BaseModel):
    value_col: str
    plot_png_base64: str
    anova: list[dict]
    anova_error: str | None
    anova_format: str | None = None
    anova_columns: list[str] | None = None
    anova_settings: dict | None = None
    sig_records: list[dict] | None = None


class PrismAnalyzeResponse(BaseModel):
    matched_columns: list[str]
    results: list[PrismAnalyzeResult]
    anova_format: str | None = None
    anova_settings: dict | None = None

FILE_TIME_COL = "__file_timepoint"
GROUP_COL = "__group"

def _parse_wells(text: str) -> list[str]:
    """
    Parse user input like:
    - 'A1 A2 A3'
    - 'A1, A2, B3'
    - 'A1-A8' (same row letter)
    """
    t = (text or "").strip()
    if not t:
        return []
    t = t.replace(",", " ").replace(";", " ")
    parts = [p for p in t.split() if p]
    out: list[str] = []
    for p in parts:
        if "-" in p:
            a, b = p.split("-", 1)
            a = a.strip().upper()
            b = b.strip().upper()
            if len(a) >= 2 and len(b) >= 2 and a[0].isalpha() and b[0].isalpha() and a[0] == b[0]:
                try:
                    start = int(a[1:])
                    end = int(b[1:])
                    step = 1 if end >= start else -1
                    for n in range(start, end + step, step):
                        out.append(f"{a[0]}{n}")
                    continue
                except Exception:
                    pass
        out.append(p.strip().upper())
    # de-dupe preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for w in out:
        if w and w not in seen:
            seen.add(w)
            deduped.append(w)
    return deduped


def _read_csv_upload(file: UploadFile, raw: bytes) -> pd.DataFrame:
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV '{file.filename}': {e}") from e


def _merge_timepoint_files(files: list[UploadFile], raws: list[bytes], time_labels: list[str]) -> pd.DataFrame:
    if len(files) != len(time_labels):
        raise HTTPException(status_code=400, detail="time_labels length must match uploaded files.")
    frames: list[pd.DataFrame] = []
    for f, raw, lab in zip(files, raws, time_labels, strict=False):
        df = _read_csv_upload(f, raw)
        df = df.copy()
        df[FILE_TIME_COL] = str(lab)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _apply_groups(df: pd.DataFrame, *, well_col: str, groups: list[PrismGroupDef]) -> pd.DataFrame:
    if well_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Well column not found: {well_col!r}")
    existing_wells = set(df[well_col].astype(str).str.upper().dropna().tolist())

    well_to_group: dict[str, str] = {}
    duplicates: dict[str, list[str]] = {}  # well -> [group names]
    missing_by_group: dict[str, list[str]] = {}
    for g in groups:
        name = (g.name or "").strip()
        if not name:
            continue
        for w in _parse_wells(g.wells):
            if w not in existing_wells:
                missing_by_group.setdefault(name, []).append(w)
                continue
            if w in well_to_group and well_to_group[w] != name:
                duplicates.setdefault(w, [well_to_group[w]]).append(name)
                continue
            well_to_group[w] = name

    if not well_to_group:
        raise HTTPException(status_code=400, detail="No groups defined (or no wells assigned).")

    if missing_by_group:
        msg = "Some wells do not exist in the CSV. Fix these:\n"
        for grp, wells in missing_by_group.items():
            msg += f"- {grp}: {', '.join(wells)}\n"
        raise HTTPException(status_code=400, detail=msg.rstrip())

    if duplicates:
        msg = "Some wells were assigned to multiple groups. Fix these:\n"
        for w, grps in duplicates.items():
            msg += f"- {w}: {', '.join(grps)}\n"
        raise HTTPException(status_code=400, detail=msg.rstrip())

    out = df.copy()
    out["_well_norm"] = out[well_col].astype(str).str.upper()
    out[GROUP_COL] = out["_well_norm"].map(well_to_group)
    out = out.drop(columns=["_well_norm"])
    # Keep only rows assigned to a group
    out = out[out[GROUP_COL].notna()]
    return out


def _normalize(s: str) -> str:
    return "".join(ch for ch in (s or "").lower() if ch.isalnum())


def _match_measurement_columns(
    columns: list[str],
    *,
    bands: list[str],
    stat: str,
    features: list[str],
) -> list[str]:
    """
    Columns are typically like:
      Delta_mean_Offset, Delta_Burst_Mean_Offset, Theta_Mean_Burst_Duration, Alpha_...
    We match:
      - starts with band token (delta/theta/alpha)
      - contains stat token (mean/median) if provided
      - contains feature token (offset/exponent/peak/etc) if provided
    """
    bands_n = {_normalize(b) for b in bands if b}
    stat_n = _normalize(stat)
    feats_n = [_normalize(f) for f in features if str(f).strip()]

    matched: list[str] = []
    for c in columns:
        toks = [t for t in str(c).replace(" ", "_").split("_") if t]
        if not toks:
            continue
        band_tok = _normalize(toks[0])
        if band_tok not in bands_n:
            continue
        c_n = _normalize(c)
        if stat_n and stat_n not in c_n:
            continue
        if feats_n and not any(fn in c_n for fn in feats_n):
            continue
        matched.append(c)
    return matched


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/debug")
def debug() -> dict[str, str]:
    return {
        "status": "ok",
        "api_version": API_VERSION,
        "anova_format": "prism_two_way_rm_v1",
        "anova_settings": json.dumps(ANOVA_SETTINGS),
    }


@app.post("/guess-columns", response_model=GuessResponse)
async def guess_columns_endpoint(file: UploadFile = File(...)) -> GuessResponse:
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}") from e
    gt, gti, gy = guess_columns(df)
    return GuessResponse(columns=list(df.columns), treatment=gt, time=gti, value=gy)


@app.post("/levels", response_model=LevelsResponse)
async def levels_endpoint(
    file: UploadFile = File(...),
    treatment: str = Form(...),
    time: str = Form(...),
    wells: str = Form(""),
    well_col: str = Form("Well_name"),
) -> LevelsResponse:
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}") from e

    if treatment not in df.columns or time not in df.columns:
        raise HTTPException(status_code=400, detail="Selected columns not found in CSV.")

    w = _parse_wells(wells)
    df_use = df
    if w:
        if well_col not in df_use.columns:
            raise HTTPException(status_code=400, detail=f"Well column not found: {well_col!r}")
        df_use = df_use[df_use[well_col].astype(str).str.upper().isin(set(w))]

    d = df_use[[treatment, time]].dropna().copy()
    d[treatment] = d[treatment].astype(str)
    d[time] = d[time].astype(str)
    g = d.groupby([treatment, time], observed=True).size().reset_index(name="n")
    cells = g.rename(columns={treatment: "treatment", time: "time"}).replace({np.nan: None}).to_dict(orient="records")

    treatments = sorted(d[treatment].unique().tolist())
    times = sorted(d[time].unique().tolist())
    return LevelsResponse(treatments=treatments, times=times, cells=cells)


@app.post("/levels-multi", response_model=LevelsResponse)
async def levels_multi_endpoint(
    files: list[UploadFile] = File(...),
    treatment: str = Form(...),
    time_labels: str = Form(...),
    wells: str = Form(""),
    well_col: str = Form("Well_name"),
) -> LevelsResponse:
    try:
        labels = [str(x) for x in json.loads(time_labels)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid time_labels JSON: {e}") from e

    raws = [await f.read() for f in files]
    df = _merge_timepoint_files(files, raws, labels)

    if treatment not in df.columns:
        raise HTTPException(status_code=400, detail="Selected treatment column not found in CSV(s).")

    w = _parse_wells(wells)
    df_use = df
    if w:
        if well_col not in df_use.columns:
            raise HTTPException(status_code=400, detail=f"Well column not found: {well_col!r}")
        df_use = df_use[df_use[well_col].astype(str).str.upper().isin(set(w))]

    d = df_use[[treatment, FILE_TIME_COL]].dropna().copy()
    d[treatment] = d[treatment].astype(str)
    d[FILE_TIME_COL] = d[FILE_TIME_COL].astype(str)
    g = d.groupby([treatment, FILE_TIME_COL], observed=True).size().reset_index(name="n")
    cells = (
        g.rename(columns={treatment: "treatment", FILE_TIME_COL: "time"})
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    treatments = sorted(d[treatment].unique().tolist())
    times = sorted(d[FILE_TIME_COL].unique().tolist())
    return LevelsResponse(treatments=treatments, times=times, cells=cells)


@app.post("/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    treatment: str = Form(...),
    time: str = Form(...),
    value: str = Form(...),
    title: str = Form(""),
    cells: str = Form(""),
    wells: str = Form(""),
    well_col: str = Form("Well_name"),
    dark: bool = Form(True),
    show_points: bool = Form(True),
) -> dict:
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}") from e

    for col, name in [(treatment, "treatment"), (time, "time"), (value, "value")]:
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column not found: {name}={col!r}")

    parsed_cells: list[tuple[str, str]] | None = None
    if cells.strip():
        try:
            items = json.loads(cells)
            parsed_cells = [(str(it["treatment"]), str(it["time"])) for it in items]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid cells payload: {e}") from e

    try:
        return analyze(
            df,
            treatment,
            time,
            value,
            title=title,
            cells=parsed_cells,
            wells=_parse_wells(wells),
            well_col=well_col,
            dark=dark,
            show_points=show_points,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/analyze-multi")
async def analyze_multi_endpoint(
    files: list[UploadFile] = File(...),
    treatment: str = Form(...),
    value: str = Form(...),
    title: str = Form(""),
    time_labels: str = Form(...),
    cells: str = Form(""),
    wells: str = Form(""),
    well_col: str = Form("Well_name"),
    dark: bool = Form(True),
    show_points: bool = Form(True),
) -> dict:
    try:
        labels = [str(x) for x in json.loads(time_labels)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid time_labels JSON: {e}") from e

    raws = [await f.read() for f in files]
    df = _merge_timepoint_files(files, raws, labels)

    if treatment not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column not found: treatment={treatment!r}")
    if value not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column not found: value={value!r}")

    parsed_cells: list[tuple[str, str]] | None = None
    if cells.strip():
        try:
            items = json.loads(cells)
            parsed_cells = [(str(it["treatment"]), str(it["time"])) for it in items]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid cells payload: {e}") from e

    try:
        return analyze(
            df,
            treatment,
            FILE_TIME_COL,
            value,
            title=title,
            cells=parsed_cells,
            wells=_parse_wells(wells),
            well_col=well_col,
            dark=dark,
            show_points=show_points,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/prism-analyze-multi", response_model=PrismAnalyzeResponse)
async def prism_analyze_multi_endpoint(
    files: list[UploadFile] = File(...),
    time_labels: str = Form(...),
    well_col: str = Form("Well_name"),
    groups: str = Form(...),
    stat: str = Form("Mean"),
    features: str = Form("[\"Offset\"]"),
    bands: str = Form("[\"Delta\",\"Theta\",\"Alpha\"]"),
    title: str = Form(""),
    dark: bool = Form(True),
    show_points: bool = Form(True),
    show_significance: bool = Form(True),
    sig_alpha: float = Form(0.05),
    anova_table_orientation: str = Form("row=group,col=time"),
) -> PrismAnalyzeResponse:
    try:
        labels = [str(x) for x in json.loads(time_labels)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid time_labels JSON: {e}") from e

    try:
        group_items = json.loads(groups)
        group_defs = [PrismGroupDef(**it) for it in group_items]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid groups JSON: {e}") from e

    try:
        band_list = [str(x) for x in json.loads(bands)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid bands JSON: {e}") from e

    try:
        feature_list = [str(x) for x in json.loads(features)]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid features JSON: {e}") from e

    raws = [await f.read() for f in files]
    df = _merge_timepoint_files(files, raws, labels)
    df = _apply_groups(df, well_col=well_col, groups=group_defs)

    matched_cols = _match_measurement_columns(list(df.columns), bands=band_list, stat=stat, features=feature_list)
    if not matched_cols:
        raise HTTPException(
            status_code=400,
            detail="No matching measurement columns. Check Band/Statistic/Feature selections.",
        )

    results: list[PrismAnalyzeResult] = []
    anova_format = "prism_two_way_rm_v1"
    # Controls ONLY the displayed labels (not the SS/DF/MS/F/P computations).
    orientation = str(anova_table_orientation or "row=group,col=time").strip().lower()
    for value_col in matched_cols:
        r = analyze(
            df,
            GROUP_COL,
            FILE_TIME_COL,
            value_col,
            title=(title or f"{value_col}").strip(),
            well_col=well_col,
            dark=dark,
            show_points=show_points,
            show_significance=show_significance,
            sig_alpha=sig_alpha,
        )
        # Force Prism-style matched two-way ANOVA (Subject = well).
        anova_error = None
        anova_records: list[dict] = []
        anova_cols: list[str] | None = None
        try:
            anova_tbl = prism_two_way_rm_anova_table(
                df,
                row_factor=GROUP_COL,
                col_factor=FILE_TIME_COL,
                subject=well_col,
                y=value_col,
            )
            if "source" in anova_tbl.columns and orientation in ("row=time,col=group", "row=time, col=group"):
                def _swap_labels(src: str) -> str:
                    s = str(src)
                    s = s.replace(f"Row factor ({GROUP_COL})", f"Row factor ({FILE_TIME_COL})")
                    s = s.replace(f"Column factor ({FILE_TIME_COL})", f"Column factor ({GROUP_COL})")
                    s = s.replace(
                        f"Row factor x Column factor ({GROUP_COL} x {FILE_TIME_COL})",
                        f"Row factor x Column factor ({FILE_TIME_COL} x {GROUP_COL})",
                    )
                    return s

                anova_tbl = anova_tbl.copy()
                anova_tbl["source"] = anova_tbl["source"].map(_swap_labels)
            anova_cols = list(anova_tbl.columns)
            anova_records = anova_tbl.replace({np.nan: None}).to_dict(orient="records")
        except Exception as e:
            anova_error = str(e)
        results.append(
            PrismAnalyzeResult(
                value_col=value_col,
                plot_png_base64=r["plot_png_base64"],
                anova=anova_records,
                anova_error=anova_error,
                anova_format=anova_format,
                anova_columns=anova_cols,
                anova_settings=ANOVA_SETTINGS,
                sig_records=r.get("sig_records"),
            )
        )

    return PrismAnalyzeResponse(
        matched_columns=matched_cols,
        results=results,
        anova_format=anova_format,
        anova_settings=ANOVA_SETTINGS,
    )
