"""Generate a standalone, offline interactive HTML report from pipeline artifacts."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from .constants import N_BAGS

REQUIRED_CANDIDATE_COLS = (
    "card_number",
    "pu_proba",
    "ordinary_proba",
    "plausible_business",
)
REQUIRED_IMPORTANCE_COLS = (
    "feature",
    "mean_importance",
    "std_importance",
    "min_importance",
    "max_importance",
    "cv",
)

MODEL_SPECS = (
    (
        "logistic_regression",
        "Logistic Regression",
        "Interpretable baseline (WOE + StandardScaler, 8 features)",
        "#64748B",
    ),
    (
        "naive_lightgbm",
        "Naive LightGBM",
        "Supervised benchmark (binary LightGBM, 10 features)",
        "#C2410C",
    ),
    (
        "pu_bagging",
        "PU Bagging",
        "Positive-Unlabeled ensemble (Mordelet & Vert, 2014)",
        "#0B5C7A",
    ),
)

DEFAULT_REPORT_TITLE = "MDQ Card Classifier: Interactive PU Learning Report"


def _escape(value: Any) -> str:
    """HTML-escape any value including quotes for safe server-side interpolation."""
    return html.escape("" if value is None else str(value), quote=True)


def _clean_number(value: Any) -> float | None:
    """Convert numeric value to finite float, returning None for NaN/Inf/missing."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _clean_bool(value: Any) -> bool:
    """Parse boolean flag robustly from CSV values."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value) and not (isinstance(value, float) and math.isnan(value))
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "t"}


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats with None so JSON serialization is strict."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML <script> element."""
    raw = json.dumps(_sanitize_json(data), ensure_ascii=False, allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_int(value: Any) -> str:
    num = _clean_number(value)
    return f"{int(round(num)):,}" if num is not None else "n/a"


def _fmt_float(value: Any, decimals: int = 4) -> str:
    num = _clean_number(value)
    return f"{num:.{decimals}f}" if num is not None else "n/a"


def _fmt_pct(value: Any, decimals: int = 1) -> str:
    num = _clean_number(value)
    return f"{num * 100:.{decimals}f}%" if num is not None else "n/a"


def load_report_artifacts(output_dir: str | Path) -> dict[str, Any]:
    """Load metrics.json, hidden_entrepreneurs.csv, and pu_feature_importance.csv."""
    base = Path(output_dir)
    metrics_path = base / "metrics.json"
    candidates_path = base / "hidden_entrepreneurs.csv"
    importance_path = base / "pu_feature_importance.csv"

    for artifact_path in (metrics_path, candidates_path, importance_path):
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Missing required pipeline artifact: {artifact_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    candidates_df = pd.read_csv(candidates_path, dtype={"card_number": str})
    importance_df = pd.read_csv(importance_path)

    missing_cand = [c for c in REQUIRED_CANDIDATE_COLS if c not in candidates_df.columns]
    if missing_cand:
        raise ValueError(f"hidden_entrepreneurs.csv is missing columns: {missing_cand}")

    missing_imp = [c for c in REQUIRED_IMPORTANCE_COLS if c not in importance_df.columns]
    if missing_imp:
        raise ValueError(f"pu_feature_importance.csv is missing columns: {missing_imp}")

    # Sort candidates by descending PU probability and build clean JSON records.
    if not candidates_df.empty:
        candidates_df = candidates_df.sort_values(
            "pu_proba", ascending=False, kind="mergesort"
        ).reset_index(drop=True)

    optional_cols = [
        col
        for col in ("dominant_mcc", "concentration_index", "avg_amount", "weekend_share")
        if col in candidates_df.columns
    ]

    candidates_records: list[dict[str, Any]] = []
    for idx, row in candidates_df.iterrows():
        pu_p = _clean_number(row["pu_proba"])
        ord_p = _clean_number(row["ordinary_proba"])
        rec: dict[str, Any] = {
            "rank": idx + 1,
            "card_number": "" if pd.isna(row["card_number"]) else str(row["card_number"]),
            "pu_proba": pu_p if pu_p is not None else 0.0,
            "ordinary_proba": ord_p if ord_p is not None else 0.0,
            "plausible_business": _clean_bool(row["plausible_business"]),
        }
        if "dominant_mcc" in optional_cols:
            raw_mcc = row["dominant_mcc"]
            rec["dominant_mcc"] = "" if pd.isna(raw_mcc) else str(raw_mcc)
        if "concentration_index" in optional_cols:
            rec["concentration_index"] = _clean_number(row["concentration_index"])
        if "avg_amount" in optional_cols:
            rec["avg_amount"] = _clean_number(row["avg_amount"])
        if "weekend_share" in optional_cols:
            rec["weekend_share"] = _clean_number(row["weekend_share"])
        candidates_records.append(rec)

    if not importance_df.empty:
        importance_df = importance_df.sort_values(
            "mean_importance", ascending=False, kind="mergesort"
        ).reset_index(drop=True)

    importance_records: list[dict[str, Any]] = []
    for _, row in importance_df.iterrows():
        importance_records.append(
            {
                "feature": "" if pd.isna(row["feature"]) else str(row["feature"]),
                "mean_importance": _clean_number(row["mean_importance"]) or 0.0,
                "std_importance": _clean_number(row["std_importance"]) or 0.0,
                "min_importance": _clean_number(row["min_importance"]) or 0.0,
                "max_importance": _clean_number(row["max_importance"]) or 0.0,
                "cv": _clean_number(row["cv"]) or 0.0,
            }
        )

    n_bags = int(metrics.get("training", {}).get("n_bags", N_BAGS))

    return {
        "metrics": metrics,
        "candidates": candidates_records,
        "optional_columns": optional_cols,
        "feature_importance": importance_records,
        "n_bags": n_bags,
    }


def _render_model_rows(models_dict: dict[str, Any], n_bags: int) -> str:
    rows: list[str] = []
    for key, label, role, color in MODEL_SPECS:
        m = models_dict.get(key, {})
        display_label = f"{label} ({n_bags}-bag)" if key == "pu_bagging" else label
        rows.append(
            "<tr>"
            f'<td><span class="model-swatch" style="background:{_escape(color)}"></span>'
            f"<strong>{_escape(display_label)}</strong>"
            f'<div class="cell-sub">{_escape(role)}</div></td>'
            f'<td class="num">{_escape(_fmt_float(m.get("roc_auc")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("accuracy")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("f1_binary")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("f1_macro")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("precision")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("recall")))}</td>'
            f'<td class="num">{_escape(_fmt_float(m.get("threshold"), 3))}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_importance_rows(feature_importance: Sequence[dict[str, Any]]) -> str:
    rows: list[str] = []
    for item in feature_importance:
        rows.append(
            "<tr>"
            f'<td class="mono">{_escape(item.get("feature", ""))}</td>'
            f'<td class="num">{_escape(_fmt_float(item.get("mean_importance"), 2))}</td>'
            f'<td class="num">{_escape(_fmt_float(item.get("std_importance"), 2))}</td>'
            f'<td class="num">{_escape(_fmt_float(item.get("min_importance"), 1))}</td>'
            f'<td class="num">{_escape(_fmt_float(item.get("max_importance"), 1))}</td>'
            f'<td class="num">{_escape(_fmt_float(item.get("cv"), 3))}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_candidate_rows_fallback(
    candidates: Sequence[dict[str, Any]],
    optional_cols: Sequence[str],
) -> str:
    """Render initial escaped candidate rows in static HTML for no-JS readability and safety."""
    rows: list[str] = []
    for row in candidates[:25]:
        plausible = bool(row.get("plausible_business"))
        status_cls = "status-yes" if plausible else "status-no"
        status_text = "Plausible B2B" if plausible else "Review needed"
        delta = (row.get("pu_proba") or 0.0) - (row.get("ordinary_proba") or 0.0)
        extra_cells: list[str] = []
        if "dominant_mcc" in optional_cols:
            extra_cells.append(f'<td class="mono">{_escape(row.get("dominant_mcc", ""))}</td>')
        if "concentration_index" in optional_cols:
            extra_cells.append(
                f'<td class="num">{_escape(_fmt_float(row.get("concentration_index"), 2))}</td>'
            )
        if "avg_amount" in optional_cols:
            val = _clean_number(row.get("avg_amount"))
            extra_cells.append(
                f'<td class="num">{_escape(f"{val:,.0f}" if val is not None else "n/a")}</td>'
            )
        if "weekend_share" in optional_cols:
            extra_cells.append(
                f'<td class="num">{_escape(_fmt_pct(row.get("weekend_share"), 1))}</td>'
            )
        rows.append(
            "<tr>"
            f'<td class="num">{_escape(row.get("rank"))}</td>'
            f'<td class="mono">{_escape(row.get("card_number", ""))}</td>'
            f'<td class="num strong">{_escape(_fmt_float(row.get("pu_proba"), 4))}</td>'
            f'<td class="num">{_escape(_fmt_float(row.get("ordinary_proba"), 4))}</td>'
            f'<td class="num">{_escape(f"{delta:+.4f}")}</td>'
            f'<td><span class="status-cell {status_cls}">{status_text}</span></td>'
            f'{"".join(extra_cells)}'
            "</tr>"
        )
    return "\n".join(rows)


def render_html_report(
    payload: dict[str, Any],
    *,
    title: str = DEFAULT_REPORT_TITLE,
) -> str:
    """Render a self-contained, zero-CDN interactive HTML report string."""
    metrics = payload.get("metrics", {})
    dataset = metrics.get("dataset", {})
    models_dict = metrics.get("models", {})
    cand_meta = metrics.get("candidates", {})
    candidates = payload.get("candidates", [])
    optional_cols = payload.get("optional_columns", [])
    feature_importance = payload.get("feature_importance", [])
    n_bags = int(payload.get("n_bags", N_BAGS))

    n_candidates = len(candidates)
    slider_max = max(n_candidates, 1)
    default_top_n = n_candidates if n_candidates > 0 else 1
    default_threshold = _clean_number(cand_meta.get("dynamic_threshold"))
    if default_threshold is None:
        default_threshold = candidates[-1]["pu_proba"] if candidates else 0.50

    optional_headers = ""
    if "dominant_mcc" in optional_cols:
        optional_headers += '<th scope="col">Dominant MCC</th>'
    if "concentration_index" in optional_cols:
        optional_headers += '<th scope="col" class="num">Concentration</th>'
    if "avg_amount" in optional_cols:
        optional_headers += '<th scope="col" class="num">Avg amount (KZT)</th>'
    if "weekend_share" in optional_cols:
        optional_headers += '<th scope="col" class="num">Weekend share</th>'

    bus_q25_str = (
        f"{cand_meta['bus_avg_amount_q25']:,.1f} KZT"
        if _clean_number(cand_meta.get("bus_avg_amount_q25")) is not None
        else "train business Q25"
    )

    embedded_payload = {
        "n_bags": n_bags,
        "dataset": dataset,
        "models": models_dict,
        "candidates_meta": cand_meta,
        "candidates": candidates,
        "optional_columns": list(optional_cols),
        "feature_importance": feature_importance,
    }
    safe_json = _safe_json_for_script(embedded_payload)

    escaped_title = _escape(title)
    model_rows_html = _render_model_rows(models_dict, n_bags)
    importance_rows_html = _render_importance_rows(feature_importance)
    fallback_candidate_rows = _render_candidate_rows_fallback(candidates, optional_cols)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escaped_title}</title>
  <style>
    :root {{
      --bg: #f6f8fb;
      --surface: #ffffff;
      --surface-subtle: #eef2f7;
      --ink: #0f172a;
      --muted: #475569;
      --border: #d8e1ec;
      --accent: #0b5c7a;
      --accent-soft: #e6f2f7;
      --lgbm: #c2410c;
      --logreg: #64748b;
      --positive: #15803d;
      --positive-bg: #eaf7ee;
      --warn: #9a3412;
      --warn-bg: #fff3eb;
      --warn-border: #fdba74;
      --font-sans: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
      --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --text-h2: 1.25rem;
      --text-body: 0.9375rem;
      --text-sm: 0.8125rem;
      --radius: 10px;
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}

    html {{
      scroll-behavior: smooth;
      background: var(--bg);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 16px;
      line-height: 1.6;
    }}

    body {{
      margin: 0;
      font-size: var(--text-body);
      color: var(--ink);
      background: var(--bg);
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
    }}

    .site-header {{
      position: sticky;
      top: 0;
      z-index: 40;
      background: rgba(246, 248, 251, 0.94);
      backdrop-filter: blur(8px);
      border-bottom: 1px solid var(--border);
    }}

    .header-inner {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 0.75rem 1.5rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1.5rem;
    }}

    .brand {{
      font-size: 1.0625rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
      text-decoration: none;
      white-space: nowrap;
    }}

    .nav-links {{
      display: flex;
      align-items: center;
      gap: 1.25rem;
      flex-wrap: wrap;
    }}

    .nav-links a {{
      font-size: var(--text-sm);
      font-weight: 500;
      color: var(--muted);
      text-decoration: none;
      transition: color 180ms cubic-bezier(0.22, 1, 0.36, 1);
    }}

    .nav-links a:hover,
    .nav-links a:focus-visible {{
      color: var(--accent);
    }}

    .container {{
      max-width: 1180px;
      margin: 0 auto;
      padding: 2rem 1.5rem 4rem;
    }}

    .masthead {{
      padding-bottom: 1.75rem;
      border-bottom: 1px solid var(--border);
    }}

    h1 {{
      margin: 0 0 0.65rem;
      font-size: clamp(1.75rem, 3.1vw, 2.35rem);
      font-weight: 750;
      line-height: 1.15;
      letter-spacing: -0.03em;
      color: var(--ink);
    }}

    .subtitle {{
      margin: 0;
      max-width: 65ch;
      color: var(--muted);
      font-size: var(--text-body);
    }}

    .summary-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 1rem;
      margin-top: 1.5rem;
    }}

    .metric-tile {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1rem 1.1rem;
    }}

    .metric-label {{
      font-size: var(--text-sm);
      color: var(--muted);
      margin: 0 0 0.25rem;
    }}

    .metric-value {{
      font-size: 1.45rem;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
      margin: 0;
      line-height: 1.2;
    }}

    .metric-detail {{
      font-size: var(--text-sm);
      color: var(--muted);
      margin: 0.3rem 0 0;
    }}

    section.panel {{
      margin-top: 2.25rem;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 1.5rem;
      scroll-margin-top: 4.5rem;
    }}

    .section-head {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
      margin-bottom: 1.15rem;
    }}

    h2 {{
      margin: 0 0 0.25rem;
      font-size: var(--text-h2);
      font-weight: 700;
      letter-spacing: -0.02em;
      color: var(--ink);
    }}

    .section-desc {{
      margin: 0;
      max-width: 65ch;
      color: var(--muted);
      font-size: var(--text-body);
    }}

    .segmented {{
      display: inline-flex;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 3px;
      gap: 2px;
    }}

    .segmented button {{
      border: 0;
      background: transparent;
      color: var(--muted);
      font-family: inherit;
      font-size: var(--text-sm);
      font-weight: 600;
      padding: 0.4rem 0.75rem;
      border-radius: 6px;
      cursor: pointer;
      transition: background-color 160ms cubic-bezier(0.22, 1, 0.36, 1),
                  color 160ms cubic-bezier(0.22, 1, 0.36, 1);
    }}

    .segmented button[aria-pressed="true"] {{
      background: var(--surface);
      color: var(--ink);
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
    }}

    .chart-stage {{
      width: 100%;
      background: #fbfcfe;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.85rem;
      margin-bottom: 1.25rem;
      overflow-x: auto;
    }}

    .chart-stage svg {{
      display: block;
      width: 100%;
      height: auto;
      max-width: 100%;
    }}

    .legend-row {{
      display: flex;
      align-items: center;
      gap: 1.25rem;
      flex-wrap: wrap;
      font-size: var(--text-sm);
      color: var(--muted);
      margin-bottom: 0.65rem;
    }}

    .legend-item {{
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
    }}

    .model-swatch {{
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 2px;
      margin-right: 0.45rem;
      vertical-align: middle;
    }}

    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: var(--text-sm);
      background: var(--surface);
    }}

    thead th {{
      text-align: left;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-subtle);
      padding: 0.65rem 0.8rem;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}

    tbody td {{
      padding: 0.65rem 0.8rem;
      border-bottom: 1px solid #edf2f7;
      vertical-align: middle;
    }}

    tbody tr:last-child td {{
      border-bottom: 0;
    }}

    tbody tr:hover {{
      background: #f8fafd;
    }}

    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}

    .strong {{
      font-weight: 700;
      color: var(--accent);
    }}

    .mono {{
      font-family: var(--font-mono);
      font-size: 0.8125rem;
    }}

    .cell-sub {{
      font-size: var(--text-sm);
      color: var(--muted);
      margin-top: 0.1rem;
    }}

    .controls-bar {{
      display: grid;
      grid-template-columns: minmax(260px, 1.4fr) minmax(220px, 1fr) minmax(180px, 0.8fr);
      gap: 1rem;
      align-items: end;
      padding: 1rem;
      background: var(--surface-subtle);
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 1.15rem;
    }}

    .control-group {{
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
    }}

    .control-label {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      font-size: var(--text-sm);
      font-weight: 600;
      color: var(--ink);
    }}

    .control-value {{
      color: var(--accent);
      font-weight: 700;
    }}

    input[type="range"] {{
      width: 100%;
      accent-color: var(--accent);
      cursor: pointer;
    }}

    input[type="search"] {{
      width: 100%;
      padding: 0.48rem 0.7rem;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-family: inherit;
      font-size: var(--text-sm);
      color: var(--ink);
      background: var(--surface);
    }}

    .live-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 0.75rem;
      margin-bottom: 1.15rem;
    }}

    .live-cell {{
      padding: 0.75rem 0.9rem;
      background: var(--surface-subtle);
      border-radius: 8px;
      border: 1px solid var(--border);
    }}

    .live-cell .metric-value {{
      font-size: 1.2rem;
    }}

    .status-cell {{
      display: inline-block;
      padding: 0.16rem 0.5rem;
      border-radius: 5px;
      font-size: 0.78rem;
      font-weight: 600;
      white-space: nowrap;
    }}

    .status-yes {{
      color: var(--positive);
      background: var(--positive-bg);
    }}

    .status-no {{
      color: var(--muted);
      background: var(--surface-subtle);
    }}

    section.panel.caveats-panel {{
      background: var(--warn-bg);
      border-color: var(--warn-border);
    }}

    .caveats-panel h2 {{
      color: var(--warn);
    }}

    .caveats-list {{
      margin: 0.85rem 0 0;
      padding-left: 1.2rem;
      display: grid;
      gap: 0.65rem;
      max-width: 72ch;
    }}

    .caveats-list li {{
      color: var(--ink);
      font-size: var(--text-body);
    }}

    .footnote {{
      margin-top: 0.85rem;
      font-size: var(--text-sm);
      color: var(--muted);
    }}

    .site-footer {{
      margin-top: 2.25rem;
      padding-top: 1.25rem;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
      flex-wrap: wrap;
      font-size: var(--text-sm);
      color: var(--muted);
    }}

    @media (max-width: 900px) {{
      .summary-grid,
      .live-strip {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
      .controls-bar {{
        grid-template-columns: 1fr;
      }}
    }}

    @media (max-width: 640px) {{
      .header-inner {{
        padding: 0.65rem 1rem;
        gap: 0.75rem;
      }}
      .nav-links {{
        flex-wrap: nowrap;
        overflow-x: auto;
        white-space: nowrap;
        gap: 0.9rem;
        scrollbar-width: none;
      }}
      .nav-links::-webkit-scrollbar {{
        display: none;
      }}
      .chart-stage svg {{
        min-width: 580px;
      }}
      .container {{
        padding: 1.25rem 1rem 3rem;
      }}
      section.panel {{
        padding: 1.1rem;
      }}
      .summary-grid,
      .live-strip {{
        grid-template-columns: 1fr;
      }}
    }}

    @media (prefers-reduced-motion: reduce) {{
      html {{ scroll-behavior: auto; }}
      *, *::before, *::after {{ transition: none !important; }}
    }}
  </style>
</head>
<body>
  <header class="site-header">
    <div class="header-inner">
      <a class="brand" href="#overview">MDQ Card Classifier</a>
      <nav class="nav-links" aria-label="Report sections">
        <a href="#overview">Overview</a>
        <a href="#models">Models</a>
        <a href="#candidates">Candidates</a>
        <a href="#stability">Stability</a>
        <a href="#limitations">Limitations</a>
      </nav>
    </div>
  </header>

  <main class="container">
    <div id="overview" class="masthead">
      <h1>{escaped_title}</h1>
      <p class="subtitle">
        Offline Positive-Unlabeled (PU) Bagging diagnostic report generated directly from pipeline artifacts
        (<code>metrics.json</code>, <code>hidden_entrepreneurs.csv</code>, and <code>pu_feature_importance.csv</code>).
      </p>

      <div class="summary-grid">
        <div class="metric-tile">
          <p class="metric-label">Scored consumer pool</p>
          <p class="metric-value">{_escape(_fmt_int(dataset.get("consumer_cards")))}</p>
          <p class="metric-detail">{_escape(_fmt_int(dataset.get("consumer_transactions")))} consumer transactions</p>
        </div>
        <div class="metric-tile">
          <p class="metric-label">Positive business cards</p>
          <p class="metric-value">{_escape(_fmt_int(dataset.get("business_cards")))}</p>
          <p class="metric-detail">{_escape(_fmt_int(dataset.get("business_transactions")))} business transactions</p>
        </div>
        <div class="metric-tile">
          <p class="metric-label">Exported PU candidates</p>
          <p class="metric-value">{_escape(_fmt_int(cand_meta.get("top_n", n_candidates)))}</p>
          <p class="metric-detail">Dynamic cutoff: {_escape(_fmt_float(default_threshold, 4))} ({_escape(n_bags)} PU bags)</p>
        </div>
        <div class="metric-tile">
          <p class="metric-label">B2B heuristic proxy-precision</p>
          <p class="metric-value">{_escape(_fmt_pct(cand_meta.get("proxy_precision"), 1))}</p>
          <p class="metric-detail">{_escape(_fmt_int(cand_meta.get("plausible_business_count")))} / {_escape(_fmt_int(cand_meta.get("top_n", n_candidates)))} pass all 4 B2B rules</p>
        </div>
      </div>
    </div>

    <section id="models" class="panel" aria-labelledby="models-heading">
      <div class="section-head">
        <div>
          <h2 id="models-heading">Three-model comparison on held-out test split</h2>
          <p class="section-desc">
            Evaluated on {_escape(_fmt_int(dataset.get("test_cards")))} held-out cards
            (split: {_escape(_fmt_int(dataset.get("train_cards")))} train /
            {_escape(_fmt_int(dataset.get("val_cards")))} val /
            {_escape(_fmt_int(dataset.get("test_cards")))} test).
            Under PU assumptions, labeled consumer "false positives" include target hidden business cards.
          </p>
        </div>
        <div class="segmented" role="group" aria-label="Model chart axis scale">
          <button type="button" id="scale-full-btn" aria-pressed="true">Full 0 to 1 scale</button>
          <button type="button" id="scale-zoom-btn" aria-pressed="false">Zoomed differences</button>
        </div>
      </div>

      <div class="legend-row" aria-hidden="true">
        <span class="legend-item"><span class="model-swatch" style="background:#64748b"></span>Logistic Regression</span>
        <span class="legend-item"><span class="model-swatch" style="background:#c2410c"></span>Naive LightGBM</span>
        <span class="legend-item"><span class="model-swatch" style="background:#0b5c7a"></span>PU Bagging ({_escape(n_bags)}-bag)</span>
      </div>

      <div class="chart-stage">
        <svg id="model-comparison-svg" viewBox="0 0 920 260" role="img" aria-label="Bar chart comparing Logistic Regression, Naive LightGBM, and PU Bagging across test metrics"></svg>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col" class="num">ROC-AUC</th>
              <th scope="col" class="num">Accuracy</th>
              <th scope="col" class="num">F1 (binary)</th>
              <th scope="col" class="num">F1 (macro)</th>
              <th scope="col" class="num">Precision</th>
              <th scope="col" class="num">Recall</th>
              <th scope="col" class="num">Val threshold</th>
            </tr>
          </thead>
          <tbody>
            {model_rows_html}
          </tbody>
        </table>
      </div>
    </section>

    <section id="candidates" class="panel" aria-labelledby="candidates-heading">
      <div class="section-head">
        <div>
          <h2 id="candidates-heading">Interactive Top-N and probability threshold explorer</h2>
          <p class="section-desc">
            Adjust analyst review capacity (Top-N) or minimum PU probability threshold to inspect candidate volume,
            B2B heuristic agreement, and score separation relative to Naive LightGBM.
          </p>
        </div>
        <div class="segmented" role="group" aria-label="Selection mode">
          <button type="button" id="mode-topn-btn" aria-pressed="true">Top-N capacity</button>
          <button type="button" id="mode-thresh-btn" aria-pressed="false">Probability threshold</button>
        </div>
      </div>

      <div class="controls-bar">
        <div class="control-group" id="topn-control-wrap">
          <label class="control-label" for="topn-slider">
            <span>Review capacity (Top-N)</span>
            <span class="control-value" id="topn-readout">{_escape(default_top_n)} cards</span>
          </label>
          <input type="range" id="topn-slider" min="1" max="{_escape(slider_max)}" step="1" value="{_escape(default_top_n)}">
        </div>

        <div class="control-group" id="thresh-control-wrap" hidden>
          <label class="control-label" for="thresh-slider">
            <span>Minimum PU probability</span>
            <span class="control-value" id="thresh-readout">p &ge; {_escape(_fmt_float(default_threshold, 2))}</span>
          </label>
          <input type="range" id="thresh-slider" min="0" max="1" step="0.01" value="{_escape(_fmt_float(default_threshold, 2))}">
        </div>

        <div class="control-group">
          <span class="control-label">Heuristic filter</span>
          <div class="segmented" role="group" aria-label="Filter candidates by B2B heuristic">
            <button type="button" data-b2b-filter="all" aria-pressed="true">All</button>
            <button type="button" data-b2b-filter="true" aria-pressed="false">Plausible B2B</button>
            <button type="button" data-b2b-filter="false" aria-pressed="false">Review needed</button>
          </div>
        </div>

        <div class="control-group">
          <label class="control-label" for="candidate-search">Filter card ID or MCC</label>
          <input type="search" id="candidate-search" placeholder="Search card or MCC...">
        </div>
      </div>

      <div class="live-strip">
        <div class="live-cell">
          <p class="metric-label">Selected candidates</p>
          <p class="metric-value" id="kpi-selected">{_escape(n_candidates)}</p>
        </div>
        <div class="live-cell">
          <p class="metric-label">Min PU score in slice</p>
          <p class="metric-value" id="kpi-cutoff">{_escape(_fmt_float(default_threshold, 4))}</p>
        </div>
        <div class="live-cell">
          <p class="metric-label">B2B proxy-precision</p>
          <p class="metric-value" id="kpi-proxy">{_escape(_fmt_pct(cand_meta.get("proxy_precision"), 1))}</p>
        </div>
        <div class="live-cell">
          <p class="metric-label">Mean score lift (PU minus LGBM)</p>
          <p class="metric-value" id="kpi-lift">0.0000</p>
        </div>
      </div>

      <div class="section-head" style="margin-bottom:0.65rem;">
        <div class="legend-row" style="margin-bottom:0;">
          <span class="legend-item"><span class="model-swatch" style="background:#0b5c7a"></span>Selected PU candidates</span>
          <span class="legend-item"><span class="model-swatch" style="background:#15803d"></span>Plausible B2B heuristic</span>
          <span class="legend-item"><span class="model-swatch" style="background:#c2410c"></span>Naive LightGBM score</span>
        </div>
        <div class="segmented" role="group" aria-label="Candidate chart mode">
          <button type="button" id="chart-rank-btn" aria-pressed="true">Rank decay curve</button>
          <button type="button" id="chart-scatter-btn" aria-pressed="false">PU vs LightGBM scatter</button>
        </div>
      </div>

      <div class="chart-stage">
        <svg id="candidate-svg" viewBox="0 0 920 270" role="img" aria-label="Interactive candidate probability plot"></svg>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col" class="num">Rank</th>
              <th scope="col">Card number</th>
              <th scope="col" class="num">PU proba</th>
              <th scope="col" class="num">Naive LGBM</th>
              <th scope="col" class="num">Delta (PU - LGBM)</th>
              <th scope="col">B2B heuristic</th>
              {optional_headers}
            </tr>
          </thead>
          <tbody id="candidates-tbody">
            {fallback_candidate_rows}
          </tbody>
        </table>
      </div>
      <p class="footnote" id="table-status">Showing {_escape(min(n_candidates, 25))} of {_escape(n_candidates)} exported candidates.</p>
    </section>

    <section id="stability" class="panel" aria-labelledby="stability-heading">
      <div class="section-head">
        <div>
          <h2 id="stability-heading">Feature importance stability across {_escape(n_bags)} PU bags</h2>
          <p class="section-desc">
            Mean LightGBM split importance with &plusmn;1 standard deviation bands, full min-to-max bag range whiskers,
            and coefficient of variation (CV = std / mean; lower CV indicates stronger stability across bags).
          </p>
        </div>
        <div class="segmented" role="group" aria-label="Sort feature importance">
          <button type="button" id="sort-mean-btn" aria-pressed="true">Sort by mean importance</button>
          <button type="button" id="sort-cv-btn" aria-pressed="false">Sort by stability (CV)</button>
        </div>
      </div>

      <div class="chart-stage">
        <svg id="importance-svg" viewBox="0 0 920 320" role="img" aria-label="Horizontal error-bar chart of PU feature importance mean plus or minus standard deviation and CV"></svg>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th scope="col">Feature</th>
              <th scope="col" class="num">Mean splits</th>
              <th scope="col" class="num">Std across bags</th>
              <th scope="col" class="num">Min</th>
              <th scope="col" class="num">Max</th>
              <th scope="col" class="num">CV (std / mean)</th>
            </tr>
          </thead>
          <tbody id="importance-tbody">
            {importance_rows_html}
          </tbody>
        </table>
      </div>
    </section>

    <section id="limitations" class="panel caveats-panel" aria-labelledby="limitations-heading">
      <h2 id="limitations-heading">Limitations &amp; Caveats</h2>
      <p class="section-desc" style="color:var(--ink);">
        Interpret candidate rankings and held-out classification metrics with the following methodological caveats before operational use:
      </p>
      <ul class="caveats-list">
        <li>
          <strong>Synthetic competition dataset:</strong> Near-perfect ROC-AUC and F1 scores on the labeled test split reflect clean class separation in synthetic competition transactions rather than expected accuracy on noisy production retail-bank portfolios.
        </li>
        <li>
          <strong>No ground truth for unlabeled consumer cards:</strong> The <code>plausible_business</code> flag and <code>proxy_precision</code> measure agreement with a four-rule B2B heuristic (concentration index &ge; 70% of reference 7.71, average amount &ge; {_escape(bus_q25_str)}, weekend share &le; 20%, and dominant MCC in the B2B reference set), not confirmed KYC business status.
        </li>
        <li>
          <strong>Heuristic and feature-subset sensitivity:</strong> Proxy-precision is sensitive to feature choice and heuristic cutoffs. In notebook ablations, restricting PU Bagging to the top three time/channel shares lifted heuristic <code>prec@100</code> from 0.25 to 0.81 while lowering Spearman rank correlation with the 8-feature baseline to 0.6822. Treat proxy-precision as a triage signal, never true precision, until verified by analyst or KYC review.
        </li>
        <li>
          <strong>In-sample consumer pool scoring:</strong> Consistent with the reference notebook, candidate ranking scores the full consumer card pool (including unlabeled consumer cards sampled across PU bags), while labeled evaluation metrics are computed strictly on the held-out 20% test split.
        </li>
      </ul>
    </section>

    <footer class="site-footer">
      <span>Generated offline by <code>mdq_card_classifier.report</code> (zero external CDN dependencies).</span>
      <span>PU Bagging ensemble ({_escape(n_bags)} bags) &middot; Operational Top-N triage</span>
    </footer>
  </main>

  <script id="report-data" type="application/json">{safe_json}</script>
  <script>
    (function () {{
      "use strict";

      var dataEl = document.getElementById("report-data");
      if (!dataEl) {{
        return;
      }}
      var DATA = JSON.parse(dataEl.textContent || "{{}}");
      var SVG_NS = "http://www.w3.org/2000/svg";

      var state = {{
        modelScale: "full",
        selectionMode: "topn",
        topN: Math.max(1, (DATA.candidates || []).length),
        threshold: (DATA.candidates_meta && typeof DATA.candidates_meta.dynamic_threshold === "number")
          ? DATA.candidates_meta.dynamic_threshold
          : 0.5,
        b2bFilter: "all",
        searchQuery: "",
        candidateChartMode: "rank",
        importanceSort: "mean"
      }};

      function svgEl(tag, attrs, text) {{
        var el = document.createElementNS(SVG_NS, tag);
        if (attrs) {{
          Object.keys(attrs).forEach(function (k) {{
            el.setAttribute(k, String(attrs[k]));
          }});
        }}
        if (text !== undefined && text !== null) {{
          el.textContent = String(text);
        }}
        return el;
      }}

      function clearNode(node) {{
        while (node.firstChild) {{
          node.removeChild(node.firstChild);
        }}
      }}

      function fmtNum(val, digits) {{
        if (typeof val !== "number" || !isFinite(val)) {{
          return "n/a";
        }}
        return val.toFixed(digits);
      }}

      function fmtPct(val, digits) {{
        if (typeof val !== "number" || !isFinite(val)) {{
          return "n/a";
        }}
        return (val * 100).toFixed(digits) + "%";
      }}

      function setPressed(buttons, activeIdOrAttr, attrName) {{
        buttons.forEach(function (btn) {{
          var val = attrName ? btn.getAttribute(attrName) : btn.id;
          btn.setAttribute("aria-pressed", val === activeIdOrAttr ? "true" : "false");
        }});
      }}

      function renderModelChart() {{
        var svg = document.getElementById("model-comparison-svg");
        if (!svg) return;
        clearNode(svg);

        var metricsList = [
          {{ key: "roc_auc", label: "ROC-AUC" }},
          {{ key: "accuracy", label: "Accuracy" }},
          {{ key: "f1_binary", label: "F1 (binary)" }},
          {{ key: "f1_macro", label: "F1 (macro)" }},
          {{ key: "precision", label: "Precision" }},
          {{ key: "recall", label: "Recall" }}
        ];
        var models = [
          {{ key: "logistic_regression", label: "LogReg", color: "#64748b" }},
          {{ key: "naive_lightgbm", label: "Naive LGBM", color: "#c2410c" }},
          {{ key: "pu_bagging", label: "PU Bagging", color: "#0b5c7a" }}
        ];

        var values = [];
        metricsList.forEach(function (m) {{
          models.forEach(function (md) {{
            var v = DATA.models && DATA.models[md.key] ? DATA.models[md.key][m.key] : null;
            if (typeof v === "number" && isFinite(v)) values.push(v);
          }});
        }});

        var minVal = 0.0;
        if (state.modelScale === "zoom" && values.length > 0) {{
          var rawMin = Math.min.apply(null, values);
          minVal = Math.max(0.0, Math.floor((rawMin - 0.005) * 200) / 200);
          if (minVal >= 0.995) minVal = 0.990;
        }}
        var maxVal = 1.0;
        var span = Math.max(0.001, maxVal - minVal);

        var W = 920, H = 260;
        var pad = {{ top: 24, right: 20, bottom: 44, left: 58 }};
        var plotW = W - pad.left - pad.right;
        var plotH = H - pad.top - pad.bottom;

        for (var i = 0; i <= 4; i++) {{
          var frac = i / 4;
          var yVal = minVal + frac * span;
          var y = pad.top + plotH - frac * plotH;
          svg.appendChild(svgEl("line", {{
            x1: pad.left, y1: y, x2: W - pad.right, y2: y,
            stroke: i === 0 ? "#cbd5e1" : "#e5ecf3", "stroke-width": 1
          }}));
          svg.appendChild(svgEl("text", {{
            x: pad.left - 8, y: y + 4,
            "text-anchor": "end", fill: "#475569", "font-size": 12
          }}, yVal.toFixed(minVal > 0.9 ? 3 : 2)));
        }}

        var groupW = plotW / metricsList.length;
        var barW = Math.min(28, (groupW - 28) / models.length);

        metricsList.forEach(function (metric, gIdx) {{
          var gx = pad.left + gIdx * groupW;
          var startX = gx + (groupW - barW * models.length - 8) / 2;

          models.forEach(function (md, mIdx) {{
            var raw = DATA.models && DATA.models[md.key] ? DATA.models[md.key][metric.key] : 0;
            var val = (typeof raw === "number" && isFinite(raw)) ? raw : 0;
            var norm = Math.max(0, Math.min(1, (val - minVal) / span));
            var bh = norm * plotH;
            var bx = startX + mIdx * (barW + 4);
            var by = pad.top + plotH - bh;

            var rect = svgEl("rect", {{
              x: bx, y: by, width: barW, height: Math.max(1, bh),
              rx: 3, fill: md.color
            }});
            rect.appendChild(svgEl("title", {{}}, md.label + " " + metric.label + ": " + fmtNum(val, 4)));
            svg.appendChild(rect);

            svg.appendChild(svgEl("text", {{
              x: bx + barW / 2, y: Math.max(14, by - 5),
              "text-anchor": "middle", fill: "#334155", "font-size": 10.5
            }}, fmtNum(val, 4)));
          }});

          svg.appendChild(svgEl("text", {{
            x: gx + groupW / 2, y: H - 14,
            "text-anchor": "middle", fill: "#0f172a", "font-size": 12.5, "font-weight": 600
          }}, metric.label));
        }});
      }}

      function getActiveSelection() {{
        var all = DATA.candidates || [];
        var baseSlice;
        if (state.selectionMode === "topn") {{
          baseSlice = all.slice(0, state.topN);
        }} else {{
          baseSlice = all.filter(function (row) {{
            return row.pu_proba >= state.threshold;
          }});
        }}

        var query = state.searchQuery.trim().toLowerCase();
        var filtered = baseSlice.filter(function (row) {{
          if (state.b2bFilter === "true" && !row.plausible_business) return false;
          if (state.b2bFilter === "false" && row.plausible_business) return false;
          if (query) {{
            var cardStr = String(row.card_number || "").toLowerCase();
            var mccStr = String(row.dominant_mcc || "").toLowerCase();
            if (cardStr.indexOf(query) === -1 && mccStr.indexOf(query) === -1) return false;
          }}
          return true;
        }});

        return {{ all: all, baseSlice: baseSlice, filtered: filtered }};
      }}

      function renderCandidateChart(all, baseSlice) {{
        var svg = document.getElementById("candidate-svg");
        if (!svg) return;
        clearNode(svg);

        var W = 920, H = 270;
        var pad = {{ top: 20, right: 24, bottom: 42, left: 58 }};
        var plotW = W - pad.left - pad.right;
        var plotH = H - pad.top - pad.bottom;

        if (!all.length) {{
          svg.appendChild(svgEl("text", {{
            x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#475569", "font-size": 14
          }}, "No candidate rows available in hidden_entrepreneurs.csv."));
          return;
        }}

        var selectedSet = {{}};
        baseSlice.forEach(function (r) {{ selectedSet[r.rank] = true; }});

        for (var i = 0; i <= 4; i++) {{
          var f = i / 4;
          var y = pad.top + plotH - f * plotH;
          svg.appendChild(svgEl("line", {{
            x1: pad.left, y1: y, x2: W - pad.right, y2: y,
            stroke: i === 0 ? "#cbd5e1" : "#e5ecf3", "stroke-width": 1
          }}));
          svg.appendChild(svgEl("text", {{
            x: pad.left - 8, y: y + 4, "text-anchor": "end", fill: "#475569", "font-size": 12
          }}, f.toFixed(2)));
        }}

        if (state.candidateChartMode === "rank") {{
          var maxRank = Math.max(all.length, 2);
          var xOfRank = function (rank) {{
            if (all.length === 1) return pad.left + plotW / 2;
            return pad.left + ((rank - 1) / (maxRank - 1)) * plotW;
          }};
          var yOfProb = function (p) {{
            return pad.top + plotH - Math.max(0, Math.min(1, p)) * plotH;
          }};

          var puPoints = all.map(function (r) {{
            return xOfRank(r.rank).toFixed(1) + "," + yOfProb(r.pu_proba).toFixed(1);
          }}).join(" ");
          var lgbPoints = all.map(function (r) {{
            return xOfRank(r.rank).toFixed(1) + "," + yOfProb(r.ordinary_proba).toFixed(1);
          }}).join(" ");

          if (all.length > 1) {{
            svg.appendChild(svgEl("polyline", {{
              points: lgbPoints, fill: "none", stroke: "#c2410c",
              "stroke-width": 1.6, "stroke-dasharray": "4 3", opacity: 0.75
            }}));
            svg.appendChild(svgEl("polyline", {{
              points: puPoints, fill: "none", stroke: "#0b5c7a", "stroke-width": 2.4
            }}));
          }}

          var cutoffScore = baseSlice.length ? baseSlice[baseSlice.length - 1].pu_proba : state.threshold;
          var cy = yOfProb(cutoffScore);
          svg.appendChild(svgEl("line", {{
            x1: pad.left, y1: cy, x2: W - pad.right, y2: cy,
            stroke: "#0b5c7a", "stroke-width": 1.2, "stroke-dasharray": "5 4"
          }}));

          if (state.selectionMode === "topn") {{
            var cx = xOfRank(Math.min(state.topN, all.length));
            svg.appendChild(svgEl("line", {{
              x1: cx, y1: pad.top, x2: cx, y2: pad.top + plotH,
              stroke: "#15803d", "stroke-width": 1.3, "stroke-dasharray": "5 4"
            }}));
          }}

          all.forEach(function (r) {{
            var inSel = !!selectedSet[r.rank];
            var dot = svgEl("circle", {{
              cx: xOfRank(r.rank),
              cy: yOfProb(r.pu_proba),
              r: inSel ? 4.2 : 3,
              fill: !inSel ? "#cbd5e1" : (r.plausible_business ? "#15803d" : "#0b5c7a"),
              stroke: "#ffffff",
              "stroke-width": 1
            }});
            dot.appendChild(svgEl("title", {{}},
              "Rank #" + r.rank + " (" + r.card_number + ") | PU=" + fmtNum(r.pu_proba, 4) +
              " | LGBM=" + fmtNum(r.ordinary_proba, 4) +
              " | B2B=" + (r.plausible_business ? "Yes" : "No")
            ));
            svg.appendChild(dot);
          }});

          svg.appendChild(svgEl("text", {{
            x: pad.left + plotW / 2, y: H - 10,
            "text-anchor": "middle", fill: "#334155", "font-size": 12.5, "font-weight": 600
          }}, "Candidate rank (1 = highest PU probability)"));
          svg.appendChild(svgEl("text", {{
            x: 16, y: pad.top + plotH / 2,
            transform: "rotate(-90 16 " + (pad.top + plotH / 2) + ")",
            "text-anchor": "middle", fill: "#334155", "font-size": 12.5, "font-weight": 600
          }}, "Predicted P(business)"));
        }} else {{
          var xProb = function (p) {{ return pad.left + Math.max(0, Math.min(1, p)) * plotW; }};
          var yProb = function (p) {{ return pad.top + plotH - Math.max(0, Math.min(1, p)) * plotH; }};

          for (var t = 0; t <= 4; t++) {{
            var tf = t / 4;
            var tx = xProb(tf);
            svg.appendChild(svgEl("line", {{
              x1: tx, y1: pad.top, x2: tx, y2: pad.top + plotH,
              stroke: "#edf2f7", "stroke-width": 1
            }}));
            svg.appendChild(svgEl("text", {{
              x: tx, y: pad.top + plotH + 16, "text-anchor": "middle", fill: "#475569", "font-size": 12
            }}, tf.toFixed(2)));
          }}

          svg.appendChild(svgEl("line", {{
            x1: xProb(0), y1: yProb(0), x2: xProb(1), y2: yProb(1),
            stroke: "#94a3b8", "stroke-width": 1.2, "stroke-dasharray": "4 4"
          }}));

          var cutY = yProb(baseSlice.length ? baseSlice[baseSlice.length - 1].pu_proba : state.threshold);
          svg.appendChild(svgEl("line", {{
            x1: pad.left, y1: cutY, x2: W - pad.right, y2: cutY,
            stroke: "#0b5c7a", "stroke-width": 1.2, "stroke-dasharray": "5 4"
          }}));

          all.forEach(function (r) {{
            var inSel = !!selectedSet[r.rank];
            var dot = svgEl("circle", {{
              cx: xProb(r.ordinary_proba),
              cy: yProb(r.pu_proba),
              r: inSel ? 4.8 : 3.2,
              fill: !inSel ? "#cbd5e1" : (r.plausible_business ? "#15803d" : "#0b5c7a"),
              opacity: inSel ? 0.9 : 0.6,
              stroke: "#ffffff",
              "stroke-width": 1
            }});
            dot.appendChild(svgEl("title", {{}},
              "Rank #" + r.rank + " (" + r.card_number + ") | PU=" + fmtNum(r.pu_proba, 4) +
              " | LGBM=" + fmtNum(r.ordinary_proba, 4)
            ));
            svg.appendChild(dot);
          }});

          svg.appendChild(svgEl("text", {{
            x: pad.left + plotW / 2, y: H - 6,
            "text-anchor": "middle", fill: "#334155", "font-size": 12.5, "font-weight": 600
          }}, "Naive LightGBM P(business)"));
          svg.appendChild(svgEl("text", {{
            x: 16, y: pad.top + plotH / 2,
            transform: "rotate(-90 16 " + (pad.top + plotH / 2) + ")",
            "text-anchor": "middle", fill: "#334155", "font-size": 12.5, "font-weight": 600
          }}, "PU Bagging P(business)"));
        }}
      }}

      function renderCandidates() {{
        var sel = getActiveSelection();
        var filtered = sel.filtered;
        var baseSlice = sel.baseSlice;
        var optCols = DATA.optional_columns || [];

        var kpiSelected = document.getElementById("kpi-selected");
        var kpiCutoff = document.getElementById("kpi-cutoff");
        var kpiProxy = document.getElementById("kpi-proxy");
        var kpiLift = document.getElementById("kpi-lift");

        if (kpiSelected) kpiSelected.textContent = String(filtered.length);
        if (kpiCutoff) {{
          kpiCutoff.textContent = filtered.length
            ? fmtNum(filtered[filtered.length - 1].pu_proba, 4)
            : "n/a";
        }}
        if (kpiProxy) {{
          if (filtered.length) {{
            var plausibleCount = filtered.filter(function (r) {{ return r.plausible_business; }}).length;
            kpiProxy.textContent = fmtPct(plausibleCount / filtered.length, 1) +
              " (" + plausibleCount + "/" + filtered.length + ")";
          }} else {{
            kpiProxy.textContent = "n/a";
          }}
        }}
        if (kpiLift) {{
          if (filtered.length) {{
            var liftSum = filtered.reduce(function (acc, r) {{
              return acc + (r.pu_proba - r.ordinary_proba);
            }}, 0);
            var liftAvg = liftSum / filtered.length;
            kpiLift.textContent = (liftAvg >= 0 ? "+" : "") + liftAvg.toFixed(4);
          }} else {{
            kpiLift.textContent = "n/a";
          }}
        }}

        renderCandidateChart(sel.all, baseSlice);

        var tbody = document.getElementById("candidates-tbody");
        var status = document.getElementById("table-status");
        if (!tbody) return;
        clearNode(tbody);

        if (!filtered.length) {{
          var emptyRow = document.createElement("tr");
          var td = document.createElement("td");
          td.colSpan = 6 + optCols.length;
          td.textContent = "No candidates match the active cutoff and filter.";
          td.style.color = "#475569";
          emptyRow.appendChild(td);
          tbody.appendChild(emptyRow);
          if (status) status.textContent = "Showing 0 of " + sel.all.length + " exported candidates.";
          return;
        }}

        var maxRows = 100;
        filtered.slice(0, maxRows).forEach(function (row) {{
          var tr = document.createElement("tr");

          var tdRank = document.createElement("td");
          tdRank.className = "num";
          tdRank.textContent = String(row.rank);
          tr.appendChild(tdRank);

          var tdCard = document.createElement("td");
          tdCard.className = "mono";
          tdCard.textContent = String(row.card_number);
          tr.appendChild(tdCard);

          var tdPu = document.createElement("td");
          tdPu.className = "num strong";
          tdPu.textContent = fmtNum(row.pu_proba, 4);
          tr.appendChild(tdPu);

          var tdOrd = document.createElement("td");
          tdOrd.className = "num";
          tdOrd.textContent = fmtNum(row.ordinary_proba, 4);
          tr.appendChild(tdOrd);

          var delta = row.pu_proba - row.ordinary_proba;
          var tdDelta = document.createElement("td");
          tdDelta.className = "num";
          tdDelta.textContent = (delta >= 0 ? "+" : "") + delta.toFixed(4);
          tr.appendChild(tdDelta);

          var tdStatus = document.createElement("td");
          var badge = document.createElement("span");
          badge.className = "status-cell " + (row.plausible_business ? "status-yes" : "status-no");
          badge.textContent = row.plausible_business ? "Plausible B2B" : "Review needed";
          tdStatus.appendChild(badge);
          tr.appendChild(tdStatus);

          if (optCols.indexOf("dominant_mcc") !== -1) {{
            var tdMcc = document.createElement("td");
            tdMcc.className = "mono";
            tdMcc.textContent = row.dominant_mcc || "";
            tr.appendChild(tdMcc);
          }}
          if (optCols.indexOf("concentration_index") !== -1) {{
            var tdConc = document.createElement("td");
            tdConc.className = "num";
            tdConc.textContent = fmtNum(row.concentration_index, 2);
            tr.appendChild(tdConc);
          }}
          if (optCols.indexOf("avg_amount") !== -1) {{
            var tdAmt = document.createElement("td");
            tdAmt.className = "num";
            tdAmt.textContent = (typeof row.avg_amount === "number" && isFinite(row.avg_amount))
              ? Math.round(row.avg_amount).toLocaleString("en-US")
              : "n/a";
            tr.appendChild(tdAmt);
          }}
          if (optCols.indexOf("weekend_share") !== -1) {{
            var tdWk = document.createElement("td");
            tdWk.className = "num";
            tdWk.textContent = fmtPct(row.weekend_share, 1);
            tr.appendChild(tdWk);
          }}

          tbody.appendChild(tr);
        }});

        if (status) {{
          var shown = Math.min(filtered.length, maxRows);
          status.textContent = "Showing " + shown + " of " + filtered.length +
            " matched candidates (" + sel.all.length + " exported total).";
        }}
      }}

      function renderImportance() {{
        var items = (DATA.feature_importance || []).slice();
        if (state.importanceSort === "cv") {{
          items.sort(function (a, b) {{ return a.cv - b.cv; }});
        }} else {{
          items.sort(function (a, b) {{ return b.mean_importance - a.mean_importance; }});
        }}

        var svg = document.getElementById("importance-svg");
        if (svg) {{
          clearNode(svg);
          if (!items.length) {{
            svg.appendChild(svgEl("text", {{
              x: 460, y: 120, "text-anchor": "middle", fill: "#475569", "font-size": 14
            }}, "No feature importance rows available."));
          }} else {{
            var rowH = 34;
            var pad = {{ top: 20, right: 170, bottom: 32, left: 165 }};
            var W = 920;
            var H = pad.top + pad.bottom + items.length * rowH;
            svg.setAttribute("viewBox", "0 0 " + W + " " + H);

            var plotW = W - pad.left - pad.right;
            var maxVal = Math.max(
              1,
              Math.max.apply(null, items.map(function (d) {{
                return Math.max(d.max_importance, d.mean_importance + d.std_importance);
              }}))
            ) * 1.08;

            var xOf = function (v) {{ return pad.left + (Math.max(0, v) / maxVal) * plotW; }};

            for (var g = 0; g <= 4; g++) {{
              var gv = (maxVal * g) / 4;
              var gx = xOf(gv);
              svg.appendChild(svgEl("line", {{
                x1: gx, y1: pad.top, x2: gx, y2: H - pad.bottom,
                stroke: g === 0 ? "#cbd5e1" : "#e5ecf3", "stroke-width": 1
              }}));
              svg.appendChild(svgEl("text", {{
                x: gx, y: H - 10, "text-anchor": "middle", fill: "#475569", "font-size": 12
              }}, Math.round(gv)));
            }}

            items.forEach(function (d, idx) {{
              var cy = pad.top + idx * rowH + rowH / 2;
              var barH = 14;

              svg.appendChild(svgEl("text", {{
                x: pad.left - 10, y: cy + 4,
                "text-anchor": "end", fill: "#0f172a", "font-size": 12.5,
                "font-family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
              }}, d.feature));

              var bar = svgEl("rect", {{
                x: pad.left, y: cy - barH / 2,
                width: Math.max(1, xOf(d.mean_importance) - pad.left),
                height: barH, rx: 3, fill: "#0b5c7a", opacity: 0.84
              }});
              bar.appendChild(svgEl("title", {{}},
                d.feature + ": mean " + fmtNum(d.mean_importance, 2) +
                " +/- " + fmtNum(d.std_importance, 2) +
                " (min " + fmtNum(d.min_importance, 1) + ", max " + fmtNum(d.max_importance, 1) +
                ", CV " + fmtNum(d.cv, 3) + ")"
              ));
              svg.appendChild(bar);

              // Min-to-max thin range whisker
              svg.appendChild(svgEl("line", {{
                x1: xOf(d.min_importance), y1: cy, x2: xOf(d.max_importance), y2: cy,
                stroke: "#64748b", "stroke-width": 1.2, "stroke-dasharray": "3 2"
              }}));

              // Mean +/- std error bar
              var lo = xOf(Math.max(0, d.mean_importance - d.std_importance));
              var hi = xOf(d.mean_importance + d.std_importance);
              svg.appendChild(svgEl("line", {{
                x1: lo, y1: cy, x2: hi, y2: cy,
                stroke: "#0f172a", "stroke-width": 2.4
              }}));
              svg.appendChild(svgEl("line", {{
                x1: lo, y1: cy - 5, x2: lo, y2: cy + 5, stroke: "#0f172a", "stroke-width": 2
              }}));
              svg.appendChild(svgEl("line", {{
                x1: hi, y1: cy - 5, x2: hi, y2: cy + 5, stroke: "#0f172a", "stroke-width": 2
              }}));

              svg.appendChild(svgEl("text", {{
                x: W - pad.right + 12, y: cy + 4,
                fill: "#334155", "font-size": 12
              }}, fmtNum(d.mean_importance, 1) + " \u00b1 " + fmtNum(d.std_importance, 1) +
                "  (CV " + fmtNum(d.cv, 3) + ")"));
            }});
          }}
        }}

        var tbody = document.getElementById("importance-tbody");
        if (tbody) {{
          clearNode(tbody);
          items.forEach(function (d) {{
            var tr = document.createElement("tr");
            var cells = [
              {{ text: d.feature, cls: "mono" }},
              {{ text: fmtNum(d.mean_importance, 2), cls: "num" }},
              {{ text: fmtNum(d.std_importance, 2), cls: "num" }},
              {{ text: fmtNum(d.min_importance, 1), cls: "num" }},
              {{ text: fmtNum(d.max_importance, 1), cls: "num" }},
              {{ text: fmtNum(d.cv, 3), cls: "num" }}
            ];
            cells.forEach(function (c) {{
              var td = document.createElement("td");
              td.className = c.cls;
              td.textContent = c.text;
              tr.appendChild(td);
            }});
            tbody.appendChild(tr);
          }});
        }}
      }}

      // Wire controls
      var scaleFullBtn = document.getElementById("scale-full-btn");
      var scaleZoomBtn = document.getElementById("scale-zoom-btn");
      if (scaleFullBtn && scaleZoomBtn) {{
        scaleFullBtn.addEventListener("click", function () {{
          state.modelScale = "full";
          setPressed([scaleFullBtn, scaleZoomBtn], "scale-full-btn");
          renderModelChart();
        }});
        scaleZoomBtn.addEventListener("click", function () {{
          state.modelScale = "zoom";
          setPressed([scaleFullBtn, scaleZoomBtn], "scale-zoom-btn");
          renderModelChart();
        }});
      }}

      var modeTopNBtn = document.getElementById("mode-topn-btn");
      var modeThreshBtn = document.getElementById("mode-thresh-btn");
      var topnWrap = document.getElementById("topn-control-wrap");
      var threshWrap = document.getElementById("thresh-control-wrap");
      var topnSlider = document.getElementById("topn-slider");
      var topnReadout = document.getElementById("topn-readout");
      var threshSlider = document.getElementById("thresh-slider");
      var threshReadout = document.getElementById("thresh-readout");

      if (modeTopNBtn && modeThreshBtn && topnWrap && threshWrap) {{
        modeTopNBtn.addEventListener("click", function () {{
          state.selectionMode = "topn";
          setPressed([modeTopNBtn, modeThreshBtn], "mode-topn-btn");
          topnWrap.hidden = false;
          threshWrap.hidden = true;
          renderCandidates();
        }});
        modeThreshBtn.addEventListener("click", function () {{
          state.selectionMode = "threshold";
          setPressed([modeTopNBtn, modeThreshBtn], "mode-thresh-btn");
          topnWrap.hidden = true;
          threshWrap.hidden = false;
          if (threshSlider && threshReadout) {{
            state.threshold = parseFloat(threshSlider.value) || 0;
            threshReadout.textContent = "p \u2265 " + state.threshold.toFixed(2);
          }}
          renderCandidates();
        }});
      }}

      if (topnSlider && topnReadout) {{
        topnSlider.addEventListener("input", function () {{
          state.topN = parseInt(topnSlider.value, 10) || 1;
          topnReadout.textContent = state.topN + (state.topN === 1 ? " card" : " cards");
          renderCandidates();
        }});
      }}

      if (threshSlider && threshReadout) {{
        threshSlider.addEventListener("input", function () {{
          state.threshold = parseFloat(threshSlider.value) || 0;
          threshReadout.textContent = "p \u2265 " + state.threshold.toFixed(2);
          renderCandidates();
        }});
      }}

      var b2bButtons = Array.prototype.slice.call(document.querySelectorAll("[data-b2b-filter]"));
      b2bButtons.forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          state.b2bFilter = btn.getAttribute("data-b2b-filter") || "all";
          setPressed(b2bButtons, state.b2bFilter, "data-b2b-filter");
          renderCandidates();
        }});
      }});

      var searchInput = document.getElementById("candidate-search");
      if (searchInput) {{
        searchInput.addEventListener("input", function () {{
          state.searchQuery = searchInput.value || "";
          renderCandidates();
        }});
      }}

      var chartRankBtn = document.getElementById("chart-rank-btn");
      var chartScatterBtn = document.getElementById("chart-scatter-btn");
      if (chartRankBtn && chartScatterBtn) {{
        chartRankBtn.addEventListener("click", function () {{
          state.candidateChartMode = "rank";
          setPressed([chartRankBtn, chartScatterBtn], "chart-rank-btn");
          renderCandidates();
        }});
        chartScatterBtn.addEventListener("click", function () {{
          state.candidateChartMode = "scatter";
          setPressed([chartRankBtn, chartScatterBtn], "chart-scatter-btn");
          renderCandidates();
        }});
      }}

      var sortMeanBtn = document.getElementById("sort-mean-btn");
      var sortCvBtn = document.getElementById("sort-cv-btn");
      if (sortMeanBtn && sortCvBtn) {{
        sortMeanBtn.addEventListener("click", function () {{
          state.importanceSort = "mean";
          setPressed([sortMeanBtn, sortCvBtn], "sort-mean-btn");
          renderImportance();
        }});
        sortCvBtn.addEventListener("click", function () {{
          state.importanceSort = "cv";
          setPressed([sortMeanBtn, sortCvBtn], "sort-cv-btn");
          renderImportance();
        }});
      }}

      renderModelChart();
      renderCandidates();
      renderImportance();
    }})();
  </script>
</body>
</html>
"""


def generate_report(
    output_dir: str | Path,
    report_path: str | Path | None = None,
    *,
    title: str = DEFAULT_REPORT_TITLE,
) -> Path:
    """Load pipeline artifacts from output_dir and write a standalone interactive HTML report."""
    base = Path(output_dir)
    payload = load_report_artifacts(base)
    html_text = render_html_report(payload, title=title)
    target = Path(report_path) if report_path is not None else base / "report.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone CLI entry point to build an interactive report from existing artifacts."""
    parser = argparse.ArgumentParser(
        prog="python -m mdq_card_classifier.report",
        description="Build a standalone interactive HTML report from pipeline output artifacts.",
    )
    parser.add_argument(
        "--input-dir",
        default="outputs",
        help="Directory containing metrics.json, hidden_entrepreneurs.csv, and pu_feature_importance.csv.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Destination HTML path (defaults to <input-dir>/report.html).",
    )
    parser.add_argument(
        "--title",
        default=DEFAULT_REPORT_TITLE,
        help="Report page title.",
    )
    args = parser.parse_args(argv)
    written = generate_report(args.input_dir, args.output, title=args.title)
    print(str(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
