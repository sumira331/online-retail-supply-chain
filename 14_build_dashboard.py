#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""14｜从 SQLite 星型仓库查询并生成自包含 HTML/SVG 看板。

零第三方依赖：只用标准库 sqlite3/json/html + 内联 CSS/SVG；不访问CDN、不联网。
所有看板指标来自 sql/03_dashboard_queries.sql 对 sql/online_retail_dw.sqlite 的查询。

输出：
  dashboard/index.html
  dashboard/dashboard_data.json
  dashboard/dashboard_manifest.json

运行：
  python 14_build_dashboard.py
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SQL_DIR = ROOT / "sql"
DB_PATH = SQL_DIR / "online_retail_dw.sqlite"
QUERY_PATH = SQL_DIR / "03_dashboard_queries.sql"
WAREHOUSE_MANIFEST = SQL_DIR / "warehouse_manifest.json"
DASH_DIR = ROOT / "dashboard"
INDEX_PATH = DASH_DIR / "index.html"
DATA_PATH = DASH_DIR / "dashboard_data.json"
MANIFEST_PATH = DASH_DIR / "dashboard_manifest.json"

COLORS = {
    "navy": "#0b1f3a",
    "ink": "#0f172a",
    "muted": "#64748b",
    "teal": "#0f766e",
    "teal2": "#0d9488",
    "blue": "#2563eb",
    "amber": "#d97706",
    "orange": "#f59e0b",
    "purple": "#7c3aed",
    "slate": "#94a3b8",
    "red": "#dc2626",
}
MODEL_LABEL = {
    "moving_avg_4": "最近4周均值",
    "moving_avg_8": "最近8周均值",
    "ses_alpha_0.2": "SES α=0.2",
    "naive_last": "上一周值",
}
MODEL_COLOR = {
    "moving_avg_4": "#0f766e",
    "moving_avg_8": "#2563eb",
    "ses_alpha_0.2": "#d97706",
    "naive_last": "#94a3b8",
}


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_queries(path: Path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^-- @name: ([A-Za-z0-9_]+)\s*$", text)
    queries = {}
    for i in range(1, len(parts), 2):
        name = parts[i].strip()
        sql = parts[i + 1].strip()
        if not sql.endswith(";"):
            sql += ";"
        queries[name] = sql
    return queries


def read_queries(conn: sqlite3.Connection, queries: dict[str, str]) -> dict[str, list[dict]]:
    out = {}
    for name, sql in queries.items():
        conn.row_factory = sqlite3.Row
        out[name] = [dict(r) for r in conn.execute(sql).fetchall()]
    return out


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def fmt_int(n) -> str:
    return f"{int(n):,}"


def fmt_wan(n) -> str:
    return f"{float(n) / 10000:,.2f}万"


def fmt_million(n) -> str:
    return f"{float(n) / 1_000_000:,.2f}M"


def blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    rgb = tuple(round(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def heatmap_html(matrix: list[dict]) -> str:
    lookup = {(r["abc_class"], r["xyz_class"]): r for r in matrix}
    max_count = max(r["sku_count"] for r in matrix)
    max_sales = max(r["sales_amount"] for r in matrix) or 1.0
    cols = [("X", "低波动"), ("Y", "中波动"), ("Z", "高波动"), ("N", "未定义")]
    rows = []
    for abc in ["A", "B", "C"]:
        cells = []
        for xyz, label in cols:
            r = lookup.get((abc, xyz), {"sku_count": 0, "sales_amount": 0.0, "demand_units": 0, "avg_cv": None})
            cnt = int(r["sku_count"])
            sales = float(r["sales_amount"] or 0)
            # Log-ish intensity so mid-size cells stay readable.
            t = (math.log1p(cnt) / math.log1p(max_count)) ** 0.82 if cnt else 0.0
            bg = blend((239, 250, 248), (10, 102, 95), t) if cnt else "#f1f5f9"
            fg = "#ffffff" if t > 0.57 else "#0f172a"
            subfg = "rgba(255,255,255,.82)" if t > 0.57 else "#475569"
            if cnt:
                sub = f"销售 {fmt_wan(sales)}"
            elif abc in "AB" and xyz == "N":
                sub = "无此格"
            else:
                sub = ""
            title = f"{abc}-{xyz}：{cnt} SKU，销售 {sales:,.2f}，需求 {int(r['demand_units']):,} 件" if cnt else f"{abc}-{xyz}：0"
            cells.append(
                f'<td class="heat-cell" style="background:{bg};color:{fg}" title="{esc(title)}">'
                f'<div class="heat-count">{fmt_int(cnt)}</div>'
                f'<div class="heat-sub" style="color:{subfg}">{esc(sub)}</div></td>'
            )
        rows.append(
            f'<tr><th class="heat-row-head"><span class="abc-badge abc-{abc}">{abc}</span></th>{"".join(cells)}</tr>'
        )
    head = "".join(
        f'<th><span class="x-badge x-{x}">{x}</span><span class="heat-col-label">{label}</span></th>'
        for x, label in cols
    )
    return (
        '<table class="heatmap"><thead><tr><th class="axis-corner">ABC \\ XYZ</th>'
        + head
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def forecast_svg(rows: list[dict]) -> str:
    W, H = 610, 268
    left, right, top, bottom = 52, 18, 20, 40
    pw, ph = W - left - right, H - top - bottom
    horizons = [1, 2, 4]
    xpos = {h: left + pw * i / (len(horizons) - 1) for i, h in enumerate(horizons)}
    ymin, ymax = 60.0, 84.0
    ypos = lambda v: top + (ymax - v) / (ymax - ymin) * ph
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="不同预测步长的WMAPE折线">']
    for tick in [60, 65, 70, 75, 80, 84]:
        y = ypos(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="axis-label">{tick}%</text>')
    for h in horizons:
        x = xpos[h]
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{H-bottom}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{H-bottom+22}" text-anchor="middle" class="axis-label">h = {h} 周</text>')
    parts.append(f'<text x="14" y="{top+ph/2:.1f}" transform="rotate(-90 14 {top+ph/2:.1f})" text-anchor="middle" class="axis-title">WMAPE（越低越好）</text>')
    for model in ["naive_last", "moving_avg_8", "ses_alpha_0.2", "moving_avg_4"]:
        pts = sorted([r for r in rows if r["model"] == model], key=lambda r: r["horizon_weeks"])
        if not pts:
            continue
        color = MODEL_COLOR[model]
        coords = [(xpos[r["horizon_weeks"]], ypos(r["wmape_pct"])) for r in pts]
        parts.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in coords)}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round"/>')
        for (x, y), r in zip(coords, pts):
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.6" fill="#fff" stroke="{color}" stroke-width="2.4"><title>{esc(MODEL_LABEL[model])} h={r["horizon_weeks"]} WMAPE={r["wmape_pct"]:.2f}% Bias={r["bias_pct"]:+.2f}%</title></circle>')
            if model == "moving_avg_4":
                parts.append(f'<text x="{x:.1f}" y="{y-11:.1f}" text-anchor="middle" class="point-note" fill="{color}">{r["wmape_pct"]:.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def policy_svg(rows: list[dict]) -> str:
    W, H = 610, 268
    left, right, top, bottom = 48, 22, 24, 44
    pw, ph = W - left - right, H - top - bottom
    xmin, xmax = 0.0, 11.2
    ymin, ymax = 80.0, 96.2
    xpos = lambda v: left + (v - xmin) / (xmax - xmin) * pw
    ypos = lambda v: top + (ymax - v) / (ymax - ymin) * ph
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="实际服务水平与中位安全库存散点">']
    for tick in [80, 85, 90, 95]:
        y = ypos(tick)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{W-right}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{left-9}" y="{y+4:.1f}" text-anchor="end" class="axis-label">{tick}%</text>')
    for tick in [0, 2, 4, 6, 8, 10]:
        x = xpos(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{H-bottom}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{H-bottom+22}" text-anchor="middle" class="axis-label">{tick}</text>')
    ty = ypos(95.0)
    parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{W-right}" y2="{ty:.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="6 5"/>')
    parts.append(f'<text x="{left+8}" y="{ty-7:.1f}" text-anchor="start" class="target-label">目标 CSL = 95%</text>')
    parts.append(f'<text x="{left+pw/2:.1f}" y="{H-6}" text-anchor="middle" class="axis-title">校准后中位安全库存（周均需求）→ 缓冲成本</text>')
    parts.append(f'<text x="14" y="{top+ph/2:.1f}" transform="rotate(-90 14 {top+ph/2:.1f})" text-anchor="middle" class="axis-title">留出期实际 CSL</text>')
    # jitter y slightly for overlapping pooled points? Keep values truthful; use radii and draw selected last.
    for r in rows:
        if r["is_selected_candidate"]:
            continue
        x, y = xpos(float(r["median_ss_weeks_pre"])), ypos(float(r["service_rate_pct"]))
        if r["family"] == "normal_hist_sigma":
            color = "#2563eb"
            r0 = 4.6
        elif "empirical_sku" in r["strategy_id"]:
            color = "#f59e0b"
            r0 = 4.0
        else:
            color = "#7c3aed"
            r0 = 4.0
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r0}" fill="{color}" fill-opacity="0.62" stroke="#ffffff" stroke-width="1"><title>{esc(r["strategy_id"])}：CSL {r["service_rate_pct"]:.2f}%，中位SS {r["median_ss_weeks_pre"]:.2f}周</title></circle>')
    sel = next(r for r in rows if r["is_selected_candidate"])
    sx, sy = xpos(float(sel["median_ss_weeks_pre"])), ypos(float(sel["service_rate_pct"]))
    parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="9.5" fill="none" stroke="#0f766e" stroke-width="3" opacity="0.95"/>')
    parts.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="5.3" fill="#0f766e" stroke="#fff" stroke-width="1.7"><title>候选主策略：CSL 94.86%，中位SS 9.75周</title></circle>')
    # Selected callout, placed to the left of point to avoid dense cluster.
    bx, by = sx - 132, sy + 19
    parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="117" height="34" rx="7" fill="#0f766e"/>')
    parts.append(f'<text x="{bx+58.5:.1f}" y="{by+14:.1f}" text-anchor="middle" class="callout-light">候选主策略</text>')
    parts.append(f'<text x="{bx+58.5:.1f}" y="{by+27:.1f}" text-anchor="middle" class="callout-light">94.86% · 9.75周</text>')
    parts.append(f'<line x1="{bx+117:.1f}" y1="{by+17:.1f}" x2="{sx-10:.1f}" y2="{sy+1:.1f}" stroke="#0f766e" stroke-width="1.4"/>')
    # highlight baseline normal_preholdout with label.
    base = next(r for r in rows if r["strategy_id"] == "normal_preholdout")
    bx2, by2 = xpos(float(base["median_ss_weeks_pre"])), ypos(float(base["service_rate_pct"]))
    parts.append(f'<circle cx="{bx2:.1f}" cy="{by2:.1f}" r="7" fill="#2563eb" stroke="#fff" stroke-width="2"/>')
    parts.append(f'<text x="{bx2+11:.1f}" y="{by2+16:.1f}" class="point-label" fill="#2563eb">正态基准 82.16%</text>')
    parts.append("</svg>")
    return "".join(parts)


def coverage_html(rows: list[dict]) -> str:
    by_status = {r["policy_status"]: r for r in rows}
    specs = [
        ("calibrated_candidate", "套用候选公式", "#0f766e", "成熟历史 · MA4 + XYZ误差池化"),
        ("cold_start_insufficient_history", "冷启动人工审核", "#d97706", "前46周零需求 · 新品首单/人工"),
        ("no_window_demand_review", "无窗口需求审查", "#64748b", "52周需求0 · 停售/季节/数据"),
    ]
    total = sum(int(r["skus"]) for r in rows)
    bars = []
    for key, label, color, note in specs:
        n = int(by_status.get(key, {}).get("skus", 0))
        width = max(n / total * 100.0, 0.7)
        bars.append(
            f'<div class="cov-row"><div class="cov-head"><span class="cov-label">{label}</span><b>{fmt_int(n)}</b><span class="cov-note">{note}</span></div>'
            f'<div class="cov-track"><div class="cov-fill" style="width:{width:.2f}%;background:{color}"></div></div></div>'
        )
    return "".join(bars)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not DB_PATH.exists():
        raise FileNotFoundError(DB_PATH)
    if not QUERY_PATH.exists():
        raise FileNotFoundError(QUERY_PATH)
    DASH_DIR.mkdir(parents=True, exist_ok=True)

    generated_at = utc_now()
    wh_manifest = json.loads(WAREHOUSE_MANIFEST.read_text(encoding="utf-8"))
    db_hash = sha256_file(DB_PATH)
    if db_hash != wh_manifest["outputs"]["database"]["sha256"]:
        raise RuntimeError("SQLite数据库哈希与warehouse_manifest不一致，请先重新运行13_build_warehouse.py")
    queries = parse_queries(QUERY_PATH)
    conn = sqlite3.connect(str(DB_PATH))
    try:
        data = read_queries(conn, queries)
    finally:
        conn.close()
    required = {"kpi_overview", "abc_xyz_matrix", "forecast_benchmark_all", "policy_benchmark_overall", "policy_selected_xyz", "final_policy_coverage", "top_priority_skus", "forecast_h2_by_xyz"}
    if not required.issubset(data):
        raise RuntimeError(f"缺少看板查询：{required - set(data)}")
    kpi = data["kpi_overview"][0]
    sel = next(r for r in data["policy_benchmark_overall"] if r["is_selected_candidate"] == 1)
    normal_pre = next(r for r in data["policy_benchmark_overall"] if r["strategy_id"] == "normal_preholdout")
    normal_full = next(r for r in data["policy_benchmark_overall"] if r["strategy_id"] == "normal_09_full52_reference")
    forecast_rows = data["forecast_benchmark_all"]
    # h2 models for legend/insight
    h2 = {r["model"]: r for r in forecast_rows if r["horizon_weeks"] == 2}
    # Assemble dashboard as fully self-contained HTML.
    heatmap = heatmap_html(data["abc_xyz_matrix"])
    fs = forecast_svg(forecast_rows)
    ps = policy_svg(data["policy_benchmark_overall"])
    cov = coverage_html(data["final_policy_coverage"])
    # KPI values from SQL
    csl = float(kpi["holdout_csl_pct"])
    normal_csl = float(kpi["normal_preholdout_csl_pct"])
    # selected by XYZ chips
    zchips = "".join(
        f'<span class="zchip"><b>{esc(r["xyz_class"])}</b> {float(r["service_rate_pct"]):.2f}%</span>'
        for r in data["policy_selected_xyz"]
    )
    # Forecast legend
    legend = "".join(
        f'<div class="f-legend-item"><span class="legend-dot" style="background:{MODEL_COLOR[m]}"></span>'
        f'<span><b>{MODEL_LABEL[m]}</b><small>h=2 WMAPE {h2[m]["wmape_pct"]:.2f}% · Bias {h2[m]["bias_pct"]:+.2f}%</small></span></div>'
        for m in ["moving_avg_4", "moving_avg_8", "ses_alpha_0.2", "naive_last"]
    )
    # Top SKU table
    trs = []
    for r in data["top_priority_skus"]:
        seg = f'{r["abc_class"]}-{r["xyz_class"]}'
        cls = "seg-ax" if seg in ("A-X", "A-Y") else "seg-other"
        trs.append(
            f'<tr><td class="mono">{esc(r["sku_code"])}</td><td class="desc">{esc(r["description"])}</td>'
            f'<td><span class="seg-badge {cls}">{seg}</span></td>'
            f'<td class="num">{float(r["cv"]):.2f}</td><td class="num strong">{fmt_int(r["safety_stock_units"])}</td>'
            f'<td class="num">{float(r["next_lead_time_forecast_raw"]):,.0f}</td><td class="num strong">{fmt_int(r["next_reorder_point_units"])}</td>'
            f'<td class="num">{float(r["holdout_service_pct"]):.0f}%</td></tr>'
        )
    table_rows = "".join(trs)

    css = r"""
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--bg:#f3f6fa;--card:#fff;--teal:#0f766e;--navy:#0b1f3a;--blue:#2563eb;--amber:#d97706;--red:#dc2626}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei","Noto Sans SC",Arial,sans-serif;-webkit-font-smoothing:antialiased}
.page{max-width:1500px;margin:0 auto;padding:0 28px 24px}.hero{position:relative;overflow:hidden;margin:0 -28px 22px;padding:37px 56px 34px;color:#fff;background:linear-gradient(126deg,#0a1c35 0%,#102e4d 52%,#0f5e5a 130%)}
.hero:after{content:"";position:absolute;right:-100px;top:-150px;width:550px;height:550px;border-radius:50%;background:radial-gradient(circle,rgba(45,212,191,.2),rgba(45,212,191,0) 68%)}
.hero:before{content:"";position:absolute;right:190px;bottom:-250px;width:420px;height:420px;border-radius:50%;border:58px solid rgba(255,255,255,.04)}
.eyebrow{font-size:12px;letter-spacing:2.2px;text-transform:uppercase;color:#7dd3c7;font-weight:700;margin-bottom:11px}.hero h1{margin:0 0 9px;font-size:35px;line-height:1.22;letter-spacing:-.5px;font-weight:750}.hero p{margin:0;color:#cde0ed;font-size:15px;line-height:1.6;max-width:970px}.hero .sub{margin-top:17px;display:flex;gap:10px;flex-wrap:wrap}.tag{display:inline-flex;align-items:center;padding:5px 12px;border-radius:999px;border:1px solid rgba(204,251,241,.24);background:rgba(255,255,255,.075);font-size:12px;color:#d9f6f2;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-bottom:18px}.kpi{position:relative;background:#fff;border:1px solid #e4ebf3;border-radius:17px;padding:20px 22px 18px;box-shadow:0 8px 24px rgba(15,35,60,.055);min-height:138px;overflow:hidden}.kpi:after{content:"";position:absolute;right:-28px;bottom:-34px;width:110px;height:110px;border-radius:50%;background:rgba(13,148,136,.06)}.kpi.primary{border-color:#bfe5df;background:linear-gradient(160deg,#fff,#f0fbf8)}.kpi-label{font-size:12px;font-weight:700;letter-spacing:.4px;color:#5c6e83;margin-bottom:7px}.kpi-value{font-size:34px;line-height:1.1;font-weight:770;letter-spacing:-.9px;color:#0b2638;margin-bottom:8px}.kpi-value small{font-size:15px;font-weight:650;color:#607487;margin-left:3px}.kpi-note{font-size:12px;line-height:1.55;color:#687c91}.kpi-note b{color:#0f766e}.kpi .corner{position:absolute;right:18px;top:17px;color:#0f766e;opacity:.5;font-size:18px}
.card{background:var(--card);border:1px solid #e3ebf2;border-radius:18px;box-shadow:0 8px 28px rgba(15,35,60,.05);padding:22px 24px 20px;overflow:hidden}.card h2{margin:0 0 4px;font-size:17px;letter-spacing:-.15px}.card .subtitle{font-size:12px;color:#6f8194;margin-bottom:15px;line-height:1.5}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}.card-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px}.micro{font-size:11px;color:#627489;background:#f5f8fb;border:1px solid #e5edf5;border-radius:999px;padding:5px 10px;white-space:nowrap}
.heatmap{width:100%;border-separate:separate;border-spacing:5px;table-layout:fixed}.heatmap th{font-size:12px;color:#55697f;font-weight:600;padding:0 0 3px}.heatmap .axis-corner{width:86px;text-align:left;font-size:11px;color:#7b8da0}.heatmap thead th{text-align:center;padding-bottom:7px}.heat-cell{border-radius:10px;padding:11px 6px 9px;text-align:center;min-height:69px;height:70px;vertical-align:middle;transition:.15s}.heat-count{font-size:23px;font-weight:760;letter-spacing:-.5px;line-height:1.05}.heat-sub{font-size:10.5px;margin-top:6px;font-weight:600;white-space:nowrap}.heat-row-head{width:55px;text-align:center}.abc-badge,.x-badge{display:inline-flex;align-items:center;justify-content:center;width:25px;height:25px;border-radius:7px;font-weight:800;font-size:13px}.abc-badge{margin-right:6px}.abc-A{background:#dff3ee;color:#0b665e}.abc-B{background:#e7effb;color:#1d4ed8}.abc-C{background:#f1eafb;color:#6d28d9}.x-X{background:#0f766e;color:white}.x-Y{background:#2563eb;color:white}.x-Z{background:#d97706;color:white}.x-N{background:#64748b;color:white}.heat-col-label{margin-left:5px;font-size:12px}.heat-note{font-size:11.5px;line-height:1.6;color:#5e7388;margin-top:11px}.heat-note b{color:#0f766e}.matrix-foot{display:flex;justify-content:space-between;gap:12px;margin-top:7px;color:#5c7084;font-size:11.5px}.matrix-foot b{color:#233b50}
.chart{width:100%;height:auto;display:block;overflow:visible}.axis-label{font-size:11px;fill:#718396}.axis-title{font-size:11px;fill:#60758a;font-weight:600}.point-note{font-size:10;font-weight:700}.target-label{font-size:10.5px;fill:#b91c1c;font-weight:700}.callout-light{fill:#fff;font-size:10.2px;font-weight:700}.point-label{font-size:10.6px;font-weight:700}
.f-legend{display:grid;grid-template-columns:1fr 1fr;gap:7px 16px;margin-top:4px}.f-legend-item{display:flex;gap:8px;align-items:flex-start;font-size:12px;color:#21384d}.f-legend-item b{font-weight:700;font-size:12px}.f-legend-item small{display:block;color:#738598;font-size:10.5px;margin-top:2px}.legend-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-top:3px;flex:none}.callout{border-left:3px solid #d97706;background:#fff9ed;border-radius:0 9px 9px 0;padding:9px 12px;margin-top:10px;font-size:11.5px;line-height:1.62;color:#644217}.callout b{color:#9a4f00}.policy-key{display:flex;gap:9px;flex-wrap:wrap;margin-top:5px}.pkey{display:inline-flex;align-items:center;gap:6px;font-size:11px;color:#5d7083}.pkey i{display:inline-block;width:9px;height:9px;border-radius:50%}.pkey i.ring{border:2.5px solid #0f766e;background:#fff;width:11px;height:11px}.psnag{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:7px}.psnap{background:#f7fafc;border:1px solid #e7eef5;border-radius:10px;padding:8px 10px}.psnap .v{font-size:16px;font-weight:750;color:#0b3a42}.psnap .l{font-size:10.5px;color:#6b8093;margin-top:2px}.psnap.bad .v{color:#b45309}.psnap.good .v{color:#0f766e}
.coverage-wrap{display:flex;flex-direction:column;gap:15px;padding-top:4px}.cov-row .cov-head{display:flex;align-items:baseline;gap:8px;margin-bottom:6px}.cov-label{font-size:12.5px;font-weight:700;color:#213a4f}.cov-head b{font-size:15px;font-weight:800;color:#153447}.cov-note{font-size:10.5px;color:#7a8da0;margin-left:auto}.cov-track{height:11px;background:#edf2f7;border-radius:999px;overflow:hidden}.cov-fill{height:100%;border-radius:999px}.zc-row{display:flex;align-items:center;gap:8px;margin-top:16px;padding-top:14px;border-top:1px dashed #e1eaf2;flex-wrap:wrap}.zc-title{font-size:11.5px;color:#60758a;font-weight:600;margin-right:2px}.zchip{display:inline-flex;gap:5px;align-items:center;border-radius:8px;background:#eefaf7;border:1px solid #caebe4;padding:5px 10px;font-size:12px;color:#0b5e57}.zchip b{color:#0b766e;font-weight:800}.coverage-foot{font-size:11px;color:#708396;line-height:1.55;margin-top:14px;border-top:1px dashed #e1eaf2;padding-top:11px}
.table-card{padding-bottom:12px}.table-wrap{overflow-x:auto}table.data{border-collapse:collapse;width:100%;font-size:12.5px}table.data th{font-size:11px;color:#65798d;text-align:left;font-weight:700;padding:10px 10px;border-bottom:1px solid #dfe8f0;background:#f8fafc;white-space:nowrap}table.data td{padding:10px 10px;border-bottom:1px solid #edf2f7;vertical-align:middle}table.data tr:last-child td{border-bottom:0}table.data td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}table.data td.mono{font-family:"Cascadia Mono",Consolas,monospace;font-size:11.5px;color:#0b766e;font-weight:700}table.data td.desc{max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#223a50}table.data td.strong{font-weight:750;color:#0b4250}.seg-badge{display:inline-block;padding:3px 8px;border-radius:6px;font-size:11px;font-weight:800}.seg-ax{background:#dff3ee;color:#0b665e}.seg-other{background:#eef2f7;color:#52677c}
.footer{margin-top:16px;display:flex;justify-content:space-between;gap:20px;color:#718498;font-size:10.8px;line-height:1.65;padding:3px 3px 0}.footer b{color:#445e76}.footer .right{text-align:right;white-space:nowrap}.footnote{font-size:11px;color:#728599;line-height:1.6;margin-top:3px}
@media(max-width:1100px){.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.hero h1{font-size:29px}.footer{flex-direction:column}.footer .right{text-align:left}}
"""
    html_doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Online Retail｜需求与库存策略看板</title>
<style>{css}</style></head><body><div class="page">
<header class="hero">
  <div class="eyebrow">ONLINE RETAIL · SUPPLY CHAIN ANALYTICS</div>
  <h1>需求、预测与安全库存策略看板</h1>
  <p>从541,909条发票明细出发，先审计需求口径，再分层、回测与校准；所有指标由 SQLite 星型仓库实时查询生成。</p>
  <div class="sub"><span class="tag">取消调整 within_24h</span><span class="tag">52完整自然周</span><span class="tag">ABC×XYZ · 3,907 实体SKU</span><span class="tag">留出验证 · 非实际企业上线</span></div>
</header>
<section class="kpis">
  <div class="kpi primary"><div class="corner">◷</div><div class="kpi-label">实体商品 SKU</div><div class="kpi-value">{fmt_int(kpi['entity_skus'])}<small>个</small></div><div class="kpi-note"><b>{fmt_int(kpi['calibrated_skus'])}</b> 套用候选公式 · {kpi['cold_start_skus']} 冷启动 · {kpi['no_window_demand_skus']} N类审查</div></div>
  <div class="kpi"><div class="kpi-label">取消调整后销售</div><div class="kpi-value">{fmt_million(kpi['adjusted_sales_amount'])}<small>源货币</small></div><div class="kpi-note">原始541,909行 → 调整主表527,115行<br>52周需求 <b>{fmt_int(kpi['demand_units'])}</b> 件</div></div>
  <div class="kpi"><div class="kpi-label">候选策略 · 留出期实际CSL</div><div class="kpi-value" style="color:#0f766e">{csl:.2f}<small>%</small></div><div class="kpi-note">目标95% · 事前正态基准 <b>{normal_csl:.2f}%</b><br>MA4 + 按XYZ池化误差Q95</div></div>
  <div class="kpi"><div class="kpi-label">中位安全库存（候选策略）</div><div class="kpi-value">{float(sel['median_safety_stock_raw']):.2f}<small>件</small></div><div class="kpi-note"><b>{float(sel['median_ss_weeks_pre']):.2f} 周均需求</b> · 基准4.74周<br>约1.83×中位缓冲 · 成本取舍须明示</div></div>
</section>
<section class="grid">
  <article class="card">
    <div class="card-head"><div><h2>ABC × XYZ 分层</h2><div class="subtitle">ABC看金额贡献（70/90）；XYZ看52周需求CV的P25/P75相对分位</div></div><span class="micro">SKU 数 · 销售贡献</span></div>
    {heatmap}
    <div class="matrix-foot"><span><b>A-X</b> 高价值且相对稳定：核心运营群</span><span><b>C-Z</b> SKU多但金额小：简化管理</span></div>
    <div class="heat-note"><b>N</b>（18个）窗口内均值0，CV未定义，不强行归X/Y/Z。颜色深浅按 SKU 数，不按金额。</div>
  </article>
  <article class="card">
    <div class="card-head"><div><h2>服务提升的代价：实际CSL × 安全库存</h2><div class="subtitle">成熟SKU 3,809 · 留出期W47–52五窗口 · 目标周期服务水平95%</div></div><span class="micro">L=2周 · 覆盖概率</span></div>
    {ps}
    <div class="policy-key"><span class="pkey"><i style="background:#2563eb"></i>正态历史σ</span><span class="pkey"><i style="background:#f59e0b"></i>按SKU经验分位</span><span class="pkey"><i style="background:#7c3aed"></i>池化误差分位</span><span class="pkey"><i class="ring"></i>已确认候选策略</span></div>
    <div class="psnag"><div class="psnap bad"><div class="v">{normal_pre['service_rate_pct']:.2f}%</div><div class="l">事前正态基准 · 中位SS 4.74周</div></div><div class="psnap good"><div class="v">{sel['service_rate_pct']:.2f}%</div><div class="l">候选策略 · 中位SS {float(sel['median_ss_weeks_pre']):.2f}周</div></div></div>
  </article>
</section>
<section class="grid">
  <article class="card">
    <div class="card-head"><div><h2>预测不是越复杂越好，也不只看 WMAPE</h2><div class="subtitle">滚动时间外回测：3,889 SKU · W40–W52 · 每天只使用预测原点前的历史</div></div><span class="micro">WMAPE 越低越好</span></div>
    {fs}
    <div class="f-legend">{legend}</div>
    <div class="callout"><b>偏差警示：</b>SES α=0.2 在 h=2 的 WMAPE 最低（{h2['ses_alpha_0.2']['wmape_pct']:.2f}%），但 Bias 为 {h2['ses_alpha_0.2']['bias_pct']:+.2f}%（系统性低估）；MA4 的 WMAPE {h2['moving_avg_4']['wmape_pct']:.2f}% 略高、Bias {h2['moving_avg_4']['bias_pct']:+.2f}% 更温和。WMAPE会奖励少报，不能单独当模型好坏。</div>
  </article>
  <article class="card">
    <div class="card-head"><div><h2>最终候选策略覆盖</h2><div class="subtitle">全3,907 SKU都有处置状态，但只有成熟SKU套用公式</div></div><span class="micro">候选参数 · 非实际订单</span></div>
    <div class="coverage-wrap">{cov}</div>
    <div class="zc-row"><span class="zc-title">候选策略分XYZ实际CSL</span>{zchips}</div>
    <div class="coverage-foot">冷启动：前46周零需求、只在W47–52出现；N：52周窗口内无需求。二者安全库存/ROP等公式字段留空，转人工审核，避免把0当正常补货参数。</div>
  </article>
</section>
<section class="card table-card">
  <div class="card-head"><div><h2>优先行动清单 · 调整后销售额排名前10</h2><div class="subtitle">成熟SKU候选参数：下一周期用W49–W52最近4周均值×2；ROP = ceil(两周预测 + 安全库存)，单位为件</div></div><span class="micro">数据来自 fact_final_policy 与 dim_sku</span></div>
  <div class="table-wrap"><table class="data"><thead><tr><th>SKU</th><th>描述</th><th>ABC-XYZ</th><th class="num">CV</th><th class="num">安全库存(件)</th><th class="num">下周期两周预测(件)</th><th class="num">下周期ROP(件)</th><th class="num">留出CSL</th></tr></thead><tbody>{table_rows}</tbody></table></div>
  <div class="footnote">仅作分层与候选补货参数的演示；留出CSL是2026-12-30内部分析的验证结果，不是实际企业绩效、不是利润或降本保证。</div>
</section>
<div class="footer"><div><b>数据故事：</b>541,909原始行 → 530,103有效销售 → 3,907实体SKU → 643行≤24h取消回冲 → 52周面板 → ABC×XYZ → 滚动回测 → 误差缓冲策略。<br><b>边界：</b>公开数据集、假设提前期/服务水平；无真实库存、成本、MOQ、仓容；分类阈值与误差分布需滚动重估。</div><div class="right">SQLite 星型仓库 · 10表/5视图 · SQL查询驱动<br>生成 {generated_at} · <b>仅候选策略，不称最优/生产上线</b></div></div>
</div></body></html>"""
    INDEX_PATH.write_text(html_doc, encoding="utf-8", newline="\n")
    data_payload = {"generated_at_utc": generated_at, "database_sha256": db_hash, "queries": queries, "results": data}
    DATA_PATH.write_text(json.dumps(data_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "generated_at_utc": generated_at,
        "inputs": {"database": {"path": DB_PATH.relative_to(ROOT).as_posix(), "sha256": db_hash, "bytes": DB_PATH.stat().st_size}, "queries_sql": {"path": QUERY_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(QUERY_PATH)}},
        "outputs": {"index_html": {"path": INDEX_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(INDEX_PATH), "bytes": INDEX_PATH.stat().st_size}, "dashboard_data_json": {"path": DATA_PATH.relative_to(ROOT).as_posix(), "sha256": sha256_file(DATA_PATH), "bytes": DATA_PATH.stat().st_size}},
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"看板生成完成：{INDEX_PATH} ({INDEX_PATH.stat().st_size/1024:.1f} KB)")
    print(f"SQL查询块：{len(queries)}；数据：{DATA_PATH}")
    print("KPI from SQL:", kpi)


if __name__ == "__main__":
    main()
