#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""05｜构建 SKU × 完整自然周的毛需求面板，并输出波动诊断画像。

本步骤暂不划分 X/Y/Z 阈值。只回答：
  - 52 个完整自然周是哪几周？
  - 每个实体商品 SKU 每周卖了多少件（缺周补 0）？
  - 零需求周、CV 分布长什么样？
  - 时间窗口选择是否带来必须正面处理的异常？

输入：
  data/cleaned/sales_product.csv
  data/cleaned/abc_sku.csv
  data/cleaned/returns_fact.csv（只用于核验 23843 的取消证据，不参与面板汇总）

输出：
  data/cleaned/weekly_demand_panel.csv        长表：3,907 SKU × 52 周 = 203,164 行
  data/cleaned/weekly_demand_wide.csv         宽表：3,907 行 × W01…W52
  data/cleaned/demand_volatility_profile.csv  每 SKU 的均值、总体标准差、CV、零周数等
  data/cleaned/weekly_demand_summary.json     机器可读汇总与质量校验
  data/cleaned/weekly_demand_manifest.json    输入/输出 SHA-256 清单
  report/05_周需求面板.md                     中文教学/诊断日志

运行：
  python 05_weekly_demand.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "cleaned"
PRODUCT_PATH = CLEAN_DIR / "sales_product.csv"
ABC_PATH = CLEAN_DIR / "abc_sku.csv"
RETURNS_PATH = CLEAN_DIR / "returns_fact.csv"

PANEL_PATH = CLEAN_DIR / "weekly_demand_panel.csv"
WIDE_PATH = CLEAN_DIR / "weekly_demand_wide.csv"
PROFILE_PATH = CLEAN_DIR / "demand_volatility_profile.csv"
SUMMARY_PATH = CLEAN_DIR / "weekly_demand_summary.json"
MANIFEST_PATH = CLEAN_DIR / "weekly_demand_manifest.json"
REPORT_PATH = ROOT / "report" / "05_周需求面板.md"

EXPECTED_PRODUCT_SHA256 = "5F03821292E12E146450CDC32C4BD3A0297AA0D90172257C17F2C9AB6EA9546C"
EXPECTED_ABC_SHA256 = "6726B4D8DF8F075672835C6A0474640DC269EF133F16F92755CB4FC0410AD3BE"
EXPECTED_RETURNS_SHA256 = "403945AE449393CC3588A223CB4BA03EC147FDA9D76DBA548D215D9F8F12DEB5"

FIRST_WEEK_START = pd.Timestamp("2010-12-06")
LAST_WEEK_START = pd.Timestamp("2011-11-28")
WEEK_COUNT = 52

EXPECTED = {
    "sales_rows": 527758,
    "sku_count": 3907,
    "sales_quantity_total": 5577100,
    "sales_amount_total_3dp": 10271433.06,
    "included_rows": 500410,
    "excluded_rows": 27348,
    "included_quantity": 5241234,
    "excluded_quantity": 335866,
    "included_amount_3dp": 9605671.07,
    "excluded_amount_3dp": 665761.99,
    "panel_rows": 203164,
    "zero_cells": 106152,
    "positive_cells": 97012,
    "zero_demand_skus": 18,
    "cv_defined_skus": 3889,
    "cv_min": 0.43762441682297154,
    "cv_max": 7.14142842854285,
    "cv_mean": 2.5195,
    "cv_median": 1.9996,
}

PANEL_COLUMNS = [
    "StockCode",
    "PrimaryDescription",
    "ABCClass",
    "ABCRank",
    "WeekIndex",
    "WeekStart",
    "WeekEnd",
    "DemandQuantity",
]
PROFILE_COLUMNS = [
    "StockCode",
    "PrimaryDescription",
    "ABCClass",
    "ABCRank",
    "TotalDemand",
    "MeanWeeklyDemand",
    "StdWeeklyDemand",
    "CV",
    "CVStatus",
    "ZeroWeeks",
    "NonZeroWeeks",
    "ZeroWeekPct",
    "MinWeeklyDemand",
    "MaxWeeklyDemand",
    "MaxWeekStart",
    "MaxWeekSharePct",
]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def amount3(value: float) -> float:
    result = round(float(value), 3)
    return 0.0 if result == 0 else result


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def atomic_write_csv(
    frame: pd.DataFrame,
    path: Path,
    float_format: str = "%.3f",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(
        tmp,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        date_format="%Y-%m-%d",
        float_format=float_format,
    )
    os.replace(tmp, path)


def add_check(checks: list[dict], check_id: str, passed: bool, detail) -> None:
    checks.append({"id": check_id, "passed": bool(passed), "detail": detail})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [PRODUCT_PATH, ABC_PATH, RETURNS_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "product": sha256_file(PRODUCT_PATH),
        "abc": sha256_file(ABC_PATH),
        "returns": sha256_file(RETURNS_PATH),
    }
    if hashes_before != {
        "product": EXPECTED_PRODUCT_SHA256,
        "abc": EXPECTED_ABC_SHA256,
        "returns": EXPECTED_RETURNS_SHA256,
    }:
        raise RuntimeError(f"输入指纹与之前 manifest 不一致：{hashes_before}")

    sales = pd.read_csv(
        PRODUCT_PATH,
        usecols=["StockCode", "InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "LineAmount", "CustomerID"],
        dtype={"StockCode": "string", "InvoiceNo": "string"},
        parse_dates=["InvoiceDate"],
    )
    abc = pd.read_csv(
        ABC_PATH,
        usecols=["StockCode", "PrimaryDescription", "ABCClass", "ABCRank"],
        dtype={"StockCode": "string", "PrimaryDescription": "string"},
    )
    returns = pd.read_csv(
        RETURNS_PATH,
        usecols=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "LineAmount", "CustomerID", "ReturnType"],
        dtype={"StockCode": "string", "InvoiceNo": "string"},
        parse_dates=["InvoiceDate"],
    )

    checks: list[dict] = []
    full_weeks = pd.date_range(FIRST_WEEK_START, LAST_WEEK_START, freq="7D")
    add_check(
        checks,
        "input_hashes",
        hashes_before["product"] == EXPECTED_PRODUCT_SHA256
        and hashes_before["abc"] == EXPECTED_ABC_SHA256
        and hashes_before["returns"] == EXPECTED_RETURNS_SHA256,
        hashes_before,
    )
    add_check(
        checks,
        "input_sales_product",
        len(sales) == EXPECTED["sales_rows"]
        and int(sales["StockCode"].nunique()) == EXPECTED["sku_count"]
        and int(sales["Quantity"].sum()) == EXPECTED["sales_quantity_total"]
        and amount3(sales["LineAmount"].sum()) == EXPECTED["sales_amount_total_3dp"],
        {"rows": len(sales), "skus": int(sales["StockCode"].nunique()), "quantity": int(sales["Quantity"].sum()), "amount_3dp": amount3(sales["LineAmount"].sum())},
    )
    add_check(
        checks,
        "abc_input",
        len(abc) == EXPECTED["sku_count"]
        and abc["StockCode"].is_unique
        and set(abc["StockCode"]) == set(sales["StockCode"])
        and abc["ABCClass"].value_counts().to_dict() == {"A": 544, "B": 790, "C": 2573}
        and abc["ABCRank"].tolist() == list(range(1, EXPECTED["sku_count"] + 1)),
        {"rows": len(abc), "class_counts": abc["ABCClass"].value_counts().to_dict()},
    )
    add_check(
        checks,
        "full_natural_weeks",
        len(full_weeks) == WEEK_COUNT
        and full_weeks[0] == FIRST_WEEK_START
        and full_weeks[-1] == LAST_WEEK_START
        and bool((full_weeks.weekday == 0).all())
        and full_weeks[0].date().isoformat() == "2010-12-06"
        and (full_weeks[-1] + pd.Timedelta(days=6)).date().isoformat() == "2011-12-04",
        {"count": len(full_weeks), "first": str(full_weeks[0].date()), "last_start": str(full_weeks[-1].date()), "last_end": str((full_weeks[-1] + pd.Timedelta(days=6)).date())},
    )

    # ---------- 1. 归周：周一为一周起点；只保留周一至周日都在数据日期范围内的完整周 ----------
    invoice_day = sales["InvoiceDate"].dt.normalize()
    sales["WeekStart"] = invoice_day - pd.to_timedelta(sales["InvoiceDate"].dt.weekday, unit="D")
    in_window = sales["WeekStart"].isin(full_weeks)
    inside = sales.loc[in_window].copy()
    outside = sales.loc[~in_window].copy()
    add_check(
        checks,
        "window_row_quantity_amount_reconcile",
        len(inside) == EXPECTED["included_rows"]
        and len(outside) == EXPECTED["excluded_rows"]
        and len(inside) + len(outside) == len(sales)
        and int(inside["Quantity"].sum()) == EXPECTED["included_quantity"]
        and int(outside["Quantity"].sum()) == EXPECTED["excluded_quantity"]
        and abs(amount3(inside["LineAmount"].sum()) - EXPECTED["included_amount_3dp"]) <= 0.0015
        and abs(amount3(outside["LineAmount"].sum()) - EXPECTED["excluded_amount_3dp"]) <= 0.0015
        and abs(amount3(inside["LineAmount"].sum() + outside["LineAmount"].sum()) - EXPECTED["sales_amount_total_3dp"]) <= 0.0015,
        {
            "inside_rows": len(inside),
            "outside_rows": len(outside),
            "inside_quantity": int(inside["Quantity"].sum()),
            "outside_quantity": int(outside["Quantity"].sum()),
            "inside_amount_3dp": amount3(inside["LineAmount"].sum()),
            "outside_amount_3dp": amount3(outside["LineAmount"].sum()),
        },
    )
    outside_by_week = []
    for week_start, part in outside.groupby("WeekStart", sort=True):
        outside_by_week.append(
            {
                "week_start": week_start.date().isoformat(),
                "week_end": (week_start + pd.Timedelta(days=6)).date().isoformat(),
                "rows": len(part),
                "distinct_skus": int(part["StockCode"].nunique()),
                "quantity": int(part["Quantity"].sum()),
                "amount_3dp": amount3(part["LineAmount"].sum()),
            }
        )
    inside_skus = set(inside["StockCode"])
    outside_skus = set(outside["StockCode"])
    zero_demand_skus = sorted(outside_skus - inside_skus)
    add_check(
        checks,
        "partial_edge_weeks_only_two",
        len(outside_by_week) == 2
        and outside_by_week[0]["week_start"] == "2010-11-29"
        and outside_by_week[1]["week_start"] == "2011-12-05"
        and len(zero_demand_skus) == EXPECTED["zero_demand_skus"]
        and "23843" in zero_demand_skus
        and "47591b" in zero_demand_skus,
        {"outside_by_week": outside_by_week, "skus_without_window_demand": zero_demand_skus},
    )

    # ---------- 2. 完整 SKU × 周网格（缺周补 0） ----------
    agg = inside.groupby(["StockCode", "WeekStart"], as_index=False)["Quantity"].sum()
    pivot = (
        agg.pivot(index="StockCode", columns="WeekStart", values="Quantity")
        .reindex(index=abc["StockCode"], columns=full_weeks)
        .fillna(0)
        .astype("int64")
    )
    pivot.index.name = "StockCode"
    pivot = pivot.sort_index()

    # 以 ABCRank 顺序组织宽表/长表，方便教学查看；汇总独立于排序。
    meta = abc[["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"]].copy()
    ordered = pivot.reset_index().merge(meta, on="StockCode", how="left", validate="one_to_one")
    ordered = ordered[
        ["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"] + list(full_weeks)
    ]
    ordered = ordered.sort_values("ABCRank").reset_index(drop=True)
    add_check(
        checks,
        "panel_grid_complete",
        ordered.shape[0] == EXPECTED["sku_count"]
        and ordered.shape[1] == 4 + WEEK_COUNT
        and ordered["ABCRank"].tolist() == list(range(1, EXPECTED["sku_count"] + 1))
        and ordered["StockCode"].notna().all()
        and ordered["ABCClass"].notna().all()
        and int(ordered[list(full_weeks)].to_numpy().min()) >= 0,
        {"shape": list(ordered.shape), "week_columns": WEEK_COUNT},
    )

    total_series = pivot.sum(axis=1).astype("int64")
    mean_series = pivot.mean(axis=1).astype("float64")
    std_series = pivot.std(axis=1, ddof=0).astype("float64")
    cv_series = (std_series / mean_series.replace(0, float("nan"))).astype("float64")
    zero_weeks = (pivot == 0).sum(axis=1).astype("int64")
    nonzero_weeks = (pivot > 0).sum(axis=1).astype("int64")
    min_week = pivot.min(axis=1).astype("int64")
    max_week = pivot.max(axis=1).astype("int64")
    max_week_start = pivot.idxmax(axis=1)

    profile = meta.copy().set_index("StockCode").reindex(pivot.index).reset_index()
    profile["TotalDemand"] = total_series.to_numpy()
    profile["MeanWeeklyDemand"] = mean_series.to_numpy()
    profile["StdWeeklyDemand"] = std_series.to_numpy()
    profile["CV"] = cv_series.to_numpy()
    profile["CVStatus"] = total_series.gt(0).map({True: "defined", False: "undefined_zero_mean"}).to_numpy()
    profile["ZeroWeeks"] = zero_weeks.to_numpy()
    profile["NonZeroWeeks"] = nonzero_weeks.to_numpy()
    profile["ZeroWeekPct"] = (zero_weeks.to_numpy() / WEEK_COUNT * 100.0)
    profile["MinWeeklyDemand"] = min_week.to_numpy()
    profile["MaxWeeklyDemand"] = max_week.to_numpy()
    profile["MaxWeekStart"] = [
        max_week_start.iloc[i].date().isoformat() if total_series.iloc[i] > 0 else pd.NA
        for i in range(len(profile))
    ]
    profile["MaxWeekSharePct"] = [
        (max_week.iloc[i] / total_series.iloc[i] * 100.0) if total_series.iloc[i] > 0 else pd.NA
        for i in range(len(profile))
    ]
    for col in ["MeanWeeklyDemand", "StdWeeklyDemand", "CV", "ZeroWeekPct", "MaxWeekSharePct"]:
        profile[col] = pd.to_numeric(profile[col], errors="coerce").astype("float64").round(6)
    profile = profile[PROFILE_COLUMNS].sort_values("ABCRank").reset_index(drop=True)

    # ---------- 3. 长表（SQL 友好）与宽表（教学查看） ----------
    wide = ordered.copy()
    rename_weeks = {week: f"W{i:02d}" for i, week in enumerate(full_weeks, start=1)}
    wide = wide.rename(columns=rename_weeks)
    long = ordered.melt(
        id_vars=["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"],
        value_vars=list(full_weeks),
        var_name="WeekStart",
        value_name="DemandQuantity",
    )
    long["WeekStart"] = pd.to_datetime(long["WeekStart"])
    long["WeekIndex"] = ((long["WeekStart"] - FIRST_WEEK_START).dt.days // 7 + 1).astype("int64")
    long["WeekEnd"] = long["WeekStart"] + pd.Timedelta(days=6)
    long["WeekStart"] = long["WeekStart"].dt.strftime("%Y-%m-%d")
    long["WeekEnd"] = long["WeekEnd"].dt.strftime("%Y-%m-%d")
    long = long[PANEL_COLUMNS].sort_values(["ABCRank", "WeekIndex"]).reset_index(drop=True)
    long["DemandQuantity"] = long["DemandQuantity"].astype("int64")

    # ---------- 4. 面板与波动画像汇总 ----------
    zero_cells = int((long["DemandQuantity"] == 0).sum())
    positive_cells = int((long["DemandQuantity"] > 0).sum())
    add_check(
        checks,
        "panel_rows_and_values",
        len(long) == EXPECTED["panel_rows"]
        and len(wide) == EXPECTED["sku_count"]
        and len(wide.columns) == 4 + WEEK_COUNT
        and long["WeekIndex"].min() == 1
        and long["WeekIndex"].max() == WEEK_COUNT
        and long["StockCode"].nunique() == EXPECTED["sku_count"]
        and int(long["DemandQuantity"].sum()) == EXPECTED["included_quantity"]
        and zero_cells == EXPECTED["zero_cells"]
        and positive_cells == EXPECTED["positive_cells"]
        and int(long.groupby("StockCode")["WeekIndex"].nunique().min()) == WEEK_COUNT
        and int(long.groupby("StockCode")["WeekIndex"].nunique().max()) == WEEK_COUNT,
        {"rows": len(long), "skus": int(long["StockCode"].nunique()), "weeks": int(long["WeekIndex"].nunique()), "zero_cells": zero_cells, "positive_cells": positive_cells, "total_quantity": int(long["DemandQuantity"].sum())},
    )
    # 对 pivot 直接复算汇总，避免只信 melt。
    add_check(
        checks,
        "profile_math",
        len(profile) == EXPECTED["sku_count"]
        and int(profile["TotalDemand"].sum()) == EXPECTED["included_quantity"]
        and int(profile.loc[profile["CVStatus"].eq("undefined_zero_mean"), "StockCode"].nunique()) == EXPECTED["zero_demand_skus"]
        and int(profile["CV"].notna().sum()) == EXPECTED["cv_defined_skus"]
        and int(profile["ZeroWeeks"].sum()) == EXPECTED["zero_cells"]
        and bool(profile["ZeroWeeks"].add(profile["NonZeroWeeks"]).eq(WEEK_COUNT).all())
        and abs(float(profile["CV"].min()) - EXPECTED["cv_min"]) <= 1e-5
        and abs(float(profile["CV"].max()) - EXPECTED["cv_max"]) <= 1e-5
        and abs(float(profile["CV"].mean()) - EXPECTED["cv_mean"]) <= 0.001
        and abs(float(profile["CV"].median()) - EXPECTED["cv_median"]) <= 0.001,
        {"cv_defined": int(profile["CV"].notna().sum()), "cv_undefined": int(profile["CV"].isna().sum()), "cv_min": float(profile["CV"].min()), "cv_max": float(profile["CV"].max()), "cv_mean": round(float(profile["CV"].mean()), 4), "cv_median": round(float(profile["CV"].median()), 4)},
    )
    add_check(
        checks,
        "cv_undefined_not_treated_as_zero",
        profile.loc[profile["CVStatus"].eq("undefined_zero_mean"), "CV"].isna().all()
        and profile.loc[profile["CVStatus"].eq("defined"), "CV"].notna().all(),
        "Zero-mean SKU CV is NULL, not 0; not labelled stable.",
    )

    cv = profile.loc[profile["CVStatus"].eq("defined"), "CV"].astype(float)
    quantile_levels = [0.1, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95]
    cv_quantiles = {str(q): round(float(cv.quantile(q)), 4) for q in quantile_levels}
    cv_bins = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
    cv_labels = ["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1.0", "1.0–1.5", "1.5–2.0", "2.0–3.0", "3.0–5.0", ">5.0"]
    binned = pd.cut(cv, bins=cv_bins, right=True, labels=cv_labels).value_counts(sort=False)
    cv_histogram = [{"bin": str(label), "skus": int(count)} for label, count in binned.items()]

    abc_breakdown = []
    for cls in ["A", "B", "C"]:
        part = profile.loc[profile["ABCClass"].eq(cls)]
        abc_breakdown.append(
            {
                "ABCClass": cls,
                "skus": int(len(part)),
                "zero_mean_skus": int(part["CV"].isna().sum()),
                "total_demand_units": int(part["TotalDemand"].sum()),
                "mean_cv": round(float(part["CV"].mean()), 4),
                "median_cv": round(float(part["CV"].median()), 4),
                "p75_cv": round(float(part["CV"].quantile(0.75)), 4),
                "avg_zero_weeks": round(float(part["ZeroWeeks"].mean()), 2),
                "avg_nonzero_weeks": round(float(part["NonZeroWeeks"].mean()), 2),
            }
        )

    # 窗口外 SKU 的明细与 23843 的取消证据。
    zero_profile = profile.loc[profile["StockCode"].isin(zero_demand_skus)].copy()
    outside_totals = (
        outside.groupby("StockCode", as_index=False)
        .agg(OutsideSalesRows=("Quantity", "size"), OutsideQuantity=("Quantity", "sum"), OutsideAmount=("LineAmount", "sum"))
    )
    zero_table = zero_profile[["ABCRank", "StockCode", "PrimaryDescription", "ABCClass", "TotalDemand", "ZeroWeeks"]].merge(
        outside_totals, on="StockCode", how="left"
    ).sort_values("ABCRank")
    zero_table["OutsideAmount"] = zero_table["OutsideAmount"].round(3)
    zero_list = [
        {
            "abc_rank": int(row.ABCRank),
            "stock_code": str(row.StockCode),
            "description": str(row.PrimaryDescription),
            "abc_class": str(row.ABCClass),
            "outside_sales_rows": int(row.OutsideSalesRows),
            "outside_quantity": int(row.OutsideQuantity),
            "outside_amount_3dp": amount3(row.OutsideAmount),
        }
        for row in zero_table.itertuples(index=False)
    ]

    sale_match = sales.loc[sales["StockCode"].eq("23843")].sort_values("InvoiceDate")
    cancel_match = returns.loc[
        returns["StockCode"].eq("23843") & returns["ReturnType"].eq("cancellation")
    ].sort_values("InvoiceDate")
    cancellation_evidence = None
    if len(sale_match) == 1 and len(cancel_match) == 1:
        sale_row = sale_match.iloc[0]
        cancel_row = cancel_match.iloc[0]
        match = (
            str(sale_row["InvoiceNo"]) == "581483"
            and str(cancel_row["InvoiceNo"]) == "C581484"
            and int(sale_row["Quantity"]) == 80995
            and int(cancel_row["Quantity"]) == -80995
            and abs(float(sale_row["UnitPrice"]) - 2.08) < 1e-9
            and abs(float(cancel_row["UnitPrice"]) - 2.08) < 1e-9
            and abs(float(sale_row["CustomerID"]) - 16446.0) < 1e-9
            and abs(float(cancel_row["CustomerID"]) - 16446.0) < 1e-9
            and int((cancel_row["InvoiceDate"] - sale_row["InvoiceDate"]).total_seconds() // 60) == 12
        )
        cancellation_evidence = {
            "abc_rank": 2,
            "abc_class": "A",
            "stock_code": "23843",
            "sale_invoice": str(sale_row["InvoiceNo"]),
            "sale_datetime": sale_row["InvoiceDate"].strftime("%Y-%m-%d %H:%M:%S"),
            "sale_quantity": int(sale_row["Quantity"]),
            "sale_unit_price": float(sale_row["UnitPrice"]),
            "sale_amount_3dp": amount3(sale_row["LineAmount"]),
            "cancel_invoice": str(cancel_row["InvoiceNo"]),
            "cancel_datetime": cancel_row["InvoiceDate"].strftime("%Y-%m-%d %H:%M:%S"),
            "cancel_quantity": int(cancel_row["Quantity"]),
            "cancel_unit_price": float(cancel_row["UnitPrice"]),
            "cancel_amount_3dp": amount3(cancel_row["LineAmount"]),
            "same_customer": True,
            "minutes_between": 12,
            "fits_exact_product_quantity_price_customer_reversal": bool(match),
            "in_52_week_window": bool(in_window.loc[sale_match.index].iloc[0]),
            "panel_total_demand": int(total_series.loc["23843"]),
            "note": "正销售发生在窗口外，且12分钟后出现同商品、反数量、同单价、同客户 C 取消；sales_product 为毛销售仍包含该行，取消在 returns_fact 单列。",
        }
        add_check(checks, "canceled_23843_evidence", match and not bool(in_window.loc[sale_match.index].iloc[0]), cancellation_evidence)
    add_check(
        checks,
        "window_zero_skus_match_profile",
        set(zero_profile["StockCode"].astype(str)) == set(zero_demand_skus),
        {"profile_zero_skus": sorted(zero_profile["StockCode"].astype(str)), "sales_window_zero_skus": zero_demand_skus},
    )

    # ---------- 5. 写入 CSV 并回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(long, PANEL_PATH)
    atomic_write_csv(wide, WIDE_PATH)
    atomic_write_csv(profile, PROFILE_PATH, float_format="%.6f")

    read_long = pd.read_csv(
        PANEL_PATH,
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string"},
    )
    read_wide = pd.read_csv(
        WIDE_PATH,
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string"},
    )
    read_profile = pd.read_csv(
        PROFILE_PATH,
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string"},
    )
    expected_wide_cols = ["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"] + [f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)]
    add_check(
        checks,
        "csv_readback_structure",
        list(read_long.columns) == PANEL_COLUMNS
        and list(read_wide.columns) == expected_wide_cols
        and list(read_profile.columns) == PROFILE_COLUMNS
        and len(read_long) == len(long) == EXPECTED["panel_rows"]
        and len(read_wide) == len(wide) == EXPECTED["sku_count"]
        and len(read_profile) == len(profile) == EXPECTED["sku_count"]
        and read_long["StockCode"].nunique() == EXPECTED["sku_count"]
        and int(read_long["DemandQuantity"].min()) == 0,
        {"long": list(read_long.shape), "wide": list(read_wide.shape), "profile": list(read_profile.shape)},
    )
    wide_long_sum = int(read_wide[[f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)]].to_numpy().sum())
    add_check(
        checks,
        "csv_readback_values",
        int(read_long["DemandQuantity"].sum()) == EXPECTED["included_quantity"]
        and wide_long_sum == EXPECTED["included_quantity"]
        and int(read_profile["TotalDemand"].sum()) == EXPECTED["included_quantity"]
        and int(read_long["DemandQuantity"].eq(0).sum()) == EXPECTED["zero_cells"]
        and int(read_profile["CV"].notna().sum()) == EXPECTED["cv_defined_skus"]
        and int(read_profile["CV"].isna().sum()) == EXPECTED["zero_demand_skus"]
        and read_long.groupby("StockCode")["WeekIndex"].nunique().eq(WEEK_COUNT).all(),
        {"long_total": int(read_long["DemandQuantity"].sum()), "wide_total": wide_long_sum, "zero_cells": int(read_long["DemandQuantity"].eq(0).sum()), "cv_defined": int(read_profile["CV"].notna().sum())},
    )
    hashes_after = {
        "product": sha256_file(PRODUCT_PATH),
        "abc": sha256_file(ABC_PATH),
        "returns": sha256_file(RETURNS_PATH),
    }
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 6. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "05_weekly_demand.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "sales_product": {"path": PRODUCT_PATH.relative_to(ROOT).as_posix(), "rows": len(sales), "sha256": hashes_after["product"]},
            "abc_sku": {"path": ABC_PATH.relative_to(ROOT).as_posix(), "rows": len(abc), "sha256": hashes_after["abc"]},
            "returns_fact_evidence_only": {"path": RETURNS_PATH.relative_to(ROOT).as_posix(), "sha256": hashes_after["returns"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    rules = {
        "window": "2010-12-01 至 2011-12-09 内，只保留周一至周日全部落在数据日期范围内的完整自然周：2010-12-06（周一）至 2011-12-04（周日），共52周。",
        "demand_metric": "sales_product.csv 主口径的行 Quantity 正数求和（保留 IsExactDuplicate=True 的副本）；不扣退货、不扣取消，不用金额代替数量。",
        "zero_fill": "每个实体商品 SKU 都有52个周格；没有销售记录的周补 DemandQuantity=0。",
        "cv": "CV=52周需求的总体标准差(ddof=0)/52周均值；均值=0时 CV=NULL、CVStatus=undefined_zero_mean，不当作0或X。",
        "not_yet": "本步骤未切 XYZ 阈值，未生成 XYZClass；先处理窗口外取消大单等异常，再决定 XYZ 口径。",
    }
    summary = {
        "metadata": metadata,
        "rules": rules,
        "window": {
            "first_week_start": full_weeks[0].date().isoformat(),
            "last_week_start": full_weeks[-1].date().isoformat(),
            "last_week_end": (full_weeks[-1] + pd.Timedelta(days=6)).date().isoformat(),
            "week_count": WEEK_COUNT,
            "weeks": [
                {"week_index": i + 1, "week_start": ws.date().isoformat(), "week_end": (ws + pd.Timedelta(days=6)).date().isoformat()}
                for i, ws in enumerate(full_weeks)
            ],
        },
        "coverage": {
            "sales_product_rows": len(sales),
            "sales_product_quantity": int(sales["Quantity"].sum()),
            "sales_product_amount_3dp": amount3(sales["LineAmount"].sum()),
            "included_rows": len(inside),
            "excluded_rows": len(outside),
            "included_quantity": int(inside["Quantity"].sum()),
            "excluded_quantity": int(outside["Quantity"].sum()),
            "included_amount_3dp": amount3(inside["LineAmount"].sum()),
            "excluded_amount_3dp": amount3(outside["LineAmount"].sum()),
            "excluded_by_partial_week": outside_by_week,
            "skus_totally_outside_window": len(zero_demand_skus),
            "skus_totally_outside_window_detail": zero_list,
        },
        "panel": {
            "skus": len(wide),
            "weeks": WEEK_COUNT,
            "cells": len(long),
            "zero_cells": zero_cells,
            "positive_cells": positive_cells,
            "zero_cell_pct": round(zero_cells / len(long) * 100.0, 4),
            "total_demand_units": int(long["DemandQuantity"].sum()),
            "all_zero_demand_skus": len(zero_demand_skus),
        },
        "cv_diagnostics": {
            "defined_skus": int(profile["CV"].notna().sum()),
            "undefined_zero_mean_skus": int(profile["CV"].isna().sum()),
            "min": round(float(cv.min()), 6),
            "mean": round(float(cv.mean()), 4),
            "median": round(float(cv.median()), 4),
            "max": round(float(cv.max()), 6),
            "quantiles": cv_quantiles,
            "histogram": cv_histogram,
            "by_abc": abc_breakdown,
        },
        "notable_findings": {
            "partial_weeks_removed": "首周2010-11-29与末周2011-12-05不完整被剔除，共27,348行、335,866件、金额665,761.99；完整周含500,410行、5,241,234件、金额9,605,671.07。",
            "zero_mean_not_stable": "18个SKU窗口内需求全为0，CV无法定义；不能把它们直接判X（最稳定），也不能误以为它们没有历史销售。",
            "cancelled_23843": cancellation_evidence,
            "cv_is_skewed": "52个完整周下，CV中位数约2.00，只有8个SKU的CV≤0.5；若机械套X≤0.5、Y≤1.0，会有3,488个SKU被打成Z。XYZ切点不能照搬教科书，须结合分布与业务容忍度，且先解决取消口径。",
            "abc_vs_xyz": "A类CV中位数约1.13，整体比C类约2.54稳定，但A并不是全都稳定；ABC金额与XYZ波动确实不是同一维度。",
        },
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary, profile, zero_table, cancellation_evidence)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (PANEL_PATH, len(long)),
        (WIDE_PATH, len(wide)),
        (PROFILE_PATH, len(profile)),
        (SUMMARY_PATH, None),
        (REPORT_PATH, None),
    ]:
        manifest_outputs.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "data_rows": rows,
            }
        )
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": PRODUCT_PATH.relative_to(ROOT).as_posix(), "bytes": PRODUCT_PATH.stat().st_size, "sha256": hashes_after["product"], "rows": len(sales)},
            {"path": ABC_PATH.relative_to(ROOT).as_posix(), "bytes": ABC_PATH.stat().st_size, "sha256": hashes_after["abc"], "rows": len(abc)},
            {"path": RETURNS_PATH.relative_to(ROOT).as_posix(), "bytes": RETURNS_PATH.stat().st_size, "sha256": hashes_after["returns"], "role": "evidence_only_not_in_panel"},
        ],
        "outputs": manifest_outputs,
        "note": "weekly_demand_manifest.json 不列自身哈希。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"周需求面板完成：{len(wide):,} SKU × {WEEK_COUNT} 完整自然周 = {len(long):,} 格")
    print(f"覆盖：客户/商品明细 {len(inside):,} 行 → {int(long['DemandQuantity'].sum()):,} 件；剔除窗口外 {len(outside):,} 行 / {int(outside['Quantity'].sum()):,} 件")
    print(f"零需求周：{zero_cells:,} / {len(long):,}（{zero_cells/len(long)*100:.2f}%）；窗口内销量为0的SKU：{EXPECTED['zero_demand_skus']}个")
    print(f"CV：可算 {EXPECTED['cv_defined_skus']:,} 个SKU；中位数 {float(cv.median()):.4f}；未切 XYZ 阈值")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"面板：{PANEL_PATH}")
    print(f"日志：{REPORT_PATH}")


def fmt_pct(value: float) -> str:
    return f"{float(value):.2f}%"


def build_markdown(summary: dict, profile: pd.DataFrame, zero_table: pd.DataFrame, cancellation: dict | None) -> str:
    meta = summary["metadata"]
    cover = summary["coverage"]
    panel = summary["panel"]
    cv = summary["cv_diagnostics"]
    quality = summary["quality_summary"]
    lines = [
        "# 05｜Online Retail SKU × 周需求面板与波动诊断",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 主输入：`{meta['inputs']['sales_product']['path']}`，{meta['inputs']['sales_product']['rows']:,} 行；SHA-256 `{meta['inputs']['sales_product']['sha256']}`",
        f"- ABC 输入：`{meta['inputs']['abc_sku']['path']}`；取消证据：`{meta['inputs']['returns_fact_evidence_only']['path']}`（只核验，不进面板汇总）",
        f"- 输入未被改写：**{meta['inputs_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 这一步在做什么",
        "",
        "ABC 已经回答“哪些 SKU 金额重要”；XYZ 将回答“每个 SKU 的需求稳不稳”。在切 X/Y/Z 之前，先把需求整理成可计算的时间面板。",
        "",
        "本次口径：",
        "",
        f"- **时间窗**：只保留周一至周日全部落在数据期间内的完整自然周：**{summary['window']['first_week_start']}（周一）至 {summary['window']['last_week_start']}（周一），最后一周到 {summary['window']['last_week_end']}（周日），共 {summary['window']['week_count']} 周**。",
        "- **需求量**：`sales_product.csv` 的 `Quantity` 正数求和（单位：件），保留 `IsExactDuplicate=True` 的主口径副本；用数量不用金额；退货/取消不冲抵。",
        "- **完整网格**：每个实体商品 SKU 都占 52 行；没有销售的周补 `DemandQuantity=0`。",
        "- **CV 诊断**：总体标准差（ddof=0）/ 均值，52 周为固定观测期；均值=0时 CV 为空（NULL），状态为 `undefined_zero_mean`，不能当成0或X。",
        "- **本步骤不切 XYZ**：未生成 `XYZClass`，未改 ABC；先让窗口异常暴露出来，再定口径。",
        "",
        "## 2. 面板规模与覆盖",
        "",
        "| 项目 | 数值 |",
        "|---|---:|",
        f"| 实体商品 SKU | {panel['skus']:,} |",
        f"| 完整自然周 | {panel['weeks']} |",
        f"| 长表单元格（SKU×周） | **{panel['cells']:,}** |",
        f"| 总需求数量 | **{panel['total_demand_units']:,} 件** |",
        f"| 零需求周 | **{panel['zero_cells']:,}（{panel['zero_cell_pct']:.2f}%）** |",
        f"| 正需求周 | {panel['positive_cells']:,} |",
        f"| 窗口内需求全为0的 SKU | **{panel['all_zero_demand_skus']}** |",
        "",
        f"窗口内纳入了 {cover['included_rows']:,} 行销售、{cover['included_quantity']:,} 件、金额 {cover['included_amount_3dp']:,.2f}；"
        f"窗口外剔除了 {cover['excluded_rows']:,} 行、{cover['excluded_quantity']:,} 件、金额 {cover['excluded_amount_3dp']:,.2f}。"
        f"两者数量 {cover['included_quantity'] + cover['excluded_quantity']:,} 件 = 清洗后实体商品总数 {cover['sales_product_quantity']:,} 件。",
        "",
        "### 2.1 被排除的只有首尾两个不完整自然周",
        "",
        "| 不完整周（周一起） | 覆盖日期 | 行数 | 涉及 SKU | 数量 | 金额 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in cover["excluded_by_partial_week"]:
        lines.append(
            f"| {item['week_start']} | {item['week_start']} 至 {item['week_end']} | {item['rows']:,} | "
            f"{item['distinct_skus']:,} | {item['quantity']:,} | {item['amount_3dp']:,.2f} |"
        )
    lines += [
        "",
        "## 3. 先看异常：窗口选择改变了个别 SKU 的画像",
        "",
        f"### 3.1 {cover['skus_totally_outside_window']} 个 SKU 在完整窗口内销量为 0",
        "",
        "这些 SKU 在窗口外的首/尾不完整周有销售，但在 2010-12-06 至 2011-12-04 的 52 个完整周没有销售，因此面板全为 0，"
        "CV 无法计算。不能把“均值=0、CV空”误判为 X（最稳定）；也不能直接丢掉这些 SKU，否则 ABC 的 3,907 个 SKU 会与 XYZ 对不齐。",
        "",
        "| ABC排名 | StockCode | 主描述 | ABC | 窗口外数量 | 窗口外金额 |",
        "|---:|---|---|---|---:|---:|",
    ]
    for row in zero_table.itertuples(index=False):
        desc = str(row.PrimaryDescription).replace("|", "/")
        lines.append(
            f"| {int(row.ABCRank)} | `{row.StockCode}` | {desc} | {row.ABCClass} | {int(row.OutsideQuantity):,} | {float(row.OutsideAmount):,.2f} |"
        )
    lines += [""]
    if cancellation:
        lines += [
            "### 3.2 更关键的发现：ABC 排名第 2 的 `23843` 是随后取消的大单",
            "",
            f"- 唯一正向销售：发票 `{cancellation['sale_invoice']}`，`{cancellation['sale_datetime']}`，数量 **{cancellation['sale_quantity']:,}**，单价 {cancellation['sale_unit_price']:.2f}，金额 **{cancellation['sale_amount_3dp']:,.2f}**。",
            f"- 取消：发票 `{cancellation['cancel_invoice']}`，`{cancellation['cancel_datetime']}`，数量 **{cancellation['cancel_quantity']:,}**，同一商品、同一单价、同一客户，间隔 **{cancellation['minutes_between']} 分钟**。",
            f"- 该销售发生在 `{cancellation['sale_datetime'][:10]}`，不在52个完整周窗口内；因此该 SKU 的周需求面板为全0，CV 为空。",
            "- **重要**：上一节 ABC 的“排名第 2、金额 168,469.60、A 类”是按毛销售计算的；原始销售保留在 `sales_product`，约12分钟后的 C 取消放在 `returns_fact`。"
            "这不代表该 SKU 真的实现了 16.8 万销售，也不代表它是稳定需求。在用 ABC-XYZ 指导补货前，必须处理这类“销售发生但随后被取消”的口径问题。",
            "",
            "这正是 ABC（按毛金额）与 XYZ（按周需求）不能机械拼接的原因。下一步先讨论取消口径，而不是急着给 3,907 个 SKU 套一个 CV 阈值。",
            "",
        ]
    lines += [
        "## 4. 波动诊断：只描述，不切类",
        "",
        f"- CV 可算：**{cv['defined_skus']:,}** 个 SKU；CV 未定义：**{cv['undefined_zero_mean_skus']}** 个 SKU（窗口内均值=0）。",
        f"- CV 最小 **{cv['min']:.3f}**、中位数 **{cv['median']:.3f}**、均值 **{cv['mean']:.3f}**、最大 **{cv['max']:.3f}**。",
        "- 注：CV 是相对波动（标准差/均值），均值很小的极稀疏 SKU 会出现很大的 CV；CV 高不等于金额重要，仍要结合 ABC。",
        "",
        "### 4.1 CV 分布（仅均值为正的 3,889 个 SKU）",
        "",
        "| CV 区间 | SKU 数 |",
        "|---|---:|",
    ]
    for item in cv["histogram"]:
        lines.append(f"| {item['bin']} | {item['skus']:,} |")
    lines += [
        "",
        "分位点（供下一步定阈值参考）：",
        "",
        "| 分位 | CV |",
        "|---:|---:|",
    ]
    for q in ["0.1", "0.25", "0.5", "0.75", "0.8", "0.85", "0.9", "0.95"]:
        lines.append(f"| P{float(q)*100:.0f} | {cv['quantiles'][q]:.3f} |")
    lines += [
        "",
        f"**不要机械套 X≤0.5、Y≤1.0**：在这组 52 周数据里，CV≤0.5 只有 8 个 SKU（0.21%），CV≤1.0 约 401 个，"
        "大多数 SKU 会被打成 Z；这说明零售散装需求高度间歇/尖峰，阈值必须结合分位数、业务容忍度和稀疏性判断，而不是照搬教科书。",
        "",
        "### 4.2 按 ABC 看 CV：相关但不等同",
        "",
        "| ABC | SKU | 窗口内总需求（件） | CV 均值 | CV 中位数 | CV P75 | 平均零周数 | 平均有需求周数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in cv["by_abc"]:
        lines.append(
            f"| {item['ABCClass']} | {item['skus']:,} | {item['total_demand_units']:,} | {item['mean_cv']:.2f} | "
            f"{item['median_cv']:.2f} | {item['p75_cv']:.2f} | {item['avg_zero_weeks']:.1f} | {item['avg_nonzero_weeks']:.1f} |"
        )
    lines += [
        "",
        "A 类整体比 C 类更稳定（CV 中位数约 1.13 vs 2.54），但 A 中仍有很多波动大的 SKU，C 中也有相对稳定的 SKU。"
        "ABC 与 XYZ 是正交的二维分层，不能只按 ABC 代替 XYZ。",
        "",
        "## 5. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/weekly_demand_panel.csv` | 长表：StockCode、PrimaryDescription、ABCClass、ABCRank、WeekIndex、WeekStart、WeekEnd、DemandQuantity |",
        "| `data/cleaned/weekly_demand_wide.csv` | 宽表：每行一个 SKU，W01…W52 周需求数量；适合透视/教学查看 |",
        "| `data/cleaned/demand_volatility_profile.csv` | SKU 级总量/均值/总体标准差/CV/CV状态/零周数/最大周等诊断 |",
        "| `data/cleaned/weekly_demand_summary.json` | 机器可读规则、覆盖、CV分位/直方图、取消证据、质量校验 |",
        "| `data/cleaned/weekly_demand_manifest.json` | 输入/输出 SHA-256 清单 |",
        "",
        "## 6. 下一步必须先定的口径",
        "",
        "本步骤未做 XYZ 分类。下一步先把 **取消/退货对需求的影响** 定清楚：至少 `23843` 的毛销售是已全额取消的尖峰，不能直接进入 A 类重点 SKU 的补货判断。"
        "建议先量化“销售行—取消行匹配”，做一个**取消调整后的需求敏感性口径**，再决定 XYZ 主口径和阈值。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
