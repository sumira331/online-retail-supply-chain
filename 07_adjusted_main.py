#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""07｜按用户确认的 within_24h 口径重建取消调整后的主表、ABC、周需求与CV画像。

已确认的需求主口径：
  - 在 sales_product 毛销售明细中，删除“严格一对一匹配、取消发生在24小时内”的643条原销售行；
  - 不覆盖毛口径文件：所有新主表使用 _adj24 后缀；
  - 其余 matched >24h 的原销售保留；退货/取消仍在 returns_fact 单列。
  - 只用于需求/ABC/XYZ，不改变原始与02–06审计结果。

输出：
  data/cleaned/sales_product_adj24.csv
  data/cleaned/sales_excluded_cancelled24h.csv
  data/cleaned/abc_sku_adj24.csv
  data/cleaned/abc_class_migration_adj24.csv
  data/cleaned/weekly_demand_panel_adj24.csv
  data/cleaned/weekly_demand_wide_adj24.csv
  data/cleaned/demand_volatility_profile_adj24.csv
  data/cleaned/adjusted_base_summary.json
  data/cleaned/adjusted_base_manifest.json
  report/07_取消调整后主口径.md

运行：
  python 07_adjusted_main.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "cleaned"
SALES_PATH = CLEAN_DIR / "sales_product.csv"
MATCHES_PATH = CLEAN_DIR / "cancellation_matches.csv"
ABC_BASE_PATH = CLEAN_DIR / "abc_sku.csv"
PROFILE_BASE_PATH = CLEAN_DIR / "demand_volatility_profile.csv"

ADJ_SALES_PATH = CLEAN_DIR / "sales_product_adj24.csv"
EXCLUDED_PATH = CLEAN_DIR / "sales_excluded_cancelled24h.csv"
ADJ_ABC_PATH = CLEAN_DIR / "abc_sku_adj24.csv"
MIGRATION_PATH = CLEAN_DIR / "abc_class_migration_adj24.csv"
ADJ_PANEL_PATH = CLEAN_DIR / "weekly_demand_panel_adj24.csv"
ADJ_WIDE_PATH = CLEAN_DIR / "weekly_demand_wide_adj24.csv"
ADJ_PROFILE_PATH = CLEAN_DIR / "demand_volatility_profile_adj24.csv"
SUMMARY_PATH = CLEAN_DIR / "adjusted_base_summary.json"
MANIFEST_PATH = CLEAN_DIR / "adjusted_base_manifest.json"
REPORT_PATH = ROOT / "report" / "07_取消调整后主口径.md"

EXPECTED_SALES_SHA256 = "5F03821292E12E146450CDC32C4BD3A0297AA0D90172257C17F2C9AB6EA9546C"
EXPECTED_MATCHES_SHA256 = "D01B29021AB27595BCF031EB35D32AF235AC7E5ED4134CE62815F2DF27444B5C"
EXPECTED_ABC_BASE_SHA256 = "6726B4D8DF8F075672835C6A0474640DC269EF133F16F92755CB4FC0410AD3BE"
EXPECTED_PROFILE_BASE_SHA256 = "0F0C67F5855A4B69274B2EC24F2291DFB0C6DAF856852F30C3706A9D9EA34C93"

WEEKS = pd.date_range("2010-12-06", "2011-11-28", freq="7D")
WEEK_COUNT = 52
CLASSES = ["A", "B", "C"]
XYZ_CANDIDATES = [
    ("classic_0.5_1.0", "教科书常用：X≤0.5，Y≤1.0", 0.50, 1.00),
    ("adapted_1.0_2.0", "结合偏高CV：X≤1.0，Y≤2.0", 1.00, 2.00),
]

EXPECTED = {
    "gross_sales_rows": 527758,
    "gross_sales_amount_3dp": 10271433.06,
    "gross_sales_quantity": 5577100,
    "removed_sales_rows": 643,
    "removed_sales_quantity": 179926,
    "removed_sales_amount_3dp": 292412.74,
    "adj_sales_rows": 527115,
    "adj_sales_quantity": 5397174,
    "adj_sales_amount_3dp": 9979020.32,
    "adj_skus": 3907,
    "abc_A": 559,
    "abc_B": 792,
    "abc_C": 2556,
    "abc_changed": 41,
    "panel_rows": 203164,
    "window_demand_units": 5142529,
    "zero_mean_skus": 18,
    "cv_defined_skus": 3889,
}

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


def atomic_write_csv(frame: pd.DataFrame, path: Path, float_format: str = "%.3f") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(
        tmp,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        date_format="%Y-%m-%d %H:%M:%S",
        float_format=float_format,
    )
    os.replace(tmp, path)


def add_check(checks: list[dict], check_id: str, passed: bool, detail) -> None:
    checks.append({"id": check_id, "passed": bool(passed), "detail": detail})


def assign_abc(prior_fraction: pd.Series) -> pd.Series:
    return prior_fraction.map(
        lambda x: "A" if x < 0.70 else ("B" if x < 0.90 else "C")
    ).astype("string")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [SALES_PATH, MATCHES_PATH, ABC_BASE_PATH, PROFILE_BASE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "sales_product": sha256_file(SALES_PATH),
        "cancellation_matches": sha256_file(MATCHES_PATH),
        "abc_sku_baseline": sha256_file(ABC_BASE_PATH),
        "demand_profile_baseline": sha256_file(PROFILE_BASE_PATH),
    }
    expected_hashes = {
        "sales_product": EXPECTED_SALES_SHA256,
        "cancellation_matches": EXPECTED_MATCHES_SHA256,
        "abc_sku_baseline": EXPECTED_ABC_BASE_SHA256,
        "demand_profile_baseline": EXPECTED_PROFILE_BASE_SHA256,
    }
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不匹配：{hashes_before}")

    sales = pd.read_csv(
        SALES_PATH,
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "Description": "string",
            "Country": "string",
            "CustomerID": "Int64",
        },
        parse_dates=["InvoiceDate"],
    )
    matches = pd.read_csv(
        MATCHES_PATH,
        usecols=["MatchID", "StockCode", "CustomerID", "MatchedQuantity", "MatchedAmount3dp", "SaleSourceRowID", "CancelSourceRowID", "CancelInvoiceNo", "CancelDateTime", "GapSeconds", "GapHours", "Within24h"],
        dtype={"StockCode": "string", "CancelInvoiceNo": "string"},
        parse_dates=["CancelDateTime"],
    )
    abc_base = pd.read_csv(
        ABC_BASE_PATH,
        usecols=["ABCRank", "StockCode", "PrimaryDescription", "ABCClass", "SalesAmount"],
        dtype={"StockCode": "string", "PrimaryDescription": "string"},
    )
    profile_base = pd.read_csv(
        PROFILE_BASE_PATH,
        usecols=["StockCode", "CV", "CVStatus", "TotalDemand"],
        dtype={"StockCode": "string"},
    )
    checks: list[dict] = []

    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "input_shapes",
        len(sales) == EXPECTED["gross_sales_rows"]
        and len(matches) == 2743
        and len(abc_base) == EXPECTED["adj_skus"]
        and len(profile_base) == EXPECTED["adj_skus"],
        {"sales": len(sales), "matches": len(matches), "abc_base": len(abc_base), "profile_base": len(profile_base)},
    )

    # ---------- 1. 按已确认主口径删除643条 ≤24h 匹配的原销售行 ----------
    cutoff = matches.loc[matches["Within24h"].eq(True)].copy()
    removed_ids = set(cutoff["SaleSourceRowID"].astype(int))
    add_check(
        checks,
        "cutoff_set",
        len(cutoff) == EXPECTED["removed_sales_rows"]
        and len(removed_ids) == EXPECTED["removed_sales_rows"]
        and int(cutoff["MatchedQuantity"].sum()) == EXPECTED["removed_sales_quantity"]
        and abs(amount3(cutoff["MatchedAmount3dp"].sum()) - EXPECTED["removed_sales_amount_3dp"]) <= 0.0015
        and bool((cutoff["GapSeconds"] <= 86400).all())
        and bool(cutoff["CancelDateTime"].notna().all()),
        {"rows": len(cutoff), "quantity": int(cutoff["MatchedQuantity"].sum()), "amount_3dp": amount3(cutoff["MatchedAmount3dp"].sum())},
    )
    removed_mask = sales["SourceRowID"].isin(removed_ids)
    adjusted = sales.loc[~removed_mask].copy().reset_index(drop=True)
    removed_sales = sales.loc[removed_mask].copy()
    add_check(
        checks,
        "row_quantity_amount_reconcile",
        len(adjusted) == EXPECTED["adj_sales_rows"]
        and len(removed_sales) == EXPECTED["removed_sales_rows"]
        and len(adjusted) + len(removed_sales) == EXPECTED["gross_sales_rows"]
        and int(adjusted["Quantity"].sum()) == EXPECTED["adj_sales_quantity"]
        and int(removed_sales["Quantity"].sum()) == EXPECTED["removed_sales_quantity"]
        and int(adjusted["Quantity"].sum()) + int(removed_sales["Quantity"].sum()) == EXPECTED["gross_sales_quantity"]
        and abs(amount3(adjusted["LineAmount"].sum()) - EXPECTED["adj_sales_amount_3dp"]) <= 0.0015
        and abs(amount3(removed_sales["LineAmount"].sum()) - EXPECTED["removed_sales_amount_3dp"]) <= 0.0015
        and abs(amount3(adjusted["LineAmount"].sum() + removed_sales["LineAmount"].sum()) - EXPECTED["gross_sales_amount_3dp"]) <= 0.0015
        and adjusted["SourceRowID"].is_unique
        and removed_sales["SourceRowID"].is_unique
        and set(adjusted["SourceRowID"]).isdisjoint(set(removed_sales["SourceRowID"])),
        {"adjusted_rows": len(adjusted), "adjusted_quantity": int(adjusted["Quantity"].sum()), "adjusted_amount_3dp": amount3(adjusted["LineAmount"].sum()), "removed_rows": len(removed_sales)},
    )

    excluded_audit = removed_sales.merge(
        cutoff[["MatchID", "SaleSourceRowID", "CancelSourceRowID", "CancelInvoiceNo", "CancelDateTime", "GapSeconds", "GapHours"]],
        left_on="SourceRowID",
        right_on="SaleSourceRowID",
        how="left",
        validate="one_to_one",
    )
    excluded_audit["CancellationMatchID"] = excluded_audit["MatchID"]
    excluded_audit = excluded_audit.drop(columns=["MatchID", "SaleSourceRowID"]).sort_values("CancellationMatchID").reset_index(drop=True)
    add_check(
        checks,
        "excluded_audit_join",
        len(excluded_audit) == EXPECTED["removed_sales_rows"]
        and excluded_audit["CancellationMatchID"].notna().all()
        and excluded_audit["CancelInvoiceNo"].notna().all()
        and excluded_audit["CancellationMatchID"].is_unique,
        {"rows": len(excluded_audit), "min_match_id": int(excluded_audit["CancellationMatchID"].min()), "max_match_id": int(excluded_audit["CancellationMatchID"].max())},
    )

    # ---------- 2. 调整后 ABC：同 04 的70/90边界、同额StockCode升序 ----------
    all_codes = sorted(abc_base["StockCode"].astype(str).tolist())
    grouped = (
        adjusted.groupby("StockCode", as_index=False)
        .agg(
            SalesRows=("StockCode", "size"),
            SalesQuantity=("Quantity", "sum"),
            SalesInvoices=("InvoiceNo", "nunique"),
            LaterDuplicateRows=("IsExactDuplicate", "sum"),
            SalesAmount=("LineAmount", "sum"),
        )
    )
    adjusted_abc = pd.DataFrame({"StockCode": all_codes}).merge(grouped, on="StockCode", how="left")
    for col in ["SalesRows", "SalesQuantity", "SalesInvoices", "LaterDuplicateRows"]:
        adjusted_abc[col] = adjusted_abc[col].fillna(0).astype("int64")
    adjusted_abc["SalesAmount"] = adjusted_abc["SalesAmount"].fillna(0.0).round(3)
    adjusted_abc = adjusted_abc.sort_values(["SalesAmount", "StockCode"], ascending=[False, True]).reset_index(drop=True)
    total_adj = float(adjusted_abc["SalesAmount"].sum())
    adjusted_abc["ABCRank"] = np.arange(1, len(adjusted_abc) + 1)
    adjusted_abc["AmountSharePct"] = (adjusted_abc["SalesAmount"] / total_adj * 100.0).round(6)
    cum = adjusted_abc["SalesAmount"].cumsum()
    prior = cum - adjusted_abc["SalesAmount"]
    adjusted_abc["CumulativePctBefore"] = (prior / total_adj * 100.0).round(6)
    adjusted_abc["CumulativePctAfter"] = (cum / total_adj * 100.0).round(6)
    adjusted_abc["ABCClass"] = assign_abc(prior / total_adj)
    adjusted_abc["PrimaryDescription"] = adjusted_abc["StockCode"].map(abc_base.set_index("StockCode")["PrimaryDescription"])
    # 描述变体数：只作辅助展示，用毛表描述映射。
    variants = adjusted.groupby("StockCode")["Description"].nunique().astype("int64")
    adjusted_abc["DescriptionVariants"] = adjusted_abc["StockCode"].map(variants).fillna(0).astype("int64")
    adjusted_abc = adjusted_abc[
        [
            "ABCRank", "StockCode", "PrimaryDescription", "DescriptionVariants",
            "SalesRows", "SalesQuantity", "SalesInvoices", "LaterDuplicateRows",
            "SalesAmount", "AmountSharePct", "CumulativePctBefore", "CumulativePctAfter", "ABCClass",
        ]
    ]
    add_check(
        checks,
        "adjusted_abc_counts",
        len(adjusted_abc) == EXPECTED["adj_skus"]
        and adjusted_abc["ABCRank"].tolist() == list(range(1, EXPECTED["adj_skus"] + 1))
        and adjusted_abc["ABCClass"].value_counts().to_dict() == {"A": EXPECTED["abc_A"], "B": EXPECTED["abc_B"], "C": EXPECTED["abc_C"]}
        and abs(amount3(adjusted_abc["SalesAmount"].sum()) - EXPECTED["adj_sales_amount_3dp"]) <= 0.0015
        and int(adjusted_abc["SalesRows"].sum()) == EXPECTED["adj_sales_rows"]
        and int(adjusted_abc["SalesQuantity"].sum()) == EXPECTED["adj_sales_quantity"]
        and adjusted_abc["PrimaryDescription"].notna().all(),
        {"classes": adjusted_abc["ABCClass"].value_counts().to_dict(), "total_3dp": amount3(adjusted_abc["SalesAmount"].sum()), "zero_revenue_skus": int(adjusted_abc["SalesAmount"].eq(0).sum())},
    )

    base_cmp = abc_base[["ABCRank", "StockCode", "PrimaryDescription", "ABCClass", "SalesAmount"]].rename(
        columns={"ABCRank": "BaselineABCRank", "ABCClass": "BaselineABCClass", "SalesAmount": "BaselineSalesAmount"}
    ).merge(
        adjusted_abc[["ABCRank", "StockCode", "ABCClass", "SalesAmount"]].rename(
            columns={"ABCRank": "AdjustedABCRank", "ABCClass": "AdjustedABCClass", "SalesAmount": "AdjustedSalesAmount"}
        ),
        on="StockCode",
        how="inner",
        validate="one_to_one",
    )
    base_cmp["SalesAmountDelta"] = (base_cmp["AdjustedSalesAmount"] - base_cmp["BaselineSalesAmount"]).round(3)
    migration = base_cmp.loc[base_cmp["BaselineABCClass"].ne(base_cmp["AdjustedABCClass"])].copy()
    migration = migration[
        ["StockCode", "PrimaryDescription", "BaselineABCRank", "BaselineABCClass", "BaselineSalesAmount", "AdjustedABCRank", "AdjustedABCClass", "AdjustedSalesAmount", "SalesAmountDelta"]
    ].sort_values("BaselineABCRank").reset_index(drop=True)
    add_check(
        checks,
        "adjusted_abc_class_migration",
        len(migration) == EXPECTED["abc_changed"]
        and len(base_cmp) == EXPECTED["adj_skus"]
        and abs(amount3(base_cmp["BaselineSalesAmount"].sum()) - EXPECTED["gross_sales_amount_3dp"]) <= 0.0015
        and abs(amount3(base_cmp["AdjustedSalesAmount"].sum()) - EXPECTED["adj_sales_amount_3dp"]) <= 0.0015,
        {"changed": len(migration), "migration_counts": {f"{a}->{b}": int(v) for (a, b), v in migration.groupby(["BaselineABCClass", "AdjustedABCClass"]).size().items()}},
    )

    # ---------- 3. 调整后周需求面板 ----------
    adjusted["WeekStart"] = adjusted["InvoiceDate"].dt.normalize() - pd.to_timedelta(adjusted["InvoiceDate"].dt.weekday, unit="D")
    window_sales = adjusted.loc[adjusted["WeekStart"].isin(WEEKS)].copy()
    agg = window_sales.groupby(["StockCode", "WeekStart"], as_index=False)["Quantity"].sum()
    pivot = (
        agg.pivot(index="StockCode", columns="WeekStart", values="Quantity")
        .reindex(index=all_codes, columns=WEEKS)
        .fillna(0)
        .astype("int64")
    )
    pivot.index.name = "StockCode"
    total_series = pivot.sum(axis=1).astype("int64")
    mean_series = pivot.mean(axis=1)
    std_series = pivot.std(axis=1, ddof=0)
    cv_series = std_series / mean_series.replace(0, float("nan"))
    zero_series = (pivot == 0).sum(axis=1).astype("int64")
    nz_series = (pivot > 0).sum(axis=1).astype("int64")
    max_series = pivot.max(axis=1).astype("int64")
    max_start = pivot.idxmax(axis=1)
    adjusted_cv = adjusted_abc[["StockCode", "PrimaryDescription", "ABCClass", "ABCRank"]].copy()
    adjusted_cv["TotalDemand"] = adjusted_cv["StockCode"].map(total_series).astype("int64")
    adjusted_cv["MeanWeeklyDemand"] = adjusted_cv["StockCode"].map(mean_series).astype(float).round(6)
    adjusted_cv["StdWeeklyDemand"] = adjusted_cv["StockCode"].map(std_series).astype(float).round(6)
    adjusted_cv["CV"] = adjusted_cv["StockCode"].map(cv_series).astype(float).round(6)
    adjusted_cv["CVStatus"] = np.where(adjusted_cv["TotalDemand"].gt(0), "defined", "undefined_zero_mean")
    adjusted_cv["ZeroWeeks"] = adjusted_cv["StockCode"].map(zero_series).astype("int64")
    adjusted_cv["NonZeroWeeks"] = adjusted_cv["StockCode"].map(nz_series).astype("int64")
    adjusted_cv["ZeroWeekPct"] = (adjusted_cv["ZeroWeeks"] / WEEK_COUNT * 100.0).round(6)
    adjusted_cv["MinWeeklyDemand"] = adjusted_cv["StockCode"].map(pivot.min(axis=1)).astype("int64")
    adjusted_cv["MaxWeeklyDemand"] = adjusted_cv["StockCode"].map(max_series).astype("int64")
    adjusted_cv["MaxWeekStart"] = [
        max_start.loc[code].date().isoformat() if total_series.loc[code] > 0 else pd.NA
        for code in adjusted_cv["StockCode"]
    ]
    adjusted_cv["MaxWeekSharePct"] = [
        round(float(max_series.loc[code]) / float(total_series.loc[code]) * 100.0, 6) if total_series.loc[code] > 0 else np.nan
        for code in adjusted_cv["StockCode"]
    ]
    adjusted_cv = adjusted_cv[PROFILE_COLUMNS].sort_values("ABCRank").reset_index(drop=True)

    add_check(
        checks,
        "adjusted_weekly_reconcile",
        len(adjusted_cv) == EXPECTED["adj_skus"]
        and int(adjusted_cv["TotalDemand"].sum()) == EXPECTED["window_demand_units"]
        and int(window_sales["Quantity"].sum()) == EXPECTED["window_demand_units"]
        and int(adjusted_cv["CV"].isna().sum()) == EXPECTED["zero_mean_skus"]
        and int(adjusted_cv["CV"].notna().sum()) == EXPECTED["cv_defined_skus"]
        and bool(adjusted_cv["ZeroWeeks"].add(adjusted_cv["NonZeroWeeks"]).eq(WEEK_COUNT).all()),
        {"window_rows": len(window_sales), "window_units": int(window_sales["Quantity"].sum()), "zero_mean": int(adjusted_cv["CV"].isna().sum()), "cv_defined": int(adjusted_cv["CV"].notna().sum())},
    )

    ordered = adjusted_abc[["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"]].copy()
    for i, ws in enumerate(WEEKS, start=1):
        ordered[f"W{i:02d}"] = ordered["StockCode"].map(pivot[ws]).astype("int64")
    wide = ordered.copy()
    ordered_long = adjusted_abc[["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"]].copy()
    for i, ws in enumerate(WEEKS, start=1):
        ordered_long[f"W{i:02d}"] = ordered_long["StockCode"].map(pivot[ws]).astype("int64")
    long = ordered_long.melt(
        id_vars=["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"],
        value_vars=[f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)],
        var_name="WeekCode",
        value_name="DemandQuantity",
    )
    long["WeekIndex"] = long["WeekCode"].str[1:].astype("int64")
    long["WeekStart"] = long["WeekIndex"].map({i + 1: ws.date().isoformat() for i, ws in enumerate(WEEKS)})
    long["WeekEnd"] = long["WeekIndex"].map({i + 1: (ws + pd.Timedelta(days=6)).date().isoformat() for i, ws in enumerate(WEEKS)})
    long = long[["StockCode", "PrimaryDescription", "ABCClass", "ABCRank", "WeekIndex", "WeekStart", "WeekEnd", "DemandQuantity"]]
    long = long.sort_values(["ABCRank", "WeekIndex"]).reset_index(drop=True)
    add_check(
        checks,
        "adjusted_panel_grid",
        len(long) == EXPECTED["panel_rows"]
        and len(wide) == EXPECTED["adj_skus"]
        and len(wide.columns) == 4 + WEEK_COUNT
        and long["WeekIndex"].min() == 1
        and long["WeekIndex"].max() == WEEK_COUNT
        and long["StockCode"].nunique() == EXPECTED["adj_skus"]
        and int(long["DemandQuantity"].sum()) == EXPECTED["window_demand_units"]
        and int(wide[[f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)]].to_numpy().sum()) == EXPECTED["window_demand_units"]
        and int(long.groupby("StockCode")["WeekIndex"].nunique().min()) == WEEK_COUNT,
        {"long_rows": len(long), "wide_shape": list(wide.shape), "total_demand": int(long["DemandQuantity"].sum()), "zero_cells": int(long["DemandQuantity"].eq(0).sum())},
    )

    # 对照06的within24h情景CV，确保新主口径完全一致。
    scenario_path = CLEAN_DIR / "cancellation_scenario_sku_impact.csv"
    if scenario_path.exists():
        s24 = pd.read_csv(scenario_path, usecols=["Scenario", "StockCode", "ScenarioCV", "ScenarioWindowDemand"], dtype={"StockCode": "string"})
        s24 = s24.loc[s24["Scenario"].eq("within_24h"), ["StockCode", "ScenarioCV", "ScenarioWindowDemand"]]
        cvcmp = adjusted_cv[["StockCode", "CV", "TotalDemand"]].merge(s24, on="StockCode", how="left")
        add_check(
            checks,
            "cv_matches_step6_scenario",
            len(cvcmp) == EXPECTED["adj_skus"]
            and cvcmp["ScenarioCV"].fillna(-1).sub(cvcmp["CV"].fillna(-1)).abs().max() <= 1e-5
            and cvcmp["ScenarioWindowDemand"].eq(cvcmp["TotalDemand"]).all(),
            {"max_cv_diff": float(cvcmp["ScenarioCV"].fillna(-1).sub(cvcmp["CV"].fillna(-1)).abs().max())},
        )

    # ---------- 4. XYZ 阈值候选：只列分布，不最终分类 ----------
    cv = adjusted_cv.loc[adjusted_cv["CV"].notna(), "CV"].astype(float)
    q25, q75 = float(cv.quantile(0.25)), float(cv.quantile(0.75))
    thresholds = []
    for code, label, x, y in XYZ_CANDIDATES:
        thresholds.append(
            {
                "rule_id": code,
                "label": label,
                "X_upper": x,
                "Y_upper": y,
                "X_skus": int(cv.le(x).sum()),
                "Y_skus": int(((cv > x) & (cv <= y)).sum()),
                "Z_skus": int(cv.gt(y).sum()),
                "X_pct_defined": round(float(cv.le(x).mean() * 100.0), 2),
                "Y_pct_defined": round(float(((cv > x) & (cv <= y)).mean() * 100.0), 2),
                "Z_pct_defined": round(float(cv.gt(y).mean() * 100.0), 2),
            }
        )
    thresholds.append(
        {
            "rule_id": "empirical_p25_p75",
            "label": "数据分位：X≤P25，Y≤P75，Z>P75",
            "X_upper": round(q25, 6),
            "Y_upper": round(q75, 6),
            "X_skus": int(cv.le(q25).sum()),
            "Y_skus": int(((cv > q25) & (cv <= q75)).sum()),
            "Z_skus": int(cv.gt(q75).sum()),
            "X_pct_defined": round(float(cv.le(q25).mean() * 100.0), 2),
            "Y_pct_defined": round(float(((cv > q25) & (cv <= q75)).mean() * 100.0), 2),
            "Z_pct_defined": round(float(cv.gt(q75).mean() * 100.0), 2),
        }
    )
    quantiles = {str(q): round(float(cv.quantile(q)), 4) for q in [0.1, 0.25, 0.3333, 0.5, 0.6667, 0.75, 0.8, 0.9, 0.95]}
    hist_bins = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
    hist_labels = ["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1.0", "1.0–1.5", "1.5–2.0", "2.0–3.0", "3.0–5.0", ">5.0"]
    hist = pd.cut(cv, bins=hist_bins, labels=hist_labels).value_counts(sort=False)
    hist_json = [{"bin": str(k), "skus": int(v)} for k, v in hist.items()]

    abc_class_summary = []
    for cls in CLASSES:
        part = adjusted_abc.loc[adjusted_abc["ABCClass"].eq(cls)]
        abc_class_summary.append(
            {
                "ABCClass": cls,
                "skus": int(len(part)),
                "sales_amount_3dp": amount3(part["SalesAmount"].sum()),
                "amount_share_pct": round(float(part["SalesAmount"].sum()) / total_adj * 100.0, 4),
                "sales_quantity": int(part["SalesQuantity"].sum()),
            }
        )
    cv_by_abc = []
    for cls in CLASSES:
        part = adjusted_cv.loc[adjusted_cv["ABCClass"].eq(cls)]
        cv_by_abc.append(
            {
                "ABCClass": cls,
                "skus": int(len(part)),
                "mean_cv": round(float(part["CV"].mean()), 4),
                "median_cv": round(float(part["CV"].median()), 4),
                "p75_cv": round(float(part["CV"].quantile(0.75)), 4),
                "zero_mean_skus": int(part["CV"].isna().sum()),
            }
        )

    # ---------- 5. 写盘与回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(adjusted, ADJ_SALES_PATH)
    atomic_write_csv(excluded_audit, EXCLUDED_PATH)
    atomic_write_csv(adjusted_abc, ADJ_ABC_PATH, float_format="%.6f")
    atomic_write_csv(migration, MIGRATION_PATH, float_format="%.3f")
    atomic_write_csv(long, ADJ_PANEL_PATH)
    atomic_write_csv(wide, ADJ_WIDE_PATH)
    atomic_write_csv(adjusted_cv, ADJ_PROFILE_PATH, float_format="%.6f")

    read_adj = pd.read_csv(ADJ_SALES_PATH, usecols=["SourceRowID", "StockCode", "Quantity", "LineAmount", "IsExactDuplicate"], dtype={"StockCode": "string"})
    read_abc = pd.read_csv(ADJ_ABC_PATH, dtype={"StockCode": "string"})
    read_mig = pd.read_csv(MIGRATION_PATH, dtype={"StockCode": "string"})
    read_long = pd.read_csv(ADJ_PANEL_PATH, dtype={"StockCode": "string"})
    read_wide = pd.read_csv(ADJ_WIDE_PATH, dtype={"StockCode": "string"})
    read_prof = pd.read_csv(ADJ_PROFILE_PATH, dtype={"StockCode": "string"})
    exp_wide_cols = ["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"] + [f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)]
    add_check(
        checks,
        "csv_readback",
        len(read_adj) == EXPECTED["adj_sales_rows"]
        and int(read_adj["Quantity"].sum()) == EXPECTED["adj_sales_quantity"]
        and abs(amount3(read_adj["LineAmount"].sum()) - EXPECTED["adj_sales_amount_3dp"]) <= 0.0015
        and len(read_abc) == EXPECTED["adj_skus"]
        and read_abc["ABCClass"].value_counts().to_dict() == {"A": EXPECTED["abc_A"], "B": EXPECTED["abc_B"], "C": EXPECTED["abc_C"]}
        and len(read_mig) == EXPECTED["abc_changed"]
        and len(read_long) == EXPECTED["panel_rows"]
        and int(read_long["DemandQuantity"].sum()) == EXPECTED["window_demand_units"]
        and list(read_wide.columns) == exp_wide_cols
        and len(read_wide) == EXPECTED["adj_skus"]
        and int(read_wide[[f"W{i:02d}" for i in range(1, WEEK_COUNT + 1)]].to_numpy().sum()) == EXPECTED["window_demand_units"]
        and len(read_prof) == EXPECTED["adj_skus"]
        and int(read_prof["CV"].notna().sum()) == EXPECTED["cv_defined_skus"]
        and int(read_prof["CV"].isna().sum()) == EXPECTED["zero_mean_skus"],
        {"adjusted_sales": len(read_adj), "abc": len(read_abc), "migration": len(read_mig), "panel": len(read_long), "profile": len(read_prof)},
    )
    hashes_after = {
        "sales_product": sha256_file(SALES_PATH),
        "cancellation_matches": sha256_file(MATCHES_PATH),
        "abc_sku_baseline": sha256_file(ABC_BASE_PATH),
        "demand_profile_baseline": sha256_file(PROFILE_BASE_PATH),
    }
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 6. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "07_adjusted_main.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "confirmed_main_rule": "within_24h：严格一对一匹配且取消在原销售后24小时内的原销售行，从需求/ABC主口径删除；毛口径保留对照。",
        "inputs": {
            "sales_product": {"path": SALES_PATH.relative_to(ROOT).as_posix(), "rows": len(sales), "sha256": hashes_after["sales_product"]},
            "cancellation_matches": {"path": MATCHES_PATH.relative_to(ROOT).as_posix(), "rows": len(matches), "sha256": hashes_after["cancellation_matches"]},
            "abc_sku_baseline": {"path": ABC_BASE_PATH.relative_to(ROOT).as_posix(), "rows": len(abc_base), "sha256": hashes_after["abc_sku_baseline"]},
            "demand_profile_baseline": {"path": PROFILE_BASE_PATH.relative_to(ROOT).as_posix(), "rows": len(profile_base), "sha256": hashes_after["demand_profile_baseline"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    rules = {
        "sales_adjustment": "sales_product_adj24 = sales_product 删除643条 Is Within24h=True 的匹配 SaleSourceRowID；不改任何保留行数量/单价/金额。",
        "abc": "同04：销售金额降序、StockCode升序；prior<70%→A，70%≤prior<90%→B，prior≥90%→C；包含全部3907实体SKU，零金额保留在底部C。",
        "weekly": "同05：2010-12-06至2011-12-04共52完整自然周；Quantity按周求和；全部3907 SKU缺周补0；退货不再另加负数。",
        "cv": "总体标准差(ddof=0)/均值；均值0时CV=NULL/CVStatus=undefined_zero_mean，不当0或X。",
        "xyz": "本步骤只给出候选阈值分布，尚未最终赋XYZClass；需用户确认后另做08。",
    }
    summary = {
        "metadata": metadata,
        "rules": rules,
        "reconciliation": {
            "gross_rows": len(sales),
            "gross_quantity": int(sales["Quantity"].sum()),
            "gross_sales_amount_3dp": amount3(sales["LineAmount"].sum()),
            "removed_rows": len(removed_sales),
            "removed_quantity": int(removed_sales["Quantity"].sum()),
            "removed_sales_amount_3dp": amount3(removed_sales["LineAmount"].sum()),
            "adjusted_rows": len(adjusted),
            "adjusted_quantity": int(adjusted["Quantity"].sum()),
            "adjusted_sales_amount_3dp": amount3(adjusted["LineAmount"].sum()),
            "adjusted_gross_minus_removed_rows": len(sales) - len(removed_sales),
            "reconciles": len(adjusted) + len(removed_sales) == len(sales)
            and int(adjusted["Quantity"].sum()) + int(removed_sales["Quantity"].sum()) == int(sales["Quantity"].sum())
            and abs(amount3(adjusted["LineAmount"].sum() + removed_sales["LineAmount"].sum()) - amount3(sales["LineAmount"].sum())) <= 0.0015,
        },
        "adjusted_abc": {
            "total_skus": len(adjusted_abc),
            "total_sales_amount_3dp": amount3(total_adj),
            "classes": abc_class_summary,
            "class_changed_skus": len(migration),
            "zero_revenue_skus": int(adjusted_abc["SalesAmount"].eq(0).sum()),
            "top10": [
                {"rank": int(r.ABCRank), "stock_code": str(r.StockCode), "description": str(r.PrimaryDescription), "sales_amount_2dp": round(float(r.SalesAmount), 2), "amount_share_pct": round(float(r.AmountSharePct), 4), "cumulative_pct": round(float(r.CumulativePctAfter), 4), "abc_class": str(r.ABCClass)}
                for r in adjusted_abc.head(10).itertuples(index=False)
            ],
            "big_movers": [
                {"stock_code": str(r.StockCode), "description": str(r.PrimaryDescription), "baseline_rank": int(r.BaselineABCRank), "baseline_class": str(r.BaselineABCClass), "baseline_amount_3dp": amount3(r.BaselineSalesAmount), "adjusted_rank": int(r.AdjustedABCRank), "adjusted_class": str(r.AdjustedABCClass), "adjusted_amount_3dp": amount3(r.AdjustedSalesAmount), "delta_3dp": amount3(r.SalesAmountDelta)}
                for r in migration.sort_values("BaselineABCRank").head(10).itertuples(index=False)
            ],
        },
        "adjusted_weekly": {
            "window_start": "2010-12-06",
            "window_end": "2011-12-04",
            "weeks": WEEK_COUNT,
            "rows": len(long),
            "skus": len(wide),
            "total_demand_units": int(long["DemandQuantity"].sum()),
            "zero_cells": int(long["DemandQuantity"].eq(0).sum()),
            "positive_cells": int(long["DemandQuantity"].gt(0).sum()),
            "zero_cell_pct": round(float(long["DemandQuantity"].eq(0).mean() * 100.0), 4),
            "zero_mean_skus": int(adjusted_cv["CV"].isna().sum()),
            "cv_defined_skus": int(adjusted_cv["CV"].notna().sum()),
            "cv_min": round(float(cv.min()), 6),
            "cv_p25": round(q25, 6),
            "cv_median": round(float(cv.median()), 6),
            "cv_p75": round(q75, 6),
            "cv_mean": round(float(cv.mean()), 6),
            "cv_max": round(float(cv.max()), 6),
            "cv_quantiles": quantiles,
            "cv_histogram": hist_json,
            "cv_by_abc": cv_by_abc,
        },
        "xyz_threshold_candidates": thresholds,
        "xyz_status": "thresholds_not_selected_not_assigned",
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (ADJ_SALES_PATH, len(adjusted)),
        (EXCLUDED_PATH, len(excluded_audit)),
        (ADJ_ABC_PATH, len(adjusted_abc)),
        (MIGRATION_PATH, len(migration)),
        (ADJ_PANEL_PATH, len(long)),
        (ADJ_WIDE_PATH, len(wide)),
        (ADJ_PROFILE_PATH, len(adjusted_cv)),
        (SUMMARY_PATH, None),
        (REPORT_PATH, None),
    ]:
        manifest_outputs.append(
            {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows}
        )
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": SALES_PATH.relative_to(ROOT).as_posix(), "bytes": SALES_PATH.stat().st_size, "sha256": hashes_after["sales_product"], "rows": len(sales)},
            {"path": MATCHES_PATH.relative_to(ROOT).as_posix(), "bytes": MATCHES_PATH.stat().st_size, "sha256": hashes_after["cancellation_matches"], "rows": len(matches)},
            {"path": ABC_BASE_PATH.relative_to(ROOT).as_posix(), "bytes": ABC_BASE_PATH.stat().st_size, "sha256": hashes_after["abc_sku_baseline"], "rows": len(abc_base)},
            {"path": PROFILE_BASE_PATH.relative_to(ROOT).as_posix(), "bytes": PROFILE_BASE_PATH.stat().st_size, "sha256": hashes_after["demand_profile_baseline"], "rows": len(profile_base)},
        ],
        "outputs": manifest_outputs,
        "note": "adjusted_base_manifest.json 不列自身哈希；_adj24为已确认的需求/ABC主口径，原毛文件保留作对照。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"调整后主口径完成：sales_product {len(sales):,} - {len(removed_sales):,} = {len(adjusted):,} 行")
    print(f"金额：{amount3(sales['LineAmount'].sum()):,.2f} - {amount3(removed_sales['LineAmount'].sum()):,.2f} = {amount3(adjusted['LineAmount'].sum()):,.2f}；数量：{int(adjusted['Quantity'].sum()):,}")
    print(f"调整后ABC：A {EXPECTED['abc_A']} / B {EXPECTED['abc_B']} / C {EXPECTED['abc_C']}；改类 {len(migration)} 个SKU")
    print(f"调整后周面板：{len(long):,} 行，总需求 {int(long['DemandQuantity'].sum()):,} 件，零均值SKU {int(adjusted_cv['CV'].isna().sum())}；CV中位 {float(cv.median()):.4f}")
    print("XYZ阈值未最终选定；候选分布：")
    for item in thresholds:
        print(f"  {item['rule_id']}: X {item['X_skus']} / Y {item['Y_skus']} / Z {item['Z_skus']}（CV已定义SKU）")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"报告：{REPORT_PATH}")


def build_markdown(summary: dict) -> str:
    meta = summary["metadata"]
    r = summary["reconciliation"]
    abc = summary["adjusted_abc"]
    wk = summary["adjusted_weekly"]
    quality = summary["quality_summary"]
    lines = [
        "# 07｜按 within_24h 重建取消调整后的需求/ABC 主口径",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 已确认规则：**{meta['confirmed_main_rule']}**",
        f"- 输入未改写：**{meta['inputs_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 主口径口径切换：不是覆盖历史，而是另建可对照的主表",
        "",
        "上一轮已经证明 `23843` 等毛销售是24小时内整单取消。本步骤按用户确认，将 `within_24h` 作为后续需求、ABC-XYZ的主口径："
        "删除严格一对一匹配且 `GapSeconds<=86400` 的原销售行。原来毛口径的 `sales_product.csv`、`abc_sku.csv`、`weekly_demand_panel.csv` "
        "全部保留作审计/敏感性对照，不被覆盖。",
        "",
        "| 项目 | 行数 | 数量（件） | 金额 |",
        "|---|---:|---:|---:|",
        f"| 毛销售 `sales_product` | {r['gross_rows']:,} | {r['gross_quantity']:,} | {r['gross_sales_amount_3dp']:,.2f} |",
        f"| 剔除：≤24h严格匹配的原销售 | {r['removed_rows']:,} | {r['removed_quantity']:,} | {r['removed_sales_amount_3dp']:,.2f} |",
        f"| **调整后主表 `sales_product_adj24`** | **{r['adjusted_rows']:,}** | **{r['adjusted_quantity']:,}** | **{r['adjusted_sales_amount_3dp']:,.2f}** |",
        "",
        f"对账：{r['gross_rows']:,} − {r['removed_rows']:,} = {r['adjusted_rows']:,} 行；"
        f"{r['gross_quantity']:,} − {r['removed_quantity']:,} = {r['adjusted_quantity']:,} 件；"
        f"{r['gross_sales_amount_3dp']:,.2f} − {r['removed_sales_amount_3dp']:,.2f} = {r['adjusted_sales_amount_3dp']:,.2f}；"
        f"对账结果：**{r['reconciles']}**。",
        "",
        "**口径含义**：≤24h的严格匹配被视作误录/立即作废，不算可实现需求；>24h的严格匹配保留在原销售周，作为已经出库的历史毛需求，"
        "长期退货仍放在 `returns_fact` 单列，不把数周后的退货从原销售周抹掉。24小时是运营假设，不是数据自带字段，须在作品/面试中说明。",
        "",
        "## 2. 调整后 ABC 重算（3907 SKU）",
        "",
        "仍按 `LineAmount` 金额降序、同额 `StockCode` 升序；仍用 prior<70%→A，70%≤prior<90%→B，prior≥90%→C；"
        "销售被删至0的SKU仍属于实体商品SKU总体，保留在C类底部，不从分母偷删。",
        "",
        "| 类别 | SKU数 | 销售金额 | 金额占比 | 数量 |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in abc["classes"]:
        lines.append(f"| **{item['ABCClass']}** | {item['skus']:,} | {item['sales_amount_3dp']:,.2f} | {item['amount_share_pct']:.2f}% | {item['sales_quantity']:,} |")
    lines += [
        "",
        f"与毛口径相比，**{abc['class_changed_skus']} 个 SKU 改类**，零金额 SKU {abc['zero_revenue_skus']} 个（在C类底部）。"
        "A类从544变559并不是“更多商品变重要”，而是总金额分母从10,271,433降到9,979,020后，相对70%边界向右扩；类别是相对的。",
        "",
        "### 2.1 调整后新前10名（摘要）",
        "",
        "| 排名 | StockCode | 描述 | 销售金额 | 金额占比 | 累计占比 | ABC |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for item in abc["top10"]:
        lines.append(f"| {item['rank']} | `{item['stock_code']}` | {str(item['description']).replace('|', '/')[:60]} | {item['sales_amount_2dp']:,.2f} | {item['amount_share_pct']:.2f}% | {item['cumulative_pct']:.2f}% | {item['abc_class']} |")
    lines += [
        "",
        "调整后第1名是 `22423`（原毛口径也是第1）；`23843` 不再在前排，已落到C底部0元；`23166` 掉到559名，但因相对边界扩大仍归A。完整排名见 `abc_sku_adj24.csv`。",
        "",
        "## 3. 调整后 SKU×52周面板与 CV 分布",
        "",
        f"- 周窗口仍为 **2010-12-06 至 2011-12-04，52个完整自然周**；全部3907实体SKU×52=203,164格。",
        f"- 总需求 **{wk['total_demand_units']:,} 件**；零需求周 **{wk['zero_cells']:,}（{wk['zero_cell_pct']:.2f}%）**；正需求周 {wk['positive_cells']:,}。",
        f"- CV可算 **{wk['cv_defined_skus']:,}** 个；窗口内均值0、CV为NULL的 **{wk['zero_mean_skus']}** 个（不当作0或X）。",
        f"- CV：min {wk['cv_min']:.3f}、P25 {wk['cv_p25']:.3f}、median {wk['cv_median']:.3f}、P75 {wk['cv_p75']:.3f}、mean {wk['cv_mean']:.3f}、max {wk['cv_max']:.3f}。",
        "",
        "### 3.1 调整后 CV 直方图（CV可算的3889个SKU）",
        "",
        "| CV区间 | SKU数 |",
        "|---|---:|",
    ]
    for item in wk["cv_histogram"]:
        lines.append(f"| {item['bin']} | {item['skus']:,} |")
    lines += [
        "",
        "### 3.2 ABC×CV（只诊断）",
        "",
        "| ABC | SKU | CV均值 | CV中位 | CV P75 | 零均值SKU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in wk["cv_by_abc"]:
        lines.append(f"| {item['ABCClass']} | {item['skus']:,} | {item['mean_cv']:.2f} | {item['median_cv']:.2f} | {item['p75_cv']:.2f} | {item['zero_mean_skus']} |")
    lines += [
        "",
        "## 4. 下一步才定 XYZ：候选阈值对照（尚未分类）",
        "",
        "XYZ 是对需求波动做**相对分层**，和 ABC 的金额贡献不是一回事。CV=周需求总体标准差/周均值。"
        "现在给三类候选，**不先替用户拍板**：",
        "",
        "| 规则 | X（低CV） | Y（中CV） | Z（高CV） | X SKU | Y SKU | Z SKU | 零均值/未定义 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in summary["xyz_threshold_candidates"]:
        lines.append(
            f"| {item['label']} | ≤{item['X_upper']} | >{item['X_upper']}～≤{item['Y_upper']} | >{item['Y_upper']} | "
            f"{item['X_skus']:,}（{item['X_pct_defined']:.1f}%） | {item['Y_skus']:,}（{item['Y_pct_defined']:.1f}%） | {item['Z_skus']:,}（{item['Z_pct_defined']:.1f}%） | {wk['zero_mean_skus']} |"
        )
    lines += [
        "",
        "- **教科书常用0.5/1.0**：在这份高间歇零售周需求里，X极少、Z过半，管理分层会很失衡；"
        "不适合机械照搬，但可作为对外基准敏感性。",
        "- **经验绝对阈值1.0/2.0**：更符合本数据的CV尺度，仍保留“低/中/高”的绝对含义；但阈值仍然带主观性。",
        "- **数据分位P25/P75**：X=最低25%、Y=中间50%、Z=最高25%，组大小较均衡、便于设计差异化补货策略；"
        "代价是阈值依赖当前窗口样本，换时期可能漂移，要在报告中说明“相对分层”。",
        "",
        "**建议**：若用于供应链管理作品集，主口径可用 **P25/P75 的数据分位XYZ** 来保证三层都有可操作样本，同时并列报告0.5/1.0教科书阈值作为敏感性；"
        "但最终采用哪一个阈值由用户确认。确认后才会生成 `XYZClass` 与 ABC×XYZ 九宫格，本步骤未写入任何XYZ类别。",
        "",
        "## 5. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/sales_product_adj24.csv` | 取消调整主销售明细：527,115行；原毛文件仍保留 |",
        "| `data/cleaned/sales_excluded_cancelled24h.csv` | 被删643行原销售，附匹配ID、取消发票、间隔；审计用 |",
        "| `data/cleaned/abc_sku_adj24.csv` | 调整后3907 SKU的ABC排名、金额、占比、累计、类别 |",
        "| `data/cleaned/abc_class_migration_adj24.csv` | 与毛ABC相比改类的41个SKU及金额/排名变化 |",
        "| `data/cleaned/weekly_demand_panel_adj24.csv` | 调整后长表203,164行 |",
        "| `data/cleaned/weekly_demand_wide_adj24.csv` | 调整后宽表3907行×W01–W52 |",
        "| `data/cleaned/demand_volatility_profile_adj24.csv` | 调整后CV、零周、ABC等诊断画像 |",
        "| `data/cleaned/adjusted_base_summary.json` | 机器可读对账、ABC、CV、阈值候选、质量校验 |",
        "| `data/cleaned/adjusted_base_manifest.json` | 07输入/输出 SHA-256清单 |",
        "",
        "下一步：用户选定XYZ阈值后，生成最终XYZ画像、保存阈值规则，再输出ABC×XYZ九宫格并解释各类的补货策略。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
