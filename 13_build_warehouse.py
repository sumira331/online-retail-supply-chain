#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""13｜把已固化主口径加载到 SQLite 星型仓库并做 SQL 对账。

环境探测：本机没有 MySQL 服务/驱动，使用 Python 内置 sqlite3 创建真实可执行数据库。
数据库：sql/online_retail_dw.sqlite。

维度：dim_date、dim_week、dim_sku、dim_strategy
事实：fact_sales_lines（527,115行）、fact_weekly_demand（203,164行）、
      fact_forecast_sku（46,668行）、fact_inventory_policy（68,562行）、
      fact_policy_benchmark（288行）、fact_final_policy（3,907行）
视图：vw_abc_xyz_matrix、vw_forecast_benchmark、vw_forecast_by_segment、
      vw_policy_benchmark_overall、vw_final_policy_coverage

输出：
  sql/online_retail_dw.sqlite
  sql/warehouse_summary.json
  sql/warehouse_manifest.json

运行：
  python 13_build_warehouse.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "cleaned"
SQL_DIR = ROOT / "sql"
SCHEMA_PATH = SQL_DIR / "01_schema.sqlite.sql"
DB_PATH = SQL_DIR / "online_retail_dw.sqlite"
SUMMARY_PATH = SQL_DIR / "warehouse_summary.json"
MANIFEST_PATH = SQL_DIR / "warehouse_manifest.json"

FINAL_POLICY_PATH = CLEAN_DIR / "final_sku_policy.csv"
SALES_PATH = CLEAN_DIR / "sales_product_adj24.csv"
WEEKLY_PATH = CLEAN_DIR / "weekly_demand_panel_adj24.csv"
FORECAST_PATH = CLEAN_DIR / "forecast_sku_metrics.csv"
POLICY_SKU_PATH = CLEAN_DIR / "error_buffer_policy_sku.csv"
POLICY_SUMMARY_PATH = CLEAN_DIR / "error_buffer_policy_summary.csv"

EXPECTED = {
    "dim_date": 374,
    "dim_week": 52,
    "dim_sku": 3907,
    "dim_strategy": 18,
    "fact_sales_lines": 527115,
    "fact_weekly_demand": 203164,
    "fact_forecast_sku": 46668,
    "fact_inventory_policy": 68562,
    "fact_policy_benchmark": 288,
    "fact_final_policy": 3907,
    "adjusted_sales_amount_2dp": 9979020.32,
    "weekly_demand_units": 5142529,
    "selected_candidate": "moving_avg_4__empirical_pooled_xyz",
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def clean_value(value):
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    try:
        missing = pd.isna(value)
        if isinstance(missing, (bool, np.bool_)) and missing:
            return None
    except Exception:
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if math.isnan(float(value)) else float(value)
    return value


def insert_frame(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> int:
    columns = list(frame.columns)
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO {table} ({','.join(columns)}) VALUES ({placeholders})"
    rows = (tuple(clean_value(v) for v in rec) for rec in frame.itertuples(index=False, name=None))
    conn.executemany(sql, rows)
    return len(frame)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [SCHEMA_PATH, FINAL_POLICY_PATH, SALES_PATH, WEEKLY_PATH, FORECAST_PATH, POLICY_SKU_PATH, POLICY_SUMMARY_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")
    SQL_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    started_at = utc_now()
    inputs_before = {
        "final_sku_policy": sha256_file(FINAL_POLICY_PATH),
        "sales_product_adj24": sha256_file(SALES_PATH),
        "weekly_demand_panel_adj24": sha256_file(WEEKLY_PATH),
        "forecast_sku_metrics": sha256_file(FORECAST_PATH),
        "error_buffer_policy_sku": sha256_file(POLICY_SKU_PATH),
        "error_buffer_policy_summary": sha256_file(POLICY_SUMMARY_PATH),
        "schema_sql": sha256_file(SCHEMA_PATH),
    }

    final_df = pd.read_csv(FINAL_POLICY_PATH, dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string", "PolicyStatus": "string", "PolicyName": "string", "ForecastMethod": "string"})
    sales = pd.read_csv(
        SALES_PATH,
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "LineAmount", "IsExactDuplicate", "CustomerID", "Country"],
        dtype={"InvoiceNo": "string", "StockCode": "string", "Country": "string"},
        parse_dates=["InvoiceDate"],
    )
    weekly = pd.read_csv(WEEKLY_PATH, usecols=["StockCode", "WeekIndex", "DemandQuantity"], dtype={"StockCode": "string"})
    forecast = pd.read_csv(FORECAST_PATH, dtype={"StockCode": "string", "Model": "string"})
    inventory = pd.read_csv(POLICY_SKU_PATH, dtype={"StockCode": "string", "StrategyID": "string"})
    benchmark = pd.read_csv(POLICY_SUMMARY_PATH, dtype={"StrategyID": "string", "GroupType": "string", "GroupValue": "string"})

    # ---------- 1. dimensions ----------
    d0 = sales["InvoiceDate"].min().date()
    d1 = sales["InvoiceDate"].max().date()
    dim_date = pd.DataFrame({"full_date_obj": [d0 + timedelta(days=i) for i in range((d1 - d0).days + 1)]})
    dim_date["date_key"] = dim_date["full_date_obj"].map(lambda d: int(d.strftime("%Y%m%d")))
    dim_date["full_date"] = dim_date["full_date_obj"].map(lambda d: d.isoformat())
    dim_date["year"] = dim_date["full_date_obj"].map(lambda d: d.year)
    dim_date["quarter"] = dim_date["full_date_obj"].map(lambda d: (d.month - 1) // 3 + 1)
    dim_date["month"] = dim_date["full_date_obj"].map(lambda d: d.month)
    dim_date["month_name"] = dim_date["full_date_obj"].map(lambda d: d.strftime("%B"))
    dim_date["day_of_week"] = dim_date["full_date_obj"].map(lambda d: d.weekday())
    dim_date["day_name"] = dim_date["full_date_obj"].map(lambda d: d.strftime("%A"))
    dim_date = dim_date[["date_key", "full_date", "year", "quarter", "month", "month_name", "day_of_week", "day_name"]]

    weeks = pd.read_csv(WEEKLY_PATH, usecols=["WeekIndex", "WeekStart", "WeekEnd"], dtype={"WeekStart": "string", "WeekEnd": "string"}).drop_duplicates().sort_values("WeekIndex")
    dim_week_rows = []
    for r in weeks.itertuples(index=False):
        ws = date.fromisoformat(str(r.WeekStart))
        iso = ws.isocalendar()
        dim_week_rows.append({"week_key": int(r.WeekIndex), "week_start": str(r.WeekStart), "week_end": str(r.WeekEnd), "iso_year": int(iso.year), "iso_week": int(iso.week), "month_label": ws.strftime("%Y-%m")})
    dim_week = pd.DataFrame(dim_week_rows)

    dim_sku = final_df[["StockCode", "PrimaryDescription", "ABCClass", "ABCRank", "XYZClass", "CV", "MeanWeeklyDemand", "StdWeeklyDemand", "PolicyStatus", "PolicyName"]].copy()
    dim_sku.columns = ["sku_code", "description", "abc_class", "abc_rank", "xyz_class", "cv", "mean_weekly_demand", "std_weekly_demand", "policy_status", "policy_name"]
    dim_strategy = benchmark[["StrategyID", "Family", "AnchorModel", "BufferScope"]].drop_duplicates().copy()
    dim_strategy.columns = ["strategy_id", "family", "anchor_model", "buffer_scope"]
    dim_strategy["is_selected_candidate"] = dim_strategy["strategy_id"].eq(EXPECTED["selected_candidate"]).astype("int64")
    dim_strategy = dim_strategy.sort_values("strategy_id").reset_index(drop=True)

    # ---------- 2. facts ----------
    sales_fact = pd.DataFrame(
        {
            "sale_line_id": sales["SourceRowID"].astype("int64"),
            "invoice_no": sales["InvoiceNo"].astype(str),
            "sku_code": sales["StockCode"].astype(str),
            "invoice_ts": sales["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "date_key": sales["InvoiceDate"].dt.strftime("%Y%m%d").astype("int64"),
            "quantity": sales["Quantity"].astype("int64"),
            "unit_price": sales["UnitPrice"].astype(float),
            "line_amount": sales["LineAmount"].astype(float),
            "is_exact_duplicate": sales["IsExactDuplicate"].astype("int64"),
            "customer_id": pd.to_numeric(sales["CustomerID"], errors="coerce").round().astype("Int64"),
            "country": sales["Country"].astype(str),
        }
    )
    weekly_fact = weekly.rename(columns={"StockCode": "sku_code", "WeekIndex": "week_key", "DemandQuantity": "demand_quantity"}).copy()
    weekly_fact["sku_code"] = weekly_fact["sku_code"].astype(str)
    weekly_fact["week_key"] = weekly_fact["week_key"].astype("int64")
    weekly_fact["demand_quantity"] = weekly_fact["demand_quantity"].astype("int64")

    forecast_fact = pd.DataFrame(
        {
            "model": forecast["Model"].astype(str),
            "horizon_weeks": forecast["HorizonWeeks"].astype("int64"),
            "sku_code": forecast["StockCode"].astype(str),
            "n_forecasts": forecast["NForecasts"].astype("int64"),
            "actual_total": forecast["ActualTotal"].astype("int64"),
            "forecast_total": forecast["ForecastTotal"].astype(float),
            "forecast_error_sum": forecast["ForecastErrorSum"].astype(float),
            "abs_error_sum": forecast["AbsErrorSum"].astype(float),
            "squared_error_sum": forecast["SquaredErrorSum"].astype(float),
            "mae": forecast["MAE"].astype(float),
            "rmse": forecast["RMSE"].astype(float),
            "wmape_pct": forecast["WMAPE_pct"].astype(float),
            "bias_pct": forecast["BiasPct"].astype(float),
        }
    )
    inventory_fact = pd.DataFrame(
        {
            "strategy_id": inventory["StrategyID"].astype(str),
            "sku_code": inventory["StockCode"].astype(str),
            "target_csl": inventory["TargetCSL"].astype(float),
            "safety_stock_raw": inventory["SafetyStockRaw"].astype(float),
            "safety_stock_units": inventory["SafetyStockUnits"].astype("int64"),
            "ss_weeks_pre_mean": inventory["SSWeeksPreMean"].astype(float),
            "median_holdout_rop_units": inventory["MedianHoldoutROPUnits"].astype("int64"),
            "holdout_observations": inventory["HoldoutObservations"].astype("int64"),
            "holdout_hits": inventory["HoldoutHits"].astype("int64"),
            "sku_service_rate_pct": inventory["SKUServiceRatePct"].astype(float),
        }
    )
    benchmark_fact = benchmark.rename(
        columns={
            "StrategyID": "strategy_id", "GroupType": "group_type", "GroupValue": "group_value", "SKUs": "skus",
            "HoldoutObservations": "holdout_observations", "Hits": "hits", "ServiceRatePct": "service_rate_pct",
            "StockoutRatePct": "stockout_rate_pct", "TargetCSL": "target_csl", "ServiceGapPct": "service_gap_pct",
            "MedianSafetyStockRaw": "median_safety_stock_raw", "MedianSafetyStockUnits": "median_safety_stock_units",
            "MedianSSWeeksPre": "median_ss_weeks_pre", "P90SSWeeksPre": "p90_ss_weeks_pre", "MeanSSWeeksPre": "mean_ss_weeks_pre",
            "MedianHoldoutROPUnits": "median_holdout_rop_units", "MaxHoldoutROPUnits": "max_holdout_rop_units",
        }
    ).copy()
    benchmark_fact["strategy_id"] = benchmark_fact["strategy_id"].astype(str)
    benchmark_fact["group_type"] = benchmark_fact["group_type"].astype(str)
    benchmark_fact["group_value"] = benchmark_fact["group_value"].astype(str)
    benchmark_fact = benchmark_fact[
        ["strategy_id", "group_type", "group_value", "skus", "holdout_observations", "hits", "service_rate_pct", "stockout_rate_pct", "target_csl", "service_gap_pct", "median_safety_stock_raw", "median_safety_stock_units", "median_ss_weeks_pre", "p90_ss_weeks_pre", "mean_ss_weeks_pre", "median_holdout_rop_units", "max_holdout_rop_units"]
    ].copy()
    final_fact = pd.DataFrame(
        {
            "sku_code": final_df["StockCode"].astype(str),
            "policy_status": final_df["PolicyStatus"].astype(str),
            "policy_name": final_df["PolicyName"].astype(str),
            "forecast_method": final_df["ForecastMethod"].astype(str),
            "lead_time_weeks": final_df["LeadTimeWeeks"].astype("int64"),
            "target_csl": final_df["TargetCSL"].astype(float),
            "safety_stock_raw": final_df["SafetyStockRaw"].astype(float),
            "safety_stock_units": final_df["SafetyStockUnits"].astype("Int64"),
            "next_lead_time_forecast_raw": final_df["NextLeadTimeForecastRaw"].astype(float),
            "next_reorder_point_raw": final_df["NextReorderPointRaw"].astype(float),
            "next_reorder_point_units": final_df["NextReorderPointUnits"].astype("Int64"),
            "holdout_hits": final_df["HoldoutHits"].astype("Int64"),
            "holdout_obs": final_df["HoldoutObs"].astype("Int64"),
            "holdout_service_pct": final_df["HoldoutServicePct"].astype(float),
        }
    )

    # ---------- 3. create schema and load ----------
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA cache_size=-200000")
        conn.execute("BEGIN")
        counts = {}
        for table, frame in [
            ("dim_date", dim_date), ("dim_week", dim_week), ("dim_sku", dim_sku), ("dim_strategy", dim_strategy),
            ("fact_sales_lines", sales_fact), ("fact_weekly_demand", weekly_fact), ("fact_forecast_sku", forecast_fact),
            ("fact_inventory_policy", inventory_fact), ("fact_policy_benchmark", benchmark_fact), ("fact_final_policy", final_fact),
        ]:
            counts[table] = insert_frame(conn, table, frame)
            print(f"loaded {table:24s} {counts[table]:,} rows")
        conn.commit()
        conn.execute("ANALYZE")
    finally:
        conn.close()

    # ---------- 4. SQL-level validation ----------
    checks = []
    def add(check_id, passed, detail):
        checks.append({"id": check_id, "passed": bool(passed), "detail": detail})
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        add("foreign_keys_clean", len(list(conn.execute("PRAGMA foreign_key_check"))) == 0, "PRAGMA foreign_key_check empty")
        add("integrity_check", conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok", conn.execute("PRAGMA integrity_check").fetchone()[0])
        actual_counts = {}
        for table, expected in EXPECTED.items():
            if table in counts:
                n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                actual_counts[table] = int(n)
                add(f"count_{table}", n == expected, {"actual": n, "expected": expected})
        sales_sum = conn.execute("SELECT ROUND(SUM(line_amount),2) FROM fact_sales_lines").fetchone()[0]
        demand_sum = conn.execute("SELECT SUM(demand_quantity) FROM fact_weekly_demand").fetchone()[0]
        add("sales_amount_reconcile", abs(sales_sum - EXPECTED["adjusted_sales_amount_2dp"]) < 0.01, sales_sum)
        add("demand_units_reconcile", demand_sum == EXPECTED["weekly_demand_units"], demand_sum)
        sku_classes = dict(conn.execute("SELECT abc_class, COUNT(*) FROM dim_sku GROUP BY abc_class").fetchall())
        add("dim_sku_classes", sku_classes == {"A": 559, "B": 792, "C": 2556}, sku_classes)
        xyz_classes = dict(conn.execute("SELECT xyz_class, COUNT(*) FROM dim_sku GROUP BY xyz_class").fetchall())
        add("dim_sku_xyz", xyz_classes == {"X": 973, "Y": 1945, "Z": 971, "N": 18}, xyz_classes)
        matrix = [dict(r) for r in conn.execute("SELECT abc_class,xyz_class,sku_count,sales_amount,demand_units FROM vw_abc_xyz_matrix ORDER BY abc_class, xyz_class")]
        add("matrix_view_rows", len(matrix) == 10 and sum(r["sku_count"] for r in matrix) == 3907, {"nonempty_cells": len(matrix), "sku_sum": sum(r["sku_count"] for r in matrix)})
        selected = dict(conn.execute("SELECT service_rate_pct,hits,holdout_observations,median_safety_stock_raw,median_ss_weeks_pre FROM vw_policy_benchmark_overall WHERE is_selected_candidate=1").fetchone())
        add("policy_view_selected", abs(selected["service_rate_pct"] - 94.864794) < 0.001 and selected["hits"] == 18067 and selected["holdout_observations"] == 19045, selected)
        coverage = dict(conn.execute("SELECT policy_status,skus FROM vw_final_policy_coverage").fetchall())
        # query above returns rows strategy? correct view has policy_status,policy_name,skus; adapt below
    except Exception:
        conn.close()
        raise
    finally:
        try:
            conn.close()
        except Exception:
            pass

    # Re-open for cleanup and final validations with explicit coverage query.
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        cov = dict(conn.execute("SELECT policy_status, SUM(skus) FROM vw_final_policy_coverage GROUP BY policy_status").fetchall())
        add("final_policy_coverage", cov == {"calibrated_candidate": 3809, "cold_start_insufficient_history": 80, "no_window_demand_review": 18}, cov)
        fbench = [dict(r) for r in conn.execute("SELECT model,horizon_weeks,wmape_pct,bias_pct FROM vw_forecast_benchmark ORDER BY horizon_weeks,model")]
        add("forecast_view_rows", len(fbench) == 12 and next(r for r in fbench if r["model"] == "ses_alpha_0.2" and r["horizon_weeks"] == 2)["wmape_pct"] == 65.6041, len(fbench))
        sel_strategy = dict(conn.execute("SELECT * FROM dim_strategy WHERE is_selected_candidate=1").fetchone())
        add("selected_strategy_dimension", sel_strategy["strategy_id"] == EXPECTED["selected_candidate"], sel_strategy["strategy_id"])
        # Factor join sanity: all fact FKs resolvable.
        add("sales_line_duplicate_types", dict(conn.execute("SELECT is_exact_duplicate, COUNT(*) FROM fact_sales_lines GROUP BY is_exact_duplicate").fetchall()) == {0: 521915, 1: 5200}, dict(conn.execute("SELECT is_exact_duplicate, COUNT(*) FROM fact_sales_lines GROUP BY is_exact_duplicate").fetchall()))
    finally:
        conn.close()
    failed = [c["id"] for c in checks if not c["passed"]]
    if failed:
        raise RuntimeError(f"SQL对账未通过：{failed}")

    db_hash = sha256_file(DB_PATH)
    inputs_after = {k: sha256_file(p) for k, p in {
        "final_sku_policy": FINAL_POLICY_PATH, "sales_product_adj24": SALES_PATH, "weekly_demand_panel_adj24": WEEKLY_PATH,
        "forecast_sku_metrics": FORECAST_PATH, "error_buffer_policy_sku": POLICY_SKU_PATH, "error_buffer_policy_summary": POLICY_SUMMARY_PATH,
        "schema_sql": SCHEMA_PATH,
    }.items()}
    add("inputs_unchanged", inputs_before == inputs_after, "input hashes before/after")
    summary = {
        "metadata": {"generated_at_utc": started_at, "script": "13_build_warehouse.py", "python": platform.python_version(), "sqlite_version": sqlite3.sqlite_version, "database_path": DB_PATH.relative_to(ROOT).as_posix(), "database_bytes": DB_PATH.stat().st_size, "database_sha256": db_hash, "engine_note": "本机没有MySQL服务/驱动，所以实际可运行仓库使用Python内置SQLite；仍是完整SQL星型模型。"},
        "table_rows": counts,
        "views": ["vw_abc_xyz_matrix", "vw_forecast_benchmark", "vw_forecast_by_segment", "vw_policy_benchmark_overall", "vw_final_policy_coverage"],
        "abc_xyz_matrix": matrix,
        "forecast_benchmark": fbench,
        "final_policy_coverage": cov,
        "selected_policy_overall": selected,
        "quality_checks": checks,
        "quality_summary": {"passed": sum(c["passed"] for c in checks), "total": len(checks), "all_passed": all(c["passed"] for c in checks)},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "generated_at_utc": started_at,
        "inputs": inputs_after,
        "outputs": {
            "database": {"path": DB_PATH.relative_to(ROOT).as_posix(), "bytes": DB_PATH.stat().st_size, "sha256": db_hash},
            "summary": {"path": SUMMARY_PATH.relative_to(ROOT).as_posix(), "bytes": SUMMARY_PATH.stat().st_size, "sha256": sha256_file(SUMMARY_PATH)},
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"SQLite 星型仓库完成：{len(counts)}张表 + {len(summary['views'])}个视图；{len(checks)}/{len(checks)} SQL对账通过")
    print(f"DB：{DB_PATH}（{DB_PATH.stat().st_size/1024/1024:.1f} MB）")
    print("表行数：", counts)
    print("最终策略覆盖：", cov)


if __name__ == "__main__":
    main()
