#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""02｜Online Retail 可复现清洗。

输入（只读）：
  data/Online Retail.xlsx

输出：
  data/cleaned/sales_fact.csv
  data/cleaned/returns_fact.csv
  data/cleaned/excluded_lines.csv
  data/cleaned/duplicate_sensitivity.csv
  data/cleaned/clean_summary.json
  data/cleaned/manifest.json
  report/02_清洗日志.md

运行：
  python 02_clean.py
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import openpyxl
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "Online Retail.xlsx"
CLEAN_DIR = ROOT / "data" / "cleaned"
REPORT_PATH = ROOT / "report" / "02_清洗日志.md"

SALES_PATH = CLEAN_DIR / "sales_fact.csv"
RETURNS_PATH = CLEAN_DIR / "returns_fact.csv"
EXCLUDED_PATH = CLEAN_DIR / "excluded_lines.csv"
SENSITIVITY_PATH = CLEAN_DIR / "duplicate_sensitivity.csv"
SUMMARY_PATH = CLEAN_DIR / "clean_summary.json"
MANIFEST_PATH = CLEAN_DIR / "manifest.json"

RAW_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]
STRING_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Country"]

SALES_COLUMNS = [
    "SourceRowID",
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
    "LineAmount",
    "IsExactDuplicate",
]
RETURNS_COLUMNS = [
    "SourceRowID",
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
    "LineAmount",
    "ReturnType",
    "IsExactDuplicate",
]
EXCLUDED_COLUMNS = [
    "SourceRowID",
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
    "LineAmount",
    "ExclusionReason",
    "IsExactDuplicate",
]

EXPECTED_SHA256 = "43465A06F2CCF7C8B5BD2892BC7DEFB52F97487934FE93B16AE4C3936424676D"
EXPECTED_COUNTS = {
    "raw_rows": 541909,
    "sales_rows": 530103,
    "returns_rows": 10624,
    "excluded_rows": 1182,
    "cancellation_rows": 9288,
    "non_c_negative_qty_adjustment_rows": 1336,
    "bad_debt_rows": 3,
    "zero_price_positive_quantity_rows": 1179,
    "raw_later_duplicate_rows": 5268,
    "sales_later_duplicate_rows": 5226,
    "returns_later_duplicate_rows": 37,
    "excluded_later_duplicate_rows": 5,
}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def pct(part: int | float, total: int | float) -> float:
    return 0.0 if total == 0 else round(float(part) / float(total) * 100.0, 4)


def money(value: float) -> float:
    result = round(float(value) + 0.0, 2)
    return 0.0 if result == 0 else result


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(
        tmp,
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        date_format="%Y-%m-%d %H:%M:%S",
        float_format="%.3f",
    )
    os.replace(tmp, path)


def add_check(checks: list[dict], check_id: str, passed: bool, detail) -> None:
    checks.append({"id": check_id, "passed": bool(passed), "detail": detail})


def load_raw() -> pd.DataFrame:
    frame = pd.read_excel(
        RAW_PATH,
        sheet_name=0,
        engine="openpyxl",
        dtype={name: "string" for name in STRING_COLUMNS},
    )
    frame = frame.reset_index(drop=True)
    if list(frame.columns) != RAW_COLUMNS:
        raise ValueError(f"原始列发生变化：{list(frame.columns)!r}")
    return frame


def fmt_money(value: float) -> str:
    value = float(value)
    if abs(value) < 0.0005:
        value = 0.0
    return f"{value:,.2f}"


def fmt_pct(value: float) -> str:
    return f"{float(value):.2f}%"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"找不到原始工作簿：{RAW_PATH}")

    started_utc = utc_now()
    input_hash_before = sha256_file(RAW_PATH)
    if input_hash_before != EXPECTED_SHA256:
        raise RuntimeError(
            "输入 SHA-256 与已核对的 Online Retail 工作簿不一致，已停止以免清洗错数据。\n"
            f"expected={EXPECTED_SHA256}\nobserved={input_hash_before}"
        )

    raw = load_raw()
    rows = len(raw)
    if rows != EXPECTED_COUNTS["raw_rows"]:
        raise RuntimeError(f"原始行数异常：{rows}")

    checks: list[dict] = []

    # ---------- 1. 原始层标记：来源行号 + 完全重复行 ----------
    # Excel 第 1 行为表头，数据从第 2 行开始；SourceRowID 可直接回查工作簿。
    working = raw.copy()
    working.insert(0, "SourceRowID", range(2, rows + 2))
    raw_later_duplicate = raw.duplicated(subset=RAW_COLUMNS, keep="first")
    raw_in_duplicate_group = raw.duplicated(subset=RAW_COLUMNS, keep=False)
    working["IsExactDuplicate"] = raw_later_duplicate.to_numpy()

    # ---------- 2. 业务分流掩码 ----------
    invoice = working["InvoiceNo"]
    stock = working["StockCode"]
    description = working["Description"]
    quantity = working["Quantity"]
    unit_price = working["UnitPrice"]

    is_c = invoice.str.startswith("C", na=False)
    is_a = invoice.str.startswith("A", na=False)
    is_negative = quantity.lt(0)
    is_bad_debt = (
        is_a
        & stock.str.strip().str.upper().eq("B")
        & description.fillna("").str.strip().str.casefold().eq("adjust bad debt")
    )

    # 优先级：坏账调整 → C 取消 → 其余负数量调整 → 有效销售 → 其余剔除。
    returns_mask = (is_c | is_negative) & ~is_bad_debt
    sales_mask = (~is_c) & (~is_bad_debt) & quantity.gt(0) & unit_price.gt(0)
    excluded_mask = is_bad_debt | ~(sales_mask | returns_mask)

    overlap_max = (
        sales_mask.astype("int8") + returns_mask.astype("int8") + excluded_mask.astype("int8")
    ).max()
    add_check(checks, "routing_is_partition", int(overlap_max) == 1, f"max_row_membership={overlap_max}")

    # ---------- 3. 类型、行金额与原因字段 ----------
    line_amount = (quantity * unit_price).round(3) + 0.0
    working["LineAmount"] = line_amount

    return_type = pd.Series(pd.NA, index=working.index, dtype="string")
    return_type.loc[returns_mask & is_c] = "cancellation"
    return_type.loc[returns_mask & ~is_c] = "non_c_negative_qty_adjustment"
    working["ReturnType"] = return_type

    exclusion_reason = pd.Series(pd.NA, index=working.index, dtype="string")
    exclusion_reason.loc[is_bad_debt] = "bad_debt_accounting_adjustment"
    other_excluded = excluded_mask & ~is_bad_debt
    exclusion_reason.loc[other_excluded & quantity.gt(0) & unit_price.eq(0)] = (
        "zero_price_positive_quantity"
    )
    exclusion_reason.loc[other_excluded & quantity.gt(0) & unit_price.lt(0)] = (
        "negative_price_positive_quantity"
    )
    exclusion_reason.loc[other_excluded & quantity.le(0)] = "nonpositive_quantity"
    exclusion_reason.loc[other_excluded & exclusion_reason.isna()] = "other_non_sales_line"
    working["ExclusionReason"] = exclusion_reason

    fractional_customer_ids = int((working["CustomerID"].dropna() % 1 != 0).sum())
    if fractional_customer_ids:
        raise RuntimeError(f"CustomerID 出现非整数：{fractional_customer_ids} 行")
    # 原始 CustomerID 因缺失值被读成 float64；事实表改为可空整数，缺失仍为空。
    working["CustomerID"] = working["CustomerID"].round().astype("Int64")

    # ---------- 4. 三张互斥输出表 ----------
    sales = working.loc[sales_mask, SALES_COLUMNS].copy()
    returns = working.loc[returns_mask, RETURNS_COLUMNS].copy()
    excluded = working.loc[excluded_mask, EXCLUDED_COLUMNS].copy()

    # ---------- 5. 行数与金额指标 ----------
    raw_invoice_count = int(raw["InvoiceNo"].nunique())
    raw_signed_amount = money(working["LineAmount"].sum())
    gross_sales = money(sales["LineAmount"].sum())
    returns_signed_amount = money(returns["LineAmount"].sum())
    excluded_signed_amount = money(excluded["LineAmount"].sum())

    cancel = returns.loc[returns["ReturnType"].eq("cancellation")].copy()
    adjustment = returns.loc[
        returns["ReturnType"].eq("non_c_negative_qty_adjustment")
    ].copy()
    cancel_rows = len(cancel)
    adjustment_rows = len(adjustment)
    cancel_value = money(-cancel["LineAmount"].sum())
    cancel_invoice_count = int(cancel["InvoiceNo"].nunique())

    bad_debt = excluded.loc[
        excluded["ExclusionReason"].eq("bad_debt_accounting_adjustment")
    ].copy()
    zero_price = excluded.loc[
        excluded["ExclusionReason"].eq("zero_price_positive_quantity")
    ].copy()
    bad_debt_positive_rows = bad_debt.loc[
        bad_debt["Quantity"].gt(0) & bad_debt["UnitPrice"].gt(0)
    ]

    sales_missing_customer_rows = int(sales["CustomerID"].isna().sum())
    sales_known_customer_rows = int(sales["CustomerID"].notna().sum())
    sales_special_mask = ~sales["StockCode"].str.match(r"^\d{5}", na=False)
    sales_special = sales.loc[sales_special_mask]

    sales_metrics = {
        "rows": len(sales),
        "row_share_of_raw_pct": pct(len(sales), rows),
        "gross_sales_amount": gross_sales,
        "total_quantity": int(sales["Quantity"].sum()),
        "distinct_invoices": int(sales["InvoiceNo"].nunique()),
        "distinct_stock_codes": int(sales["StockCode"].nunique()),
        "distinct_countries": int(sales["Country"].nunique()),
        "known_customer_rows": sales_known_customer_rows,
        "missing_customer_rows": sales_missing_customer_rows,
        "missing_customer_row_pct": pct(sales_missing_customer_rows, len(sales)),
        "distinct_known_customers": int(sales["CustomerID"].nunique()),
        "min_invoice_datetime": sales["InvoiceDate"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "max_invoice_datetime": sales["InvoiceDate"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "nonstandard_stockcode_rows": len(sales_special),
        "nonstandard_stockcode_distinct": int(sales_special["StockCode"].nunique()),
        "nonstandard_stockcode_amount": money(sales_special["LineAmount"].sum()),
        "amount_note": "含 IsExactDuplicate=True 的重复副本；是有效销售毛额，未减去 C 取消。",
    }

    returns_metrics = {
        "rows": len(returns),
        "row_share_of_raw_pct": pct(len(returns), rows),
        "signed_line_amount": returns_signed_amount,
        "by_type": {
            "cancellation": {
                "rows": cancel_rows,
                "distinct_invoices": cancel_invoice_count,
                "quantity_absolute": int(-cancel["Quantity"].sum()),
                "signed_line_amount": money(cancel["LineAmount"].sum()),
                "gross_cancelled_value": cancel_value,
                "later_duplicate_rows": int(cancel["IsExactDuplicate"].sum()),
            },
            "non_c_negative_qty_adjustment": {
                "rows": adjustment_rows,
                "distinct_invoices": int(adjustment["InvoiceNo"].nunique()),
                "quantity_absolute": int(-adjustment["Quantity"].sum()),
                "signed_line_amount": money(adjustment["LineAmount"].sum()),
                "later_duplicate_rows": int(adjustment["IsExactDuplicate"].sum()),
            },
        },
        "note": "非 C 负数量行单价为 0，属库存/账务调整，不是客户退款金额。",
    }

    cancellation_rates = {
        "cancellation_rows": cancel_rows,
        "raw_rows": rows,
        "cancellation_line_share_of_raw_rows_pct": pct(cancel_rows, rows),
        "cancelled_invoices": cancel_invoice_count,
        "all_unique_invoice_numbers": raw_invoice_count,
        "cancelled_invoice_share_pct": pct(cancel_invoice_count, raw_invoice_count),
        "gross_cancelled_value": cancel_value,
        "gross_sales_amount": gross_sales,
        "cancelled_value_over_gross_sales_pct": pct(cancel_value, gross_sales),
        "note": "三个比率分母不同，不可混用；全部按原始行/原始发票号口径计算。",
    }

    exclusion_breakdown = []
    for reason in sorted(excluded["ExclusionReason"].dropna().unique()):
        part = excluded.loc[excluded["ExclusionReason"].eq(reason)]
        exclusion_breakdown.append(
            {
                "reason": str(reason),
                "rows": len(part),
                "signed_line_amount": money(part["LineAmount"].sum()),
                "later_duplicate_rows": int(part["IsExactDuplicate"].sum()),
            }
        )

    exclusions = {
        "rows": len(excluded),
        "row_share_of_raw_pct": pct(len(excluded), rows),
        "signed_line_amount": excluded_signed_amount,
        "by_reason": exclusion_breakdown,
        "bad_debt_positive_rows_that_would_leak": len(bad_debt_positive_rows),
        "bad_debt_positive_amount_that_would_leak": money(
            bad_debt_positive_rows["LineAmount"].sum()
        ),
        "note": "A563185 为正数量、正单价坏账调整，按数值规则会误入销售；本次随同发票 A563186/A563187 一起剔除。",
    }

    # ---------- 6. raw → 每步剔除 → sales_fact 漏斗 ----------
    funnel_masks = [
        (
            1,
            "cancellation_c",
            "C 发票取消（同时为负数量）",
            is_c & returns_mask,
            "returns_fact / cancellation",
        ),
        (
            2,
            "non_c_negative_qty_adjustment",
            "非 C 负数量、零单价调整",
            returns_mask & ~is_c,
            "returns_fact / non_c_negative_qty_adjustment",
        ),
        (
            3,
            "bad_debt_accounting_adjustment",
            "坏账调整（A 发票、B / Adjust bad debt）",
            is_bad_debt,
            "excluded_lines / bad_debt_accounting_adjustment",
        ),
        (
            4,
            "zero_price_positive_quantity",
            "其余正数量、非正单价行",
            other_excluded,
            "excluded_lines / zero_price_positive_quantity",
        ),
    ]
    funnel = []
    running_rows = rows
    running_signed_amount = raw_signed_amount
    for order, rule_id, rule_label, mask, destination in funnel_masks:
        removed_rows = int(mask.sum())
        removed_amount = money(working.loc[mask, "LineAmount"].sum())
        before_rows = running_rows
        before_amount = running_signed_amount
        running_rows -= removed_rows
        running_signed_amount = money(running_signed_amount - removed_amount)
        funnel.append(
            {
                "step": order,
                "rule_id": rule_id,
                "rule": rule_label,
                "destination": destination,
                "rows_before": before_rows,
                "rows_removed": removed_rows,
                "rows_remaining": running_rows,
                "signed_amount_before": before_amount,
                "signed_amount_removed": removed_amount,
                "signed_amount_remaining": running_signed_amount,
            }
        )
    funnel.append(
        {
            "step": "final",
            "rule_id": "sales_fact",
            "rule": "最终有效销售",
            "destination": "sales_fact",
            "rows_before": running_rows,
            "rows_removed": 0,
            "rows_remaining": running_rows,
            "signed_amount_before": running_signed_amount,
            "signed_amount_removed": 0.0,
            "signed_amount_remaining": running_signed_amount,
        }
    )

    # ---------- 7. 完全重复行明细与敏感性 ----------
    raw_any_count = int(raw_in_duplicate_group.sum())
    duplicate_groups = int(
        raw.loc[raw_in_duplicate_group].drop_duplicates(subset=RAW_COLUMNS).shape[0]
    )
    sales_dup_rows = int(sales["IsExactDuplicate"].sum())
    returns_dup_rows = int(returns["IsExactDuplicate"].sum())
    excluded_dup_rows = int(excluded["IsExactDuplicate"].sum())
    duplicates = {
        "definition": "8 个原始字段完全一致；每组第一条 IsExactDuplicate=False，后续副本为 True。",
        "raw_later_duplicate_rows": int(raw_later_duplicate.sum()),
        "raw_distinct_rows": rows - int(raw_later_duplicate.sum()),
        "raw_rows_in_any_duplicate_group": raw_any_count,
        "raw_duplicate_groups": duplicate_groups,
        "raw_later_duplicate_pct": pct(int(raw_later_duplicate.sum()), rows),
        "sales_later_duplicate_rows": sales_dup_rows,
        "returns_later_duplicate_rows": returns_dup_rows,
        "excluded_later_duplicate_rows": excluded_dup_rows,
        "sales_duplicate_share_pct": pct(sales_dup_rows, len(sales)),
    }

    sales_dedup = sales.loc[~sales["IsExactDuplicate"]].copy()
    returns_dedup = returns.loc[~returns["IsExactDuplicate"]].copy()
    cancel_dedup = cancel.loc[~cancel["IsExactDuplicate"]].copy()

    sensitivity = []

    def add_sensitivity(metric: str, unit: str, before, after, note: str) -> None:
        if unit == "amount":
            before_value = money(before)
            after_value = money(after)
            diff_value = money(after_value - before_value)
        else:
            before_value = int(before)
            after_value = int(after)
            diff_value = after_value - before_value
        sensitivity.append(
            {
                "metric": metric,
                "unit": unit,
                "retain_all_rows": before_value,
                "drop_later_duplicates": after_value,
                "difference": diff_value,
                "difference_pct": pct(diff_value, before_value),
                "note": note,
            }
        )

    add_sensitivity(
        "raw_rows",
        "rows",
        rows,
        rows - int(raw_later_duplicate.sum()),
        "8 列完全去重，每组保留一条",
    )
    add_sensitivity(
        "sales_rows", "rows", len(sales), len(sales_dedup), "剔除销售表中 IsExactDuplicate=True 的副本"
    )
    add_sensitivity(
        "sales_invoices",
        "invoices",
        sales["InvoiceNo"].nunique(),
        sales_dedup["InvoiceNo"].nunique(),
        "销售表唯一 InvoiceNo 数",
    )
    add_sensitivity(
        "sales_quantity",
        "units",
        sales["Quantity"].sum(),
        sales_dedup["Quantity"].sum(),
        "销售表 Quantity 合计",
    )
    add_sensitivity(
        "gross_sales_amount",
        "amount",
        gross_sales,
        sales_dedup["LineAmount"].sum(),
        "有效销售毛额",
    )
    add_sensitivity(
        "returns_rows", "rows", len(returns), len(returns_dedup), "剔除退货/调整表重复副本"
    )
    add_sensitivity(
        "cancellation_rows",
        "rows",
        len(cancel),
        len(cancel_dedup),
        "仅 C 取消行，不含非 C 负数量调整",
    )
    add_sensitivity(
        "gross_cancelled_value",
        "amount",
        cancel_value,
        -cancel_dedup["LineAmount"].sum(),
        "C 取消行绝对金额（正数展示）",
    )
    sensitivity_frame = pd.DataFrame(sensitivity)

    # ---------- 8. 清洗前后质量校验 ----------
    source_ids_all = pd.concat(
        [sales["SourceRowID"], returns["SourceRowID"], excluded["SourceRowID"]],
        ignore_index=True,
    )
    add_check(checks, "input_sha256", input_hash_before == EXPECTED_SHA256, input_hash_before)
    add_check(checks, "raw_shape", rows == 541909 and raw.shape[1] == 8, f"{rows} x {raw.shape[1]}")
    add_check(
        checks,
        "expected_counts",
        len(sales) == EXPECTED_COUNTS["sales_rows"]
        and len(returns) == EXPECTED_COUNTS["returns_rows"]
        and len(excluded) == EXPECTED_COUNTS["excluded_rows"]
        and len(sales) + len(returns) + len(excluded) == rows,
        {
            "sales": len(sales),
            "returns": len(returns),
            "excluded": len(excluded),
            "sum": len(sales) + len(returns) + len(excluded),
            "raw": rows,
        },
    )
    add_check(
        checks,
        "sales_rules",
        bool(
            (~sales["InvoiceNo"].str.startswith("C", na=False)).all()
            and sales["Quantity"].gt(0).all()
            and sales["UnitPrice"].gt(0).all()
            and sales["IsExactDuplicate"].notna().all()
        ),
        f"rows={len(sales)}, min_qty={sales['Quantity'].min()}, min_price={sales['UnitPrice'].min()}",
    )
    add_check(
        checks,
        "cancellation_structure",
        cancel_rows == EXPECTED_COUNTS["cancellation_rows"]
        and bool(cancel["Quantity"].lt(0).all())
        and bool(cancel["UnitPrice"].gt(0).all())
        and bool(returns.loc[returns["InvoiceNo"].str.startswith("C", na=False), "ReturnType"].eq("cancellation").all()),
        f"rows={cancel_rows}, min_qty={cancel['Quantity'].min()}, min_price={cancel['UnitPrice'].min()}",
    )
    add_check(
        checks,
        "non_c_negative_adjustments",
        adjustment_rows == EXPECTED_COUNTS["non_c_negative_qty_adjustment_rows"]
        and bool(adjustment["UnitPrice"].eq(0).all())
        and bool(adjustment["Quantity"].lt(0).all()),
        f"rows={adjustment_rows}, min_price={adjustment['UnitPrice'].min()}",
    )
    add_check(
        checks,
        "returns_all_negative",
        len(returns) == cancel_rows + adjustment_rows and bool(returns["Quantity"].lt(0).all()),
        f"rows={len(returns)}, max_qty={returns['Quantity'].max()}",
    )
    add_check(
        checks,
        "bad_debt_routed",
        len(bad_debt) == EXPECTED_COUNTS["bad_debt_rows"]
        and int(is_bad_debt.sum()) == len(bad_debt)
        and not bool((sales_mask & is_bad_debt).any())
        and not bool((returns_mask & is_bad_debt).any()),
        f"rows={len(bad_debt)}, positive_filter_leak_rows={len(bad_debt_positive_rows)}, leak_amount={money(bad_debt_positive_rows['LineAmount'].sum())}",
    )
    add_check(
        checks,
        "zero_price_routed",
        len(zero_price) == EXPECTED_COUNTS["zero_price_positive_quantity_rows"]
        and bool(zero_price["UnitPrice"].eq(0).all())
        and bool(zero_price["Quantity"].gt(0).all()),
        f"rows={len(zero_price)}, unit_price_min={zero_price['UnitPrice'].min()}",
    )
    add_check(
        checks,
        "exclusion_reasons_complete",
        bool(excluded["ExclusionReason"].notna().all())
        and len(bad_debt) + len(zero_price) == len(excluded)
        and bool(excluded["ExclusionReason"].isin(["bad_debt_accounting_adjustment", "zero_price_positive_quantity"]).all()),
        excluded["ExclusionReason"].value_counts().to_dict(),
    )
    add_check(
        checks,
        "duplicate_markers",
        int(raw_later_duplicate.sum()) == EXPECTED_COUNTS["raw_later_duplicate_rows"]
        and sales_dup_rows == EXPECTED_COUNTS["sales_later_duplicate_rows"]
        and returns_dup_rows == EXPECTED_COUNTS["returns_later_duplicate_rows"]
        and excluded_dup_rows == EXPECTED_COUNTS["excluded_later_duplicate_rows"]
        and sales_dup_rows + returns_dup_rows + excluded_dup_rows
        == int(raw_later_duplicate.sum()),
        {
            "raw": int(raw_later_duplicate.sum()),
            "sales": sales_dup_rows,
            "returns": returns_dup_rows,
            "excluded": excluded_dup_rows,
        },
    )
    add_check(
        checks,
        "source_row_ids",
        int(source_ids_all.nunique()) == rows
        and len(source_ids_all) == rows
        and int(source_ids_all.min()) == 2
        and int(source_ids_all.max()) == rows + 1,
        f"count={len(source_ids_all)}, unique={int(source_ids_all.nunique())}, min={int(source_ids_all.min())}, max={int(source_ids_all.max())}",
    )
    add_check(
        checks,
        "line_amount_rounding",
        bool(
            ((working["LineAmount"] - working["Quantity"] * working["UnitPrice"]).abs() <= 0.0005001).all()
        ),
        f"max_abs_diff={float((working['LineAmount'] - working['Quantity'] * working['UnitPrice']).abs().max()):.6f}",
    )
    parts_signed = money(sales["LineAmount"].sum() + returns["LineAmount"].sum() + excluded["LineAmount"].sum())
    add_check(
        checks,
        "amount_reconciles_to_raw",
        parts_signed == raw_signed_amount,
        {"raw": raw_signed_amount, "parts": parts_signed, "sales": gross_sales, "returns": returns_signed_amount, "excluded": excluded_signed_amount},
    )
    add_check(
        checks,
        "sales_customer_missing_preserved",
        sales_missing_customer_rows == 132219 and sales_known_customer_rows == 397884,
        {"missing_rows": sales_missing_customer_rows, "known_rows": sales_known_customer_rows, "distinct_known_customers": int(sales["CustomerID"].nunique())},
    )
    add_check(
        checks,
        "null_and_date_structure",
        bool(sales["InvoiceDate"].notna().all())
        and bool(returns["InvoiceDate"].notna().all())
        and bool(excluded["InvoiceDate"].notna().all())
        and int(sales["InvoiceNo"].isna().sum() + sales["StockCode"].isna().sum()) == 0,
        "InvoiceDate 全部可解析；销售表 InvoiceNo/StockCode 无空值。",
    )
    add_check(
        checks,
        "customer_id_integral",
        fractional_customer_ids == 0
        and bool(sales["CustomerID"].dropna().mod(1).eq(0).all()),
        f"fractional_rows={fractional_customer_ids}",
    )

    failed_before_write = [item["id"] for item in checks if not item["passed"]]
    if failed_before_write:
        raise RuntimeError(f"写入前质量校验未通过：{failed_before_write}")

    # ---------- 9. 写表并回读校验 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(sales, SALES_PATH)
    atomic_write_csv(returns, RETURNS_PATH)
    atomic_write_csv(excluded, EXCLUDED_PATH)
    atomic_write_csv(sensitivity_frame, SENSITIVITY_PATH)

    read_sales = pd.read_csv(
        SALES_PATH,
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "UnitPrice", "LineAmount", "IsExactDuplicate", "CustomerID"],
    )
    read_returns = pd.read_csv(
        RETURNS_PATH,
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        usecols=["SourceRowID", "InvoiceNo", "ReturnType", "Quantity", "UnitPrice", "LineAmount", "IsExactDuplicate", "CustomerID"],
    )
    read_excluded = pd.read_csv(
        EXCLUDED_PATH,
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "ExclusionReason", "Quantity", "UnitPrice", "LineAmount", "IsExactDuplicate"],
    )
    read_sensitivity = pd.read_csv(SENSITIVITY_PATH)
    readback_ids = pd.concat(
        [read_sales["SourceRowID"], read_returns["SourceRowID"], read_excluded["SourceRowID"]],
        ignore_index=True,
    )
    add_check(
        checks,
        "csv_readback_rows_and_keys",
        len(read_sales) == len(sales)
        and len(read_returns) == len(returns)
        and len(read_excluded) == len(excluded)
        and readback_ids.is_unique
        and len(readback_ids) == rows
        and int(readback_ids.min()) == 2
        and int(readback_ids.max()) == rows + 1
        and len(read_sensitivity) == len(sensitivity_frame),
        {"sales": len(read_sales), "returns": len(read_returns), "excluded": len(read_excluded), "unique_source_ids": int(readback_ids.nunique())},
    )
    add_check(
        checks,
        "csv_readback_amounts",
        money(read_sales["LineAmount"].sum()) == gross_sales
        and money(read_returns["LineAmount"].sum()) == returns_signed_amount
        and money(read_excluded["LineAmount"].sum()) == excluded_signed_amount
        and int(read_sales["IsExactDuplicate"].sum()) == sales_dup_rows
        and bool(read_sales["InvoiceNo"].str.len().eq(6).all())
        and not bool(read_sales["InvoiceNo"].str.startswith("C").any()),
        {"sales": money(read_sales["LineAmount"].sum()), "returns": money(read_returns["LineAmount"].sum()), "excluded": money(read_excluded["LineAmount"].sum()), "sales_duplicates": int(read_sales["IsExactDuplicate"].sum())},
    )

    input_hash_after = sha256_file(RAW_PATH)
    add_check(
        checks,
        "raw_file_unchanged",
        input_hash_before == input_hash_after == EXPECTED_SHA256,
        {"before": input_hash_before, "after": input_hash_after},
    )
    sensitivity_by_metric = {item["metric"]: item for item in sensitivity}
    add_check(
        checks,
        "duplicate_sensitivity_expected",
        sensitivity_by_metric["raw_rows"]["drop_later_duplicates"] == 536641
        and sensitivity_by_metric["sales_rows"]["drop_later_duplicates"] == 524877
        and sensitivity_by_metric["gross_sales_amount"]["drop_later_duplicates"] == 10631048.74
        and sensitivity_by_metric["sales_invoices"]["drop_later_duplicates"] == 19959
        and sensitivity_by_metric["returns_rows"]["drop_later_duplicates"] == 10587
        and sensitivity_by_metric["cancellation_rows"]["drop_later_duplicates"] == 9251
        and sensitivity_by_metric["gross_cancelled_value"]["drop_later_duplicates"] == 893979.73,
        {
            "raw_rows_after": sensitivity_by_metric["raw_rows"]["drop_later_duplicates"],
            "sales_rows_after": sensitivity_by_metric["sales_rows"]["drop_later_duplicates"],
            "gross_sales_after": sensitivity_by_metric["gross_sales_amount"]["drop_later_duplicates"],
            "cancelled_value_after": sensitivity_by_metric["gross_cancelled_value"]["drop_later_duplicates"],
        },
    )

    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"回读校验未通过：{failed}")

    # ---------- 10. 汇总 JSON、Markdown 日志、清单 ----------
    metadata = {
        "generated_at_utc": started_utc,
        "script": "02_clean.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "openpyxl": openpyxl.__version__,
        "input_path": RAW_PATH.relative_to(ROOT).as_posix(),
        "input_bytes": RAW_PATH.stat().st_size,
        "input_sha256": input_hash_after,
        "raw_file_unchanged": input_hash_before == input_hash_after,
        "amount_rounding": "LineAmount = round(Quantity × UnitPrice, 3); summary monetary totals rounded to 2 decimals.",
        "currency_note": "UnitPrice/LineAmount 保留原始价格单位，不做汇率换算；源数据通常按英镑理解。",
    }
    rules = {
        "sales_fact": "排除 C 发票、Quantity<=0、UnitPrice<=0，并剔除 A 发票中 B/Adjust bad debt 坏账调整；保留缺 CustomerID 的行；完全重复行保留并标 IsExactDuplicate。",
        "returns_fact": "单列 C 发票取消和全部负数量行；C=客户取消，非 C 负数量零单价行=库存/账务调整；重复行保留并标记。",
        "excluded_lines": "单列坏账调整，以及其余正数量但单价<=0的零价行，作为审计隔离表；不是从原始数据中删除。",
        "duplicates": "按 8 个原始字段完全一致定义，每组第一条为 False、后续副本为 True，不盲删；另输出保留全部与每组仅留一条的敏感性对比。",
        "scope": "本次仅做清洗、分流、对账与重复敏感性；未做 ABC-XYZ、需求预测或数据库建表。",
    }

    summary = {
        "metadata": metadata,
        "rules": rules,
        "row_reconciliation": {
            "raw_rows": rows,
            "funnel": funnel,
            "final_outputs": {
                "sales_fact": len(sales),
                "returns_fact": len(returns),
                "excluded_lines": len(excluded),
                "sum": len(sales) + len(returns) + len(excluded),
                "reconciles_to_raw": len(sales) + len(returns) + len(excluded) == rows,
            },
        },
        "sales_metrics": sales_metrics,
        "returns_metrics": returns_metrics,
        "cancellation_rates": cancellation_rates,
        "exclusions": exclusions,
        "duplicates": duplicates,
        "duplicate_sensitivity": sensitivity,
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }

    summary_text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(SUMMARY_PATH, summary_text)
    report_text = build_markdown(summary)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_rows = [
        ("sales_fact.csv", SALES_PATH, len(sales)),
        ("returns_fact.csv", RETURNS_PATH, len(returns)),
        ("excluded_lines.csv", EXCLUDED_PATH, len(excluded)),
        ("duplicate_sensitivity.csv", SENSITIVITY_PATH, len(sensitivity_frame)),
        ("clean_summary.json", SUMMARY_PATH, None),
        ("02_清洗日志.md", REPORT_PATH, None),
    ]
    outputs = []
    for name, path, output_rows in manifest_rows:
        outputs.append(
            {
                "name": name,
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "data_rows": output_rows,
            }
        )
    manifest = {
        "generated_at_utc": started_utc,
        "input": {
            "path": RAW_PATH.relative_to(ROOT).as_posix(),
            "bytes": RAW_PATH.stat().st_size,
            "sha256": input_hash_after,
        },
        "outputs": outputs,
        "note": "manifest.json 不列自身哈希；所有哈希为 SHA-256（大写十六进制）。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"清洗完成：{rows:,} 行 → sales {len(sales):,} + returns {len(returns):,} + excluded {len(excluded):,}")
    print(f"有效销售毛额：{fmt_money(gross_sales)}（保留全部重复标记行）")
    print(f"C 取消：{cancel_rows:,} 行 / {cancel_value:,.2f}；取消行占比 {fmt_pct(cancellation_rates['cancellation_line_share_of_raw_rows_pct'])}")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入指纹前后一致：{input_hash_before == input_hash_after}")
    print(f"输出目录：{CLEAN_DIR}")
    print(f"日志：{REPORT_PATH}")


def build_markdown(summary: dict) -> str:
    meta = summary["metadata"]
    rec = summary["row_reconciliation"]
    sales = summary["sales_metrics"]
    returns = summary["returns_metrics"]
    cancel = returns["by_type"]["cancellation"]
    adjustment = returns["by_type"]["non_c_negative_qty_adjustment"]
    rates = summary["cancellation_rates"]
    exclusions = summary["exclusions"]
    dups = summary["duplicates"]
    quality = summary["quality_summary"]

    lines = [
        "# 02｜Online Retail 清洗日志",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']} / openpyxl {meta['openpyxl']}",
        f"- 输入：`{meta['input_path']}`（{meta['input_bytes']:,} 字节）",
        f"- 输入 SHA-256：`{meta['input_sha256']}`",
        f"- 清洗前后输入指纹一致：**{meta['raw_file_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        f"- 金额口径：{meta['amount_rounding']} {meta['currency_note']}",
        "",
        "## 1. 清洗口径",
        "",
        "- **有效销售 `sales_fact`**：非 C 发票、`Quantity > 0`、`UnitPrice > 0`；额外剔除坏账调整；"
        "保留缺失 CustomerID 的行用于总体销售；完全重复行保留并打标。",
        "- **退货/调整 `returns_fact`**：C 发票取消与全部负数量行单列。`ReturnType` 区分 `cancellation` 与 "
        "`non_c_negative_qty_adjustment`；后者为负数量、单价 0 的库存/账务调整，不能当客户退款额。",
        "- **剔除隔离 `excluded_lines`**：坏账调整与其余正数量非正单价行；不删除原始数据，每行可回查。",
        "- **重复行**：8 个原始字段完全一致；每组第一条 `IsExactDuplicate=False`，后续副本为 `True`。不盲删，另做敏感性测试。",
        "- 保留 Description 原文（包括尾部空格），不静默改写；`CustomerID` 从原始浮点读法输出为可空整数。",
        "",
        "## 2. raw → 每步剔除 → 最终销售",
        "",
        f"原始带符号行金额（Quantity × UnitPrice）为 **{fmt_money(rec['funnel'][0]['signed_amount_before'])}**，"
        "混合销售、取消、坏账与调整，不能直接作为销售额。",
        "",
        "| 步骤 | 规则 | 转出到 | 转出行数 | 转出带符号金额 | 剩余行数 |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for step in rec["funnel"]:
        if step["step"] == "final":
            continue
        lines.append(
            f"| {step['step']} | {step['rule']} | `{step['destination']}` | {step['rows_removed']:,} | "
            f"{fmt_money(step['signed_amount_removed'])} | {step['rows_remaining']:,} |"
        )
    lines += [
        "",
        f"最终 **sales_fact = {rec['final_outputs']['sales_fact']:,} 行**；"
        f"returns_fact = {rec['final_outputs']['returns_fact']:,} 行；"
        f"excluded_lines = {rec['final_outputs']['excluded_lines']:,} 行。"
        f"三者合计 {rec['final_outputs']['sum']:,} 行，与原始 {rec['raw_rows']:,} 行对账："
        f"**{rec['final_outputs']['reconciles_to_raw']}**。",
        "",
        "## 3. 最终口径的金额与取消率",
        "",
        "### 3.1 有效销售（毛额，不先减取消）",
        "",
        f"- 行数：**{sales['rows']:,}**；销售毛额：**{fmt_money(sales['gross_sales_amount'])}**；"
        f"总数量：{sales['total_quantity']:,}。",
        f"- 唯一有效发票号：{sales['distinct_invoices']:,}；StockCode：{sales['distinct_stock_codes']:,} 个；国家：{sales['distinct_countries']} 个。",
        f"- 有 CustomerID：{sales['known_customer_rows']:,} 行 / {sales['distinct_known_customers']:,} 个客户；"
        f"缺 CustomerID：**{sales['missing_customer_rows']:,}** 行（{fmt_pct(sales['missing_customer_row_pct'])}）。"
        "总体销售保留这些行；做 RFM/客户分层时再排除缺失 ID，不能把总体销售与客户口径混用。",
        f"- 销售日期范围：{sales['min_invoice_datetime']} 至 {sales['max_invoice_datetime']}。",
        "",
        "### 3.2 退货与调整（并列表，不冲抵销售）",
        "",
        "| ReturnType | 行数 | 唯一发票号 | 原始带符号行金额 | 毛额/绝对值展示 | 说明 |",
        "|---|---:|---:|---:|---:|---|",
        f"| `cancellation` | {cancel['rows']:,} | {cancel['distinct_invoices']:,} | {fmt_money(cancel['signed_line_amount'])} | {fmt_money(cancel['gross_cancelled_value'])} | C 客户取消，负数量、正单价 |",
        f"| `non_c_negative_qty_adjustment` | {adjustment['rows']:,} | {adjustment['distinct_invoices']:,} | {fmt_money(adjustment['signed_line_amount'])} | {fmt_money(-adjustment['signed_line_amount'])} | 非 C 负数量、零单价；库存/账务调整，非客户退款额 |",
        "",
        "### 3.3 取消率（三个分母不同，禁止混称）",
        "",
        f"- **按行**：C 取消 {rates['cancellation_rows']:,} / 原始 {rates['raw_rows']:,} = **{fmt_pct(rates['cancellation_line_share_of_raw_rows_pct'])}**。",
        f"- **按发票号**：C 取消发票 {rates['cancelled_invoices']:,} / 原始唯一发票号 {rates['all_unique_invoice_numbers']:,} = **{fmt_pct(rates['cancelled_invoice_share_pct'])}**。",
        f"- **按金额（仅供规模对照）**：C 取消绝对值 {fmt_money(rates['gross_cancelled_value'])} / 有效销售毛额 {fmt_money(rates['gross_sales_amount'])} = **{fmt_pct(rates['cancelled_value_over_gross_sales_pct'])}**。",
        "- 销售毛额与取消金额分列，未做净额冲销；取消可能跨期，不能据此声称已计算净收入。",
        "",
        "## 4. 被剔除的行去了哪里",
        "",
        "| ExclusionReason | 行数 | 带符号行金额 | 备注 |",
        "|---|---:|---:|---|",
    ]
    reason_notes = {
        "bad_debt_accounting_adjustment": "A 发票 / B / Adjust bad debt；包括 1 行正数量正单价的坏账误入风险",
        "zero_price_positive_quantity": "正数量但单价为 0，多为赠品/人工调整/数据修正",
    }
    for item in exclusions["by_reason"]:
        lines.append(
            f"| `{item['reason']}` | {item['rows']:,} | {fmt_money(item['signed_line_amount'])} | "
            f"{reason_notes.get(item['reason'], '')} |"
        )
    lines += [
        "",
        f"- **关键例外**：`A563185` 正数量、正单价，若只做三条数值过滤，会以 "
        f"**{fmt_money(exclusions['bad_debt_positive_amount_that_would_leak'])}** 混入销售额；"
        "本次把同组的 A563185/A563186/A563187 三行坏账调整全部隔离。",
        f"- 非标准 StockCode 未整体剔除：`sales_fact` 中仍有非 `^\\d{{5}}` 代码 **{sales['nonstandard_stockcode_rows']:,}** 行、"
        f"{sales['nonstandard_stockcode_distinct']} 个不同代码、金额 {fmt_money(sales['nonstandard_stockcode_amount'])}；"
        "含 DOT/POST/C2 等邮费、人工调整、手续费、礼品券及部分特殊商品。做 SKU ABC-XYZ 前必须单独映射/剔除，不能直接全部当商品需求。",
        "",
        "## 5. 完全重复行敏感性（保留 vs 每组仅留一条）",
        "",
        f"原始 8 列完全一致的后续副本 **{dups['raw_later_duplicate_rows']:,}** 行（{fmt_pct(dups['raw_later_duplicate_pct'])}），"
        f"落入重复组共 {dups['raw_rows_in_any_duplicate_group']:,} 行 / {dups['raw_duplicate_groups']:,} 组；"
        f"销售表内标记 {dups['sales_later_duplicate_rows']:,} 行，退货/调整表内标记 {dups['returns_later_duplicate_rows']:,} 行，"
        f"剔除表内标记 {dups['excluded_later_duplicate_rows']:,} 行。",
        "",
        "| 指标 | 单位 | 保留全部标记行 | 每组仅留一条 | 差异（后−前） | 差异率 | 说明 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for item in summary["duplicate_sensitivity"]:
        if item["unit"] == "amount":
            cells = [fmt_money(item["retain_all_rows"]), fmt_money(item["drop_later_duplicates"]), fmt_money(item["difference"])]
        else:
            cells = [f"{item['retain_all_rows']:,}", f"{item['drop_later_duplicates']:,}", f"{item['difference']:,}"]
        lines.append(
            f"| `{item['metric']}` | {item['unit']} | {cells[0]} | {cells[1]} | {cells[2]} | "
            f"{fmt_pct(item['difference_pct'])} | {item['note']} |"
        )
    lines += [
        "",
        "- 结论：主表保留全部原始记录并打标，避免无证据删行；若按“首次出现”口径去重，销售金额会小幅下降。"
        "后续做需求/金额 KPI 时，应同时报告这两种口径，主结果与敏感性结果并列。",
        "",
        "## 6. 输出文件与字段",
        "",
        "| 文件 | 数据行 | 用途 |",
        "|---|---:|---|",
        f"| `data/cleaned/sales_fact.csv` | {sales['rows']:,} | 有效销售明细（多保留，不先去重） |",
        f"| `data/cleaned/returns_fact.csv` | {returns['rows']:,} | 取消与负数量调整，附 ReturnType |",
        f"| `data/cleaned/excluded_lines.csv` | {exclusions['rows']:,} | 坏账/零价异常隔离，附 ExclusionReason |",
        "| `data/cleaned/duplicate_sensitivity.csv` | — | 重复处理敏感性对比 |",
        "| `data/cleaned/clean_summary.json` | — | 机器可读清洗汇总与质量校验 |",
        "| `data/cleaned/manifest.json` | — | 输入/输出 SHA-256、字节数、行数 |",
        "",
        "- 公共原始字段：`SourceRowID`（Excel 行号，可直接回查）、`InvoiceNo`、`StockCode`、`Description`、`Quantity`、`InvoiceDate`、`UnitPrice`、`CustomerID`、`Country`。",
        "- 派生字段：`LineAmount = Quantity × UnitPrice`（保留 3 位小数）；`IsExactDuplicate`（8 列完全重复的后续副本）；"
        "`ReturnType`（退货/调整类型）；`ExclusionReason`（剔除原因）。",
        "",
        "## 7. 质量校验",
        "",
        f"共 **{quality['passed']}/{quality['total']}** 项全部通过；包括输入指纹、口径分流互斥、行数/金额对账、"
        "SourceRowID 唯一且覆盖全部原始行、取消结构、坏账/零价隔离、缺失 CustomerID 保留、CSV 回读与原始文件未改动。",
        "逐项结果见 `data/cleaned/clean_summary.json` 的 `quality_checks`。",
        "",
        "## 8. 复现",
        "",
        "```powershell",
        "python 01_profile.py",
        "python 02_clean.py",
        "```",
        "",
        "依赖版本见 `requirements.txt`。脚本使用相对自身路径定位项目，不会改写 `data/Online Retail.xlsx`。",
        "本步骤只做清洗与对账；ABC-XYZ、补货模型、SQL 建表与可视化不在本日志范围。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
