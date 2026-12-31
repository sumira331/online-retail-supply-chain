#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""04｜实体商品 SKU 的 ABC 金额贡献分类。

输入（只读）：
  data/cleaned/sales_product.csv

主口径：
  - 按 StockCode 汇总销售毛额 LineAmount（不扣退货/取消，不用销量代替金额）
  - 保留所有标记行，包括 IsExactDuplicate=True 的副本（与 02/03 主口径一致）
  - 金额降序、StockCode 升序打破平局
  - 用“加入当前 SKU 之前的累计金额占比”判类：
       prior < 70% → A；70% ≤ prior < 90% → B；prior ≥ 90% → C
    即把累计占比推过阈值的那个 SKU 归入正在完成的当前类。
敏感性：
  - 每组完全重复只留第一条，再用完全相同规则重算并比较迁移。

输出：
  data/cleaned/abc_sku.csv
  data/cleaned/abc_class_sensitivity.csv
  data/cleaned/abc_class_migration.csv
  data/cleaned/abc_summary.json
  data/cleaned/abc_manifest.json
  report/04_ABC分类.md

运行：
  python 04_abc.py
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
ABC_SKU_PATH = CLEAN_DIR / "abc_sku.csv"
SENSITIVITY_PATH = CLEAN_DIR / "abc_class_sensitivity.csv"
MIGRATION_PATH = CLEAN_DIR / "abc_class_migration.csv"
SUMMARY_PATH = CLEAN_DIR / "abc_summary.json"
MANIFEST_PATH = CLEAN_DIR / "abc_manifest.json"
REPORT_PATH = ROOT / "report" / "04_ABC分类.md"

EXPECTED_PRODUCT_SHA256 = "5F03821292E12E146450CDC32C4BD3A0297AA0D90172257C17F2C9AB6EA9546C"
CLASSES = ["A", "B", "C"]
THRESHOLD_A = 0.70
THRESHOLD_B = 0.90

EXPECTED = {
    "input_rows": 527758,
    "input_amount_3dp": 10271433.06,
    "input_quantity": 5577100,
    "input_duplicate_rows": 5221,
    "input_codes": 3907,
    "main": {
        "A": {"skus": 544, "amount_3dp": 7194081.84, "quantity": 3146061, "rank_min": 1, "rank_max": 544},
        "B": {"skus": 790, "amount_3dp": 2050290.0, "quantity": 1420101, "rank_min": 545, "rank_max": 1334},
        "C": {"skus": 2573, "amount_3dp": 1027061.22, "quantity": 1010938, "rank_min": 1335, "rank_max": 3907},
    },
    "dedup_rows": 522537,
    "dedup_amount_3dp": 10247219.32,
    "dedup": {
        "A": {"skus": 543, "amount_3dp": 7175275.50},
        "B": {"skus": 791, "amount_3dp": 2048524.83},
        "C": {"skus": 2573, "amount_3dp": 1023418.99},
    },
    "migration_count": 5,
    "migration_codes": {"15058C", "22082", "22504", "23241", "23249"},
}

ABC_COLUMNS = [
    "ABCRank",
    "StockCode",
    "PrimaryDescription",
    "DescriptionVariants",
    "SalesRows",
    "SalesQuantity",
    "SalesInvoices",
    "LaterDuplicateRows",
    "SalesAmount",
    "AmountSharePct",
    "CumulativePctBefore",
    "CumulativePctAfter",
    "ABCClass",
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


def pct(value: float, digits: int = 4) -> float:
    return round(float(value) * 100.0, digits)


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
        float_format=float_format,
    )
    os.replace(tmp, path)


def add_check(checks: list[dict], check_id: str, passed: bool, detail) -> None:
    checks.append({"id": check_id, "passed": bool(passed), "detail": detail})


def fmt_money(value: float) -> str:
    return f"{float(value):,.2f}"


def choose_primary_description(series: pd.Series) -> str:
    values = series.dropna().astype(str)
    if values.empty:
        return ""
    counts = values.value_counts()
    tied = sorted(counts.loc[counts.eq(counts.max())].index.tolist())
    return tied[0]


def assign_class(prior_fraction: pd.Series) -> pd.Series:
    return prior_fraction.map(
        lambda x: "A" if x < THRESHOLD_A else ("B" if x < THRESHOLD_B else "C")
    ).astype("string")


def build_ranking(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        frame.groupby("StockCode", as_index=False)
        .agg(
            PrimaryDescription=("Description", choose_primary_description),
            DescriptionVariants=("Description", "nunique"),
            SalesRows=("StockCode", "size"),
            SalesQuantity=("Quantity", "sum"),
            SalesInvoices=("InvoiceNo", "nunique"),
            LaterDuplicateRows=("IsExactDuplicate", "sum"),
            SalesAmount=("LineAmount", "sum"),
        )
        .sort_values(["SalesAmount", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    grouped["SalesAmount"] = grouped["SalesAmount"].round(3) + 0.0
    total = float(grouped["SalesAmount"].sum())
    grouped["ABCRank"] = range(1, len(grouped) + 1)
    grouped["AmountSharePct"] = (grouped["SalesAmount"] / total * 100.0).round(6)
    cumulative = grouped["SalesAmount"].cumsum()
    prior = cumulative - grouped["SalesAmount"]
    grouped["CumulativePctBefore"] = (prior / total * 100.0).round(6)
    grouped["CumulativePctAfter"] = (cumulative / total * 100.0).round(6)
    grouped["ABCClass"] = assign_class(prior / total)
    return grouped[ABC_COLUMNS].copy()


def summarize_classes(ranking: pd.DataFrame) -> dict:
    total = float(ranking["SalesAmount"].sum())
    result = {}
    for cls in CLASSES:
        part = ranking.loc[ranking["ABCClass"].eq(cls)]
        result[cls] = {
            "skus": int(len(part)),
            "sku_share_pct": round(len(part) / len(ranking) * 100.0, 4),
            "sales_amount_3dp": amount3(part["SalesAmount"].sum()),
            "sales_amount_2dp": round(float(part["SalesAmount"].sum()), 2),
            "amount_share_pct": round(float(part["SalesAmount"].sum()) / total * 100.0, 4),
            "sales_quantity": int(part["SalesQuantity"].sum()),
            "sales_rows": int(part["SalesRows"].sum()),
            "later_duplicate_rows": int(part["LaterDuplicateRows"].sum()),
            "rank_min": int(part["ABCRank"].min()),
            "rank_max": int(part["ABCRank"].max()),
        }
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not PRODUCT_PATH.exists():
        raise FileNotFoundError(f"找不到上一步实体商品表：{PRODUCT_PATH}")

    started_at = utc_now()
    input_hash_before = sha256_file(PRODUCT_PATH)
    if input_hash_before != EXPECTED_PRODUCT_SHA256:
        raise RuntimeError(
            "sales_product.csv 的 SHA-256 与 03 manifest 不一致，停止以免分类错数据。\n"
            f"expected={EXPECTED_PRODUCT_SHA256}\nobserved={input_hash_before}"
        )

    product = pd.read_csv(
        PRODUCT_PATH,
        usecols=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "LineAmount",
            "IsExactDuplicate",
            "ProductScopeCategory",
        ],
        dtype={"InvoiceNo": "string", "StockCode": "string", "Description": "string"},
    )
    checks: list[dict] = []
    add_check(checks, "input_product_sha256", input_hash_before == EXPECTED_PRODUCT_SHA256, input_hash_before)
    add_check(
        checks,
        "input_product_reconciles_step3",
        len(product) == EXPECTED["input_rows"]
        and amount3(product["LineAmount"].sum()) == EXPECTED["input_amount_3dp"]
        and int(product["Quantity"].sum()) == EXPECTED["input_quantity"]
        and int(product["IsExactDuplicate"].sum()) == EXPECTED["input_duplicate_rows"]
        and int(product["StockCode"].nunique()) == EXPECTED["input_codes"]
        and set(product["ProductScopeCategory"].unique())
        == {"standard_product_sku", "dcgs_physical_product"},
        {
            "rows": len(product),
            "amount_3dp": amount3(product["LineAmount"].sum()),
            "quantity": int(product["Quantity"].sum()),
            "duplicate_rows": int(product["IsExactDuplicate"].sum()),
            "stock_codes": int(product["StockCode"].nunique()),
        },
    )

    # ---------- 1. 主口径：保留全部标记行 ----------
    ranking = build_ranking(product)
    main_total = amount3(ranking["SalesAmount"].sum())
    main_summary = summarize_classes(ranking)
    top_n = {}
    for n in [10, 20, 50, 100]:
        top_n[str(n)] = round(float(ranking.head(n)["SalesAmount"].sum()) / main_total * 100.0, 4)

    # ---------- 2. 敏感性：完全重复每组仅留第一条 ----------
    dedup_source = product.loc[~product["IsExactDuplicate"]].copy()
    ranking_dedup = build_ranking(dedup_source)
    dedup_total = amount3(ranking_dedup["SalesAmount"].sum())
    dedup_summary = summarize_classes(ranking_dedup)

    main_cmp = ranking[["StockCode", "PrimaryDescription", "ABCRank", "SalesAmount", "ABCClass"]].rename(
        columns={
            "ABCRank": "MainABCRank",
            "SalesAmount": "MainSalesAmount",
            "ABCClass": "MainABCClass",
        }
    )
    dedup_cmp = ranking_dedup[["StockCode", "ABCRank", "SalesAmount", "ABCClass"]].rename(
        columns={
            "ABCRank": "DedupABCRank",
            "SalesAmount": "DedupSalesAmount",
            "ABCClass": "DedupABCClass",
        }
    )
    comparison = main_cmp.merge(dedup_cmp, on="StockCode", how="outer", indicator=True)
    changed = comparison.loc[comparison["MainABCClass"].ne(comparison["DedupABCClass"])].copy()
    changed["AmountDifference"] = (
        changed["DedupSalesAmount"] - changed["MainSalesAmount"]
    ).round(3)
    migrations = (
        changed[
            [
                "StockCode",
                "PrimaryDescription",
                "MainABCRank",
                "DedupABCRank",
                "MainABCClass",
                "DedupABCClass",
                "MainSalesAmount",
                "DedupSalesAmount",
                "AmountDifference",
            ]
        ]
        .sort_values(["MainABCRank", "StockCode"])
        .reset_index(drop=True)
    )

    sensitivity_rows = []
    for cls in CLASSES:
        m = main_summary[cls]
        d = dedup_summary[cls]
        sensitivity_rows.append(
            {
                "ABCClass": cls,
                "MainSKUs": m["skus"],
                "MainSKUCountPct": m["sku_share_pct"],
                "MainSalesAmount": m["sales_amount_3dp"],
                "MainAmountSharePct": m["amount_share_pct"],
                "DedupSKUs": d["skus"],
                "DedupSKUCountPct": d["sku_share_pct"],
                "DedupSalesAmount": d["sales_amount_3dp"],
                "DedupAmountSharePct": d["amount_share_pct"],
                "SKUCountDifference": d["skus"] - m["skus"],
                "DedupMinusMainSalesAmount": amount3(d["sales_amount_3dp"] - m["sales_amount_3dp"]),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)

    cross = (
        pd.crosstab(comparison["MainABCClass"], comparison["DedupABCClass"])
        .reindex(index=CLASSES, columns=CLASSES, fill_value=0)
        .astype(int)
    )
    crosstab_json = {int_row: {str(k): int(v) for k, v in row.items()} for int_row, row in cross.iterrows()}
    migration_pairs = {
        f"{main_cls}->{dedup_cls}": int(count)
        for (main_cls, dedup_cls), count in changed.groupby(
            ["MainABCClass", "DedupABCClass"], sort=True
        ).size().items()
    }
    rank_changed = int((comparison["MainABCRank"] != comparison["DedupABCRank"]).sum())

    # ---------- 3. 质量校验 ----------
    add_check(
        checks,
        "aggregation_covers_every_sku",
        len(ranking) == EXPECTED["input_codes"]
        and ranking["StockCode"].nunique() == EXPECTED["input_codes"]
        and set(ranking["StockCode"]) == set(product["StockCode"])
        and int(ranking["SalesRows"].sum()) == len(product)
        and int(ranking["SalesQuantity"].sum()) == int(product["Quantity"].sum())
        and amount3(ranking["SalesAmount"].sum()) == EXPECTED["input_amount_3dp"],
        {"skus": len(ranking), "rows": int(ranking["SalesRows"].sum()), "quantity": int(ranking["SalesQuantity"].sum()), "amount_3dp": main_total},
    )
    add_check(
        checks,
        "ranking_integrity",
        ranking["ABCRank"].tolist() == list(range(1, len(ranking) + 1))
        and ranking["SalesAmount"].is_monotonic_decreasing
        and ranking["StockCode"].notna().all()
        and ranking["PrimaryDescription"].ne("").all()
        and int(ranking["LaterDuplicateRows"].sum()) == EXPECTED["input_duplicate_rows"],
        {"rank_min": int(ranking["ABCRank"].min()), "rank_max": int(ranking["ABCRank"].max()), "duplicate_rows": int(ranking["LaterDuplicateRows"].sum())},
    )
    add_check(
        checks,
        "shares_and_cumulative",
        abs(float(ranking["AmountSharePct"].sum()) - 100.0) <= 0.001
        and abs(float(ranking["CumulativePctAfter"].iloc[-1]) - 100.0) <= 0.001
        and abs(float((ranking["AmountSharePct"] + ranking["CumulativePctBefore"] - ranking["CumulativePctAfter"]).abs().max())) <= 0.001,
        {"share_sum": round(float(ranking["AmountSharePct"].sum()), 6), "last_cumulative": float(ranking["CumulativePctAfter"].iloc[-1])},
    )
    rebuilt_class = assign_class((ranking["SalesAmount"].cumsum() - ranking["SalesAmount"]) / main_total)
    add_check(
        checks,
        "abc_class_rule",
        rebuilt_class.equals(ranking["ABCClass"])
        and ranking.loc[ranking["ABCClass"].eq("A"), "CumulativePctBefore"].max() < 70.0
        and ranking.loc[ranking["ABCClass"].eq("B"), "CumulativePctBefore"].min() >= 70.0
        and ranking.loc[ranking["ABCClass"].eq("B"), "CumulativePctBefore"].max() < 90.0
        and ranking.loc[ranking["ABCClass"].eq("C"), "CumulativePctBefore"].min() >= 90.0,
        {
            "max_prior_A_pct": float(ranking.loc[ranking["ABCClass"].eq("A"), "CumulativePctBefore"].max()),
            "min_prior_B_pct": float(ranking.loc[ranking["ABCClass"].eq("B"), "CumulativePctBefore"].min()),
            "max_prior_B_pct": float(ranking.loc[ranking["ABCClass"].eq("B"), "CumulativePctBefore"].max()),
            "min_prior_C_pct": float(ranking.loc[ranking["ABCClass"].eq("C"), "CumulativePctBefore"].min()),
        },
    )
    main_counts_ok = all(
        main_summary[cls]["skus"] == EXPECTED["main"][cls]["skus"]
        and abs(main_summary[cls]["sales_amount_3dp"] - EXPECTED["main"][cls]["amount_3dp"]) <= 0.0015
        and main_summary[cls]["sales_quantity"] == EXPECTED["main"][cls]["quantity"]
        and main_summary[cls]["rank_min"] == EXPECTED["main"][cls]["rank_min"]
        and main_summary[cls]["rank_max"] == EXPECTED["main"][cls]["rank_max"]
        for cls in CLASSES
    )
    add_check(checks, "main_class_results", main_counts_ok, main_summary)
    add_check(
        checks,
        "class_amounts_reconcile",
        abs(amount3(sum(main_summary[c]["sales_amount_3dp"] for c in CLASSES)) - main_total) <= 0.0015
        and abs(sum(main_summary[c]["skus"] for c in CLASSES) - len(ranking)) == 0,
        {"sum_class_amounts_3dp": amount3(sum(main_summary[c]["sales_amount_3dp"] for c in CLASSES)), "total": main_total},
    )
    add_check(
        checks,
        "main_concentration",
        top_n == {"10": 9.4256, "20": 13.5206, "50": 22.0439, "100": 32.7668},
        top_n,
    )
    add_check(
        checks,
        "sensitivity_input",
        len(dedup_source) == EXPECTED["dedup_rows"]
        and amount3(dedup_source["LineAmount"].sum()) == EXPECTED["dedup_amount_3dp"]
        and len(product) - len(dedup_source) == EXPECTED["input_duplicate_rows"],
        {"rows": len(dedup_source), "amount_3dp": amount3(dedup_source["LineAmount"].sum()), "removed_rows": len(product) - len(dedup_source)},
    )
    dedup_counts_ok = all(
        dedup_summary[cls]["skus"] == EXPECTED["dedup"][cls]["skus"]
        and abs(dedup_summary[cls]["sales_amount_3dp"] - EXPECTED["dedup"][cls]["amount_3dp"]) <= 0.0015
        for cls in CLASSES
    )
    add_check(
        checks,
        "sensitivity_class_results",
        dedup_counts_ok
        and abs(amount3(sum(dedup_summary[c]["sales_amount_3dp"] for c in CLASSES)) - dedup_total) <= 0.0015,
        {"total": dedup_total, "classes": dedup_summary},
    )
    add_check(
        checks,
        "duplicate_migration",
        set(comparison["_merge"].unique()) == {"both"}
        and len(comparison) == EXPECTED["input_codes"]
        and len(migrations) == EXPECTED["migration_count"]
        and set(migrations["StockCode"].astype(str)) == EXPECTED["migration_codes"]
        and migration_pairs
        == {"A->B": 2, "B->A": 1, "B->C": 1, "C->B": 1},
        {"migration_count": len(migrations), "pairs": migration_pairs, "rank_changed_skus": rank_changed, "crosstab": crosstab_json},
    )

    failed_before_write = [item["id"] for item in checks if not item["passed"]]
    if failed_before_write:
        raise RuntimeError(f"写入前质量校验未通过：{failed_before_write}")

    # ---------- 4. 落盘 + 回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(ranking, ABC_SKU_PATH, float_format="%.6f")
    atomic_write_csv(sensitivity, SENSITIVITY_PATH, float_format="%.6f")
    atomic_write_csv(migrations, MIGRATION_PATH)

    read_abc = pd.read_csv(
        ABC_SKU_PATH,
        dtype={"StockCode": "string", "PrimaryDescription": "string"},
    )
    read_sens = pd.read_csv(SENSITIVITY_PATH)
    read_mig = pd.read_csv(MIGRATION_PATH, dtype={"StockCode": "string"})
    add_check(
        checks,
        "csv_readback_structure",
        list(read_abc.columns) == ABC_COLUMNS
        and len(read_abc) == len(ranking)
        and read_abc["ABCRank"].tolist() == list(range(1, len(ranking) + 1))
        and read_abc["StockCode"].nunique() == len(ranking)
        and len(read_sens) == 3
        and len(read_mig) == EXPECTED["migration_count"]
        and set(read_mig["StockCode"]) == EXPECTED["migration_codes"],
        {"abc_rows": len(read_abc), "sensitivity_rows": len(read_sens), "migration_rows": len(read_mig)},
    )
    add_check(
        checks,
        "csv_readback_values",
        abs(amount3(read_abc["SalesAmount"].sum()) - main_total) <= 0.0015
        and read_abc["ABCClass"].value_counts().to_dict() == {c: EXPECTED["main"][c]["skus"] for c in CLASSES}
        and int(read_abc["LaterDuplicateRows"].sum()) == EXPECTED["input_duplicate_rows"]
        and abs(float(read_abc["CumulativePctAfter"].iloc[-1]) - 100.0) <= 0.001
        and int(read_sens["MainSKUs"].sum()) == len(ranking)
        and int(read_sens["DedupSKUs"].sum()) == len(ranking),
        {"abc_amount_3dp": amount3(read_abc["SalesAmount"].sum()), "class_counts": read_abc["ABCClass"].value_counts().to_dict(), "duplicate_rows": int(read_abc["LaterDuplicateRows"].sum())},
    )
    input_hash_after = sha256_file(PRODUCT_PATH)
    add_check(
        checks,
        "input_product_unchanged",
        input_hash_before == input_hash_after == EXPECTED_PRODUCT_SHA256,
        {"before": input_hash_before, "after": input_hash_after},
    )
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"回读校验未通过：{failed}")

    # ---------- 5. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "04_abc.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "input_path": PRODUCT_PATH.relative_to(ROOT).as_posix(),
        "input_rows": len(product),
        "input_sha256": input_hash_after,
        "input_unchanged": input_hash_before == input_hash_after,
    }
    rules = {
        "population": "sales_product.csv 的实体商品 SKU，金额贡献分析（非利润、非成本、非销量 ABC）。",
        "metric": "按 StockCode 汇总 LineAmount；含重复标记行，不含退货/取消，未做净额冲销。",
        "sort": "SalesAmount 降序；金额相同按 StockCode 升序，保证可复现。",
        "threshold_rule": "用加入当前 SKU 之前的累计金额占比 prior 判类：prior<70%→A；70%≤prior<90%→B；prior≥90%→C。把累计占比推过阈值的该 SKU 归入正在完成的类。",
        "main": "保留 IsExactDuplicate=True 的行（与 sales_fact/sales_product 主口径一致）。",
        "sensitivity": "剔除 IsExactDuplicate=True 的副本（每组仅留首条），其他规则不变；只用于对照，不替代主结果。",
        "scope": "本步骤只做 ABC；XYZ 未计算。",
    }
    summary = {
        "metadata": metadata,
        "rules": rules,
        "thresholds": {"A_prior_lt": THRESHOLD_A, "B_prior_lt": THRESHOLD_B, "C_prior_gte": THRESHOLD_B},
        "main": {
            "input_rows": len(product),
            "total_skus": len(ranking),
            "total_sales_amount_3dp": main_total,
            "total_sales_amount_2dp": round(main_total, 2),
            "total_quantity": int(product["Quantity"].sum()),
            "later_duplicate_rows": int(product["IsExactDuplicate"].sum()),
            "classes": main_summary,
            "top_n_amount_share_pct": top_n,
        },
        "sensitivity_deduplicated": {
            "input_rows": len(dedup_source),
            "removed_later_duplicate_rows": len(product) - len(dedup_source),
            "total_skus": len(ranking_dedup),
            "total_sales_amount_3dp": dedup_total,
            "classes": dedup_summary,
            "class_migration_count": len(migrations),
            "migration_pairs": migration_pairs,
            "rank_changed_skus": rank_changed,
            "crosstab_main_to_dedup": crosstab_json,
        },
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary, ranking, sensitivity, migrations)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (ABC_SKU_PATH, len(ranking)),
        (SENSITIVITY_PATH, len(sensitivity)),
        (MIGRATION_PATH, len(migrations)),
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
        "input": {
            "path": PRODUCT_PATH.relative_to(ROOT).as_posix(),
            "bytes": PRODUCT_PATH.stat().st_size,
            "sha256": input_hash_after,
            "rows": len(product),
        },
        "outputs": manifest_outputs,
        "note": "abc_manifest.json 不列自身哈希。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"ABC 分类完成：{len(ranking):,} 个 SKU，销售金额 {main_total:,.2f}")
    for cls in CLASSES:
        item = main_summary[cls]
        print(f"  {cls}：{item['skus']:,} SKU（{item['sku_share_pct']:.2f}%） / 金额 {item['sales_amount_2dp']:,.2f}（{item['amount_share_pct']:.2f}%） / 排名 {item['rank_min']}-{item['rank_max']}")
    print(f"去重敏感性：{len(migrations)} 个 SKU 改类；主口径不变，结果另表对照")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入 sales_product 未改")
    print(f"ABC 明细：{ABC_SKU_PATH}")
    print(f"报告：{REPORT_PATH}")


def short_text(value: str, max_len: int = 58) -> str:
    text = str(value).replace("|", "/").replace("\n", " ").strip()
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def build_markdown(
    summary: dict,
    ranking: pd.DataFrame,
    sensitivity: pd.DataFrame,
    migrations: pd.DataFrame,
) -> str:
    meta = summary["metadata"]
    main = summary["main"]
    sens = summary["sensitivity_deduplicated"]
    quality = summary["quality_summary"]

    lines = [
        "# 04｜Online Retail 实体商品 ABC 分类",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 输入：`{meta['input_path']}`，{meta['input_rows']:,} 行；SHA-256 `{meta['input_sha256']}`",
        f"- 输入未被改写：**{meta['input_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 这一步在回答什么问题",
        "",
        "ABC 回答：**哪些 SKU 贡献了大部分销售金额？**它按销售金额贡献做帕累托分类，不按销量、库存量，也不按需求波动；也不是利润率分类。",
        "",
        "本次口径：",
        "",
        "- 输入只用上一步的 `sales_product.csv`（实体商品）；邮费/人工调整等不参与。",
        "- 按 `StockCode` 汇总 `LineAmount`（销售毛额，不含退货/取消，未做净额冲销）。",
        "- 主结果保留 `IsExactDuplicate=True` 的行，和 02/03 主口径一致；另做去重敏感性。",
        "- 金额从高到低排名，金额相同的 SKU 按 `StockCode` 升序，保证排名可复现。",
        "- **边界规则**：用加入当前 SKU**之前**的累计金额占比判类：prior <70% → A；70% ≤ prior <90% → B；prior ≥90% → C。"
        "也就是“把累计占比推过阈值的那个 SKU 归入正在完成的类”。由于 SKU 不可拆，A 的累计金额会略高于 70% 而非恰好 70%。",
        "",
        "## 2. 主结果：3907 个 SKU 的 ABC",
        "",
        "| 类别 | SKU 数 | SKU 占比 | 销售金额 | 金额占比 | 销量 | 排名区间 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cls in CLASSES:
        item = main["classes"][cls]
        lines.append(
            f"| **{cls}** | {item['skus']:,} | {item['sku_share_pct']:.2f}% | {fmt_money(item['sales_amount_2dp'])} | "
            f"{item['amount_share_pct']:.2f}% | {item['sales_quantity']:,} | {item['rank_min']}–{item['rank_max']} |"
        )
    lines += [
        f"| 合计 | {main['total_skus']:,} | 100.00% | {fmt_money(main['total_sales_amount_2dp'])} | 100.00% | {main['total_quantity']:,} | 1–{main['total_skus']} |",
        "",
        f"**读法**：A 类只有 **{main['classes']['A']['skus']:,}** 个 SKU（{main['classes']['A']['sku_share_pct']:.2f}% 的 SKU），"
        f"却贡献 **{main['classes']['A']['amount_share_pct']:.2f}%** 的销售金额；"
        f"C 类有 **{main['classes']['C']['skus']:,}** 个 SKU（{main['classes']['C']['sku_share_pct']:.2f}% 的 SKU），"
        f"只贡献 **{main['classes']['C']['amount_share_pct']:.2f}%**。A 类应优先投入盘点/补货管理精力，C 类适合简化控制。"
        "这是管理优先级，不代表 C 类可以全部砍掉，也不代表 A 类需求稳定。",
        "",
        "### 2.1 金额集中度（Top-N SKU）",
        "",
        "| Top-N SKU | 累计金额占比 |",
        "|---:|---:|",
    ]
    for n in ["10", "20", "50", "100"]:
        lines.append(f"| 前 {n} 个 | {main['top_n_amount_share_pct'][n]:.2f}% |")
    lines += [
        "",
        "### 2.2 前 15 个 SKU（教学示例，不是全部）",
        "",
        "| 排名 | StockCode | 主描述 | 销售金额 | 金额占比 | 累计占比（加入后） | ABC |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for row in ranking.head(15).itertuples(index=False):
        lines.append(
            f"| {int(row.ABCRank)} | `{row.StockCode}` | {short_text(row.PrimaryDescription)} | {fmt_money(row.SalesAmount)} | "
            f"{row.AmountSharePct:.2f}% | {row.CumulativePctAfter:.2f}% | {row.ABCClass} |"
        )
    lines += [
        "",
        "**口径陷阱**：排名第 2 的 `23843`（PAPER CRAFT , LITTLE BIRDIE）金额 168,469.60，但只有 1 张发票、销量 80,995；"
        "它是高金额 SKU，不能据此认定需求稳定。ABC 负责“金额重要性”，下一步 XYZ 才看“需求波动”。",
        "",
        "### 2.3 70% 与 90% 边界怎么切",
        "",
        "| 排名 | StockCode | 描述 | 销售金额 | 加入前累计 | 加入后累计 | 类别 |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    boundary_ranks = [543, 544, 545, 1334, 1335, 1336]
    boundary = ranking.loc[ranking["ABCRank"].isin(boundary_ranks)].sort_values("ABCRank")
    for row in boundary.itertuples(index=False):
        lines.append(
            f"| {int(row.ABCRank)} | `{row.StockCode}` | {short_text(row.PrimaryDescription, 38)} | {fmt_money(row.SalesAmount)} | "
            f"{row.CumulativePctBefore:.4f}% | {row.CumulativePctAfter:.4f}% | **{row.ABCClass}** |"
        )
    lines += [
        "",
        "排名 544 加入前累计 69.9941%，加入后到 70.0397%，跨越 70% 且归 A；排名 545 开始累计已在 70% 以上，归 B。"
        "排名 1334 加入后刚过 90%，归 B；排名 1335 开始已过 90%，归 C。",
        "",
        "## 3. 重复行敏感性：每组仅留第一条",
        "",
        "主结果保留全部标记行；这里只做对照：把 `IsExactDuplicate=True` 的 5,221 行去掉后重算金额排名和 ABC，规则不变。"
        f"销售金额从 {fmt_money(main['total_sales_amount_2dp'])} 降至 {fmt_money(sens['total_sales_amount_3dp'])}。",
        "",
        "| 类别 | 主结果 SKU | 主结果金额 | 主结果金额占比 | 去重后 SKU | 去重后金额 | 去重后金额占比 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sensitivity.itertuples(index=False):
        lines.append(
            f"| **{row.ABCClass}** | {int(row.MainSKUs):,} | {fmt_money(row.MainSalesAmount)} | {row.MainAmountSharePct:.2f}% | "
            f"{int(row.DedupSKUs):,} | {fmt_money(row.DedupSalesAmount)} | {row.DedupAmountSharePct:.2f}% |"
        )
    lines += [
        "",
        f"两种口径下 **{len(ranking) - sens['class_migration_count']:,} / {len(ranking):,} 个 SKU 类别不变，只有 {sens['class_migration_count']} 个跨边界改类**：",
        "",
        "| StockCode | 描述 | 主结果排名→类别 | 去重后排名→类别 | 主/去重金额 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in migrations.itertuples(index=False):
        lines.append(
            f"| `{row.StockCode}` | {short_text(row.PrimaryDescription, 42)} | {int(row.MainABCRank)} → {row.MainABCClass} | "
            f"{int(row.DedupABCRank)} → {row.DedupABCClass} | {fmt_money(row.MainSalesAmount)} / {fmt_money(row.DedupSalesAmount)} |"
        )
    lines += [
        "",
        f"改类方向：A→B 2 个、B→A 1 个、B→C 1 个、C→B 1 个；主口径和敏感性口径的结论都是 A 约 70% 金额、B 约 20%、C 约 10%，"
        "因此主结果采用保留全部标记行的口径，边界 SKU 的归属需在报告中透明说明。",
        "",
        "## 4. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/abc_sku.csv` | 3,907 个 SKU 的排名、主描述、销量、金额、占比、累计占比、ABC |",
        "| `data/cleaned/abc_class_sensitivity.csv` | 主口径 vs 去重口径的 A/B/C 对照 |",
        "| `data/cleaned/abc_class_migration.csv` | 5 个跨边界 SKU 的迁移明细 |",
        "| `data/cleaned/abc_summary.json` | 机器可读汇总、规则、质量校验 |",
        "| `data/cleaned/abc_manifest.json` | 本步骤输入/输出 SHA-256、行数与字节数 |",
        "",
        "字段说明：`ABCRank` 是金额排名；`PrimaryDescription` 是出现次数最多的描述（描述可能有变体，`DescriptionVariants` 记录变体数）；"
        "`SalesRows` 是该 SKU 在商品表中的明细行数；`SalesInvoices` 是唯一发票号数；`LaterDuplicateRows` 是其中标记为后续完全重复的行数；"
        "`AmountSharePct`、`CumulativePctBefore/After` 都是百分数（0–100），判类用未舍入的比例。",
        "",
        "## 5. 下一步",
        "",
        "ABC 已完成；下一步做 **XYZ 需求波动分类**。XYZ 不能按金额排名算，而是把每个 SKU 的**时间需求序列**统计出波动（常用需求变异系数 CV=标准差/均值），"
        "再分 X 稳定 / Y 中等波动 / Z 高波动。先从 A 类做起也可以，但最终 ABC-XYZ 交叉表需要覆盖全部实体商品 SKU。",
        "",
        "时间粒度需要先确定：本数据集覆盖约 53 周；日度有很多零值且尖峰多，月度只有 13 个日历月且首尾不完整。建议用**完整自然周的周需求**做 XYZ，"
        "并在计算前明确退货/取消不冲抵、缺周补 0、使用总需求还是净需求。等下一步确认。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
