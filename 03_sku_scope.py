#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""03｜商品范围划分：把有效销售拆成实体商品 SKU 与非商品/异常行。

输入（只读）：
  data/cleaned/sales_fact.csv

输出：
  data/cleaned/stockcode_scope_map.csv   21 个非标准 StockCode 的显式分类
  data/cleaned/sales_product.csv         只含实体商品的 SKU 销售额明细
  data/cleaned/sales_non_product.csv     被剔除的非商品/异常销售行（审计）
  data/cleaned/sku_scope_summary.json    机器可读汇总与校验
  data/cleaned/sku_scope_manifest.json   输入/输出 SHA-256 清单
  report/03_商品范围.md                  中文教学/清洗日志

运行：
  python 03_sku_scope.py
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
SALES_PATH = CLEAN_DIR / "sales_fact.csv"
MAPPING_PATH = CLEAN_DIR / "stockcode_scope_map.csv"
PRODUCT_PATH = CLEAN_DIR / "sales_product.csv"
NON_PRODUCT_PATH = CLEAN_DIR / "sales_non_product.csv"
SUMMARY_PATH = CLEAN_DIR / "sku_scope_summary.json"
MANIFEST_PATH = CLEAN_DIR / "sku_scope_manifest.json"
REPORT_PATH = ROOT / "report" / "03_商品范围.md"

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
SCOPED_COLUMNS = SALES_COLUMNS + ["ProductScopeCategory"]
STRING_COLUMNS = ["InvoiceNo", "StockCode", "Description", "Country"]
READ_DTYPES = {name: "string" for name in STRING_COLUMNS} | {"CustomerID": "Int64"}

EXPECTED_SALES_SHA256 = "757C1F7E105D778CCBED1FB03BB2D4AA7BA158118AA6F5A9C5FF5CDDB56327F9"
STANDARD_PRODUCT_CATEGORY = "standard_product_sku"

# 仅对非 ^\d{5} 的例外代码显式映射：code -> (分类, 是否进入商品需求, 业务理由)
SCOPE_OVERRIDES = {
    "DOT": (
        "logistics_service",
        False,
        "DOTCOM POSTAGE；邮费，不是商品需求，也无库存可补",
    ),
    "POST": (
        "logistics_service",
        False,
        "POSTAGE；邮费，不是商品需求",
    ),
    "C2": (
        "logistics_service",
        False,
        "CARRIAGE；运费，不是商品需求",
    ),
    "M": (
        "manual_adjustment",
        False,
        "Manual；人工调整/录入，不是可补货 SKU",
    ),
    "m": (
        "manual_adjustment",
        False,
        "Manual 小写代码；人工调整，与 M 同等处理",
    ),
    "AMAZONFEE": (
        "marketplace_fee",
        False,
        "AMAZON FEE；平台费用，不是商品销售",
    ),
    "BANK CHARGES": (
        "bank_charge",
        False,
        "Bank Charges；银行费用，不是商品销售",
    ),
    "gift_0001_10": (
        "gift_voucher",
        False,
        "面值 10 的 Dotcomgiftshop 礼品券；非实物库存",
    ),
    "gift_0001_20": (
        "gift_voucher",
        False,
        "面值 20 的 Dotcomgiftshop 礼品券；非实物库存",
    ),
    "gift_0001_30": (
        "gift_voucher",
        False,
        "面值 30 的 Dotcomgiftshop 礼品券；非实物库存",
    ),
    "gift_0001_40": (
        "gift_voucher",
        False,
        "面值 40 的 Dotcomgiftshop 礼品券；非实物库存",
    ),
    "gift_0001_50": (
        "gift_voucher",
        False,
        "面值 50 的 Dotcomgiftshop 礼品券；非实物库存",
    ),
    "S": (
        "sample",
        False,
        "SAMPLES；样品描述，无法映射到具体可补货商品",
    ),
    "PADS": (
        "placeholder_amount",
        False,
        "PADS TO MATCH ALL CUSHIONS；单价 0.001、3 行合计 0.003，占位/异常价，暂不纳入 SKU 需求",
    ),
    "DCGSSBOY": (
        "dcgs_physical_product",
        True,
        "BOYS PARTY BAG；明确的实体商品，保留为特殊编码 SKU",
    ),
    "DCGSSGIRL": (
        "dcgs_physical_product",
        True,
        "GIRLS PARTY BAG；明确的实体商品，保留为特殊编码 SKU",
    ),
    "DCGS0076": (
        "dcgs_physical_product",
        True,
        "SUNJAR LED NIGHT LIGHT；明确的实体商品，保留",
    ),
    "DCGS0004": (
        "dcgs_physical_product",
        True,
        "HAYNES CAMPER SHOULDER BAG；明确的实体商品，保留",
    ),
    "DCGS0069": (
        "dcgs_physical_product",
        True,
        "OOH LA LA DOGS COLLAR；明确的实体商品，保留",
    ),
    "DCGS0070": (
        "dcgs_physical_product",
        True,
        "CAMOUFLAGE DOG COLLAR；明确的实体商品，保留",
    ),
    "DCGS0003": (
        "dcgs_physical_product",
        True,
        "BOXED GLASS ASHTRAY；明确的实体商品，保留",
    ),
}

CATEGORY_ORDER = [
    "logistics_service",
    "manual_adjustment",
    "marketplace_fee",
    "bank_charge",
    "gift_voucher",
    "sample",
    "placeholder_amount",
    "dcgs_physical_product",
]

EXPECTED = {
    "sales_rows": 530103,
    "sales_amount_3dp": 10655622.484,
    "sales_quantity": 5588375,
    "sales_duplicate_rows": 5226,
    "nonstandard_codes": 21,
    "nonstandard_rows": 2378,
    "nonstandard_amount_3dp": 384587.873,
    "keep_codes": 7,
    "exclude_codes": 14,
    "product_rows": 527758,
    "product_amount_3dp": 10271433.06,
    "product_quantity": 5577100,
    "product_codes": 3907,
    "product_duplicate_rows": 5221,
    "standard_rows": 527725,
    "standard_amount_3dp": 10271034.61,
    "standard_codes": 3900,
    "dcgs_rows": 33,
    "dcgs_amount_2dp": 398.45,
    "nonproduct_rows": 2345,
    "nonproduct_amount_3dp": 384189.424,
    "nonproduct_quantity": 11275,
    "nonproduct_codes": 14,
    "nonproduct_duplicate_rows": 5,
}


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


def amount2(value: float) -> float:
    result = round(float(value), 2)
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


def fmt_money(value: float) -> str:
    return f"{float(value):,.2f}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not SALES_PATH.exists():
        raise FileNotFoundError(f"找不到上一步销售事实表：{SALES_PATH}")

    started_at = utc_now()
    input_hash_before = sha256_file(SALES_PATH)
    if input_hash_before != EXPECTED_SALES_SHA256:
        raise RuntimeError(
            "sales_fact.csv 的 SHA-256 与上一步 manifest 不一致，停止以免作用在未知数据上。\n"
            f"expected={EXPECTED_SALES_SHA256}\nobserved={input_hash_before}"
        )

    sales = pd.read_csv(
        SALES_PATH,
        dtype=READ_DTYPES,
        parse_dates=["InvoiceDate"],
    )
    checks: list[dict] = []
    add_check(checks, "input_sales_sha256", input_hash_before == EXPECTED_SALES_SHA256, input_hash_before)
    add_check(
        checks,
        "input_sales_shape",
        list(sales.columns) == SALES_COLUMNS and len(sales) == EXPECTED["sales_rows"],
        {"rows": len(sales), "columns": list(sales.columns)},
    )

    standard_mask = sales["StockCode"].str.match(r"^\d{5}", na=False)
    nonstandard = sales.loc[~standard_mask].copy()
    nonstandard_codes = sorted(nonstandard["StockCode"].dropna().unique().tolist())
    mapping_codes = sorted(SCOPE_OVERRIDES)
    add_check(
        checks,
        "mapping_covers_all_nonstandard_codes",
        nonstandard_codes == mapping_codes
        and len(nonstandard_codes) == EXPECTED["nonstandard_codes"],
        {"sales_nonstandard_codes": nonstandard_codes, "mapping_codes": mapping_codes},
    )
    if nonstandard_codes != mapping_codes:
        raise RuntimeError(
            "非标准 StockCode 与显式映射不完全一致，必须先补充业务分类。\n"
            f"sales_only={sorted(set(nonstandard_codes) - set(mapping_codes))}\n"
            f"mapping_only={sorted(set(mapping_codes) - set(nonstandard_codes))}"
        )

    keep_codes = sorted(code for code, item in SCOPE_OVERRIDES.items() if item[1])
    exclude_codes = sorted(code for code, item in SCOPE_OVERRIDES.items() if not item[1])
    include_category = {
        code: item[0] for code, item in SCOPE_OVERRIDES.items() if item[1]
    }
    category_order_index = {name: i for i, name in enumerate(CATEGORY_ORDER)}

    # ---------- 1. 21 个例外代码的逐码审计表 ----------
    def describe(series: pd.Series) -> str:
        counts = series.dropna().astype(str).value_counts()
        return " | ".join(str(x) for x in counts.index[:3])

    grouped = (
        nonstandard.groupby("StockCode", sort=False)
        .agg(
            SalesRows=("StockCode", "size"),
            DistinctInvoices=("InvoiceNo", "nunique"),
            SalesQuantity=("Quantity", "sum"),
            SalesAmount=("LineAmount", "sum"),
            ObservedDescription=("Description", describe),
        )
        .reset_index()
    )
    grouped["StockCode"] = grouped["StockCode"].astype("string")
    mapping_rows = []
    for _, source_row in grouped.iterrows():
        code = str(source_row["StockCode"])
        category, include, reason = SCOPE_OVERRIDES[code]
        mapping_rows.append(
            {
                "StockCode": code,
                "ScopeCategory": category,
                "IncludeInProductDemand": bool(include),
                "SalesRows": int(source_row["SalesRows"]),
                "DistinctInvoices": int(source_row["DistinctInvoices"]),
                "SalesQuantity": int(source_row["SalesQuantity"]),
                "SalesAmount": amount3(source_row["SalesAmount"]),
                "ObservedDescription": str(source_row["ObservedDescription"]),
                "Reason": reason,
            }
        )
    mapping = pd.DataFrame(mapping_rows)
    mapping["_category_order"] = mapping["ScopeCategory"].map(category_order_index)
    mapping = (
        mapping.sort_values(
            ["IncludeInProductDemand", "_category_order", "SalesAmount", "StockCode"],
            ascending=[False, True, False, True],
        )
        .drop(columns="_category_order")
        .reset_index(drop=True)
    )
    mapping = mapping[
        [
            "StockCode",
            "ScopeCategory",
            "IncludeInProductDemand",
            "SalesRows",
            "DistinctInvoices",
            "SalesQuantity",
            "SalesAmount",
            "ObservedDescription",
            "Reason",
        ]
    ]
    mapping["IncludeInProductDemand"] = mapping["IncludeInProductDemand"].astype(bool)

    # ---------- 2. 对 sales_fact 逐行套范围规则 ----------
    product_mask = standard_mask | sales["StockCode"].isin(keep_codes)
    scope_category = pd.Series(
        STANDARD_PRODUCT_CATEGORY, index=sales.index, dtype="string"
    )
    for code, item in SCOPE_OVERRIDES.items():
        scope_category.loc[sales["StockCode"].eq(code)] = item[0]

    scoped = sales.copy()
    scoped["ProductScopeCategory"] = scope_category
    product = scoped.loc[product_mask, SCOPED_COLUMNS].copy().reset_index(drop=True)
    non_product = (
        scoped.loc[~product_mask, SCOPED_COLUMNS].copy().reset_index(drop=True)
    )

    # ---------- 3. 指标与分类分布 ----------
    sales_amount_3dp = amount3(sales["LineAmount"].sum())
    product_amount_3dp = amount3(product["LineAmount"].sum())
    nonproduct_amount_3dp = amount3(non_product["LineAmount"].sum())
    nonstandard_amount_3dp = amount3(nonstandard["LineAmount"].sum())

    category_breakdown = []
    for category in [STANDARD_PRODUCT_CATEGORY] + CATEGORY_ORDER:
        part = scoped.loc[scoped["ProductScopeCategory"].eq(category)]
        codes = sorted(part["StockCode"].unique().tolist())
        included = category in {STANDARD_PRODUCT_CATEGORY, "dcgs_physical_product"}
        category_breakdown.append(
            {
                "category": category,
                "include_in_product_demand": included,
                "code_count": len(codes),
                "codes": codes if category != STANDARD_PRODUCT_CATEGORY else None,
                "rows": len(part),
                "quantity": int(part["Quantity"].sum()),
                "line_amount_3dp": amount3(part["LineAmount"].sum()),
                "line_amount_2dp": amount2(part["LineAmount"].sum()),
                "later_duplicate_rows": int(part["IsExactDuplicate"].sum()),
            }
        )

    product_metrics = {
        "rows": len(product),
        "row_share_of_sales_fact_pct": round(len(product) / len(sales) * 100, 4),
        "line_amount_3dp": product_amount_3dp,
        "line_amount_2dp": amount2(product["LineAmount"].sum()),
        "total_quantity": int(product["Quantity"].sum()),
        "distinct_invoices": int(product["InvoiceNo"].nunique()),
        "distinct_stock_codes": int(product["StockCode"].nunique()),
        "later_duplicate_rows": int(product["IsExactDuplicate"].sum()),
    }
    non_product_metrics = {
        "rows": len(non_product),
        "row_share_of_sales_fact_pct": round(len(non_product) / len(sales) * 100, 4),
        "line_amount_3dp": nonproduct_amount_3dp,
        "line_amount_2dp": amount2(non_product["LineAmount"].sum()),
        "total_quantity": int(non_product["Quantity"].sum()),
        "distinct_invoices": int(non_product["InvoiceNo"].nunique()),
        "distinct_stock_codes": int(non_product["StockCode"].nunique()),
        "later_duplicate_rows": int(non_product["IsExactDuplicate"].sum()),
    }

    # ---------- 4. 质量校验 ----------
    add_check(
        checks,
        "input_sales_reconciles_previous_step",
        len(sales) == EXPECTED["sales_rows"]
        and sales_amount_3dp == EXPECTED["sales_amount_3dp"]
        and int(sales["Quantity"].sum()) == EXPECTED["sales_quantity"]
        and int(sales["IsExactDuplicate"].sum()) == EXPECTED["sales_duplicate_rows"],
        {
            "rows": len(sales),
            "line_amount_3dp": sales_amount_3dp,
            "quantity": int(sales["Quantity"].sum()),
            "duplicate_rows": int(sales["IsExactDuplicate"].sum()),
        },
    )
    add_check(
        checks,
        "mapping_counts",
        len(mapping) == EXPECTED["nonstandard_codes"]
        and int(mapping["SalesRows"].sum()) == EXPECTED["nonstandard_rows"]
        and abs(amount3(mapping["SalesAmount"].sum()) - EXPECTED["nonstandard_amount_3dp"]) <= 0.0015
        and abs(nonstandard_amount_3dp - EXPECTED["nonstandard_amount_3dp"]) <= 0.0015
        and int(mapping["IncludeInProductDemand"].sum()) == EXPECTED["keep_codes"]
        and int((~mapping["IncludeInProductDemand"]).sum()) == EXPECTED["exclude_codes"],
        {
            "mapped_codes": len(mapping),
            "mapped_rows": int(mapping["SalesRows"].sum()),
            "mapped_amount_3dp": amount3(mapping["SalesAmount"].sum()),
            "nonstandard_amount_3dp": nonstandard_amount_3dp,
            "keep_codes": int(mapping["IncludeInProductDemand"].sum()),
            "exclude_codes": int((~mapping["IncludeInProductDemand"]).sum()),
        },
    )
    add_check(
        checks,
        "mapping_metrics_match_sales",
        all(
            int(mapping.loc[mapping["StockCode"].eq(code), "SalesRows"].iloc[0])
            == int(nonstandard.loc[nonstandard["StockCode"].eq(code)].shape[0])
            for code in mapping_codes
        ),
        "每个映射码的行数与 sales_fact 实际分组一致",
    )
    add_check(
        checks,
        "include_rule",
        product_mask.equals(standard_mask | sales["StockCode"].isin(keep_codes)),
        f"include = 五位数字开头 OR StockCode in {keep_codes}",
    )
    add_check(
        checks,
        "all_sales_rows_scoped_exactly_once",
        len(product) + len(non_product) == len(sales)
        and int(product["SourceRowID"].nunique()) + int(non_product["SourceRowID"].nunique()) == len(sales)
        and set(product["SourceRowID"]).isdisjoint(set(non_product["SourceRowID"]))
        and set(product["SourceRowID"]) | set(non_product["SourceRowID"]) == set(sales["SourceRowID"]),
        {"product": len(product), "non_product": len(non_product), "sum": len(product) + len(non_product), "sales_fact": len(sales)},
    )
    add_check(
        checks,
        "product_counts",
        len(product) == EXPECTED["product_rows"]
        and int(product["Quantity"].sum()) == EXPECTED["product_quantity"]
        and int(product["StockCode"].nunique()) == EXPECTED["product_codes"]
        and int(product["IsExactDuplicate"].sum()) == EXPECTED["product_duplicate_rows"]
        and abs(product_amount_3dp - EXPECTED["product_amount_3dp"]) <= 0.0015,
        {
            "rows": len(product),
            "quantity": int(product["Quantity"].sum()),
            "codes": int(product["StockCode"].nunique()),
            "duplicate_rows": int(product["IsExactDuplicate"].sum()),
            "line_amount_3dp": product_amount_3dp,
        },
    )
    add_check(
        checks,
        "standard_and_dcgs_mix",
        int(standard_mask.sum()) == EXPECTED["standard_rows"]
        and abs(amount3(sales.loc[standard_mask, "LineAmount"].sum()) - EXPECTED["standard_amount_3dp"]) <= 0.0015
        and int(sales.loc[standard_mask, "StockCode"].nunique()) == EXPECTED["standard_codes"]
        and int(product["StockCode"].isin(keep_codes).sum()) == EXPECTED["dcgs_rows"]
        and amount2(product.loc[product["StockCode"].isin(keep_codes), "LineAmount"].sum()) == EXPECTED["dcgs_amount_2dp"],
        {
            "standard_rows": int(standard_mask.sum()),
            "standard_amount_3dp": amount3(sales.loc[standard_mask, "LineAmount"].sum()),
            "standard_codes": int(sales.loc[standard_mask, "StockCode"].nunique()),
            "dcgs_rows_in_product": int(product["StockCode"].isin(keep_codes).sum()),
            "dcgs_amount_2dp": amount2(product.loc[product["StockCode"].isin(keep_codes), "LineAmount"].sum()),
        },
    )
    add_check(
        checks,
        "nonproduct_counts",
        len(non_product) == EXPECTED["nonproduct_rows"]
        and int(non_product["Quantity"].sum()) == EXPECTED["nonproduct_quantity"]
        and int(non_product["StockCode"].nunique()) == EXPECTED["nonproduct_codes"]
        and int(non_product["IsExactDuplicate"].sum()) == EXPECTED["nonproduct_duplicate_rows"]
        and abs(nonproduct_amount_3dp - EXPECTED["nonproduct_amount_3dp"]) <= 0.0015,
        {
            "rows": len(non_product),
            "quantity": int(non_product["Quantity"].sum()),
            "codes": int(non_product["StockCode"].nunique()),
            "duplicate_rows": int(non_product["IsExactDuplicate"].sum()),
            "line_amount_3dp": nonproduct_amount_3dp,
        },
    )
    add_check(
        checks,
        "no_excluded_code_in_product",
        not bool(product["StockCode"].isin(exclude_codes).any())
        and all(code in set(product["StockCode"]) for code in keep_codes),
        "被剔除的 14 个码完全不在商品表；7 个 DCGS 码均保留。",
    )
    add_check(
        checks,
        "no_standard_code_in_nonproduct",
        not bool(non_product["StockCode"].str.match(r"^\d{5}", na=False).any()),
        "五位数字开头的标准商品码全部保留在商品表。",
    )
    add_check(
        checks,
        "amount_reconciles",
        abs(amount3(product_amount_3dp + nonproduct_amount_3dp) - sales_amount_3dp) <= 0.0015
        and abs(amount3(nonstandard_amount_3dp + amount3(sales.loc[standard_mask, "LineAmount"].sum())) - sales_amount_3dp) <= 0.0015,
        {"sales_fact": sales_amount_3dp, "product": product_amount_3dp, "non_product": nonproduct_amount_3dp, "standard_plus_nonstandard": amount3(nonstandard_amount_3dp + amount3(sales.loc[standard_mask, "LineAmount"].sum()))},
    )
    add_check(
        checks,
        "duplicate_flags_preserved",
        int(product["IsExactDuplicate"].sum()) + int(non_product["IsExactDuplicate"].sum())
        == int(sales["IsExactDuplicate"].sum()),
        {"sales_fact": int(sales["IsExactDuplicate"].sum()), "product": int(product["IsExactDuplicate"].sum()), "non_product": int(non_product["IsExactDuplicate"].sum())},
    )
    add_check(
        checks,
        "category_values_complete",
        bool(scoped["ProductScopeCategory"].notna().all())
        and scoped["ProductScopeCategory"].nunique() == len([STANDARD_PRODUCT_CATEGORY] + CATEGORY_ORDER)
        and sum(item["rows"] for item in category_breakdown) == len(sales)
        and abs(amount3(sum(item["line_amount_3dp"] for item in category_breakdown)) - sales_amount_3dp) <= 0.0015,
        {"category_count": int(scoped["ProductScopeCategory"].nunique()), "rows_sum": sum(item["rows"] for item in category_breakdown)},
    )

    failed_before_write = [item["id"] for item in checks if not item["passed"]]
    if failed_before_write:
        raise RuntimeError(f"写入前质量校验未通过：{failed_before_write}")

    # ---------- 5. 落盘 + 回读校验 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(mapping, MAPPING_PATH)
    atomic_write_csv(product, PRODUCT_PATH)
    atomic_write_csv(non_product, NON_PRODUCT_PATH)

    read_mapping = pd.read_csv(MAPPING_PATH, dtype={"StockCode": "string"})
    read_product = pd.read_csv(
        PRODUCT_PATH,
        dtype={name: "string" for name in STRING_COLUMNS},
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "LineAmount", "IsExactDuplicate", "ProductScopeCategory"],
    )
    read_non_product = pd.read_csv(
        NON_PRODUCT_PATH,
        dtype={name: "string" for name in STRING_COLUMNS},
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "LineAmount", "IsExactDuplicate", "ProductScopeCategory"],
    )
    read_ids = pd.concat(
        [read_product["SourceRowID"], read_non_product["SourceRowID"]],
        ignore_index=True,
    )
    add_check(
        checks,
        "csv_readback_rows_keys_categories",
        len(read_mapping) == len(mapping)
        and read_mapping["StockCode"].nunique() == EXPECTED["nonstandard_codes"]
        and int(read_mapping["IncludeInProductDemand"].sum()) == EXPECTED["keep_codes"]
        and len(read_product) == len(product)
        and len(read_non_product) == len(non_product)
        and len(read_ids) == len(sales)
        and read_ids.is_unique
        and set(read_ids) == set(sales["SourceRowID"])
        and bool(read_product["ProductScopeCategory"].notna().all())
        and bool(read_non_product["ProductScopeCategory"].notna().all()),
        {"mapping_rows": len(read_mapping), "product_rows": len(read_product), "non_product_rows": len(read_non_product), "unique_source_ids": int(read_ids.nunique())},
    )
    add_check(
        checks,
        "csv_readback_amounts_and_rules",
        abs(amount3(read_product["LineAmount"].sum()) - product_amount_3dp) <= 0.0015
        and abs(amount3(read_non_product["LineAmount"].sum()) - nonproduct_amount_3dp) <= 0.0015
        and int(read_product["IsExactDuplicate"].sum()) == EXPECTED["product_duplicate_rows"]
        and not bool(read_product["StockCode"].isin(exclude_codes).any())
        and set(read_product.loc[~read_product["StockCode"].str.match(r"^\d{5}", na=False), "StockCode"]) == set(keep_codes),
        {"product_amount_3dp": amount3(read_product["LineAmount"].sum()), "non_product_amount_3dp": amount3(read_non_product["LineAmount"].sum()), "product_duplicate_rows": int(read_product["IsExactDuplicate"].sum())},
    )
    input_hash_after = sha256_file(SALES_PATH)
    add_check(
        checks,
        "input_sales_unchanged",
        input_hash_before == input_hash_after == EXPECTED_SALES_SHA256,
        {"before": input_hash_before, "after": input_hash_after},
    )

    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"回读校验未通过：{failed}")

    # ---------- 6. JSON 汇总 + 中文日志 + 清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "03_sku_scope.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "input_path": SALES_PATH.relative_to(ROOT).as_posix(),
        "input_rows": len(sales),
        "input_sha256": input_hash_after,
        "input_unchanged": input_hash_before == input_hash_after,
    }
    rules = {
        "default_include": r"StockCode 以五位数字开头 ^\d{5} -> 实体商品标准 SKU（本数据集 3,900 个代码）",
        "exception_include": "非标准码仅保留 DCGSSBOY、DCGSSGIRL、DCGS0076、DCGS0004、DCGS0069、DCGS0070、DCGS0003（7 个，描述为实体商品）",
        "exception_exclude": "其余 14 个非标准码按业务含义排除：物流/费用/人工调整/礼品券/样品/占位异常",
        "fallback": "任何未映射的非标准码直接报错，不静默默认保留或删除。",
        "duplicates": "继承 sales_fact 全部行与 IsExactDuplicate，不去重、不改写原始行金额。",
        "scope": "本步骤只划分商品范围；尚未计算 ABC-XYZ、需求预测、安全库存/ROP 或 SQL。",
    }
    summary = {
        "metadata": metadata,
        "rules": rules,
        "reconciliation": {
            "sales_fact_rows": len(sales),
            "product_rows": len(product),
            "non_product_rows": len(non_product),
            "rows_sum": len(product) + len(non_product),
            "rows_reconcile": len(product) + len(non_product) == len(sales),
            "sales_fact_amount_3dp": sales_amount_3dp,
            "product_amount_3dp": product_amount_3dp,
            "non_product_amount_3dp": nonproduct_amount_3dp,
            "amount_sum_3dp": amount3(product_amount_3dp + nonproduct_amount_3dp),
            "amount_reconcile": abs(amount3(product_amount_3dp + nonproduct_amount_3dp) - sales_amount_3dp) <= 0.0015,
            "sales_fact_amount_2dp": amount2(sales["LineAmount"].sum()),
            "product_amount_2dp": amount2(product["LineAmount"].sum()),
            "non_product_amount_2dp": amount2(non_product["LineAmount"].sum()),
        },
        "mapping": {
            "path": MAPPING_PATH.relative_to(ROOT).as_posix(),
            "codes": len(mapping),
            "include_codes": keep_codes,
            "exclude_codes": exclude_codes,
            "nonstandard_rows": int(mapping["SalesRows"].sum()),
            "nonstandard_amount_3dp": amount3(nonstandard["LineAmount"].sum()),
            "nonstandard_amount_2dp": amount2(nonstandard["LineAmount"].sum()),
        },
        "product_metrics": product_metrics,
        "non_product_metrics": non_product_metrics,
        "category_breakdown": category_breakdown,
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }

    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary, mapping)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (MAPPING_PATH, len(mapping)),
        (PRODUCT_PATH, len(product)),
        (NON_PRODUCT_PATH, len(non_product)),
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
            "path": SALES_PATH.relative_to(ROOT).as_posix(),
            "bytes": SALES_PATH.stat().st_size,
            "sha256": input_hash_after,
            "rows": len(sales),
        },
        "outputs": manifest_outputs,
        "note": "sku_scope_manifest.json 不列自身哈希。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"商品范围划分完成：sales_fact {len(sales):,} 行 → 实体商品 {len(product):,} 行 + 非商品 {len(non_product):,} 行")
    print(f"实体商品金额：{fmt_money(product['LineAmount'].sum())}；非商品金额：{fmt_money(non_product['LineAmount'].sum())}")
    print("映射：21 个例外码；保留 7 个 DCGS 实体商品码，剔除 14 个服务/费用/礼品券/样品/占位码")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入 sales_fact 未改")
    print(f"商品销售表：{PRODUCT_PATH}")
    print(f"日志：{REPORT_PATH}")


def build_markdown(summary: dict, mapping: pd.DataFrame) -> str:
    meta = summary["metadata"]
    rec = summary["reconciliation"]
    prod = summary["product_metrics"]
    non = summary["non_product_metrics"]
    quality = summary["quality_summary"]
    mapping_info = summary["mapping"]

    lines = [
        "# 03｜Online Retail 商品范围划分",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 输入：`{meta['input_path']}`，{meta['input_rows']:,} 行；SHA-256 `{meta['input_sha256']}`",
        f"- 输入未被改写：**{meta['input_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 为什么要单独做这一步",
        "",
        "ABC-XYZ、需求预测、安全库存/ROP 的对象必须是**可补货的实体商品 SKU**，而不是发票上的所有正向金额行。",
        "直接把 `sales_fact` 全表当商品需求，会把邮费、人工调整、手续费、礼品券当成商品；按“非五位数字开头”一刀切，又会错删明确是实体商品的 DCGS 编码。",
        "所以这一步按业务含义逐码映射，不按代码格式盲删。",
        "",
        "## 2. 规则（可执行、可审计）",
        "",
        "1. **默认实体商品**：`StockCode` 以五位数字开头（`^\\d{5}`），本数据集共 3,900 个代码、"
        f"{rec['sales_fact_rows'] - mapping_info['nonstandard_rows']:,} 行。此规则指代码格式，不把邮费/手工码列为标准商品。",
        "2. **非标准码例外保留**：7 个 DCGS 代码有明确实体商品描述，保留为特殊编码 SKU。",
        "3. **非标准码例外剔除**：其余 14 个代码按业务性质剔除，放入独立审计表。",
        "4. **未映射非标准码直接报错**：将来数据出现新非标准码不会静默进入或静默消失，必须补业务分类。",
        "5. **重复行处理不变**：继承 `sales_fact` 的 `IsExactDuplicate`，本步不去重；行金额沿用上一步。",
        "",
        "## 3. 21 个非标准 StockCode 的逐码分类",
        "",
        "| StockCode | 看到的描述 | 分类 | 进入商品需求 | 行数 | 金额 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in mapping.itertuples(index=False):
        lines.append(
            f"| `{row.StockCode}` | {row.ObservedDescription} | `{row.ScopeCategory}` | "
            f"{'是' if row.IncludeInProductDemand else '否'} | {int(row.SalesRows):,} | {fmt_money(row.SalesAmount)} |"
        )
    lines += [
        "",
        "业务理由全文见 `data/cleaned/stockcode_scope_map.csv` 的 `Reason` 列。",
        "",
        "### 3.1 分类汇总",
        "",
        "| ProductScopeCategory | 是否进入商品需求 | 代码数 | 行数 | 数量 | 金额 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in summary["category_breakdown"]:
        lines.append(
            f"| `{item['category']}` | {'是' if item['include_in_product_demand'] else '否'} | "
            f"{item['code_count']:,} | {item['rows']:,} | {item['quantity']:,} | {fmt_money(item['line_amount_2dp'])} |"
        )
    lines += [
        "",
        "DCGS 7 个实体商品码共 33 行、398.45；金额不大，但它们是实体商品，不能因代码格式被误删。"
        "非商品中最大的是邮费/运费（DOT、POST、C2）和人工调整、平台费；它们不是库存需求。",
        "",
        "## 4. 与 sales_fact 的行数与金额对账",
        "",
        "| 口径 | 行数 | 金额（3 位精度） | 说明 |",
        "|---|---:|---:|---|",
        f"| `sales_fact` 全部有效销售 | {rec['sales_fact_rows']:,} | {rec['sales_fact_amount_3dp']:,.3f} | 上一步主表 |",
        f"| `sales_product` 实体商品 | **{rec['product_rows']:,}** | **{rec['product_amount_3dp']:,.3f}** | 下一步 ABC-XYZ 的输入 |",
        f"| `sales_non_product` 非商品/异常 | {rec['non_product_rows']:,} | {rec['non_product_amount_3dp']:,.3f} | 独立审计，不混入 SKU 需求 |",
        f"| 合计 | {rec['rows_sum']:,} | {rec['amount_sum_3dp']:,.3f} | 对账：{rec['rows_reconcile']} / {rec['amount_reconcile']} |",
        "",
        "金额展示到 2 位时：实体商品 **{0}**，非商品 **{1}**；两者合计 **{2}**。".format(
            fmt_money(rec["product_amount_2dp"]),
            fmt_money(rec["non_product_amount_2dp"]),
            fmt_money(rec["sales_fact_amount_2dp"]),
        ),
        "",
        f"- 实体商品表：唯一发票号 {prod['distinct_invoices']:,}；StockCode {prod['distinct_stock_codes']:,} 个；"
        f"数量 {prod['total_quantity']:,}；保留重复标记 {prod['later_duplicate_rows']:,} 行。",
        f"- 非商品表：唯一发票号 {non['distinct_invoices']:,}；StockCode {non['distinct_stock_codes']} 个；"
        f"数量 {non['total_quantity']:,}；保留重复标记 {non['later_duplicate_rows']:,} 行。",
        f"- 重复标记合计：{prod['later_duplicate_rows'] + non['later_duplicate_rows']:,} = sales_fact 的 5,226 行，未丢失。",
        "",
        "## 5. 产出与用途",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/stockcode_scope_map.csv` | 21 个非标准码：分类、是否纳入商品、业务理由、行数/金额 |",
        "| `data/cleaned/sales_product.csv` | 只含实体商品的行级明细（含 DCGS 保留码、重复标记） |",
        "| `data/cleaned/sales_non_product.csv` | 被排除的非商品/异常行，带分类，供审计 |",
        "| `data/cleaned/sku_scope_summary.json` | 机器可读汇总、分类分布、质量校验 |",
        "| `data/cleaned/sku_scope_manifest.json` | 本步骤输入/输出 SHA-256、字节数、行数 |",
        "",
        "## 6. 下一步",
        "",
        "下一步才做 **ABC 分类**：先把 `sales_product` 按 SKU 聚合，再按金额贡献排序、计算累计占比并切 A/B/C。"
        "XYZ 要在 ABC 后单独按每个 SKU 的时间需求波动计算，不能现在就把金额和波动混在一起。",
        "",
        "复现：`python 03_sku_scope.py`（先确保上一步 `02_clean.py` 已生成并通过校验）。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
