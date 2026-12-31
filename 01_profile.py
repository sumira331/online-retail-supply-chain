#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""01｜Online Retail 原始数据只读体检。

本脚本不修改原始工作簿，只生成：
  - data/profile/profile_summary.json
  - report/01_数据体检.md

运行：
  python 01_profile.py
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
PROFILE_DIR = ROOT / "data" / "profile"
REPORT_PATH = ROOT / "report" / "01_数据体检.md"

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
EXPECTED_SHA256 = "43465A06F2CCF7C8B5BD2892BC7DEFB52F97487934FE93B16AE4C3936424676D"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().upper()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def pct(part: int | float, total: int | float) -> float:
    return 0.0 if total == 0 else round(float(part) / float(total) * 100.0, 4)


def money(value: float) -> float:
    return round(float(value), 2)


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


def build_profile(frame: pd.DataFrame) -> dict:
    qty = frame["Quantity"]
    price = frame["UnitPrice"]
    invoice = frame["InvoiceNo"]
    description = frame["Description"]
    rows = len(frame)
    signed_amount = money((qty * price).sum())

    is_c = invoice.str.startswith("C", na=False)
    is_a = invoice.str.startswith("A", na=False)
    is_negative = qty < 0
    is_zero_qty = qty == 0
    desc_clean = description.fillna("").str.strip().str.casefold()
    is_bad_debt = (
        is_a
        & frame["StockCode"].str.strip().str.upper().eq("B")
        & desc_clean.eq("adjust bad debt")
    )

    dup_later = frame.duplicated(subset=RAW_COLUMNS, keep="first")
    dup_any = frame.duplicated(subset=RAW_COLUMNS, keep=False)

    schema = []
    for name in RAW_COLUMNS:
        non_null = int(frame[name].notna().sum())
        nulls = int(frame[name].isna().sum())
        schema.append(
            {
                "column": name,
                "dtype": str(frame[name].dtype),
                "non_null": non_null,
                "nulls": nulls,
                "null_pct": pct(nulls, rows),
                "distinct_non_null": int(frame[name].nunique(dropna=True)),
                "example": (
                    None
                    if frame[name].dropna().empty
                    else str(frame[name].dropna().iloc[0])
                ),
            }
        )

    prefix = invoice.str[:1].value_counts(sort=False)
    invoice_prefix_counts = {str(key): int(value) for key, value in prefix.items()}

    nonstandard_stock_codes = ~frame["StockCode"].str.match(r"^\d{5}", na=False)
    desc_nonnull = description.dropna()
    desc_has_edge_space = desc_nonnull != desc_nonnull.str.strip()

    negative_price = price < 0
    zero_price = price == 0

    # 这是 02_clean.py 将要执行的业务分流预览；01 本身不落事实表。
    returns_preview = (is_c | is_negative) & ~is_bad_debt
    sales_preview = (
        (~is_c)
        & (~is_bad_debt)
        & qty.gt(0)
        & price.gt(0)
    )
    excluded_preview = ~(returns_preview | sales_preview | is_bad_debt)

    profile = {
        "metadata": {
            "generated_at_utc": utc_now(),
            "script": "01_profile.py",
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "openpyxl": openpyxl.__version__,
            "input_path": RAW_PATH.relative_to(ROOT).as_posix(),
            "input_bytes": RAW_PATH.stat().st_size,
            "input_sha256": sha256_file(RAW_PATH),
            "expected_sha256": EXPECTED_SHA256,
            "sha256_matches": sha256_file(RAW_PATH) == EXPECTED_SHA256,
            "mode": "read_only_profile",
        },
        "shape": {"rows": rows, "columns": len(frame.columns)},
        "schema": schema,
        "time_coverage": {
            "min": frame["InvoiceDate"].min().isoformat(sep=" "),
            "max": frame["InvoiceDate"].max().isoformat(sep=" "),
        },
        "duplicates": {
            "definition": "all 8 raw columns exactly equal; later occurrences flagged",
            "later_duplicate_rows": int(dup_later.sum()),
            "distinct_rows": int(rows - dup_later.sum()),
            "rows_in_any_duplicate_group": int(dup_any.sum()),
            "duplicate_groups": int(
                frame.loc[dup_any].drop_duplicates(subset=RAW_COLUMNS).shape[0]
            ),
            "later_duplicate_pct_of_raw_rows": pct(int(dup_later.sum()), rows),
        },
        "missing": {
            "counts": {
                name: int(frame[name].isna().sum())
                for name in RAW_COLUMNS
                if frame[name].isna().any()
            },
            "rates_pct": {
                name: pct(int(frame[name].isna().sum()), rows)
                for name in RAW_COLUMNS
                if frame[name].isna().any()
            },
        },
        "numeric_extremes": {
            "quantity_min": int(qty.min()),
            "quantity_max": int(qty.max()),
            "unit_price_min": float(price.min()),
            "unit_price_max": float(price.max()),
            "raw_signed_line_amount": signed_amount,
        },
        "anomalies": {
            "invoice_prefix_counts": invoice_prefix_counts,
            "unique_invoices": int(invoice.nunique()),
            "unique_stock_codes": int(frame["StockCode"].nunique()),
            "unique_countries": int(frame["Country"].nunique()),
            "unique_known_customers": int(frame["CustomerID"].nunique()),
            "known_customer_rows": int(frame["CustomerID"].notna().sum()),
            "cancellation_c_rows": int(is_c.sum()),
            "cancellation_c_invoices": int(invoice.loc[is_c].nunique()),
            "cancellation_c_signed_amount": money((qty.loc[is_c] * price.loc[is_c]).sum()),
            "cancellation_c_all_negative_qty": bool(qty.loc[is_c].lt(0).all()),
            "cancellation_c_all_positive_price": bool(price.loc[is_c].gt(0).all()),
            "negative_quantity_rows": int(is_negative.sum()),
            "negative_quantity_c_rows": int((is_negative & is_c).sum()),
            "negative_quantity_non_c_rows": int((is_negative & ~is_c).sum()),
            "non_c_negative_qty_zero_price_rows": int(
                ((~is_c) & is_negative & zero_price).sum()
            ),
            "zero_quantity_rows": int(is_zero_qty.sum()),
            "nonpositive_price_rows": int((price <= 0).sum()),
            "negative_price_rows": int(negative_price.sum()),
            "zero_price_rows": int(zero_price.sum()),
            "positive_quantity_nonpositive_price_rows": int(
                ((qty > 0) & (price <= 0)).sum()
            ),
            "positive_quantity_zero_price_rows": int(
                ((qty > 0) & zero_price).sum()
            ),
            "positive_quantity_negative_price_rows": int(
                ((qty > 0) & negative_price).sum()
            ),
            "a_invoice_rows": int(is_a.sum()),
            "bad_debt_adjustment_rows": int(is_bad_debt.sum()),
            "bad_debt_positive_rows_that_pass_qty_price_filter": int(
                (is_bad_debt & qty.gt(0) & price.gt(0)).sum()
            ),
            "bad_debt_positive_amount_that_would_leak": money(
                (qty.loc[is_bad_debt & (qty > 0) & (price > 0)]
                 * price.loc[is_bad_debt & (qty > 0) & (price > 0)]).sum()
            ),
            "nonstandard_stock_code_rows": int(nonstandard_stock_codes.sum()),
            "nonstandard_stock_codes_distinct": int(
                frame.loc[nonstandard_stock_codes, "StockCode"].nunique()
            ),
            "description_missing_rows": int(description.isna().sum()),
            "description_edge_whitespace_rows": int(desc_has_edge_space.sum()),
            "customer_id_fractional_rows": int(
                (frame["CustomerID"].dropna() % 1 != 0).sum()
            ),
        },
        "routing_preview": {
            "note": "预览，供 02_clean.py 对账；以 02 实际输出和清洗日志为准。",
            "sales_fact_rows": int(sales_preview.sum()),
            "returns_fact_rows": int(returns_preview.sum()),
            "excluded_rows": int(excluded_preview.sum() + is_bad_debt.sum()),
            "excluded_detail": {
                "bad_debt_adjustments": int(is_bad_debt.sum()),
                "nonpositive_price_positive_quantity": int(excluded_preview.sum()),
            },
            "rows_reconcile": int(
                sales_preview.sum() + returns_preview.sum() + excluded_preview.sum()
                + is_bad_debt.sum()
            )
            == rows,
        },
    }
    return profile


def fmt_pct(value: float) -> str:
    return f"{value:.2f}%"


def build_markdown(profile: dict) -> str:
    meta = profile["metadata"]
    shape = profile["shape"]
    an = profile["anomalies"]
    dup = profile["duplicates"]
    extremes = profile["numeric_extremes"]
    preview = profile["routing_preview"]

    lines = [
        "# 01｜Online Retail 原始数据体检（只读）",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 输入：`{meta['input_path']}`，{meta['input_bytes']:,} 字节",
        f"- SHA-256：`{meta['input_sha256']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']} / openpyxl {meta['openpyxl']}",
        f"- 原始文件未被改写；指纹与预期一致：**{meta['sha256_matches']}**",
        "",
        "## 1. 基本盘",
        "",
        f"- 形状：**{shape['rows']:,} 行 × {shape['columns']} 列**。",
        f"- 时间：{profile['time_coverage']['min']} 至 {profile['time_coverage']['max']}。",
        f"- 发票号 {an['unique_invoices']:,} 个；商品码 {an['unique_stock_codes']:,} 个；"
        f"国家 {an['unique_countries']} 个；有 CustomerID 的客户 {an['unique_known_customers']:,} 个。",
        f"- 原始带符号行金额合计（Quantity × UnitPrice）：{extremes['raw_signed_line_amount']:,.2f}。"
        "该数混合销售、取消、坏账和零价调整，不能直接当销售额。",
        "",
        "## 2. 字段质量",
        "",
        "| 字段 | dtype | 缺失行 | 缺失率 | 非空去重值 |",
        "|---|---|---:|---:|---:|",
    ]
    for item in profile["schema"]:
        lines.append(
            f"| `{item['column']}` | `{item['dtype']}` | {item['nulls']:,} | "
            f"{fmt_pct(item['null_pct'])} | {item['distinct_non_null']:,} |"
        )
    lines += [
        "",
        "## 3. 重复行（先标记，不盲删）",
        "",
        "- 定义：8 个原始字段**完全一致**；每组第一条不标，后续副本标 `IsExactDuplicate=True`。",
        f"- 后续副本：**{dup['later_duplicate_rows']:,}** 行，占原始 {fmt_pct(dup['later_duplicate_pct_of_raw_rows'])}；"
        f"完全去重后为 {dup['distinct_rows']:,} 行。",
        f"- 落入重复组的行共 {dup['rows_in_any_duplicate_group']:,} 行，共 {dup['duplicate_groups']:,} 组。",
        "- 清洗事实表保留全部行并打标；`02_clean.py` 另做“保留全部 vs 每组仅留一条”的金额敏感性测试。",
        "",
        "## 4. 必须按业务规则分流的异常",
        "",
        "| 项目 | 行数 | 说明 |",
        "|---|---:|---|",
        f"| InvoiceNo 前缀 `C` | {an['cancellation_c_rows']:,} | {an['cancellation_c_invoices']:,} 张取消发票；全部为负数量、正单价 |",
        f"| 负数量 | {an['negative_quantity_rows']:,} | 其中 C 发票 {an['negative_quantity_c_rows']:,} 行，非 C {an['negative_quantity_non_c_rows']:,} 行 |",
        f"| 非 C 负数量且单价为 0 | {an['non_c_negative_qty_zero_price_rows']:,} | 描述含 damages / check / destroyed 等，是库存或账务调整，不是客户退款额 |",
        f"| 数量为 0 | {an['zero_quantity_rows']:,} | 原始数据无零数量行 |",
        f"| 单价 ≤ 0 | {an['nonpositive_price_rows']:,} | 负单价 {an['negative_price_rows']:,} 行；零单价 {an['zero_price_rows']:,} 行 |",
        f"| 正数量且单价 ≤ 0 | {an['positive_quantity_nonpositive_price_rows']:,} | 正数量零单价 {an['positive_quantity_zero_price_rows']:,} 行；正数量负单价 {an['positive_quantity_negative_price_rows']:,} 行 |",
        f"| InvoiceNo 前缀 `A` | {an['a_invoice_rows']:,} | 全部是 `B / Adjust bad debt` 坏账调整；其中 1 行正数量正单价，会被单纯数值过滤漏掉 |",
        f"| 非标准 StockCode | {an['nonstandard_stock_code_rows']:,} | {an['nonstandard_stock_codes_distinct']} 个不同代码，含邮费、手续费、人工调整、礼品券等；不等于全部是商品 SKU |",
        f"| Description 边缘空白 | {an['description_edge_whitespace_rows']:,} | 主要为尾部空格，保留原文，不在清洗事实表中静默改写 |",
        "",
        "## 5. 本次清洗口径预览",
        "",
        f"- `sales_fact`：排除 C、数量 ≤ 0、单价 ≤ 0，并额外剔除坏账调整，预计 **{preview['sales_fact_rows']:,}** 行。",
        f"- `returns_fact`：C 取消 + 全部负数量行单列保存，预计 **{preview['returns_fact_rows']:,}** 行，并用类型区分取消与非 C 负数量调整。",
        f"- `excluded_lines`：坏账调整 {preview['excluded_detail']['bad_debt_adjustments']} 行，"
        f"以及其余正数量非正单价行 {preview['excluded_detail']['nonpositive_price_positive_quantity']:,} 行，"
        f"合计 **{preview['excluded_rows']:,}** 行。",
        f"- 分流对账：{preview['sales_fact_rows']:,} + {preview['returns_fact_rows']:,} + {preview['excluded_rows']:,} = "
        f"{shape['rows']:,}；`rows_reconcile={preview['rows_reconcile']}`。",
        "",
        "## 6. 输出",
        "",
        "- 机器可读：`data/profile/profile_summary.json`。",
        "- 本报告：`report/01_数据体检.md`。",
        "- 下一步：`python 02_clean.py` 生成三张事实/剔除表和清洗日志。",
        "",
        "> 关键提醒：`A563185` 虽为正数量、正单价，但它是坏账调整，不是销售。"
        "若不单独剔除，会把 11,062.06 记入销售额。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"找不到原始工作簿：{RAW_PATH}")

    input_hash_before = sha256_file(RAW_PATH)
    frame = load_raw()
    profile = build_profile(frame)
    input_hash_after = sha256_file(RAW_PATH)
    profile["metadata"]["input_sha256_after_profile"] = input_hash_after
    profile["metadata"]["input_unchanged"] = input_hash_before == input_hash_after
    if not profile["metadata"]["input_unchanged"]:
        raise RuntimeError("体检前后输入 SHA-256 不一致，请检查原始文件。")

    summary_text = json.dumps(profile, ensure_ascii=False, indent=2) + "\n"
    report_text = build_markdown(profile)
    atomic_write_text(PROFILE_DIR / "profile_summary.json", summary_text)
    atomic_write_text(REPORT_PATH, report_text)

    print(f"体检完成：{profile['shape']['rows']:,} 行 × {profile['shape']['columns']} 列")
    print(f"输入 SHA-256：{profile['metadata']['input_sha256']}")
    print(f"JSON：{PROFILE_DIR / 'profile_summary.json'}")
    print(f"报告：{REPORT_PATH}")


if __name__ == "__main__":
    main()
