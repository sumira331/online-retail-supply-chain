#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""06｜C 取消与正向销售行的一对一匹配，以及取消调整需求/ABC 敏感性。

本步骤仅做诊断与情景对照，不替代前面已确认的主表，不切 XYZ 阈值。

严格匹配候选条件（同一实体商品）：
  - StockCode 相同
  - CustomerID 相同且非缺失
  - UnitPrice（保留 3 位）相同
  - 销售 Quantity == -取消 Quantity
  - 销售日期 <= 取消日期

一对一回配：在同一匹配键内，销售、取消都按时间升序；
依次为每张取消选择“取消时间之前、尚未被使用、时间最近”的一笔销售。
CustomerID 缺失、找不到先前精确销售行或候选销售已被更早取消占用，均保留为未匹配，
不做模糊配对，不强行删除。

情景（仅剔除匹配取消对应的原销售行；取消行本来就不在 sales_product 正销量里）：
  baseline      不剔除（当前毛销售口径）
  within_1h     Gap <= 1 小时
  within_24h    Gap <= 24 小时（建议作为“作废/当日撤销”候选主口径，待用户确认）
  within_7d     Gap <= 7 天
  all_strict    Gap >= 0 的所有严格匹配（最宽的取消调整上限）

输出：
  data/cleaned/cancellation_matches.csv
  data/cleaned/cancellation_unmatched.csv
  data/cleaned/cancellation_scenario_summary.csv
  data/cleaned/cancellation_scenario_sku_impact.csv
  data/cleaned/cancellation_summary.json
  data/cleaned/cancellation_manifest.json
  report/06_取消匹配与敏感性.md

运行：
  python 06_cancellation_review.py
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "cleaned"
PRODUCT_PATH = CLEAN_DIR / "sales_product.csv"
RETURNS_PATH = CLEAN_DIR / "returns_fact.csv"
ABC_PATH = CLEAN_DIR / "abc_sku.csv"
PROFILE_PATH = CLEAN_DIR / "demand_volatility_profile.csv"

MATCHES_PATH = CLEAN_DIR / "cancellation_matches.csv"
UNMATCHED_PATH = CLEAN_DIR / "cancellation_unmatched.csv"
SCENARIO_PATH = CLEAN_DIR / "cancellation_scenario_summary.csv"
IMPACT_PATH = CLEAN_DIR / "cancellation_scenario_sku_impact.csv"
SUMMARY_PATH = CLEAN_DIR / "cancellation_summary.json"
MANIFEST_PATH = CLEAN_DIR / "cancellation_manifest.json"
REPORT_PATH = ROOT / "report" / "06_取消匹配与敏感性.md"

EXPECTED_PRODUCT_SHA256 = "5F03821292E12E146450CDC32C4BD3A0297AA0D90172257C17F2C9AB6EA9546C"
EXPECTED_RETURNS_SHA256 = "403945AE449393CC3588A223CB4BA03EC147FDA9D76DBA548D215D9F8F12DEB5"
EXPECTED_ABC_SHA256 = "6726B4D8DF8F075672835C6A0474640DC269EF133F16F92755CB4FC0410AD3BE"
EXPECTED_PROFILE_SHA256 = "0F0C67F5855A4B69274B2EC24F2291DFB0C6DAF856852F30C3706A9D9EA34C93"

CLASSES = ["A", "B", "C"]
WEEKS = pd.date_range("2010-12-06", "2011-11-28", freq="7D")
WEEK_COUNT = 52

EXPECTED = {
    "c_all": 9288,
    "c_non_object_codes": 600,
    "c_product_rows": 8688,
    "c_product_abs_quantity": 271977,
    "c_product_abs_amount_3dp": 478513.71,
    "candidate_pairs": 3963,
    "candidate_cancel_rows": 2773,
    "matched_rows": 2743,
    "matched_quantity": 225019,
    "matched_amount_3dp": 388459.01,
    "missing_customer_rows": 165,
    "missing_customer_quantity": 2546,
    "missing_customer_abs_amount_3dp": 4320.85,
    "known_unmatched_rows": 5780,
    "known_unmatched_quantity": 44412,
    "known_unmatched_abs_amount_3dp": 85733.85,
    "no_prior_exact_rows": 5750,
    "candidate_exhausted_rows": 30,
    "one_hour_rows": 435,
    "one_hour_quantity": 172798,
    "one_hour_amount_3dp": 278581.77,
    "one_day_rows": 643,
    "one_day_quantity": 179926,
    "one_day_amount_3dp": 292412.74,
    "seven_day_rows": 1236,
    "seven_day_quantity": 195144,
    "seven_day_amount_3dp": 321862.76,
    "scenario_24h": {
        "removed_sale_rows": 643,
        "removed_sales_quantity_all": 179926,
        "removed_sales_amount_3dp": 292412.74,
        "remaining_sales_amount_3dp": 9979020.32,
        "abc_A_skus": 559,
        "abc_B_skus": 792,
        "abc_C_skus": 2556,
        "zero_mean_skus": 18,
        "window_demand_units": 5142529,
        "abc_class_changed_skus": 41,
    },
    "scenario_7d": {
        "removed_sale_rows": 1236,
        "removed_sales_quantity_all": 195144,
        "removed_sales_amount_3dp": 321862.76,
        "remaining_sales_amount_3dp": 9949570.30,
        "abc_A_skus": 559,
        "abc_B_skus": 792,
        "abc_C_skus": 2556,
        "zero_mean_skus": 20,
        "window_demand_units": 5127320,
        "abc_class_changed_skus": 47,
    },
    "scenario_all": {
        "removed_sale_rows": 2743,
        "removed_sales_quantity_all": 225019,
        "removed_sales_amount_3dp": 388459.01,
        "remaining_sales_amount_3dp": 9882974.05,
        "abc_A_skus": 559,
        "abc_B_skus": 792,
        "abc_C_skus": 2556,
        "zero_mean_skus": 22,
        "window_demand_units": 5097608,
        "abc_class_changed_skus": 52,
    },
}

SCENARIOS = [
    ("baseline", "不剔除（当前毛销售）", None),
    ("within_1h", "剔除严格匹配且取消≤1小时的销售", 3600),
    ("within_24h", "剔除严格匹配且取消≤24小时的销售", 24 * 3600),
    ("within_7d", "剔除严格匹配且取消≤7天的销售", 7 * 24 * 3600),
    ("all_strict", "剔除全部严格一对一匹配的销售", -1),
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


def compute_abc(sales: pd.DataFrame, all_codes: list[str], remove_ids: set[int]) -> tuple[pd.DataFrame, float]:
    frame = sales.loc[~sales["SourceRowID"].isin(remove_ids)]
    amounts = (
        frame.groupby("StockCode")["LineAmount"].sum()
        .reindex(all_codes)
        .fillna(0.0)
        .round(3)
    )
    result = pd.DataFrame({"StockCode": all_codes, "SalesAmount": amounts.to_numpy()})
    result = result.sort_values(["SalesAmount", "StockCode"], ascending=[False, True]).reset_index(drop=True)
    total = float(result["SalesAmount"].sum())
    result["ABCRank"] = np.arange(1, len(result) + 1)
    prior = result["SalesAmount"].cumsum() - result["SalesAmount"]
    result["ABCClass"] = assign_abc(prior / total)
    return result, amount3(total)


def compute_weekly_cv(
    window_sales: pd.DataFrame,
    all_codes: list[str],
    remove_ids: set[int],
) -> pd.DataFrame:
    frame = window_sales.loc[~window_sales["SourceRowID"].isin(remove_ids)]
    pivot = (
        frame.groupby(["StockCode", "WeekStart"])["Quantity"].sum()
        .unstack(fill_value=0)
        .reindex(index=all_codes, columns=WEEKS)
        .fillna(0)
        .astype("int64")
    )
    total = pivot.sum(axis=1)
    mean = pivot.mean(axis=1)
    std = pivot.std(axis=1, ddof=0)
    cv = std / mean.replace(0, float("nan"))
    return pd.DataFrame(
        {
            "StockCode": pivot.index,
            "WindowDemandUnits": total.to_numpy(),
            "ScenarioCV": cv.to_numpy(),
            "ScenarioCVStatus": np.where(total.to_numpy() > 0, "defined", "undefined_zero_mean"),
        }
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [PRODUCT_PATH, RETURNS_PATH, ABC_PATH, PROFILE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "sales_product": sha256_file(PRODUCT_PATH),
        "returns_fact": sha256_file(RETURNS_PATH),
        "abc_sku": sha256_file(ABC_PATH),
        "demand_profile": sha256_file(PROFILE_PATH),
    }
    expected_hashes = {
        "sales_product": EXPECTED_PRODUCT_SHA256,
        "returns_fact": EXPECTED_RETURNS_SHA256,
        "abc_sku": EXPECTED_ABC_SHA256,
        "demand_profile": EXPECTED_PROFILE_SHA256,
    }
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹与之前 manifest 不一致：{hashes_before}")

    sales = pd.read_csv(
        PRODUCT_PATH,
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "LineAmount", "IsExactDuplicate"],
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        parse_dates=["InvoiceDate"],
    )
    returns = pd.read_csv(
        RETURNS_PATH,
        usecols=["SourceRowID", "InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "LineAmount", "ReturnType"],
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        parse_dates=["InvoiceDate"],
    )
    abc = pd.read_csv(
        ABC_PATH,
        usecols=["ABCRank", "StockCode", "PrimaryDescription", "ABCClass"],
        dtype={"StockCode": "string", "PrimaryDescription": "string"},
    )
    profile = pd.read_csv(
        PROFILE_PATH,
        usecols=["StockCode", "CV", "CVStatus", "TotalDemand"],
        dtype={"StockCode": "string"},
    )
    checks: list[dict] = []

    # ---------- 1. 取消记录范围与匹配键 ----------
    active_codes = set(sales["StockCode"].astype(str))
    all_codes = sorted(active_codes)
    all_c = returns.loc[returns["ReturnType"].eq("cancellation")].copy()
    c_product = all_c.loc[all_c["StockCode"].isin(active_codes)].copy()
    c_out = all_c.loc[~all_c["StockCode"].isin(active_codes)].copy()

    sales["custkey"] = sales["CustomerID"].round().astype("Int64")
    sales["pricekey"] = sales["UnitPrice"].round(3)
    sales["qtykey"] = sales["Quantity"].astype("int64")
    c_product["custkey"] = c_product["CustomerID"].round().astype("Int64")
    c_product["pricekey"] = c_product["UnitPrice"].round(3)
    c_product["qtykey"] = (-c_product["Quantity"]).astype("int64")
    keys = ["StockCode", "custkey", "pricekey", "qtykey"]

    c_qty_abs = int(-c_product["Quantity"].sum())
    c_amount_abs = amount3(-c_product["LineAmount"].sum())
    add_check(
        checks,
        "input_hashes",
        hashes_before == expected_hashes,
        hashes_before,
    )
    add_check(
        checks,
        "c_product_scope",
        len(all_c) == EXPECTED["c_all"]
        and len(c_out) == EXPECTED["c_non_object_codes"]
        and len(c_product) == EXPECTED["c_product_rows"]
        and c_qty_abs == EXPECTED["c_product_abs_quantity"]
        and abs(c_amount_abs - EXPECTED["c_product_abs_amount_3dp"]) <= 0.0015
        and bool(c_product["Quantity"].lt(0).all())
        and bool(c_product["UnitPrice"].gt(0).all()),
        {"all_c": len(all_c), "outside_active_product_codes": len(c_out), "in_product": len(c_product), "abs_quantity": c_qty_abs, "abs_amount_3dp": c_amount_abs},
    )

    # 精确候选：同键、同客户非空、销售时间<=取消时间；不要求唯一。
    sales_key = sales.loc[sales["custkey"].notna(), ["SourceRowID", "InvoiceDate", *keys]].rename(
        columns={"SourceRowID": "SaleRowID", "InvoiceDate": "SaleDate"}
    )
    c_key = c_product.loc[c_product["custkey"].notna(), ["SourceRowID", "InvoiceDate", *keys]].rename(
        columns={"SourceRowID": "CancelRowID", "InvoiceDate": "CancelDate"}
    )
    candidates = c_key.merge(sales_key, on=keys, how="inner")
    candidates = candidates.loc[candidates["SaleDate"].le(candidates["CancelDate"])].copy()
    prior_counts = candidates.groupby("CancelRowID").size()
    add_check(
        checks,
        "candidate_pairs",
        len(candidates) == EXPECTED["candidate_pairs"]
        and len(prior_counts) == EXPECTED["candidate_cancel_rows"],
        {"candidate_pairs": len(candidates), "cancellations_with_prior_candidate": int(len(prior_counts)), "max_prior_candidates": int(prior_counts.max())},
    )

    # ---------- 2. 一对一时间贪心：按匹配键分组，取消按时间升序，取最近未使用的前序销售 ----------
    groups: dict[tuple, list[list]] = defaultdict(lambda: [[], []])
    for row in sales.loc[sales["custkey"].notna()].itertuples(index=False):
        key = (str(row.StockCode), int(row.custkey), float(row.pricekey), int(row.qtykey))
        groups[key][0].append((row.InvoiceDate, int(row.SourceRowID)))
    for row in c_product.loc[c_product["custkey"].notna()].itertuples(index=False):
        key = (str(row.StockCode), int(row.custkey), float(row.pricekey), int(row.qtykey))
        groups[key][1].append((row.InvoiceDate, int(row.SourceRowID)))
    for sale_list, _ in groups.values():
        sale_list.sort(key=lambda x: (x[0], x[1]))

    pairs: list[tuple[int, int]] = []
    for _, (sale_list, cancel_list) in groups.items():
        if not cancel_list:
            continue
        cancel_list.sort(key=lambda x: (x[0], x[1]))
        sale_times = [x[0] for x in sale_list]
        used: set[int] = set()
        for cancel_time, cancel_id in cancel_list:
            j = bisect.bisect_right(sale_times, cancel_time) - 1
            while j >= 0 and j in used:
                j -= 1
            if j >= 0:
                used.add(j)
                pairs.append((cancel_id, sale_list[j][1]))
    pair_frame = pd.DataFrame(pairs, columns=["CancelRowID", "SaleRowID"])
    if pair_frame["CancelRowID"].duplicated().any() or pair_frame["SaleRowID"].duplicated().any():
        raise RuntimeError("一对一回配出现重复使用")

    sales_by_id = sales.set_index("SourceRowID")
    cancel_by_id = c_product.set_index("SourceRowID")
    desc_map = abc.set_index("StockCode")["PrimaryDescription"]
    match_rows = []
    for cancel_id, sale_id in pair_frame.itertuples(index=False, name=None):
        cancel_row = cancel_by_id.loc[cancel_id]
        sale_row = sales_by_id.loc[sale_id]
        gap_seconds = float((cancel_row["InvoiceDate"] - sale_row["InvoiceDate"]).total_seconds())
        match_rows.append(
            {
                "StockCode": str(cancel_row["StockCode"]),
                "PrimaryDescription": str(desc_map.loc[str(cancel_row["StockCode"])]),
                "CustomerID": int(cancel_row["CustomerID"]),
                "UnitPrice": round(float(cancel_row["UnitPrice"]), 3),
                "MatchedQuantity": int(-cancel_row["Quantity"]),
                "MatchedAmount3dp": amount3(sale_row["LineAmount"]),
                "SaleSourceRowID": int(sale_id),
                "SaleInvoiceNo": str(sale_row["InvoiceNo"]),
                "SaleDateTime": sale_row["InvoiceDate"],
                "CancelSourceRowID": int(cancel_id),
                "CancelInvoiceNo": str(cancel_row["InvoiceNo"]),
                "CancelDateTime": cancel_row["InvoiceDate"],
                "GapSeconds": gap_seconds,
                "GapHours": round(gap_seconds / 3600.0, 4),
                "GapDays": round(gap_seconds / 86400.0, 4),
                "Within1h": gap_seconds <= 3600,
                "Within24h": gap_seconds <= 86400,
                "Within7d": gap_seconds <= 7 * 86400,
                "SaleWasExactDuplicate": bool(sale_row["IsExactDuplicate"]),
            }
        )
    matches = pd.DataFrame(match_rows).sort_values(["CancelDateTime", "CancelSourceRowID"]).reset_index(drop=True)
    matches.insert(0, "MatchID", np.arange(1, len(matches) + 1))
    add_check(
        checks,
        "greedy_one_to_one_match",
        len(matches) == EXPECTED["matched_rows"]
        and matches["CancelSourceRowID"].is_unique
        and matches["SaleSourceRowID"].is_unique
        and bool(matches["GapSeconds"].ge(0).all())
        and int(matches["MatchedQuantity"].sum()) == EXPECTED["matched_quantity"]
        and abs(amount3(matches["MatchedAmount3dp"].sum()) - EXPECTED["matched_amount_3dp"]) <= 0.0015
        and abs(amount3(cancel_by_id.loc[matches["CancelSourceRowID"], "LineAmount"].abs().sum()) - EXPECTED["matched_amount_3dp"]) <= 0.0015,
        {"matches": len(matches), "quantity": int(matches["MatchedQuantity"].sum()), "amount_3dp": amount3(matches["MatchedAmount3dp"].sum()), "distinct_skus": int(matches["StockCode"].nunique())},
    )
    add_check(
        checks,
        "gap_threshold_counts",
        int((matches["GapSeconds"] <= 3600).sum()) == EXPECTED["one_hour_rows"]
        and int((matches["GapSeconds"] <= 86400).sum()) == EXPECTED["one_day_rows"]
        and int((matches["GapSeconds"] <= 7 * 86400).sum()) == EXPECTED["seven_day_rows"]
        and int(matches.loc[matches["GapSeconds"] <= 3600, "MatchedQuantity"].sum()) == EXPECTED["one_hour_quantity"]
        and int(matches.loc[matches["GapSeconds"] <= 86400, "MatchedQuantity"].sum()) == EXPECTED["one_day_quantity"]
        and int(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedQuantity"].sum()) == EXPECTED["seven_day_quantity"]
        and abs(amount3(matches.loc[matches["GapSeconds"] <= 3600, "MatchedAmount3dp"].sum()) - EXPECTED["one_hour_amount_3dp"]) <= 0.0015
        and abs(amount3(matches.loc[matches["GapSeconds"] <= 86400, "MatchedAmount3dp"].sum()) - EXPECTED["one_day_amount_3dp"]) <= 0.0015
        and abs(amount3(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedAmount3dp"].sum()) - EXPECTED["seven_day_amount_3dp"]) <= 0.0015,
        {
            "within_1h": {"rows": int((matches["GapSeconds"] <= 3600).sum()), "qty": int(matches.loc[matches["GapSeconds"] <= 3600, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 3600, "MatchedAmount3dp"].sum())},
            "within_24h": {"rows": int((matches["GapSeconds"] <= 86400).sum()), "qty": int(matches.loc[matches["GapSeconds"] <= 86400, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 86400, "MatchedAmount3dp"].sum())},
            "within_7d": {"rows": int((matches["GapSeconds"] <= 7 * 86400).sum()), "qty": int(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedAmount3dp"].sum())},
        },
    )

    # ---------- 3. 未匹配取消记录与原因 ----------
    matched_cancel_ids = set(matches["CancelSourceRowID"])
    unmatched = c_product.loc[~c_product["SourceRowID"].isin(matched_cancel_ids)].copy()
    unmatched["PriorExactSaleCount"] = unmatched["SourceRowID"].map(prior_counts).fillna(0).astype("int64")
    unmatched["UnmatchedReason"] = np.select(
        [
            unmatched["CustomerID"].isna(),
            unmatched["PriorExactSaleCount"].eq(0),
            unmatched["PriorExactSaleCount"].gt(0),
        ],
        ["missing_customer_id", "no_earlier_exact_line", "candidate_sales_exhausted"],
        default="unclassified",
    )
    unmatched["PrimaryDescription"] = unmatched["StockCode"].map(desc_map)
    unmatched = unmatched[
        ["SourceRowID", "InvoiceNo", "StockCode", "PrimaryDescription", "CustomerID", "Quantity", "InvoiceDate", "UnitPrice", "LineAmount", "ReturnType", "PriorExactSaleCount", "UnmatchedReason"]
    ].copy().rename(columns={"SourceRowID": "CancelSourceRowID"})
    unmatched["PriorExactSaleCount"] = unmatched["PriorExactSaleCount"].astype("int64")
    unmatched["CustomerID"] = unmatched["CustomerID"].astype("Int64")
    unmatched = unmatched.sort_values("CancelSourceRowID").reset_index(drop=True)

    missing = unmatched.loc[unmatched["UnmatchedReason"].eq("missing_customer_id")]
    no_prior = unmatched.loc[unmatched["UnmatchedReason"].eq("no_earlier_exact_line")]
    exhausted = unmatched.loc[unmatched["UnmatchedReason"].eq("candidate_sales_exhausted")]
    known_unmatched = unmatched.loc[~unmatched["UnmatchedReason"].eq("missing_customer_id")]
    add_check(
        checks,
        "unmatched_reasons_complete",
        len(unmatched) == len(c_product) - len(matches)
        and len(unmatched) == EXPECTED["missing_customer_rows"] + EXPECTED["known_unmatched_rows"]
        and len(missing) == EXPECTED["missing_customer_rows"]
        and int(-missing["Quantity"].sum()) == EXPECTED["missing_customer_quantity"]
        and abs(amount3(-missing["LineAmount"].sum()) - EXPECTED["missing_customer_abs_amount_3dp"]) <= 0.0015
        and len(known_unmatched) == EXPECTED["known_unmatched_rows"]
        and int(-known_unmatched["Quantity"].sum()) == EXPECTED["known_unmatched_quantity"]
        and abs(amount3(-known_unmatched["LineAmount"].sum()) - EXPECTED["known_unmatched_abs_amount_3dp"]) <= 0.0015
        and len(no_prior) == EXPECTED["no_prior_exact_rows"]
        and len(exhausted) == EXPECTED["candidate_exhausted_rows"]
        and int(unmatched["UnmatchedReason"].eq("unclassified").sum()) == 0,
        {
            "unmatched": len(unmatched),
            "missing_customer": {"rows": len(missing), "qty": int(-missing["Quantity"].sum()), "amount_3dp": amount3(-missing["LineAmount"].sum())},
            "known_unmatched": {"rows": len(known_unmatched), "qty": int(-known_unmatched["Quantity"].sum()), "amount_3dp": amount3(-known_unmatched["LineAmount"].sum())},
            "no_prior": len(no_prior),
            "candidate_exhausted": len(exhausted),
        },
    )
    add_check(
        checks,
        "cancel_amount_quantity_reconcile",
        abs(amount3(matches["MatchedAmount3dp"].sum() + (-missing["LineAmount"].sum()) + (-known_unmatched["LineAmount"].sum())) - c_amount_abs) <= 0.0015
        and int(matches["MatchedQuantity"].sum() - missing["Quantity"].sum() - known_unmatched["Quantity"].sum()) == c_qty_abs,
        {"matched_qty": int(matches["MatchedQuantity"].sum()), "missing_qty": int(-missing["Quantity"].sum()), "known_unmatched_qty": int(-known_unmatched["Quantity"].sum()), "total_qty": c_qty_abs},
    )

    # ---------- 4. 五个情景：ABC/排名、52周需求、CV ----------
    sales["WeekStart"] = sales["InvoiceDate"].dt.normalize() - pd.to_timedelta(sales["InvoiceDate"].dt.weekday, unit="D")
    window_sales = sales.loc[sales["WeekStart"].isin(WEEKS)].copy()
    baseline_abc, _ = compute_abc(sales, all_codes, set())
    baseline_cv = compute_weekly_cv(window_sales, all_codes, set())
    baseline_cv["BaselineCVStatus"] = baseline_cv["ScenarioCVStatus"]

    # 主表 abc/cv 交叉核对：计算出的 baseline 应与 04/05 产出完全一致。
    base_compare = abc.merge(
        baseline_abc.rename(columns={"SalesAmount": "CalcSalesAmount", "ABCRank": "CalcABCRank", "ABCClass": "CalcABCClass"}),
        on="StockCode",
        how="outer",
        indicator=True,
    )
    profile_compare = profile.merge(
        baseline_cv[["StockCode", "ScenarioCV", "ScenarioCVStatus", "WindowDemandUnits"]].rename(columns={"ScenarioCV": "CalcCV", "ScenarioCVStatus": "CalcCVStatus", "WindowDemandUnits": "CalcTotalDemand"}),
        on="StockCode",
        how="outer",
        indicator=True,
    )
    add_check(
        checks,
        "baseline_matches_step4_abc",
        len(base_compare) == 3907
        and base_compare["_merge"].eq("both").all()
        and base_compare["ABCClass"].astype(str).equals(base_compare["CalcABCClass"].astype(str))
        and abs(amount3(baseline_abc["SalesAmount"].sum()) - 10271433.06) <= 0.0015,
        {"rows": len(base_compare), "class_match": bool(base_compare["ABCClass"].astype(str).equals(base_compare["CalcABCClass"].astype(str))), "rank_differences_only_from_equal_amount_ties": int(base_compare["ABCRank"].ne(base_compare["CalcABCRank"]).sum())},
    )
    add_check(
        checks,
        "baseline_matches_step5_cv",
        len(profile_compare) == 3907
        and profile_compare["_merge"].eq("both").all()
        and profile_compare["CV"].fillna(-1).sub(profile_compare["CalcCV"].fillna(-1)).abs().max() <= 1e-5
        and profile_compare["CalcCVStatus"].eq(profile_compare["CVStatus"]).all()
        and profile_compare["TotalDemand"].eq(profile_compare["CalcTotalDemand"]).all(),
        {"rows": len(profile_compare), "max_cv_diff": float(profile_compare["CV"].fillna(-1).sub(profile_compare["CalcCV"].fillna(-1)).abs().max())},
    )

    scenario_results: dict[str, dict] = {}
    summary_rows = []
    for scenario_id, label, max_seconds in SCENARIOS:
        if scenario_id == "baseline":
            removed_ids: set[int] = set()
        elif max_seconds == -1:
            removed_ids = set(matches["SaleSourceRowID"].astype(int))
        else:
            removed_ids = set(matches.loc[matches["GapSeconds"] <= max_seconds, "SaleSourceRowID"].astype(int))

        removed_sales = sales.loc[sales["SourceRowID"].isin(removed_ids)]
        scenario_abc, scenario_total = compute_abc(sales, all_codes, removed_ids)
        scenario_cv = compute_weekly_cv(window_sales, all_codes, removed_ids)
        comparison = baseline_abc[["StockCode", "ABCRank", "ABCClass"]].rename(
            columns={"ABCRank": "OldRank", "ABCClass": "OldClass"}
        ).merge(
            scenario_abc[["StockCode", "ABCRank", "ABCClass"]].rename(
                columns={"ABCRank": "NewRank", "ABCClass": "NewClass"}
            ),
            on="StockCode",
            how="inner",
        )
        class_changed = int(comparison["OldClass"].ne(comparison["NewClass"]).sum())
        rank_changed = int(comparison["OldRank"].ne(comparison["NewRank"]).sum())
        crosstab = pd.crosstab(comparison["OldClass"], comparison["NewClass"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0).astype(int)
        migrations = {old: {new: int(crosstab.loc[old, new]) for new in CLASSES} for old in CLASSES}
        cv_defined = scenario_cv.loc[scenario_cv["ScenarioCV"].notna(), "ScenarioCV"].astype(float)

        row = {
            "Scenario": scenario_id,
            "ScenarioLabel": label,
            "GapThresholdHours": None if max_seconds is None else (max_seconds / 3600.0 if max_seconds >= 0 else "all"),
            "RemovedMatchedCancelRows": int(len(removed_ids)),
            "RemovedSaleRows": int(len(removed_ids)),
            "RemovedSkus": int(removed_sales["StockCode"].nunique()),
            "RemovedSalesQuantityAll": int(removed_sales["Quantity"].sum()),
            "RemovedSalesAmount3dp": amount3(removed_sales["LineAmount"].sum()),
            "RemainingSalesRows": int(len(sales) - len(removed_ids)),
            "RemainingSalesAmount3dp": scenario_total,
            "ABCA_SKUs": int(scenario_abc["ABCClass"].eq("A").sum()),
            "ABCB_SKUs": int(scenario_abc["ABCClass"].eq("B").sum()),
            "ABCC_SKUs": int(scenario_abc["ABCClass"].eq("C").sum()),
            "ABCClassChangedSKUs": class_changed,
            "ABCRankChangedSKUs": rank_changed,
            "WindowRemovedDemandUnits": int(baseline_cv["WindowDemandUnits"].sum() - scenario_cv["WindowDemandUnits"].sum()),
            "WindowDemandUnits": int(scenario_cv["WindowDemandUnits"].sum()),
            "ZeroMeanSKUs": int(scenario_cv["ScenarioCV"].isna().sum()),
            "CVDefinedSKUs": int(len(cv_defined)),
            "CVMedianDefined": round(float(cv_defined.median()), 4),
            "CVP75Defined": round(float(cv_defined.quantile(0.75)), 4),
            "CVP90Defined": round(float(cv_defined.quantile(0.90)), 4),
        }
        summary_rows.append(row)
        scenario_results[scenario_id] = {
            "removed_ids": removed_ids,
            "abc": scenario_abc,
            "cv": scenario_cv,
            "summary": row,
            "migrations": migrations,
        }
        if scenario_id in {"within_24h", "within_7d", "all_strict"}:
            expected_key = {"within_24h": "scenario_24h", "within_7d": "scenario_7d", "all_strict": "scenario_all"}[scenario_id]
            exp = EXPECTED[expected_key]
            keys = {
                "RemovedSaleRows": exp["removed_sale_rows"],
                "RemovedSalesQuantityAll": exp["removed_sales_quantity_all"],
                "RemovedSalesAmount3dp": exp["removed_sales_amount_3dp"],
                "RemainingSalesAmount3dp": exp["remaining_sales_amount_3dp"],
                "ABCA_SKUs": exp["abc_A_skus"],
                "ABCB_SKUs": exp["abc_B_skus"],
                "ABCC_SKUs": exp["abc_C_skus"],
                "ZeroMeanSKUs": exp["zero_mean_skus"],
                "WindowDemandUnits": exp["window_demand_units"],
                "ABCClassChangedSKUs": exp["abc_class_changed_skus"],
            }
            add_check(
                checks,
                f"scenario_expected_{scenario_id}",
                all(
                    (abs(float(row[k]) - float(v)) <= 0.0015 if isinstance(v, float) else int(row[k]) == int(v))
                    for k, v in keys.items()
                ),
                {"observed": {k: row[k] for k in keys}, "expected": keys, "migrations": migrations},
            )

    summary_frame = pd.DataFrame(summary_rows)

    # ---------- 5. SKU 级情景影响长表 ----------
    baseline_info = abc.copy()
    baseline_info["BaselineSalesAmount"] = baseline_info["StockCode"].map(
        baseline_abc.set_index("StockCode")["SalesAmount"]
    )
    baseline_cv_small = baseline_cv[["StockCode", "WindowDemandUnits", "ScenarioCV"]].rename(
        columns={"WindowDemandUnits": "BaselineWindowDemand", "ScenarioCV": "BaselineCV"}
    )
    baseline_info = baseline_info.merge(baseline_cv_small, on="StockCode", how="left", validate="one_to_one")

    impact_frames = []
    for scenario_id, _, _ in SCENARIOS:
        if scenario_id == "baseline":
            continue
        result = scenario_results[scenario_id]
        removed_sales = sales.loc[sales["SourceRowID"].isin(result["removed_ids"])]
        removed_by_sku = (
            removed_sales.groupby("StockCode")
            .agg(RemovedSalesRows=("SourceRowID", "size"), RemovedSalesQuantity=("Quantity", "sum"), RemovedSalesAmount=("LineAmount", "sum"))
            .reset_index()
        )
        part = baseline_info.merge(
            result["abc"].rename(columns={"SalesAmount": "ScenarioSalesAmount", "ABCRank": "ScenarioABCRank", "ABCClass": "ScenarioABCClass"})[["StockCode", "ScenarioSalesAmount", "ScenarioABCRank", "ScenarioABCClass"]],
            on="StockCode",
            how="left",
            validate="one_to_one",
        ).merge(
            result["cv"].rename(columns={"WindowDemandUnits": "ScenarioWindowDemand"}),
            on="StockCode",
            how="left",
            validate="one_to_one",
        ).merge(
            removed_by_sku,
            on="StockCode",
            how="left",
            validate="one_to_one",
        )
        for col in ["RemovedSalesRows", "RemovedSalesQuantity", "RemovedSalesAmount"]:
            part[col] = part[col].fillna(0)
        part["RemovedSalesRows"] = part["RemovedSalesRows"].astype("int64")
        part["RemovedSalesQuantity"] = part["RemovedSalesQuantity"].astype("int64")
        part["RemovedSalesAmount"] = part["RemovedSalesAmount"].astype(float).round(3)
        part["SalesAmountDelta"] = (part["ScenarioSalesAmount"] - part["BaselineSalesAmount"]).round(3)
        baseline_demand_map = baseline_info.set_index("StockCode")["BaselineWindowDemand"]
        scenario_demand_map = result["cv"].set_index("StockCode")["WindowDemandUnits"]
        part["WindowDemandDelta"] = part["StockCode"].map(scenario_demand_map).astype("int64") - part["StockCode"].map(baseline_demand_map).astype("int64")
        part["ABCClassChanged"] = part["ABCClass"].ne(part["ScenarioABCClass"])
        part["ABCRankDelta"] = part["ScenarioABCRank"] - part["ABCRank"]
        part["Scenario"] = scenario_id
        part["ScenarioLabel"] = dict((x[0], x[1]) for x in SCENARIOS)[scenario_id]
        part = part[
            [
                "Scenario", "ScenarioLabel", "StockCode", "PrimaryDescription",
                "ABCRank", "ABCClass", "BaselineSalesAmount", "BaselineWindowDemand", "BaselineCV",
                "ScenarioABCRank", "ScenarioABCClass", "ScenarioSalesAmount", "ScenarioWindowDemand", "ScenarioCV", "ScenarioCVStatus",
                "RemovedSalesRows", "RemovedSalesQuantity", "RemovedSalesAmount",
                "SalesAmountDelta", "WindowDemandDelta", "ABCClassChanged", "ABCRankDelta",
            ]
        ].rename(columns={"ABCRank": "BaselineABCRank", "ABCClass": "BaselineABCClass"})
        part = part.sort_values("BaselineABCRank").reset_index(drop=True)
        impact_frames.append(part)
    impact = pd.concat(impact_frames, ignore_index=True)
    add_check(
        checks,
        "sku_impact_complete",
        len(impact) == 4 * 3907
        and impact.groupby("Scenario")["StockCode"].nunique().eq(3907).all()
        and impact["StockCode"].notna().all()
        and impact["ScenarioABCClass"].notna().all()
        and impact.groupby("Scenario")["RemovedSalesAmount"].sum().round(3).to_dict()
        == {
            "within_1h": EXPECTED["one_hour_amount_3dp"],
            "within_24h": EXPECTED["scenario_24h"]["removed_sales_amount_3dp"],
            "within_7d": EXPECTED["scenario_7d"]["removed_sales_amount_3dp"],
            "all_strict": EXPECTED["scenario_all"]["removed_sales_amount_3dp"],
        },
        {"rows": len(impact), "scenarios": impact["Scenario"].unique().tolist()},
    )

    # ---------- 6. 写 CSV 并回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(matches, MATCHES_PATH, float_format="%.4f")
    atomic_write_csv(unmatched, UNMATCHED_PATH, float_format="%.3f")
    atomic_write_csv(summary_frame, SCENARIO_PATH, float_format="%.4f")
    atomic_write_csv(impact, IMPACT_PATH, float_format="%.6f")

    read_matches = pd.read_csv(MATCHES_PATH, dtype={"StockCode": "string", "SaleInvoiceNo": "string", "CancelInvoiceNo": "string"})
    read_unmatched = pd.read_csv(UNMATCHED_PATH, dtype={"StockCode": "string", "CancelSourceRowID": "int64"})
    read_summary = pd.read_csv(SCENARIO_PATH)
    read_impact = pd.read_csv(IMPACT_PATH, dtype={"StockCode": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_matches) == EXPECTED["matched_rows"]
        and len(read_unmatched) == EXPECTED["c_product_rows"] - EXPECTED["matched_rows"]
        and len(read_summary) == len(summary_frame) == 5
        and len(read_impact) == len(impact) == 4 * 3907
        and int(read_matches["MatchedQuantity"].sum()) == EXPECTED["matched_quantity"]
        and abs(amount3(read_matches["MatchedAmount3dp"].sum()) - EXPECTED["matched_amount_3dp"]) <= 0.0015
        and set(read_matches["CancelSourceRowID"]).isdisjoint(set(read_unmatched["CancelSourceRowID"]))
        and set(read_matches["CancelSourceRowID"]) | set(read_unmatched["CancelSourceRowID"]) == set(c_product["SourceRowID"])
        and read_summary["RemovedSaleRows"].tolist() == summary_frame["RemovedSaleRows"].tolist(),
        {"matches": len(read_matches), "unmatched": len(read_unmatched), "scenarios": len(read_summary), "impact_rows": len(read_impact)},
    )
    hashes_after = {
        "sales_product": sha256_file(PRODUCT_PATH),
        "returns_fact": sha256_file(RETURNS_PATH),
        "abc_sku": sha256_file(ABC_PATH),
        "demand_profile": sha256_file(PROFILE_PATH),
    }
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 7. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "06_cancellation_review.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "sales_product": {"path": PRODUCT_PATH.relative_to(ROOT).as_posix(), "rows": len(sales), "sha256": hashes_after["sales_product"]},
            "returns_fact": {"path": RETURNS_PATH.relative_to(ROOT).as_posix(), "rows": len(returns), "sha256": hashes_after["returns_fact"]},
            "abc_sku": {"path": ABC_PATH.relative_to(ROOT).as_posix(), "rows": len(abc), "sha256": hashes_after["abc_sku"]},
            "demand_volatility_profile": {"path": PROFILE_PATH.relative_to(ROOT).as_posix(), "rows": len(profile), "sha256": hashes_after["demand_profile"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    rules = {
        "scope": "只匹配 returns_fact 中 ReturnType=cancellation、StockCode 属于 sales_product 实体商品代码的 C 行；非实体商品/无正向商品销售的 C 码不进匹配。",
        "candidate": "同 StockCode、同非缺失 CustomerID、同 UnitPrice(3位)、销售 Quantity = -取消 Quantity、销售时间<=取消时间。",
        "one_to_one": "按匹配键分组，销售与取消都按时间升序；每张取消选择取消时间前、尚未使用且最近的销售；一张销售最多配一张取消。",
        "unmatched": "CustomerID 缺失不强行匹配；同键但没有先前精确销售行；或有候选但已被更早取消占用。均保留审计，不模糊配对、不臆造对应。",
        "scenarios": "只从 sales_product 删除匹配到的原销售行；取消行原本就不在正销售口径中。baseline=0删除；within_*按GapSeconds；all_strict=全部严格匹配。",
        "cv": "各情景仍用 2010-12-06至2011-12-04 的52个完整自然周、缺周0、总体标准差(ddof=0)/均值；均值0时CV=NULL。",
        "not_final": "本步骤只是量化与敏感性，未选定最终需求主口径，未重写 sales_product，未切 XYZ。",
    }
    match_stats = {
        "all_cancellation_rows": len(all_c),
        "outside_active_product_codes": len(c_out),
        "product_cancellation_rows": len(c_product),
        "product_cancellation_abs_quantity": c_qty_abs,
        "product_cancellation_abs_amount_3dp": c_amount_abs,
        "matched": {
            "rows": len(matches),
            "quantity": int(matches["MatchedQuantity"].sum()),
            "amount_3dp": amount3(matches["MatchedAmount3dp"].sum()),
            "amount_share_pct": round(float(matches["MatchedAmount3dp"].sum()) / c_amount_abs * 100.0, 4),
            "distinct_skus": int(matches["StockCode"].nunique()),
            "distinct_customers": int(matches["CustomerID"].nunique()),
            "within_1h": {"rows": int((matches["GapSeconds"] <= 3600).sum()), "quantity": int(matches.loc[matches["GapSeconds"] <= 3600, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 3600, "MatchedAmount3dp"].sum())},
            "within_24h": {"rows": int((matches["GapSeconds"] <= 86400).sum()), "quantity": int(matches.loc[matches["GapSeconds"] <= 86400, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 86400, "MatchedAmount3dp"].sum())},
            "within_7d": {"rows": int((matches["GapSeconds"] <= 7 * 86400).sum()), "quantity": int(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedQuantity"].sum()), "amount_3dp": amount3(matches.loc[matches["GapSeconds"] <= 7 * 86400, "MatchedAmount3dp"].sum())},
        },
        "unmatched": {
            "rows": len(unmatched),
            "abs_quantity": int(-unmatched["Quantity"].sum()),
            "abs_amount_3dp": amount3(-unmatched["LineAmount"].sum()),
            "missing_customer_id": {"rows": len(missing), "quantity": int(-missing["Quantity"].sum()), "abs_amount_3dp": amount3(-missing["LineAmount"].sum())},
            "no_earlier_exact_line": len(no_prior),
            "candidate_sales_exhausted": len(exhausted),
            "known_customer_unmatched": {"rows": len(known_unmatched), "quantity": int(-known_unmatched["Quantity"].sum()), "abs_amount_3dp": amount3(-known_unmatched["LineAmount"].sum())},
        },
        "candidate_diagnostics": {
            "candidate_pairs": len(candidates),
            "cancellations_with_prior_exact_sale_candidate": int(len(prior_counts)),
            "max_prior_candidates_for_one_cancel": int(prior_counts.max()),
            "candidate_pairs_not_chosen_one_to_one": int(len(candidates) - len(matches)),
        },
        "gap_seconds": {"min": float(matches["GapSeconds"].min()), "median": float(matches["GapSeconds"].median()), "p95": float(matches["GapSeconds"].quantile(0.95)), "max": float(matches["GapSeconds"].max())},
    }
    scenario_json = {}
    for scenario_id, _, _ in SCENARIOS:
        result = scenario_results[scenario_id]
        row = result["summary"]
        scenario_json[scenario_id] = {**row, "old_to_new_class_counts": result["migrations"]}

    top_drivers_frame = matches.nlargest(12, "MatchedAmount3dp")[
        ["StockCode", "PrimaryDescription", "MatchedQuantity", "MatchedAmount3dp", "SaleInvoiceNo", "CancelInvoiceNo", "GapHours", "Within24h", "SaleDateTime", "CancelDateTime"]
    ].copy()
    top_drivers_frame["SaleDateTime"] = top_drivers_frame["SaleDateTime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    top_drivers_frame["CancelDateTime"] = top_drivers_frame["CancelDateTime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    top_drivers = top_drivers_frame.to_dict("records")
    key_sku_notes = {}
    for code in ["23843", "23166", "23113"]:
        base = baseline_info.loc[baseline_info["StockCode"].eq(code)].iloc[0]
        s24 = scenario_results["within_24h"]["abc"].loc[lambda x: x["StockCode"].eq(code)].iloc[0]
        sall = scenario_results["all_strict"]["abc"].loc[lambda x: x["StockCode"].eq(code)].iloc[0]
        cv24 = scenario_results["within_24h"]["cv"].loc[lambda x: x["StockCode"].eq(code)].iloc[0]
        cvall = scenario_results["all_strict"]["cv"].loc[lambda x: x["StockCode"].eq(code)].iloc[0]
        key_sku_notes[code] = {
            "description": str(base["PrimaryDescription"]),
            "baseline_rank": int(base["ABCRank"]),
            "baseline_class": str(base["ABCClass"]),
            "baseline_amount_3dp": amount3(base["BaselineSalesAmount"]),
            "baseline_cv": None if pd.isna(base["BaselineCV"]) else round(float(base["BaselineCV"]), 4),
            "matched_pairs": int((matches["StockCode"].eq(code)).sum()),
            "matched_amount_3dp": amount3(matches.loc[matches["StockCode"].eq(code), "MatchedAmount3dp"].sum()),
            "within_24h_rank": int(s24["ABCRank"]),
            "within_24h_class": str(s24["ABCClass"]),
            "within_24h_amount_3dp": amount3(s24["SalesAmount"]),
            "within_24h_cv": None if pd.isna(cv24["ScenarioCV"]) else round(float(cv24["ScenarioCV"]), 4),
            "all_strict_rank": int(sall["ABCRank"]),
            "all_strict_class": str(sall["ABCClass"]),
            "all_strict_amount_3dp": amount3(sall["SalesAmount"]),
            "all_strict_cv": None if pd.isna(cvall["ScenarioCV"]) else round(float(cvall["ScenarioCV"]), 4),
        }

    summary = {
        "metadata": metadata,
        "rules": rules,
        "matching": match_stats,
        "top_matched_drivers": top_drivers,
        "key_sku_notes": key_sku_notes,
        "scenarios": scenario_json,
        "recommendation": {
            "status": "awaiting_user_confirmation",
            "suggested_demand_main": "within_24h",
            "reason": "极短时间内的同客户、同商品、同价、完全反数量行更像误录/立即作废，不应作为可实现需求；这类取消只有643行但金额292,412.74，包含23843整单。超过24小时的严格匹配更可能是已履约后的退货：货物已出库，不应把原销售从历史出库需求中抹掉，宜继续单列退货。all_strict作为最宽敏感性上限，不直接当主口径。",
            "caveat": "24小时是运营假设而非数据集字段真相；必须敏感测试。ABC主结果当前仍是毛销售，不自动改写；待用户确认后另建调整后主表/面板。",
        },
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary, matches, unmatched, summary_frame, impact)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (MATCHES_PATH, len(matches)),
        (UNMATCHED_PATH, len(unmatched)),
        (SCENARIO_PATH, len(summary_frame)),
        (IMPACT_PATH, len(impact)),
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
            {"path": PRODUCT_PATH.relative_to(ROOT).as_posix(), "bytes": PRODUCT_PATH.stat().st_size, "sha256": hashes_after["sales_product"], "rows": len(sales)},
            {"path": RETURNS_PATH.relative_to(ROOT).as_posix(), "bytes": RETURNS_PATH.stat().st_size, "sha256": hashes_after["returns_fact"], "rows": len(returns)},
            {"path": ABC_PATH.relative_to(ROOT).as_posix(), "bytes": ABC_PATH.stat().st_size, "sha256": hashes_after["abc_sku"], "rows": len(abc)},
            {"path": PROFILE_PATH.relative_to(ROOT).as_posix(), "bytes": PROFILE_PATH.stat().st_size, "sha256": hashes_after["demand_profile"], "rows": len(profile)},
        ],
        "outputs": manifest_outputs,
        "note": "cancellation_manifest.json 不列自身哈希。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"取消匹配完成：C实体商品取消 {len(c_product):,} 行 → 严格一对一匹配 {len(matches):,} 行，未匹配 {len(unmatched):,} 行")
    print(f"匹配金额 {amount3(matches['MatchedAmount3dp'].sum()):,.2f} / 取消绝对值 {c_amount_abs:,.2f}；其中≤24小时 {int((matches['GapSeconds']<=86400).sum()):,} 行 / {amount3(matches.loc[matches['GapSeconds']<=86400,'MatchedAmount3dp'].sum()):,.2f}")
    for scenario_id in ["within_24h", "within_7d", "all_strict"]:
        row = scenario_results[scenario_id]["summary"]
        print(f"  {scenario_id}: 删除销售行 {row['RemovedSaleRows']:,} / {row['RemovedSalesAmount3dp']:,.2f}；窗口需求 {row['WindowDemandUnits']:,}；零均值SKU {row['ZeroMeanSKUs']}；A/B/C {row['ABCA_SKUs']}/{row['ABCB_SKUs']}/{row['ABCC_SKUs']}；改类 {row['ABCClassChangedSKUs']}；CV中位 {row['CVMedianDefined']}")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入均未改")
    print(f"报告：{REPORT_PATH}")


def fmt_pct(value: float) -> str:
    return f"{float(value)*100:.2f}%"


def build_markdown(summary: dict, matches: pd.DataFrame, unmatched: pd.DataFrame, scenario: pd.DataFrame, impact: pd.DataFrame) -> str:
    meta = summary["metadata"]
    m = summary["matching"]
    quality = summary["quality_summary"]
    sc = summary["scenarios"]
    lines = [
        "# 06｜C 取消与销售的严格匹配，以及需求/ABC 敏感性",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 输入：`sales_product.csv` {meta['inputs']['sales_product']['rows']:,} 行；`returns_fact.csv` {meta['inputs']['returns_fact']['rows']:,} 行；`abc_sku.csv` {meta['inputs']['abc_sku']['rows']:,} 行；`demand_volatility_profile.csv` {meta['inputs']['demand_volatility_profile']['rows']:,} 行",
        f"- 输入未改写：**{meta['inputs_unchanged']}**；质量校验 **{quality['passed']}/{quality['total']}** 通过。",
        "- 本步骤是**匹配和敏感性诊断**，尚未选定最终需求主口径，也不重写前面的 ABC/周面板，不切 XYZ。",
        "",
        "## 1. 匹配规则：为什么必须保守",
        "",
        "一张取消行只有在下面条件全部满足时才作为“原销售行”的严格候选：",
        "",
        "1. `StockCode` 相同（同一实体商品）；",
        "2. `CustomerID` 相同且非缺失（不拿缺失客户强行拼）；",
        "3. `UnitPrice` 相同（保留 3 位）；",
        "4. 销售 `Quantity` = 取消 `Quantity` 的相反数；",
        "5. 销售时间 ≤ 取消时间。",
        "",
        "然后在同匹配键内一一配对：销售、取消都按时间升序；每张取消优先选取消前**最近一笔尚未被使用**的销售。"
        "一张销售最多配一张取消。找不到精确反数量的取消不被强行匹配，可能是历史订单退货、部分退货、价格变化、售后折扣等，不能编造关系。",
        "",
        "## 2. 匹配结果",
        "",
        "| 项目 | 行数 | 数量（件） | 金额绝对值 | 说明 |",
        "|---|---:|---:|---:|---|",
        f"| 原始 C 取消（全部） | {m['all_cancellation_rows']:,} | — | — | `returns_fact.ReturnType=cancellation` |",
        f"| 其中非当前实体商品代码 | {m['outside_active_product_codes']:,} | — | — | 服务码/C-only码，不进商品需求匹配 |",
        f"| 当前实体商品 C 取消 | {m['product_cancellation_rows']:,} | {m['product_cancellation_abs_quantity']:,} | {m['product_cancellation_abs_amount_3dp']:,.2f} | 匹配范围 |",
        f"| **严格一对一匹配** | **{m['matched']['rows']:,}** | **{m['matched']['quantity']:,}** | **{m['matched']['amount_3dp']:,.2f}**（{m['matched']['amount_share_pct']:.2f}%） | {m['matched']['distinct_skus']:,} 个 SKU、{m['matched']['distinct_customers']:,} 个客户 |",
        f"| 未匹配：缺 CustomerID | {m['unmatched']['missing_customer_id']['rows']:,} | {m['unmatched']['missing_customer_id']['quantity']:,} | {m['unmatched']['missing_customer_id']['abs_amount_3dp']:,.2f} | 不强行匹配 |",
        f"| 未匹配：无先前精确同键销售 | {m['unmatched']['no_earlier_exact_line']:,} | — | — | 可能为上期购买后退货/部分取消等，不能认定无退货 |",
        f"| 未匹配：候选销售已被更早取消占用 | {m['unmatched']['candidate_sales_exhausted']:,} | — | — | 一一配对，避免同一销售被重复冲减 |",
        f"| 未匹配：已知客户合计 | {m['unmatched']['known_customer_unmatched']['rows']:,} | {m['unmatched']['known_customer_unmatched']['quantity']:,} | {m['unmatched']['known_customer_unmatched']['abs_amount_3dp']:,.2f} | 保留在未匹配审计表 |",
        "",
        f"候选对共 {m['candidate_diagnostics']['candidate_pairs']:,} 对、涉及 {m['candidate_diagnostics']['cancellations_with_prior_exact_sale_candidate']:,} 张取消；"
        f"单张取消最多有 {m['candidate_diagnostics']['max_prior_candidates_for_one_cancel']} 笔先前相同键销售。因为要求一对一，最终只匹配 {m['matched']['rows']:,} 对。",
        "",
        "### 2.1 匹配取消与销售的时间间隔",
        "",
        "| 门槛 | 匹配行数 | 数量（件） | 匹配金额 | 金额占匹配总额 |",
        "|---|---:|---:|---:|---:|",
    ]
    matched_amt = m["matched"]["amount_3dp"]
    for label, key in [("≤ 1 小时", "within_1h"), ("≤ 24 小时", "within_24h"), ("≤ 7 天", "within_7d"), ("全部严格匹配", None)]:
        if key is None:
            rr, qq, aa = m["matched"]["rows"], m["matched"]["quantity"], m["matched"]["amount_3dp"]
        else:
            rr, qq, aa = m["matched"][key]["rows"], m["matched"][key]["quantity"], m["matched"][key]["amount_3dp"]
        lines.append(f"| {label} | {rr:,} | {qq:,} | {aa:,.2f} | {aa / matched_amt * 100:.2f}% |")
    lines += [
        "",
        f"匹配间隔中位数 {m['gap_seconds']['median']/86400:.2f} 天，P95 {m['gap_seconds']['p95']/86400:.1f} 天，最长 {m['gap_seconds']['max']/86400:.1f} 天。"
        "短间隔更像是录错或马上撤销；长间隔更可能是收到货后的退货，二者业务含义不同。",
        "",
        "### 2.2 匹配金额最大的原销售行（教学重点）",
        "",
        "| StockCode | 描述 | 数量 | 金额 | 销售发票 → 取消发票 | 间隔（小时） | ≤24h |",
        "|---|---|---:|---:|---|---:|---|",
    ]
    for item in summary["top_matched_drivers"][:12]:
        desc = str(item["PrimaryDescription"]).replace("|", "/")
        lines.append(
            f"| `{item['StockCode']}` | {desc} | {item['MatchedQuantity']:,} | {item['MatchedAmount3dp']:,.2f} | "
            f"`{item['SaleInvoiceNo']}` → `{item['CancelInvoiceNo']}` | {item['GapHours']:.2f} | {'是' if item['Within24h'] else '否'} |"
        )
    lines += [
        "",
        "**两个大单**：`23843` 80,995件、168,469.60，销售 `581483` → 取消 `C581484`，间隔0.20小时；"
        "`23166` 74,215件、77,183.60，销售 `541431` → 取消 `C541433`，间隔约0.27小时。"
        "后者在52周窗口内，直接把 `23166` 的周 CV 推高到约6.80；它们不是稳定的真实需求。",
        "",
        "## 3. 情景对照：删除匹配的原销售行会怎样",
        "",
        "**注意**：这里删除的是匹配到的**原正向销售行**，不是把 C 取消负数再加到某周。各情景都仍用同一52个完整自然周和同一ABC阈值；"
        "`baseline` 是上一版毛销售。ABC重新排序会改变边界成员，所以看金额变化和类别迁移一起看。",
        "",
        "### 3.1 需求面板与 CV",
        "",
        "| 情景 | 删除原销售行 | 删除数量（全期） | 删除销售金额 | 剩余销售金额 | 52周窗口需求（件） | 零均值SKU | CV中位数 | CV P75 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scenario.itertuples(index=False):
        lines.append(
            f"| `{row.Scenario}` {row.ScenarioLabel} | {int(row.RemovedSaleRows):,} | {int(row.RemovedSalesQuantityAll):,} | "
            f"{row.RemovedSalesAmount3dp:,.2f} | {row.RemainingSalesAmount3dp:,.2f} | {int(row.WindowDemandUnits):,} | "
            f"{int(row.ZeroMeanSKUs)} | {row.CVMedianDefined:.4f} | {row.CVP75Defined:.4f} |"
        )
    lines += [
        "",
        "**读法**：",
        "",
        "- `within_24h` 只删 643 行，但删除金额 **292,412.74**，占匹配总额的 75.28%；窗口需求从 5,241,234 降到 **5,142,529 件**，"
        "零均值SKU仍为18；CV中位数仅从约2.00变为1.994，大多数SKU的CV不变，但个别大单SKU会剧烈变化。",
        "- `all_strict` 删除2,743行、388,459.01（匹配总额全部），窗口需求降到5,097,608件，零均值SKU从18增至22；"
        "它把几周/几个月后的正常退货也从原销售周抹掉，作为上限敏感性，不宜直接当补货主需求。",
        "- `within_7d` 介于两者：删除1,236行、321,862.76，窗口需求5,127,320件，零均值20。",
        "",
        "### 3.2 ABC类别人数变化",
        "",
        "| 情景 | A SKU | B SKU | C SKU | 相对baseline改类SKU | 排名变化SKU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in scenario.itertuples(index=False):
        lines.append(
            f"| `{row.Scenario}` | {int(row.ABCA_SKUs):,} | {int(row.ABCB_SKUs):,} | {int(row.ABCC_SKUs):,} | {int(row.ABCClassChangedSKUs):,} | {int(row.ABCRankChangedSKUs):,} |"
        )
    lines += [
        "",
        "ABC是以“相对累计占比70%/90%”切分的；大批高金额被剔除后，分母变小，边界会移动，A类SKU数可能反而增加。"
        "这不是错误，而是相对分类的边界效应。排名变化SKU包含因金额变化、同额排序造成的名次移动，不等于类别改变；管理上先看类别迁移。",
        "",
        "### 3.3 关键 SKU 的画像变化（取 `within_24h` 和 `all_strict`）",
        "",
        "| StockCode | 描述 | baseline 排名/类/金额 | 24h 排名/类/金额 | all_strict 排名/类/金额 | baseline CV → 24h CV → all CV | 匹配对数 |",
        "|---|---|---|---|---|---|---:|",
    ]
    for code, item in summary["key_sku_notes"].items():
        cv0 = "NULL" if item["baseline_cv"] is None else f"{item['baseline_cv']:.3f}"
        cv24 = "NULL" if item["within_24h_cv"] is None else f"{item['within_24h_cv']:.3f}"
        cvall = "NULL" if item["all_strict_cv"] is None else f"{item['all_strict_cv']:.3f}"
        desc = str(item["description"]).replace("|", "/")
        lines.append(
            f"| `{code}` | {desc} | {item['baseline_rank']} / {item['baseline_class']} / {item['baseline_amount_3dp']:,.2f} | "
            f"{item['within_24h_rank']} / {item['within_24h_class']} / {item['within_24h_amount_3dp']:,.2f} | "
            f"{item['all_strict_rank']} / {item['all_strict_class']} / {item['all_strict_amount_3dp']:,.2f} | {cv0} → {cv24} → {cvall} | {item['matched_pairs']} |"
        )
    lines += [
        "",
        "`23843`：baseline毛金额排名第2，24小时后金额0、降到C底部；它的CV始终为空（窗口内本来没有销售）。"
        "`23166`：baseline A第6、CV约6.8；24h后金额从81,700.92降到约4,501，排名约559，但仍被相对ABC边界划为A，说明“A类”不等于高稳定或高金额没被取消。",
        "",
        "## 4. 建议的需求主口径（待用户确认）",
        "",
        "**建议 `within_24h` 作为需求与XYZ的候选主口径**：剔除严格匹配、取消发生在24小时内的原销售行，将其视为“误录/立即作废”，不作为可实现需求。"
        "更长间隔的严格匹配（>24小时）保留在毛出库需求中，另列退货分析：货已经出库，不能把数周后的退货从原来那一周的出库历史里抹掉。"
        "`all_strict` 可作为上限敏感性；`within_1h`/`within_7d` 展示阈值敏感。",
        "",
        "必须向面试官/报告读者说清楚：24小时是运营假设，不是数据自带的真相。主口径确认后才另建调整后的需求面板、CV画像和ABC。本步骤没有改销售主表，没有选定最终口径，也没有切XYZ。",
        "",
        "## 5. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/cancellation_matches.csv` | 2,743 对严格匹配（取消/销售发票、时间、客户、数量、金额、间隔、24h标记） |",
        "| `data/cleaned/cancellation_unmatched.csv` | 5,945 行未匹配取消及原因 |",
        "| `data/cleaned/cancellation_scenario_summary.csv` | baseline + 四个取消调整情景的需求/ABC/CV汇总 |",
        "| `data/cleaned/cancellation_scenario_sku_impact.csv` | 4情景 × 3,907 SKU的金额/排名/类别/需求/CV影响明细 |",
        "| `data/cleaned/cancellation_summary.json` | 规则、匹配诊断、Top驱动、key SKU、情景、质量校验 |",
        "| `data/cleaned/cancellation_manifest.json` | 输入/输出 SHA-256 清单 |",
        "",
        "下一步请确认：是否采用 **`within_24h`（严格匹配且≤24小时撤销的销售行剔除）** 作为需求/XYZ主口径？确认后才会重建调整后的周面板、CV与ABC-XYZ分类表。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
