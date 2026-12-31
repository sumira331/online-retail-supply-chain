#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""11｜两周提前期下：误差分位安全库存策略的时间顺序校准/验证比较。

重要背景：
  - 提前期固定L=2周，目标周期服务水平CSL=95%（z=1.6448536）。
  - 10的h=2逐周误差不是两周累计提前期误差；本脚本从调整后周需求直接构造两周滚动窗口。
  - 3,889个XYZ可定义SKU中，80个在前46周历史需求全0、只在后面新出现；它们没有成熟历史σ，
    不能纳入公平的策略排名，单列为新品/冷启动（不伪造0方差正常缓冲）。
  - 其余3,809个成熟SKU进入比较。

时间顺序设计（不随机拆分、不用未来校准）：
  - 校准期：观测终点origin=39..44，对应两周实际窗口[40,41]...[45,46]，共6窗口；
  - 留出验证：origin=46..50，对应窗口[47,48]...[51,52]，共5窗口；
    校准窗口最后覆盖到46，验证窗口从47开始，无重叠；跳过origin45以防边界重叠。
  - 历史均值/σ用WeekIndex1..46(ddof=0)，留出验证W47..52不进入任何校准参数。
  - 验证期相邻窗口共享一周，服务观测相关；本步骤是情景比较，不作独立统计显著性声明。
  - ABC/XYZ分组标签沿用全52周画像，因此“按组池化”的标签含全期信息，属事后分层，
    不能宣称为完全前瞻的生产策略；这个限制在报告里明示。

策略：
  Normal_09_full52：09的L2/95%历史σ正态基准（全52周，含验证期；只作乐观参考）。
  Normal_preholdout：同一正态公式但只用前46周μ/σ，公平的事前基准。
  对每个forecast anchor∈{naive_last, moving_avg_4, moving_avg_8, ses_alpha_0.2}：
    empirical_sku：每个SKU的6个校准期两周低估误差(A−F)取95%分位作SS；
    empirical_pooled_xyz：按XYZ池化标准化误差e/σL_pre，取组95%分位×σL_pre作SS；
    empirical_pooled_abc_xyz：按ABC×XYZ池化，同上；
    empirical_pooled_all：所有成熟SKU池化，同上。
  经验策略ROP_t = ceil(F_t^LT + SS校准)；安全库存只由校准期决定，不在验证期再调。

输出：
  data/cleaned/error_buffer_policy_sku.csv
  data/cleaned/error_buffer_policy_summary.csv
  data/cleaned/error_buffer_cold_start_skus.csv
  data/cleaned/error_buffer_summary.json
  data/cleaned/error_buffer_manifest.json
  report/11_误差缓冲安全库存策略比较.md

运行：
  python 11_error_buffer_policy.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "cleaned"
WIDE_PATH = CLEAN_DIR / "weekly_demand_wide_adj24.csv"
SKU_PATH = CLEAN_DIR / "abc_xyz_sku_adj24.csv"
INV_BASE_PATH = CLEAN_DIR / "inventory_policy_baseline.csv"

SKU_OUT_PATH = CLEAN_DIR / "error_buffer_policy_sku.csv"
SUMMARY_OUT_PATH = CLEAN_DIR / "error_buffer_policy_summary.csv"
COLD_PATH = CLEAN_DIR / "error_buffer_cold_start_skus.csv"
SUMMARY_PATH = CLEAN_DIR / "error_buffer_summary.json"
MANIFEST_PATH = CLEAN_DIR / "error_buffer_manifest.json"
REPORT_PATH = ROOT / "report" / "11_误差缓冲安全库存策略比较.md"

EXPECTED_WIDE_SHA256 = "132071288C45D478CFB2C9E63D8CEEB0D0879CE2EC3CED529C6C42C72FD4C9A4"
EXPECTED_SKU_SHA256 = "6CF05CD639F3F68BE7937A3F3F2AC167708EC247EEACE3C73137137184567562"
EXPECTED_INV_SHA256 = "615A47813D0D30885725B17274866CF96897E3F3B8A801F9AA7F4F8499C11E74"

TARGET_CSL = 0.95
Z95 = 1.6448536269514722
LEAD_TIME = 2
CAL_ORIGINS = list(range(39, 45))   # 6 origins: windows W40-41 ... W45-46
HOLD_ORIGINS = list(range(46, 51))  # 5 origins: windows W47-48 ... W51-52
ANCHORS = ["naive_last", "moving_avg_4", "moving_avg_8", "ses_alpha_0.2"]
EMP_SCOPES = ["empirical_sku", "empirical_pooled_xyz", "empirical_pooled_abc_xyz", "empirical_pooled_all"]
STRATEGY_IDS = (
    ["normal_09_full52_reference", "normal_preholdout"]
    + [f"{a}__{scope}" for a in ANCHORS for scope in EMP_SCOPES]
)

EXPECTED = {
    "eligible_skus": 3809,
    "cold_start_skus": 80,
    "eligible_counts_xyz": {"X": 973, "Y": 1941, "Z": 895},
    "strategies": 18,
    "sku_rows": 18 * 3809,
    "summary_rows": 18 * 16,
    "calibration_windows": 6,
    "holdout_windows": 5,
}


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


def atomic_write_csv(frame: pd.DataFrame, path: Path, float_format: str = "%.6f") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8", lineterminator="\n", float_format=float_format)
    os.replace(tmp, path)


def add_check(checks: list[dict], check_id: str, passed: bool, detail) -> None:
    checks.append({"id": check_id, "passed": bool(passed), "detail": detail})


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [WIDE_PATH, SKU_PATH, INV_BASE_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "weekly_demand_wide_adj24": sha256_file(WIDE_PATH),
        "abc_xyz_sku_adj24": sha256_file(SKU_PATH),
        "inventory_policy_baseline_09": sha256_file(INV_BASE_PATH),
    }
    expected_hashes = {
        "weekly_demand_wide_adj24": EXPECTED_WIDE_SHA256,
        "abc_xyz_sku_adj24": EXPECTED_SKU_SHA256,
        "inventory_policy_baseline_09": EXPECTED_INV_SHA256,
    }
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不匹配：{hashes_before}")

    wide = pd.read_csv(WIDE_PATH, dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string"})
    all_sku = pd.read_csv(
        SKU_PATH,
        usecols=["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "MeanWeeklyDemand", "StdWeeklyDemand", "CV"],
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string"},
    )
    inv = pd.read_csv(INV_BASE_PATH, usecols=["StockCode", "XYZClass", "SafetyStockRaw", "ReorderPointRaw"], dtype={"StockCode": "string", "XYZClass": "string"})
    checks: list[dict] = []
    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "input_shapes",
        len(wide) == 3907 and len(all_sku) == 3907 and len(inv) == 3907 and set(wide["StockCode"]) == set(all_sku["StockCode"]),
        {"wide": len(wide), "sku": len(all_sku), "inventory": len(inv)},
    )

    # 只考虑XYZ X/Y/Z 3889；再剔除前46周全0的冷启动80，得到成熟可比3809。
    candidates = all_sku.loc[all_sku["XYZClass"].isin(["X", "Y", "Z"])].sort_values("ABCRank").reset_index(drop=True)
    W_all = wide.set_index("StockCode").loc[candidates["StockCode"], [f"W{i:02d}" for i in range(1, 53)]].to_numpy(dtype=float)
    pre_std_all = W_all[:, :46].std(axis=1, ddof=0)
    pre_mean_all = W_all[:, :46].mean(axis=1)
    mature_mask = pre_std_all > 0
    cold_mask = ~mature_mask
    cold = candidates.loc[cold_mask].copy()
    cold["Pre46DemandTotal"] = W_all[cold_mask, :46].sum(axis=1).astype("int64")
    cold["Holdout47_52DemandTotal"] = W_all[cold_mask, 46:].sum(axis=1).astype("int64")
    cold["Full52DemandTotal"] = W_all[cold_mask].sum(axis=1).astype("int64")
    cold["ExclusionReason"] = "zero_demand_first46_weeks_cold_start"
    cold = cold[["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "Pre46DemandTotal", "Holdout47_52DemandTotal", "Full52DemandTotal", "ExclusionReason"]].reset_index(drop=True)

    meta = candidates.loc[mature_mask].reset_index(drop=True)
    W = W_all[mature_mask]
    n = len(meta)
    meta["ABC_XYZ"] = meta["ABCClass"].astype(str) + "-" + meta["XYZClass"].astype(str)
    add_check(
        checks,
        "evaluation_universe_mature",
        n == EXPECTED["eligible_skus"]
        and len(cold) == EXPECTED["cold_start_skus"]
        and meta["XYZClass"].value_counts().to_dict() == EXPECTED["eligible_counts_xyz"]
        and bool((W[:, :46].sum(axis=1) == 0).sum() == 0)
        and bool((W[:, :46].std(axis=1, ddof=0) > 0).all())
        and bool((cold["Pre46DemandTotal"] == 0).all())
        and bool((cold["Holdout47_52DemandTotal"] > 0).all()),
        {"eligible": n, "excluded_cold_start": len(cold), "eligible_xyz": meta["XYZClass"].value_counts().to_dict(), "cold_xyz": cold["XYZClass"].value_counts().to_dict(), "cold_abc": cold["ABCClass"].value_counts().to_dict()},
    )

    # ---------- 1. 历史参数仅用前46周；验证周47–52不进入 μ/σ ----------
    mu_pre = W[:, :46].mean(axis=1)
    std_pre = W[:, :46].std(axis=1, ddof=0)
    sigL_pre = std_pre * math.sqrt(LEAD_TIME)
    mean52 = W.mean(axis=1)
    sigL52 = W.std(axis=1, ddof=0) * math.sqrt(LEAD_TIME)

    # 09全52周正态基准：仅作含全期信息参考；与09 baseline计算值核对。
    ss_full = Z95 * sigL52
    rop_full_raw = LEAD_TIME * mean52 + ss_full
    rop_full_units = np.ceil(rop_full_raw).astype("int64")
    ss_pre = Z95 * sigL_pre
    rop_pre_raw = LEAD_TIME * mu_pre + ss_pre
    rop_pre_units = np.ceil(rop_pre_raw).astype("int64")
    inv_aligned = inv.set_index("StockCode").reindex(meta["StockCode"])
    add_check(
        checks,
        "normal_reference_matches_09",
        np.allclose(ss_full, inv_aligned["SafetyStockRaw"].to_numpy(), atol=1e-5)
        and np.allclose(rop_full_raw, inv_aligned["ReorderPointRaw"].to_numpy(), atol=1e-5)
        and np.allclose(rop_pre_raw, LEAD_TIME * mu_pre + Z95 * sigL_pre, atol=1e-8),
        {"max_ss_diff": float(np.max(np.abs(ss_full - inv_aligned["SafetyStockRaw"].to_numpy()))), "max_rop_diff": float(np.max(np.abs(rop_full_raw - inv_aligned["ReorderPointRaw"].to_numpy())))},
    )

    # ---------- 2. 两周窗口与滚动预测 ----------
    # A[:,j] = W weeks (o+1)+(o+2), zero-based columns o,o+1
    A_cal = np.column_stack([W[:, o] + W[:, o + 1] for o in CAL_ORIGINS])
    A_hold = np.column_stack([W[:, o] + W[:, o + 1] for o in HOLD_ORIGINS])
    add_check(
        checks,
        "time_ordered_windows",
        A_cal.shape == (n, 6)
        and A_hold.shape == (n, 5)
        and all(o + 1 >= 40 and o + 2 <= 46 for o in CAL_ORIGINS)
        and all(o + 1 >= 47 and o + 2 <= 52 for o in HOLD_ORIGINS)
        and int(A_cal.sum()) == 1653561
        and int(A_hold.sum()) == 1625165
        and set(CAL_ORIGINS).isdisjoint(set(o for o in HOLD_ORIGINS)),
        {"cal_origins": CAL_ORIGINS, "holdout_origins": HOLD_ORIGINS, "cal_actual_total": int(A_cal.sum()), "holdout_actual_total": int(A_hold.sum())},
    )
    # SES状态：仍然只用已观测到的周。
    alpha = 0.2
    ses_state = np.empty_like(W)
    state = W[:, 0].copy()
    ses_state[:, 0] = state
    for j in range(1, 52):
        state = alpha * W[:, j] + (1 - alpha) * state
        ses_state[:, j] = state

    def forecast_level(anchor: str, origin: int) -> np.ndarray:
        # origin = number of observed weeks, forecast level for a future week using only weeks 1..origin
        if anchor == "naive_last":
            return W[:, origin - 1]
        if anchor == "moving_avg_4":
            return W[:, origin - 4:origin].mean(axis=1)
        if anchor == "moving_avg_8":
            return W[:, origin - 8:origin].mean(axis=1)
        if anchor == "ses_alpha_0.2":
            return ses_state[:, origin - 1]
        raise ValueError(anchor)

    # ---------- 3. 生成18策略的SKU级结果 ----------
    sku_rows = []
    overall_rows = []
    multipliers_by_anchor = {}

    def add_strategy(strategy_id: str, family: str, anchor: str, scope: str, ss_raw: np.ndarray, rop_units_matrix: np.ndarray, rop_raw_matrix: np.ndarray, forecast_matrix: np.ndarray | None) -> None:
        hits = (A_hold <= rop_units_matrix).astype("int64")
        sku_service = hits.mean(axis=1) * 100.0
        ss_units = np.ceil(ss_raw).astype("int64")
        ssw = ss_raw / mu_pre
        frame = meta[["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "ABC_XYZ"]].copy()
        frame["StrategyID"] = strategy_id
        frame["Family"] = family
        frame["AnchorModel"] = anchor
        frame["BufferScope"] = scope
        frame["TargetCSL"] = TARGET_CSL
        frame["SafetyStockRaw"] = np.round(ss_raw, 6)
        frame["SafetyStockUnits"] = ss_units
        frame["SSWeeksPreMean"] = np.round(ssw, 6)
        frame["MedianHoldoutROPRaw"] = np.round(np.median(rop_raw_matrix, axis=1), 6)
        frame["MedianHoldoutROPUnits"] = np.median(rop_units_matrix, axis=1).astype("int64")
        frame["MedianHoldoutForecastRaw"] = np.nan if forecast_matrix is None else np.round(np.median(forecast_matrix, axis=1), 6)
        frame["HoldoutObservations"] = len(HOLD_ORIGINS)
        frame["HoldoutHits"] = hits.sum(axis=1)
        frame["SKUServiceRatePct"] = np.round(sku_service, 6)
        sku_rows.append(frame)

        # 汇总记录：ALL + ABC + XYZ + ABC_XYZ
        groups = [("ALL", "ALL", np.ones(n, dtype=bool))]
        for cls in ["A", "B", "C"]:
            groups.append(("ABC", cls, meta["ABCClass"].eq(cls).to_numpy()))
        for cls in ["X", "Y", "Z"]:
            groups.append(("XYZ", cls, meta["XYZClass"].eq(cls).to_numpy()))
        for cls in sorted(meta["ABC_XYZ"].unique()):
            groups.append(("ABC_XYZ", cls, meta["ABC_XYZ"].eq(cls).to_numpy()))
        for group_type, group_value, mask in groups:
            if not mask.any():
                continue
            hh = int(hits[mask].sum())
            oo = int(mask.sum() * len(HOLD_ORIGINS))
            rate = hh / oo * 100.0
            overall_rows.append(
                {
                    "StrategyID": strategy_id,
                    "Family": family,
                    "AnchorModel": anchor,
                    "BufferScope": scope,
                    "GroupType": group_type,
                    "GroupValue": str(group_value),
                    "SKUs": int(mask.sum()),
                    "HoldoutObservations": oo,
                    "Hits": hh,
                    "ServiceRatePct": round(rate, 6),
                    "StockoutRatePct": round(100.0 - rate, 6),
                    "TargetCSL": TARGET_CSL,
                    "ServiceGapPct": round(rate - TARGET_CSL * 100.0, 6),
                    "MedianSafetyStockRaw": round(float(np.median(ss_raw[mask])), 6),
                    "MedianSafetyStockUnits": float(np.median(ss_units[mask])),
                    "MedianSSWeeksPre": round(float(np.median(ssw[mask])), 6),
                    "P90SSWeeksPre": round(float(np.quantile(ssw[mask], 0.90)), 6),
                    "MeanSSWeeksPre": round(float(ssw[mask].mean()), 6),
                    "MedianHoldoutROPUnits": float(np.median(np.median(rop_units_matrix, axis=1)[mask])),
                    "MaxHoldoutROPUnits": int(np.max(np.ceil(rop_units_matrix[mask]).astype("int64"))),
                }
            )

    # Normal参照/事前基准
    add_strategy("normal_09_full52_reference", "normal_hist_sigma", "static_mean52", "full_sample_reference", ss_full, rop_full_units[:, None] * np.ones((1, len(HOLD_ORIGINS)), dtype="int64"), rop_full_raw[:, None] * np.ones((1, len(HOLD_ORIGINS))), None)
    add_strategy("normal_preholdout", "normal_hist_sigma", "static_mean_pre46", "preholdout_only", ss_pre, rop_pre_units[:, None] * np.ones((1, len(HOLD_ORIGINS)), dtype="int64"), rop_pre_raw[:, None] * np.ones((1, len(HOLD_ORIGINS))), None)

    # Empirical误差策略
    groups_xyz = meta["XYZClass"].astype(str).to_numpy()
    groups_cell = meta["ABC_XYZ"].astype(str).to_numpy()
    groups_all = np.repeat("ALL", n)
    for anchor in ANCHORS:
        F_cal = np.column_stack([LEAD_TIME * forecast_level(anchor, o) for o in CAL_ORIGINS])
        F_hold = np.column_stack([LEAD_TIME * forecast_level(anchor, o) for o in HOLD_ORIGINS])
        E_cal = A_cal - F_cal  # positive = underforecast
        # per SKU raw empirical quantile
        q_sku = np.quantile(E_cal, TARGET_CSL, axis=1, method="linear")
        ss_sku = np.maximum(q_sku, 0.0)
        rop_sku_raw = F_hold + ss_sku[:, None]
        rop_sku_units = np.ceil(rop_sku_raw).astype("int64")
        add_strategy(f"{anchor}__empirical_sku", "empirical_error_quantile", anchor, "per_sku", ss_sku, rop_sku_units, rop_sku_raw, F_hold)
        # pooled standardized errors
        multipliers_by_anchor[anchor] = {"calibration_bias_pct": round(float((F_cal.sum() - A_cal.sum()) / A_cal.sum() * 100.0), 4), "groups": {}}
        normalized = E_cal / sigL_pre[:, None]
        for scope, group_arr, group_key in [("empirical_pooled_xyz", groups_xyz, "XYZ"), ("empirical_pooled_abc_xyz", groups_cell, "ABC_XYZ"), ("empirical_pooled_all", groups_all, "ALL")]:
            mult = {}
            for g in pd.unique(group_arr):
                mask = group_arr == g
                mult[str(g)] = float(np.quantile(normalized[mask].ravel(), TARGET_CSL, method="linear"))
            multipliers_by_anchor[anchor]["groups"][group_key] = {k: round(v, 6) for k, v in mult.items()}
            q_std = np.array([mult[g] for g in group_arr])
            ss = np.maximum(q_std, 0.0) * sigL_pre
            rop_raw = F_hold + ss[:, None]
            rop_units = np.ceil(rop_raw).astype("int64")
            add_strategy(f"{anchor}__{scope}", "empirical_error_quantile", anchor, group_key, ss, rop_units, rop_raw, F_hold)

    policy_sku = pd.concat(sku_rows, ignore_index=True)
    policy_summary = pd.DataFrame(overall_rows)
    add_check(
        checks,
        "strategy_universe_and_rows",
        len(policy_sku) == EXPECTED["sku_rows"]
        and len(policy_summary) == EXPECTED["summary_rows"]
        and policy_sku["StrategyID"].nunique() == EXPECTED["strategies"]
        and policy_summary["StrategyID"].nunique() == EXPECTED["strategies"]
        and policy_sku.groupby("StrategyID")["StockCode"].nunique().eq(n).all()
        and policy_summary.groupby("StrategyID").size().eq(16).all()
        and set(policy_sku["StrategyID"]) == set(STRATEGY_IDS),
        {"sku_rows": len(policy_sku), "summary_rows": len(policy_summary), "strategies": int(policy_sku["StrategyID"].nunique())},
    )
    overall_tbl = policy_summary.loc[policy_summary["GroupType"].eq("ALL")].set_index("StrategyID")
    # 记录几个关键数值用于回归检查/报告
    key_expected = {
        "normal_09_full52_reference": 85.48,
        "normal_preholdout": 82.16,
        "moving_avg_4__empirical_pooled_xyz": 94.86,
        "moving_avg_4__empirical_pooled_all": 95.20,
        "moving_avg_4__empirical_sku": 84.32,
        "ses_alpha_0.2__empirical_sku": 83.86,
    }
    checks_rates = {k: float(overall_tbl.loc[k, "ServiceRatePct"]) for k in key_expected}
    add_check(
        checks,
        "key_strategy_service_reproducible",
        all(abs(checks_rates[k] - v) <= 0.05 for k, v in key_expected.items())
        and all(0.0 <= v <= 100.0 for v in policy_summary["ServiceRatePct"]),
        {"observed": checks_rates, "expected_approx": key_expected},
    )
    # 逻辑校验 & 无泄漏：校准只用 W<=46；验证周47–52不在μ/σ/误差校准中使用
    add_check(
        checks,
        "buffer_and_counts_valid",
        bool((policy_sku["SafetyStockRaw"] >= 0).all())
        and bool((policy_sku["HoldoutObservations"] == 5).all())
        and bool(policy_sku["HoldoutHits"].between(0, 5).all())
        and int(policy_sku.loc[policy_sku["StrategyID"].eq("normal_preholdout"), "SafetyStockUnits"].sum()) > 0
        and int(policy_sku.loc[policy_sku["StrategyID"].eq("moving_avg_4__empirical_pooled_xyz"), "SafetyStockUnits"].sum()) > 0,
        "SS非负、每个策略每SKU五个验证窗口、hits0–5；验证期不参与校准。",
    )
    add_check(
        checks,
        "summary_reconciles_to_sku",
        all(
            abs(
                policy_summary.loc[(policy_summary["StrategyID"] == sid) & (policy_summary["GroupType"] == "ALL"), "Hits"].iloc[0]
                - policy_sku.loc[policy_sku["StrategyID"] == sid, "HoldoutHits"].sum()
            ) == 0
            for sid in STRATEGY_IDS
        ),
        "各策略ALL命中数等于SKU级命中数和",
    )

    # ---------- 4. 输出CSV并回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(policy_sku, SKU_OUT_PATH, float_format="%.6f")
    atomic_write_csv(policy_summary, SUMMARY_OUT_PATH, float_format="%.6f")
    atomic_write_csv(cold, COLD_PATH, float_format="%.3f")
    read_sku = pd.read_csv(SKU_OUT_PATH, dtype={"StockCode": "string", "StrategyID": "string", "XYZClass": "string", "ABCClass": "string"})
    read_sum = pd.read_csv(SUMMARY_OUT_PATH, dtype={"StrategyID": "string", "GroupType": "string", "GroupValue": "string"})
    read_cold = pd.read_csv(COLD_PATH, dtype={"StockCode": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_sku) == len(policy_sku)
        and len(read_sum) == len(policy_summary)
        and len(read_cold) == len(cold) == 80
        and read_sku["StrategyID"].nunique() == 18
        and read_sum["StrategyID"].nunique() == 18
        and set(read_cold["StockCode"]) == set(cold["StockCode"])
        and abs(float(read_sum.loc[(read_sum["StrategyID"] == "normal_preholdout") & (read_sum["GroupType"] == "ALL"), "ServiceRatePct"].iloc[0]) - float(overall_tbl.loc["normal_preholdout", "ServiceRatePct"])) <= 1e-4,
        {"sku_rows": len(read_sku), "summary_rows": len(read_sum), "cold_rows": len(read_cold)},
    )
    hashes_after = {"weekly_demand_wide_adj24": sha256_file(WIDE_PATH), "abc_xyz_sku_adj24": sha256_file(SKU_PATH), "inventory_policy_baseline_09": sha256_file(INV_BASE_PATH)}
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 5. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "11_error_buffer_policy.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "weekly_demand_wide_adj24": {"path": WIDE_PATH.relative_to(ROOT).as_posix(), "rows": len(wide), "sha256": hashes_after["weekly_demand_wide_adj24"]},
            "abc_xyz_sku_adj24": {"path": SKU_PATH.relative_to(ROOT).as_posix(), "rows": len(all_sku), "sha256": hashes_after["abc_xyz_sku_adj24"]},
            "inventory_policy_baseline_09": {"path": INV_BASE_PATH.relative_to(ROOT).as_posix(), "rows": len(inv), "sha256": hashes_after["inventory_policy_baseline_09"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    design = {
        "target": "L=2周、CSL=95%、周期缺货概率5%；每两周提前期窗口实际需求A=W[o+1]+W[o+2]，F_LT=2×forecast level from history≤o。",
        "candidates": "XYZ可定义3889 SKU；剔除前46周需求与σ为0的80个冷启动SKU，得到成熟可比3809（X973/Y1941/Z895）。N18不纳入。",
        "calibration": "origin39..44六窗口覆盖W40–46；per-SKU raw误差分位/按组标准化误差分位只在此校准。",
        "holdout": "origin46..50五窗口覆盖W47–52；与校准实际周无重叠（W40–46 vs W47–52），相邻验证窗口共享一周，观测相关。",
        "normal_baseline": "Normal_preholdout仅用W1–46的μ/σ，z=1.6449；Normal09_full52为原09全52周基准在成熟3809上复算，含验证期信息，仅作乐观参考。",
        "empirical_formula": "低估误差e=A−F_LT>0为风险；SS_sku=max(0,Q0.95(e))；池化Q0.95(e/σL_pre)×σL_pre；ROP_t=ceil(F_t^LT+SS)。",
        "leakage_notes": "预测origins只用≤origin历史，校准不触碰验证actual；但ABC/XYZ分组标签来自全52周画像，池化使用事后标签；验证窗口重叠，不是独立样本。",
        "scope": "是假设下的策略比较，不是利润/成本最优，也无真实库存/提前期；不做最终生产策略宣称。",
    }
    # overview records clean
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list): return [clean(v) for v in o]
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, float) and math.isnan(o): return None
        return o
    summary = {
        "metadata": metadata,
        "design": design,
        "cold_start": {
            "count": len(cold),
            "by_xyz": cold["XYZClass"].value_counts().to_dict(),
            "by_abc": cold["ABCClass"].value_counts().to_dict(),
            "total_week1_52_demand": int(cold["Full52DemandTotal"].sum()),
            "total_holdout_weeks47_52_demand": int(cold["Holdout47_52DemandTotal"].sum()),
            "note": "前46周无需求，不能从成熟历史估计μ/σ或做正常安全库存；应走新品/冷启动流程，不能把全期事后均值当实时可用。",
        },
        "overall_strategies": policy_summary.loc[policy_summary["GroupType"].eq("ALL")].to_dict("records"),
        "by_xyz": policy_summary.loc[policy_summary["GroupType"].eq("XYZ")].to_dict("records"),
        "multipliers_by_anchor": multipliers_by_anchor,
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(clean(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report_text = build_markdown(clean(summary), policy_summary)
    atomic_write_text(REPORT_PATH, report_text)
    manifest_outputs = []
    for path, rows in [(SKU_OUT_PATH, len(policy_sku)), (SUMMARY_OUT_PATH, len(policy_summary)), (COLD_PATH, len(cold)), (SUMMARY_PATH, None), (REPORT_PATH, None)]:
        manifest_outputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows})
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": WIDE_PATH.relative_to(ROOT).as_posix(), "bytes": WIDE_PATH.stat().st_size, "sha256": hashes_after["weekly_demand_wide_adj24"], "rows": len(wide)},
            {"path": SKU_PATH.relative_to(ROOT).as_posix(), "bytes": SKU_PATH.stat().st_size, "sha256": hashes_after["abc_xyz_sku_adj24"], "rows": len(all_sku)},
            {"path": INV_BASE_PATH.relative_to(ROOT).as_posix(), "bytes": INV_BASE_PATH.stat().st_size, "sha256": hashes_after["inventory_policy_baseline_09"], "rows": len(inv)},
        ],
        "outputs": manifest_outputs,
        "note": "error_buffer_manifest.json 不列自身哈希；比较仅基于成熟历史SKU，80个冷启动单列。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"误差缓冲策略比较完成：成熟可比 {n:,} SKU；冷启动单列 {len(cold)} 个；18策略×5验证窗口")
    show_ids = ["normal_09_full52_reference", "normal_preholdout", "moving_avg_4__empirical_sku", "moving_avg_4__empirical_pooled_xyz", "moving_avg_4__empirical_pooled_all", "ses_alpha_0.2__empirical_pooled_xyz"]
    for sid in show_ids:
        r = overall_tbl.loc[sid]
        print(f"  {sid:42s} CSL={r.ServiceRatePct:.2f}% 中位SS={r.MedianSafetyStockRaw:.2f}件({r.MedianSSWeeksPre:.2f}周) 中位ROP={r.MedianHoldoutROPUnits:.1f}")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"SKU策略：{SKU_OUT_PATH}")
    print(f"报告：{REPORT_PATH}")


def build_markdown(summary: dict, policy_summary: pd.DataFrame) -> str:
    meta = summary["metadata"]
    quality = summary["quality_summary"]
    cold = summary["cold_start"]
    overall = policy_summary.loc[policy_summary["GroupType"].eq("ALL")].copy()
    byxyz = policy_summary.loc[policy_summary["GroupType"].eq("XYZ")].copy()
    lines = [
        "# 11｜误差分位安全库存策略：时间顺序校准与留出比较",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        "- 输入：`weekly_demand_wide_adj24.csv`、`abc_xyz_sku_adj24.csv`、`inventory_policy_baseline.csv`（09）；输入未改写：**" + str(meta["inputs_unchanged"]) + "**",
        f"- 质量校验：**{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 这一步回答什么，以及一个必须先处理的公平性问题",
        "",
        "目标：固定提前期L=2周、目标周期服务水平CSL=95%，比较：",
        "",
        "1. 09的历史μ/σ正态公式；",
        "2. 用滚动预测的**低估误差**（实际−预测）的历史分位作安全库存。",
        "",
        "**冷启动发现**：XYZ可定义3889 SKU中，有 **80个SKU在前46周需求全为0**，只在最后6周才出现销售（多为新品/晚出现）。"
        "若用前46周算μ/σ会得到0，正常公式会把ROP设为0，无法合理预测；用全52周算则偷看了未来。"
        f"这80个按XYZ分布：{cold['by_xyz']}；按ABC：{cold['by_abc']}；它们W47–52合计需求 {cold['total_holdout_weeks47_52_demand']:,}件。"
        "本脚本将其单列（`error_buffer_cold_start_skus.csv`），不强行混入策略排名；应另走新品/冷启动补货流程。",
        "",
        "公平比较对象：其余 **3,809个成熟SKU**（X973/Y1941/Z895）。",
        "",
        "## 2. 时间顺序的校准与验证（避免用同一批误差自证）",
        "",
        "- 两周提前期实际需求窗口：`A(o)=W[o+1]+W[o+2]`；预测`F_LT(o)=2×forecast level(o)`（naive/MA/SES对未来周的水平相同）。",
        "- **校准期**：origin=39…44，对应实际周W40–41,…,W45–46，共6个窗口；经验分位仅用这6个窗口的误差估计。",
        "- **留出验证期**：origin=46…50，对应W47–48,…,W51–52，共5个窗口；与校准实际周完全不重叠。",
        "- 历史μ、σ只由W1–46计算（ddof=0）；预测在origin o只用≤o的已知数据。相邻验证窗口共享一周，观测相关，不能当独立显著样本。",
        "- **限制披露**：ABC/XYZ标签来自全52周画像，按XYZ/ABC×XYZ池化时用到事后标签；因此这是策略比较，不是完全前瞻的生产验证。",
        "",
        "### 2.1 策略定义",
        "",
        "- `Normal_preholdout`（公平基准）：`μL=2×μ(W1–46)`、`σL=√2×σ(W1–46)`、`SS=z×σL`、`ROP=ceil(μL+SS)`，z=1.6449，不随预测滚动。",
        "- `Normal_09_full52_reference`：原09全52周基准在成熟3809上复算；包含验证期信息，仅作乐观参考。",
        "- `empirical_sku`：每个SKU的6个校准误差e=A−F_LT，取 `SSraw=max(0,Q95(e))`；",
        "- `empirical_pooled_xyz` / `empirical_pooled_abc_xyz` / `empirical_pooled_all`：将校准误差标准化 `e/σL_pre`，在对应组内池化取Q95乘回该SKU的`σL_pre`；",
        "- 经验策略每个留出窗口的 `ROP_t=ceil(F_t^LT+SS固定校准)`；验证期不再调参。",
        "",
        "## 3. 总体结果：实际达成的服务水平与缓冲成本",
        "",
        "**ServiceRate** = 留出5窗口×SKU中 `实际≤ROP取整` 的比例；目标95%，负Gap=未达标。**中位SS件数/周数只作跨策略相对成本代理，不能跨SKU相加，也不等同资金占用（无成本数据）。**",
        "",
        "| 策略（按ServiceRate降序） | 类型/锚 | 实际CSL | Gap(pp) | 中位SS(件) | 中位SS(周均) | P90 SS(周均) | 中位ROP(件) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    view = overall.sort_values(["ServiceRatePct", "StrategyID"], ascending=[False, True])
    for r in view.itertuples(index=False):
        short = r.StrategyID.replace("__empirical_", " ∕ ").replace("__", " ∕ ")
        lines.append(f"| `{short}` | {r.Family} / {r.AnchorModel} | {r.ServiceRatePct:.2f}% | {r.ServiceGapPct:+.2f} | {r.MedianSafetyStockRaw:.2f} | {r.MedianSSWeeksPre:.2f} | {r.P90SSWeeksPre:.2f} | {r.MedianHoldoutROPUnits:.1f} |")
    lines += [
        "",
        "### 3.1 最关键的结果（不用18行自己找）",
        "",
        "- **正态公式在时间外没有达到95%**：事前 `Normal_preholdout` 在成熟SKU上实际仅约 **82.16%**，即使偷看全52周的 `Normal_09_full52` 参考也约 **85.48%**。"
        "说明“名义95%服务水平”在非正态、间歇、分布漂移的零售周需求上会显著打折；不能把09公式值当成真实保证。",
        "- **按SKU单独取经验分位不可靠**：只有6个校准误差，95%分位几乎等于最大误差但样本噪声大；4个锚的per-SKU实际CSL约 **82%–86%**，多数仍达不到95%，且中位SS件数反而更小（约8–15件），并没有免费提高服务。",
        "- **池化组内误差显著提升，但缓冲成本也明显上升**：按XYZ/ABC-XYZ/ALL池化后实际CSL多在 **94.3%–95.2%**，接近目标95%；中位SS约 **49–55件/约9–10周均需求**，相对事前正态基准中位约28件/4.7周，**安全库存约增加到1.8–2倍**（仅件数中位、非总资金）。",
        "- **没有一个策略同时免费满足所有子组95%**：例如 `moving_avg_4__empirical_pooled_xyz` 总体约94.86%，但X/Y/Z仍各自约94.2/94.3/96.9%；`moving_avg_4__empirical_pooled_all`总体最高约95.20%，但Y组只有约93.5%。目标是否按总体、每类或每SKU约束必须业务明确。",
        "- 锚模型比较：按XYZ池化的MA4总体94.86%略高于SES94.36%、MA8 94.51%；MA4在10中也有较温和的负偏差（-16.8%校准累计），比SES(-21.6%)少靠低估。但差异只有零点几个百分点，不能宣称统计显著或最优；选择缓冲策略是服务—库存成本权衡。",
        "",
        "### 3.2 分XYZ的实际CSL（%）",
        "",
        "| 策略 | X | Y | Z | 总体 |",
        "|---|---:|---:|---:|---:|",
    ]
    byxyz_pivot = byxyz.pivot(index="StrategyID", columns="GroupValue", values="ServiceRatePct")
    # show reference + all pooled strategies; skip per-sku noisy duplicate anchors? include all18 but table manageable
    for sid in view["StrategyID"]:
        if sid in byxyz_pivot.index:
            row = byxyz_pivot.loc[sid]
            overall_rate = float(overall.loc[overall["StrategyID"].eq(sid), "ServiceRatePct"].iloc[0])
            lines.append(f"| `{sid.replace('__empirical_', ' ∕ ').replace('__', ' ∕ ')}` | {row.get('X', np.nan):.2f} | {row.get('Y', np.nan):.2f} | {row.get('Z', np.nan):.2f} | {overall_rate:.2f} |")
    lines += [
        "",
        "## 4. 读结论：服务更真实，但代价也要明说",
        "",
        "- 对比目标：09的95%来自**正态假设**，在时间外只实现约82–85%；误差池化把服务拉回约95%，代价是安全库存中位周数从约4.7周升到约9–10周。不能只报“服务水平提升”，必须同时报缓冲成本上升。",
        "- 误差校准池化有效，是因为它把“零售需求右偏、低估更常见”的**实际历史误差形状**放进了缓冲，而不是假设对称正态。但池化依赖事后XYZ标签，且留出只有5个相关窗口；应视为候选策略，不是最终生产结论。",
        "- 对高价值A与Z类没有做单独成本加权；所有SKU每件含义不同，中位SS周数是相对缓冲尺度，不是总金额。若真实业务有缺货损失/持有成本/MOQ/仓容，应进一步用成本优化选择；本数据没有。",
        "- 下一步若要选策略：推荐把 `moving_avg_4__empirical_pooled_xyz` 作为候选主策略，优点是用分组误差分布、总体接近95%且X/Y/Z较均衡；但它的中位SS周数较高（约9.75周），需在报告中明确库存投入取舍。也可保留全局池化MA4作为总体95%备选，但要暴露Y组低于95%的代价。",
        "",
        "## 5. 冷启动80个SKU",
        "",
        "这些SKU前46周历史需求为0、最后6周才出现，不能用成熟SKU的μ/σ/误差池化方法直接套。明细：`data/cleaned/error_buffer_cold_start_skus.csv`（含全52周、前46周、留出期需求）。"
        "下一步需单独定义新品预测/初始库存/首单策略，不能把它们当作“σ=0所以不用库存”。",
        "",
        "## 6. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/error_buffer_policy_sku.csv` | 18策略×3809成熟SKU=68,562行：SS raw/units、中位ROP、五窗口hits/service |",
        "| `data/cleaned/error_buffer_policy_summary.csv` | 18策略×(ALL/ABC/XYZ/ABC-XYZ)=288行：实际CSL、Gap、SS成本代理、ROP等 |",
        "| `data/cleaned/error_buffer_cold_start_skus.csv` | 80个冷启动SKU及需求诊断 |",
        "| `data/cleaned/error_buffer_summary.json` | 规则、冷启动、策略总体/分组、池化乘数、质量校验 |",
        "| `data/cleaned/error_buffer_manifest.json` | 输入/输出SHA-256清单 |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
