#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""12｜固化用户确认的候选策略表，并生成一页业务结论。

已确认候选主策略：
  moving_avg_4__empirical_pooled_xyz
  - 最近4周均值作周需求水平预测；
  - L=2周提前期，F_LT=2×最近4周均值水平；
  - 目标CSL=95%；
  - 用W40–46六个两周窗口的MA4低估误差，按XYZ组标准化后取Q95乘回历史σL_pre；
  - 组乘数：X=2.358227, Y=3.380148, Z=3.46738；
  - ROP_t=ceil(F_LT_t+SS_校准)；在W47–52五个不重叠实际周的留出验证CSL94.86%。
  - 80个冷启动、18个N不套用该策略，分别走人工新品/无需求审查。

本步骤只固化已确认的候选策略与内部分析结果，不是生产上线、不是成本最优，也没有实际降本数据。

输出（均新增，不覆盖历史）：
  data/cleaned/final_sku_policy.csv
  data/cleaned/final_strategy_parameters.csv
  data/cleaned/final_strategy_summary.json
  data/cleaned/final_strategy_manifest.json
  report/12_最终策略与一页业务结论.md

运行：
  python 12_finalize_strategy.py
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
SKU_PATH = CLEAN_DIR / "abc_xyz_sku_adj24.csv"
WIDE_PATH = CLEAN_DIR / "weekly_demand_wide_adj24.csv"
POLICY_SKU_PATH = CLEAN_DIR / "error_buffer_policy_sku.csv"
POLICY_SUM_PATH = CLEAN_DIR / "error_buffer_policy_summary.csv"
ERR_SUMMARY_PATH = CLEAN_DIR / "error_buffer_summary.json"

FINAL_SKU_PATH = CLEAN_DIR / "final_sku_policy.csv"
PARAM_PATH = CLEAN_DIR / "final_strategy_parameters.csv"
SUMMARY_PATH = CLEAN_DIR / "final_strategy_summary.json"
MANIFEST_PATH = CLEAN_DIR / "final_strategy_manifest.json"
REPORT_PATH = ROOT / "report" / "12_最终策略与一页业务结论.md"

STRATEGY_ID = "moving_avg_4__empirical_pooled_xyz"
EXPECTED_SKU_SHA256 = "6CF05CD639F3F68BE7937A3F3F2AC167708EC247EEACE3C73137137184567562"
EXPECTED_WIDE_SHA256 = "132071288C45D478CFB2C9E63D8CEEB0D0879CE2EC3CED529C6C42C72FD4C9A4"
EXPECTED_POLICY_SKU_SHA256 = "1D5A2EEC88FA67B082712AEB945782B0DAFAF73A621DB3BC366434A17D5E9BC1"
EXPECTED_POLICY_SUM_SHA256 = "212B233DBB4849D7C62598585FF5A71E186214AD0A3FAAFF24C705C1B8CC2C94"
EXPECTED_ERR_SUMMARY_SHA256 = "A1E3CF97E811AF088D3AF616B352C4939DCF4E76ADC8A471A4D4C3368F972914"

TARGET_CSL = 0.95
LEAD_TIME = 2
LOOKBACK = 4
MULTIPLIERS = {"X": 2.358227, "Y": 3.380148, "Z": 3.46738}
EXPECTED = {
    "all_skus": 3907,
    "calibrated": 3809,
    "cold_start": 80,
    "N": 18,
    "overall_service_pct": 94.864794,
    "overall_hits": 18067,
    "overall_obs": 19045,
    "median_ss_raw": 51.392628,
    "median_ss_weeks": 9.750346,
    "normal_pre_service_pct": 82.158,
    "normal_pre_median_ss_raw": 28.055,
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
    for path in [SKU_PATH, WIDE_PATH, POLICY_SKU_PATH, POLICY_SUM_PATH, ERR_SUMMARY_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "abc_xyz_sku_adj24": sha256_file(SKU_PATH),
        "weekly_demand_wide_adj24": sha256_file(WIDE_PATH),
        "error_buffer_policy_sku": sha256_file(POLICY_SKU_PATH),
        "error_buffer_policy_summary": sha256_file(POLICY_SUM_PATH),
        "error_buffer_summary": sha256_file(ERR_SUMMARY_PATH),
    }
    expected_hashes = {
        "abc_xyz_sku_adj24": EXPECTED_SKU_SHA256,
        "weekly_demand_wide_adj24": EXPECTED_WIDE_SHA256,
        "error_buffer_policy_sku": EXPECTED_POLICY_SKU_SHA256,
        "error_buffer_policy_summary": EXPECTED_POLICY_SUM_SHA256,
        "error_buffer_summary": EXPECTED_ERR_SUMMARY_SHA256,
    }
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不匹配：{hashes_before}")

    sku = pd.read_csv(
        SKU_PATH,
        usecols=["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "SalesAmount", "CV", "MeanWeeklyDemand", "StdWeeklyDemand"],
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string"},
    )
    wide = pd.read_csv(WIDE_PATH, dtype={"StockCode": "string"})
    policy_sku = pd.read_csv(POLICY_SKU_PATH, dtype={"StrategyID": "string", "StockCode": "string", "ABCClass": "string", "XYZClass": "string"})
    policy_sum = pd.read_csv(POLICY_SUM_PATH, dtype={"StrategyID": "string", "GroupType": "string", "GroupValue": "string"})
    err_summary = json.loads(ERR_SUMMARY_PATH.read_text(encoding="utf-8"))
    checks: list[dict] = []
    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "confirmed_strategy_exists",
        err_summary["quality_summary"]["all_passed"]
        and err_summary["overall_strategies"] is not None
        and len(sku) == EXPECTED["all_skus"]
        and set(policy_sku["StrategyID"]) >= {STRATEGY_ID},
        {"all_skus": len(sku), "policy_strategies": int(policy_sku["StrategyID"].nunique())},
    )

    selected = policy_sku.loc[policy_sku["StrategyID"].eq(STRATEGY_ID)].copy()
    selected["SafetyStockUnits"] = pd.to_numeric(selected["SafetyStockUnits"], errors="raise").astype("int64")
    selected_summary = policy_sum.loc[policy_sum["StrategyID"].eq(STRATEGY_ID)].copy()
    selected_overall = selected_summary.loc[selected_summary["GroupType"].eq("ALL")].iloc[0]
    add_check(
        checks,
        "selected_policy_parameters",
        len(selected) == EXPECTED["calibrated"]
        and selected["StockCode"].nunique() == EXPECTED["calibrated"]
        and dict(zip(selected_summary.loc[selected_summary["GroupType"].eq("XYZ"), "GroupValue"], selected_summary.loc[selected_summary["GroupType"].eq("XYZ"), "ServiceRatePct"].round(6))) == {"X": 94.224049, "Y": 94.250386, "Z": 96.893855}
        and abs(float(selected_overall["ServiceRatePct"]) - EXPECTED["overall_service_pct"]) <= 0.001
        and int(selected_overall["Hits"]) == EXPECTED["overall_hits"]
        and int(selected_overall["HoldoutObservations"]) == EXPECTED["overall_obs"]
        and err_summary["multipliers_by_anchor"]["moving_avg_4"]["groups"]["XYZ"] == MULTIPLIERS
        and abs(float(selected_overall["MedianSafetyStockRaw"]) - EXPECTED["median_ss_raw"]) <= 0.001
        and abs(float(selected_overall["MedianSSWeeksPre"]) - EXPECTED["median_ss_weeks"]) <= 0.001,
        {"overall_service_pct": float(selected_overall["ServiceRatePct"]), "xyz_service": selected_summary.loc[selected_summary["GroupType"].eq("XYZ"), ["GroupValue", "ServiceRatePct"]].to_dict("records"), "median_ss_raw": float(selected_overall["MedianSafetyStockRaw"]), "multipliers": err_summary["multipliers_by_anchor"]["moving_avg_4"]["groups"]["XYZ"]},
    )

    # ---------- 1. 全3907 SKU最终候选策略状态 ----------
    final = sku.copy()
    final["SalesAmount"] = final["SalesAmount"].round(3)
    for col in ["SafetyStockRaw", "SafetyStockUnits", "HoldoutObs", "HoldoutHits", "HoldoutServicePct", "NextLeadTimeForecastRaw", "NextReorderPointRaw", "NextReorderPointUnits"]:
        final[col] = pd.Series(pd.NA, index=final.index, dtype="Float64")
    final["PolicyStatus"] = ""
    final["PolicyName"] = ""
    final["ForecastMethod"] = ""
    final["ActionNote"] = ""

    selected_idx = selected.set_index("StockCode")
    mature_mask = final["StockCode"].isin(selected_idx.index)
    cold_mask = ~mature_mask & ~final["XYZClass"].eq("N")
    n_mask = final["XYZClass"].eq("N")
    add_check(
        checks,
        "status_partition",
        int(mature_mask.sum()) == EXPECTED["calibrated"]
        and int(cold_mask.sum()) == EXPECTED["cold_start"]
        and int(n_mask.sum()) == EXPECTED["N"]
        and int(mature_mask.sum() + cold_mask.sum() + n_mask.sum()) == EXPECTED["all_skus"],
        {"calibrated": int(mature_mask.sum()), "cold_start": int(cold_mask.sum()), "N": int(n_mask.sum())},
    )

    # 下一个补货周期的F_LT：对成熟SKU用截至W52的最近4周水平×2；仅候选策略的参数，不是下注实际需求。
    wide_idx = wide.set_index("StockCode")
    last4_level = wide_idx.loc[final.loc[mature_mask, "StockCode"], ["W49", "W50", "W51", "W52"]].mean(axis=1)
    next_forecast = 2.0 * last4_level.to_numpy(dtype=float)
    ss_raw_mature = selected_idx.loc[final.loc[mature_mask, "StockCode"], "SafetyStockRaw"].to_numpy(dtype=float)
    next_rop_raw = next_forecast + ss_raw_mature
    next_rop_units = np.ceil(next_rop_raw).astype("int64")

    final.loc[mature_mask, "PolicyStatus"] = "calibrated_candidate"
    final.loc[mature_mask, "PolicyName"] = STRATEGY_ID
    final.loc[mature_mask, "ForecastMethod"] = "moving_avg_4"
    final.loc[mature_mask, "SafetyStockRaw"] = np.round(ss_raw_mature, 6)
    final.loc[mature_mask, "SafetyStockUnits"] = selected_idx.loc[final.loc[mature_mask, "StockCode"], "SafetyStockUnits"].to_numpy(dtype=float)
    final.loc[mature_mask, "HoldoutObs"] = selected_idx.loc[final.loc[mature_mask, "StockCode"], "HoldoutObservations"].to_numpy(dtype=float)
    final.loc[mature_mask, "HoldoutHits"] = selected_idx.loc[final.loc[mature_mask, "StockCode"], "HoldoutHits"].to_numpy(dtype=float)
    final.loc[mature_mask, "HoldoutServicePct"] = selected_idx.loc[final.loc[mature_mask, "StockCode"], "SKUServiceRatePct"].to_numpy(dtype=float)
    final.loc[mature_mask, "NextLeadTimeForecastRaw"] = np.round(next_forecast, 6)
    final.loc[mature_mask, "NextReorderPointRaw"] = np.round(next_rop_raw, 6)
    final.loc[mature_mask, "NextReorderPointUnits"] = next_rop_units
    final.loc[mature_mask, "ActionNote"] = "A-X/Y等按分层策略管理；公式化候选参数需结合真实提前期/成本/仓容复核后再执行。"
    final.loc[cold_mask, "PolicyStatus"] = "cold_start_insufficient_history"
    final.loc[cold_mask, "PolicyName"] = "manual_new_product_review"
    final.loc[cold_mask, "ForecastMethod"] = "none"
    final.loc[cold_mask, "ActionNote"] = "前46周零需求、后6周才出现；不能套成熟σ/误差公式，转新品首单/人工审核。"
    final.loc[n_mask, "PolicyStatus"] = "no_window_demand_review"
    final.loc[n_mask, "PolicyName"] = "manual_no_window_demand_review"
    final.loc[n_mask, "ForecastMethod"] = "none"
    final.loc[n_mask, "ActionNote"] = "52周窗口需求0、CV未定义；先查停售/季节/数据遗漏，不按公式补货。"
    for col in ["SafetyStockUnits", "NextReorderPointUnits", "HoldoutHits", "HoldoutObs"]:
        final[col] = pd.to_numeric(final[col], errors="coerce").astype("Int64")
    final["LeadTimeWeeks"] = LEAD_TIME
    final["TargetCSL"] = TARGET_CSL

    final = final[
        ["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "SalesAmount", "CV", "MeanWeeklyDemand", "StdWeeklyDemand", "PolicyStatus", "PolicyName", "ForecastMethod", "LeadTimeWeeks", "TargetCSL", "SafetyStockRaw", "SafetyStockUnits", "NextLeadTimeForecastRaw", "NextReorderPointRaw", "NextReorderPointUnits", "HoldoutHits", "HoldoutObs", "HoldoutServicePct", "ActionNote"]
    ].sort_values("ABCRank").reset_index(drop=True)

    add_check(
        checks,
        "final_policy_values",
        len(final) == EXPECTED["all_skus"]
        and final["PolicyStatus"].value_counts().to_dict() == {"calibrated_candidate": 3809, "cold_start_insufficient_history": 80, "no_window_demand_review": 18}
        and final.loc[mature_mask, "SafetyStockRaw"].notna().all()
        and final.loc[~mature_mask, ["SafetyStockRaw", "SafetyStockUnits", "NextLeadTimeForecastRaw", "NextReorderPointRaw", "NextReorderPointUnits"]].isna().all().all()
        and bool((final.loc[mature_mask, "NextLeadTimeForecastRaw"] >= 0).all())
        and bool((final.loc[mature_mask, "NextReorderPointRaw"] >= final.loc[mature_mask, "NextLeadTimeForecastRaw"]).all())
        and np.array_equal(final.loc[mature_mask, "NextReorderPointUnits"].astype("int64").to_numpy(), np.ceil(final.loc[mature_mask, "NextReorderPointRaw"].astype("float64")).astype("int64"))
        and bool((final.loc[mature_mask, "SafetyStockRaw"] >= 0).all()),
        {"status_counts": final["PolicyStatus"].value_counts().to_dict(), "next_forecast_sum": round(float(final["NextLeadTimeForecastRaw"].sum()), 2), "next_rop_units_sum": int(final["NextReorderPointUnits"].sum())},
    )
    # 用校准乘数独立复算：SS/σL_pre = 多乘数
    W = wide_idx.loc[final.loc[mature_mask, "StockCode"], [f"W{i:02d}" for i in range(1, 47)]].to_numpy(dtype=float)
    sigL_pre = W.std(axis=1, ddof=0) * math.sqrt(2.0)
    expected_mult = final.loc[mature_mask, "XYZClass"].map(MULTIPLIERS).to_numpy(dtype=float)
    add_check(
        checks,
        "pooled_multiplier_recompute",
        np.allclose(final.loc[mature_mask, "SafetyStockRaw"].to_numpy(dtype=float), expected_mult * sigL_pre, atol=1e-4),
        {"max_abs_diff": float(np.max(np.abs(final.loc[mature_mask, "SafetyStockRaw"].to_numpy(dtype=float) - expected_mult * sigL_pre)))},
    )

    # ---------- 2. 组参数表 ----------
    xyz_summary = selected_summary.loc[selected_summary["GroupType"].eq("XYZ")].set_index("GroupValue")
    params = pd.DataFrame(
        [
            {
                "XYZClass": z,
                "SKUs": int(xyz_summary.loc[z, "SKUs"]),
                "ForecastMethod": "moving_avg_4",
                "LookbackWeeks": LOOKBACK,
                "LeadTimeWeeks": LEAD_TIME,
                "TargetCSL": TARGET_CSL,
                "ErrorBufferMultiplier": MULTIPLIERS[z],
                "HoldoutServicePct": float(xyz_summary.loc[z, "ServiceRatePct"]),
                "HoldoutHits": int(xyz_summary.loc[z, "Hits"]),
                "HoldoutObservations": int(xyz_summary.loc[z, "HoldoutObservations"]),
                "Formula": "SS=BufferMultiplier×σL_pre；ROP_t=ceil(2×最近4周均值+SS)",
            }
            for z in ["X", "Y", "Z"]
        ]
    )

    # ---------- 3. 写盘与回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(final, FINAL_SKU_PATH, float_format="%.6f")
    atomic_write_csv(params, PARAM_PATH, float_format="%.6f")
    read_final = pd.read_csv(FINAL_SKU_PATH, dtype={"StockCode": "string", "ABCClass": "string", "XYZClass": "string", "PolicyStatus": "string", "PolicyName": "string"})
    read_params = pd.read_csv(PARAM_PATH, dtype={"XYZClass": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_final) == 3907
        and read_final["StockCode"].nunique() == 3907
        and read_final["PolicyStatus"].value_counts().to_dict() == {"calibrated_candidate": 3809, "cold_start_insufficient_history": 80, "no_window_demand_review": 18}
        and len(read_params) == 3
        and np.allclose(read_params["ErrorBufferMultiplier"].to_numpy(dtype=float), [MULTIPLIERS[z] for z in ["X", "Y", "Z"]], atol=1e-6)
        and abs(float(read_final.loc[read_final["PolicyStatus"].eq("calibrated_candidate"), "SafetyStockRaw"].median()) - EXPECTED["median_ss_raw"]) <= 0.001
        and bool(read_final.loc[read_final["PolicyStatus"].ne("calibrated_candidate"), ["SafetyStockRaw", "NextReorderPointUnits"]].isna().all().all()),
        {"final_rows": len(read_final), "params_rows": len(read_params), "status_counts": read_final["PolicyStatus"].value_counts().to_dict()},
    )
    hashes_after = {
        "abc_xyz_sku_adj24": sha256_file(SKU_PATH),
        "weekly_demand_wide_adj24": sha256_file(WIDE_PATH),
        "error_buffer_policy_sku": sha256_file(POLICY_SKU_PATH),
        "error_buffer_policy_summary": sha256_file(POLICY_SUM_PATH),
        "error_buffer_summary": sha256_file(ERR_SUMMARY_PATH),
    }
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 4. JSON 汇总与一页业务结论 ----------
    normal_row = policy_sum.loc[(policy_sum["StrategyID"].eq("normal_preholdout")) & (policy_sum["GroupType"].eq("ALL"))].iloc[0]
    summary = {
        "metadata": {
            "generated_at_utc": started_at,
            "script": "12_finalize_strategy.py",
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "inputs_unchanged": hashes_before == hashes_after,
            "inputs": hashes_after,
        },
        "confirmed_candidate_policy": {
            "strategy_id": STRATEGY_ID,
            "forecast_method": "moving_avg_4",
            "forecast_level": "mean(W49–W52) at end of W52; F_LT=2×level for next lead-time window",
            "lead_time_weeks": LEAD_TIME,
            "target_csl": TARGET_CSL,
            "buffer_multipliers_xyz": MULTIPLIERS,
            "calibration": "W40–46 six two-week windows using MA4 underforecast errors normalized by σL_pre=√2×std(W1–46), pooled by XYZ, Q95.",
            "holdout": "W47–52 five non-overlapping actual weeks; no re-calibration.",
            "overall_service_pct": float(selected_overall["ServiceRatePct"]),
            "holdout_hits": int(selected_overall["Hits"]),
            "holdout_observations": int(selected_overall["HoldoutObservations"]),
            "xyz_service_pct": {z: float(xyz_summary.loc[z, "ServiceRatePct"]) for z in ["X", "Y", "Z"]},
            "median_safety_stock_raw": float(selected_overall["MedianSafetyStockRaw"]),
            "median_safety_stock_units": float(selected_overall["MedianSafetyStockUnits"]),
            "median_safety_stock_weeks_pre": float(selected_overall["MedianSSWeeksPre"]),
            "p90_safety_stock_weeks_pre": float(selected_overall["P90SSWeeksPre"]),
            "normal_preholdout_service_pct": float(normal_row["ServiceRatePct"]),
            "normal_preholdout_median_ss_raw": float(normal_row["MedianSafetyStockRaw"]),
            "normal_preholdout_median_ss_weeks": float(normal_row["MedianSSWeeksPre"]),
            "service_gain_pp_vs_normal_preholdout": round(float(selected_overall["ServiceRatePct"]) - float(normal_row["ServiceRatePct"]), 4),
            "median_buffer_ratio_vs_normal_preholdout": round(float(selected_overall["MedianSafetyStockRaw"]) / float(normal_row["MedianSafetyStockRaw"]), 4),
        },
        "scope": {
            "all_entity_skus": len(final),
            "calibrated_candidate_skus": int(mature_mask.sum()),
            "cold_start_not_calibrated": int(cold_mask.sum()),
            "N_no_window_demand_not_calibrated": int(n_mask.sum()),
            "note": "最终策略表覆盖全部3907；只有3809成熟SKU有公式化候选参数。80冷启动、18N分别人工审查，数值留空。",
        },
        "cautions": [
            "公开数据集、假设情景；不是企业上线/实际降本/最优模型。",
            "80冷启动SKU前46周零需求，需要新品首单流程；N18窗口内无需求，需查停售/季节/数据。",
            "验证5窗口共享周且分组标签为全期事后画像；有效样本有限。",
            "缓冲成本上升；无库存成本/缺货损失/MOQ/仓容，不能声称利润最优。",
            "阈值与校准来自本窗口；真实部署需滚动重估/漂移监控。",
        ],
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_one_page(summary)
    atomic_write_text(REPORT_PATH, report_text)
    manifest_outputs = []
    for path, rows in [(FINAL_SKU_PATH, len(final)), (PARAM_PATH, len(params)), (SUMMARY_PATH, None), (REPORT_PATH, None)]:
        manifest_outputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows})
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": SKU_PATH.relative_to(ROOT).as_posix(), "bytes": SKU_PATH.stat().st_size, "sha256": hashes_after["abc_xyz_sku_adj24"], "rows": len(sku)},
            {"path": WIDE_PATH.relative_to(ROOT).as_posix(), "bytes": WIDE_PATH.stat().st_size, "sha256": hashes_after["weekly_demand_wide_adj24"], "rows": len(wide)},
            {"path": POLICY_SKU_PATH.relative_to(ROOT).as_posix(), "bytes": POLICY_SKU_PATH.stat().st_size, "sha256": hashes_after["error_buffer_policy_sku"], "rows": len(policy_sku)},
            {"path": POLICY_SUM_PATH.relative_to(ROOT).as_posix(), "bytes": POLICY_SUM_PATH.stat().st_size, "sha256": hashes_after["error_buffer_policy_summary"], "rows": len(policy_sum)},
            {"path": ERR_SUMMARY_PATH.relative_to(ROOT).as_posix(), "bytes": ERR_SUMMARY_PATH.stat().st_size, "sha256": hashes_after["error_buffer_summary"], "rows": None},
        ],
        "outputs": manifest_outputs,
        "note": "final_strategy_manifest.json 不列自身哈希；最终策略表含3809 calibrated_candidate +80 cold_start +18 N。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print("最终候选策略表完成：", final["PolicyStatus"].value_counts().to_dict())
    print(f"选中策略 {STRATEGY_ID}：实际CSL {selected_overall['ServiceRatePct']:.2f}%（目标95%）；中位SS {selected_overall['MedianSafetyStockRaw']:.2f}件/{selected_overall['MedianSSWeeksPre']:.2f}周")
    print("分组乘数：X=2.358227 Y=3.380148 Z=3.467380；冷启动80、N18留空人工审查")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"最终表：{FINAL_SKU_PATH}")
    print(f"一页结论：{REPORT_PATH}")


def build_one_page(summary: dict) -> str:
    p = summary["confirmed_candidate_policy"]
    sc = summary["scope"]
    quality = summary["quality_summary"]
    lines = [
        "# Online Retail 供应链数据分析：一页业务结论",
        "",
        "> 公开数据集（541,909条发票明细）的独立作品；结论是假设情景与候选策略，不是企业上线结果，也不宣称实际降本。",
        "",
        "## 一句话结论",
        "",
        "先把“哪些行算真实需求、哪些SKU值得投入、哪些需求预测可信”审计清楚，再给出一个在时间外验证中更接近目标服务水平的补货候选："
        "**最近4周均值预测 + 按XYZ池化的两周低估误差95%分位缓冲**，留出期实际CSL约 **94.86%**，但中位安全库存由事前正态基准的约4.7周升至约9.8周，服务提升有明确库存代价。",
        "",
        "## 1. 数据底座：可复现、先审计后建模",
        "",
        "- 541,909×8原始行 → 有效销售530,103行/10,655,622.48；清理C取消、非C负数量库存调整、坏账和零价行，保留重复标记并做去重敏感性。",
        "- 21个非标准StockCode逐码分类，保留7个DCGS实体商品，商品范围=3,907个实体SKU。",
        "- 发现 `A563185` 是把坏账记成正销售的例外（11,062.06）；`23843` 与 `23166` 的巨额“销售”其实是12/16分钟后整单取消。按严格匹配且≤24小时口径，剔除643行原销售、292,412.74，重建取消调整主表527,115行/9,979,020.32。",
        "- 所有步骤脚本化、带manifest SHA-256、行/金额对账与回读校验；毛口径保留可追溯，不覆盖。",
        "",
        "## 2. 需求分层：ABC×XYZ（取消调整、52完整自然周）",
        "",
        "| ABC \\ XYZ | X 低波动 | Y 中波动 | Z 高波动 | N 未定义 | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
        "| A | 358 | 180 | 21 | 0 | 559 |",
        "| B | 355 | 397 | 40 | 0 | 792 |",
        "| C | 260 | 1,368 | 910 | 18 | 2,556 |",
        f"| 合计 | 973 | 1,945 | 971 | 18 | {sc['all_entity_skus']:,} |",
        "",
        "规则：ABC按销售金额贡献，70/90相对边界；XYZ按52周需求CV的P25/P75（1.358763/3.148584）相对分层；18个窗口内均值0的SKU单列N。"
        "A-X等核心格优先，Z/N按例外流程；阈值是窗口相对口径，不能当绝对稳定定律。",
        "",
        "## 3. 预测要诚实：时间外回测与偏差",
        "",
        "- 3,889个可定义SKU、最后13周、滚动1/2/4周预测；无随机拆分、无泄漏。SES α=.2的h2 WMAPE最低65.60%，但Bias=-18.89%明显低估；MA4 h2 WMAPE67.32%但Bias=-13.04%，更温和。WMAPE会奖励低估，必须同时看偏差。",
        "- h2按XYZ的SES WMAPE：X约54%、Y约73%、Z约124%，Z类高间歇难预测。年度季节朴素因只有52周，无法无泄漏回测，未假装使用。",
        "",
        "## 4. 候选补货策略：公式、结果和代价",
        "",
        "已确认的候选主策略：`moving_avg_4__empirical_pooled_xyz`。固定提前期L=2周，目标周期服务水平CSL=95%，连续盘点。",
        "",
        "```text",
        "周需求水平预测：最近4周均值；两周提前期预测 F_LT = 2 × 最近4周均值",
        "安全库存：SS = q_XYZ × σL_pre，σL_pre = √2 × std(W1–46, ddof=0)",
        "组乘数：X = 2.358227，Y = 3.380148，Z = 3.467380",
        "再订货点：ROP_t = ceil(F_LT_t + SS校准)",
        "校准：W40–46六个两周窗口的MA4低估误差（实际−预测）标准化后按XYZ取Q95；W47–52五个窗口只验证不再调参",
        "```",
        "",
        f"- **实际留出结果**：{p['holdout_hits']:,}/{p['holdout_observations']:,} = **{p['overall_service_pct']:.2f}%**（目标95%，Gap{p['overall_service_pct']-95:+.2f}pp）；X/Y/Z = {p['xyz_service_pct']['X']:.2f}%/{p['xyz_service_pct']['Y']:.2f}%/{p['xyz_service_pct']['Z']:.2f}%。",
        f"- **对照基准**：只用W1–46历史μ/σ的正态公式实际CSL仅 **{p['normal_preholdout_service_pct']:.2f}%**。候选策略提升约 **{p['service_gain_pp_vs_normal_preholdout']:+.2f}pp**，但中位SS由 {p['normal_preholdout_median_ss_raw']:.2f}件（{p['normal_preholdout_median_ss_weeks']:.2f}周）升至 **{p['median_safety_stock_raw']:.2f}件（{p['median_safety_stock_weeks_pre']:.2f}周）**，约 **{p['median_buffer_ratio_vs_normal_preholdout']:.2f}倍**。",
        "- 这不是免费改善：若仓容/资金紧张，事前正态基准缓冲更小但服务更差；没有成本数据不能断言哪套“最优”。",
        f"- **范围边界**：最终策略表覆盖{sc['all_entity_skus']:,} SKU；仅{sc['calibrated_candidate_skus']:,}个成熟SKU有公式参数。"
        f"{sc['cold_start_not_calibrated']}个冷启动SKU前46周需求0、后6周才出现，转新品首单/人工审核；{sc['N_no_window_demand_not_calibrated']}个N类窗口内无需求，转停售/季节/数据审查。两者不套公式，也不把0当正常ROP。",
        "",
        "## 5. 面试/简历可用的克制表述",
        "",
        "- “独立搭建541,909行零售数据清洗到补货策略的可复现分析管线；识别坏账/负数量调整/重复行，建立取消调整的52周SKU×周需求面板并量化敏感性。”",
        "- “对3,907个实体SKU做ABC×XYZ分层，搭建无泄漏滚动回测；比较历史σ正态安全库存与误差分位池化缓冲，在两周提前期留出窗口把实际周期服务水平从约82%基准提升到约95%，同时披露中位缓冲约增至1.8倍。”",
        "- “把阈值、冷启动、偏差与库存成本边界写清，不声称实际企业降本或最优。”",
        "",
        "## 6. 下一步应做什么（真实业务）",
        "",
        "用企业真实提前期分布、缺货损失/持有成本、MOQ/仓容、供应商可靠性和新品计划重新校准；用小范围A/B或离线回放验证，再滚动监控预测偏差、实际CSL、库存与缺货。",
        "",
        "---",
        "",
        f"*技术审计：本页由可复现脚本生成，最终表/参数/质量校验见 `final_sku_policy.csv`、`final_strategy_parameters.csv`、`final_strategy_summary.json`；本次生成质量校验{quality['passed']}/{quality['total']}通过。*",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
