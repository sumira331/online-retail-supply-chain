#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""09｜安全库存与再订货点 ROP：已确认基准 + 提前期/服务水平情景。

已确认的基准情景：
  - 连续盘点；固定提前期 L=2周；
  - 需求来自调整后主口径的52周周需求（*_adj24）；
  - 各周需求独立同分布，提前期需求正态近似；
  - 目标周期服务水平 CSL=95%（缺货概率5%），z=1.6448536269514722；
  - 平均提前期需求 μL = L × μ周；
  - 提前期需求标准差 σL = sqrt(L) × σ周（总体标准差ddof=0）；
  - 安全库存 SS = z × σL；再订货点 ROP = μL + SS；
  - SS/ROP保留raw值，同时向上取整为整数件（SafetyStockUnits/ReorderPointUnits）。

N类（窗口内均值0、CV为空）不进行补货参数计算，保留空白并标状态；不能把0当作正常ROP。
情景敏感性：L∈{1,2,4}周 × 服务水平∈{90%,95%,99%}。这仍是假设情景，不是实际业务参数。

输出：
  data/cleaned/inventory_policy_baseline.csv
  data/cleaned/inventory_policy_scenarios.csv
  data/cleaned/inventory_policy_scenario_summary.csv
  data/cleaned/inventory_policy_summary.json
  data/cleaned/inventory_policy_manifest.json
  report/09_安全库存与ROP基准.md

运行：
  python 09_inventory_policy.py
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
PANEL_PATH = CLEAN_DIR / "weekly_demand_panel_adj24.csv"

BASE_PATH = CLEAN_DIR / "inventory_policy_baseline.csv"
SCENARIO_PATH = CLEAN_DIR / "inventory_policy_scenarios.csv"
SCENARIO_SUMMARY_PATH = CLEAN_DIR / "inventory_policy_scenario_summary.csv"
SUMMARY_PATH = CLEAN_DIR / "inventory_policy_summary.json"
MANIFEST_PATH = CLEAN_DIR / "inventory_policy_manifest.json"
REPORT_PATH = ROOT / "report" / "09_安全库存与ROP基准.md"

EXPECTED_SKU_SHA256 = "6CF05CD639F3F68BE7937A3F3F2AC167708EC247EEACE3C73137137184567562"
EXPECTED_PANEL_SHA256 = "F4E0B3C65A7F5EEFC96711B3FA6C42799DAA3231E86CC4BB5887A176F8F084EF"

BASE_LEAD_TIME_WEEKS = 2
BASE_SERVICE_LEVEL = 0.95
Z_MAP = {
    0.90: 1.2815515655446004,
    0.95: 1.6448536269514722,
    0.99: 2.3263478740408408,
}
LEAD_TIMES = [1, 2, 4]
SERVICE_LEVELS = [0.90, 0.95, 0.99]

EXPECTED = {
    "skus": 3907,
    "computed": 3889,
    "not_computed_N": 18,
    "scenarios": 9,
    "scenario_rows": 9 * 3907,
    "scenario_computed": 9 * 3889,
    "scenario_N": 9 * 18,
    "baseline_counts": {"X": 973, "Y": 1945, "Z": 971, "N": 18},
}

BASE_COLUMNS = [
    "StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank",
    "MeanWeeklyDemand", "StdWeeklyDemand", "CV",
    "LeadTimeWeeks", "CycleServiceLevel", "ZValue",
    "LeadTimeDemandMean", "LeadTimeDemandStd",
    "SafetyStockRaw", "SafetyStockUnits", "ReorderPointRaw", "ReorderPointUnits",
    "InventoryPolicyStatus",
]

SCENARIO_COLUMNS = [
    "ScenarioID", "LeadTimeWeeks", "CycleServiceLevel", "ZValue",
    "StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank",
    "MeanWeeklyDemand", "StdWeeklyDemand", "CV",
    "LeadTimeDemandMean", "LeadTimeDemandStd",
    "SafetyStockRaw", "SafetyStockUnits", "ReorderPointRaw", "ReorderPointUnits",
    "InventoryPolicyStatus",
]

SUMMARY_COLUMNS = [
    "ScenarioID", "LeadTimeWeeks", "ServiceLevel", "ZValue", "XYZClass", "SKUs",
    "MedianLeadTimeDemandUnits", "MedianSafetyStockRaw", "MedianSafetyStockUnits",
    "MedianSSWeeks", "MeanSSWeeks", "P90SSWeeks", "MaxSSWeeks",
    "MedianROPUnits", "MaxROPUnits",
]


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


def scenario_id(lead_time: int, service: float) -> str:
    return f"L{lead_time}_SL{int(round(service * 100))}"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [SKU_PATH, PANEL_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {"abc_xyz_sku_adj24": sha256_file(SKU_PATH), "weekly_demand_panel_adj24": sha256_file(PANEL_PATH)}
    expected_hashes = {"abc_xyz_sku_adj24": EXPECTED_SKU_SHA256, "weekly_demand_panel_adj24": EXPECTED_PANEL_SHA256}
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不匹配：{hashes_before}")

    sku = pd.read_csv(
        SKU_PATH,
        usecols=[
            "StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank",
            "MeanWeeklyDemand", "StdWeeklyDemand", "CV", "CVStatus",
            "TotalDemand", "ZeroWeeks", "NonZeroWeeks", "SalesAmount",
        ],
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string", "CVStatus": "string"},
    )
    panel = pd.read_csv(
        PANEL_PATH,
        usecols=["StockCode", "WeekIndex", "DemandQuantity"],
        dtype={"StockCode": "string"},
    )
    checks: list[dict] = []
    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "input_labels",
        len(sku) == EXPECTED["skus"]
        and sku["StockCode"].is_unique
        and sku["XYZClass"].value_counts().reindex(["X", "Y", "Z", "N"], fill_value=0).to_dict() == EXPECTED["baseline_counts"]
        and int(sku["CV"].notna().sum()) == EXPECTED["computed"]
        and int(sku["XYZClass"].eq("N").sum()) == EXPECTED["not_computed_N"]
        and bool(sku.loc[sku["XYZClass"].eq("N"), "CV"].isna().all()),
        {"rows": len(sku), "xyz_counts": sku["XYZClass"].value_counts().reindex(["X", "Y", "Z", "N"], fill_value=0).to_dict()},
    )

    # 从调整后长表独立重算周均值/总体标准差，核对输入标签的统计值。
    pivot = panel.pivot(index="StockCode", columns="WeekIndex", values="DemandQuantity").reindex(index=sku["StockCode"].astype(str)).sort_index(axis=1)
    mean_check = pivot.mean(axis=1)
    std_check = pivot.std(axis=1, ddof=0)
    total_check = pivot.sum(axis=1)
    sku_idx = sku.set_index(sku["StockCode"].astype(str))
    sku_idx = sku_idx.reindex(pivot.index)
    add_check(
        checks,
        "weekly_stats_recomputed",
        pivot.shape == (EXPECTED["skus"], 52)
        and int(pivot.to_numpy().sum()) == 5142529
        and np.allclose(sku_idx["MeanWeeklyDemand"].to_numpy(), mean_check.to_numpy(), atol=1e-5)
        and np.allclose(sku_idx["StdWeeklyDemand"].to_numpy(), std_check.to_numpy(), atol=1e-5)
        and np.array_equal(sku_idx["TotalDemand"].to_numpy(), total_check.to_numpy())
        and bool(pivot.loc[sku_idx["XYZClass"].eq("N")].eq(0).all().all())
        and bool(pivot.loc[sku_idx["XYZClass"].isin(["X", "Y", "Z"])].sum(axis=1).gt(0).all()),
        {"panel_shape": list(pivot.shape), "max_mean_diff": float(np.max(np.abs(sku_idx["MeanWeeklyDemand"].to_numpy() - mean_check.to_numpy()))), "max_std_diff": float(np.max(np.abs(sku_idx["StdWeeklyDemand"].to_numpy() - std_check.to_numpy())))},
    )

    # ---------- 1. 情景计算 ----------
    defined = sku["XYZClass"].isin(["X", "Y", "Z"])
    scenario_frames = []
    for lead_time in LEAD_TIMES:
        for service_level in SERVICE_LEVELS:
            z = Z_MAP[service_level]
            part = sku.copy()
            ld_mean = part["MeanWeeklyDemand"] * lead_time
            ld_std = part["StdWeeklyDemand"] * math.sqrt(lead_time)
            ss_raw = z * ld_std
            rop_raw = ld_mean + ss_raw
            part["ScenarioID"] = scenario_id(lead_time, service_level)
            part["LeadTimeWeeks"] = lead_time
            part["CycleServiceLevel"] = service_level
            part["ServiceLevel"] = service_level
            part["ZValue"] = z
            part["LeadTimeDemandMean"] = ld_mean
            part["LeadTimeDemandStd"] = ld_std
            part["SafetyStockRaw"] = ss_raw
            part["SafetyStockUnits"] = np.ceil(ss_raw)
            part["ReorderPointRaw"] = rop_raw
            part["ReorderPointUnits"] = np.ceil(rop_raw)
            part["InventoryPolicyStatus"] = np.where(defined, "computed", "excluded_N_no_window_demand")
            for col in ["LeadTimeDemandMean", "LeadTimeDemandStd", "SafetyStockRaw", "ReorderPointRaw"]:
                part.loc[~defined, col] = np.nan
            part["SafetyStockUnits"] = part["SafetyStockUnits"].astype("Int64")
            part["ReorderPointUnits"] = part["ReorderPointUnits"].astype("Int64")
            part.loc[~defined, "SafetyStockUnits"] = pd.NA
            part.loc[~defined, "ReorderPointUnits"] = pd.NA
            scenario_frames.append(part[SCENARIO_COLUMNS])
    scenarios = pd.concat(scenario_frames, ignore_index=True)
    baseline = scenarios.loc[scenarios["ScenarioID"].eq("L2_SL95")][BASE_COLUMNS].copy().reset_index(drop=True)

    # ---------- 2. 情景汇总（按 XYZ + ALL；N不计算） ----------
    summary_rows = []
    computed = scenarios.loc[scenarios["InventoryPolicyStatus"].eq("computed")].copy()
    computed["SafetyStockRaw"] = pd.to_numeric(computed["SafetyStockRaw"], errors="coerce")
    computed["SSWeeks"] = computed["SafetyStockRaw"] / computed["MeanWeeklyDemand"]
    for (sid, lead_time, sl, z), scen in computed.groupby(["ScenarioID", "LeadTimeWeeks", "CycleServiceLevel", "ZValue"], sort=True):
        groups = [("X", scen.loc[scen["XYZClass"].eq("X")]), ("Y", scen.loc[scen["XYZClass"].eq("Y")]), ("Z", scen.loc[scen["XYZClass"].eq("Z")]), ("ALL", scen)]
        for label, part in groups:
            if part.empty:
                continue
            summary_rows.append(
                {
                    "ScenarioID": sid,
                    "LeadTimeWeeks": int(lead_time),
                    "ServiceLevel": float(sl),
                    "ZValue": float(z),
                    "XYZClass": label,
                    "SKUs": int(len(part)),
                    "MedianLeadTimeDemandUnits": round(float(part["LeadTimeDemandMean"].median()), 3),
                    "MedianSafetyStockRaw": round(float(part["SafetyStockRaw"].median()), 3),
                    "MedianSafetyStockUnits": round(float(pd.to_numeric(part["SafetyStockUnits"]).median()), 3),
                    "MedianSSWeeks": round(float(part["SSWeeks"].median()), 4),
                    "MeanSSWeeks": round(float(part["SSWeeks"].mean()), 4),
                    "P90SSWeeks": round(float(part["SSWeeks"].quantile(0.90)), 4),
                    "MaxSSWeeks": round(float(part["SSWeeks"].max()), 4),
                    "MedianROPUnits": round(float(pd.to_numeric(part["ReorderPointUnits"]).median()), 3),
                    "MaxROPUnits": int(pd.to_numeric(part["ReorderPointUnits"]).max()),
                }
            )
    scenario_summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    scenario_summary["_lead"] = scenario_summary["LeadTimeWeeks"]
    scenario_summary["_sl"] = scenario_summary["ServiceLevel"]
    scenario_summary["_xyz_order"] = scenario_summary["XYZClass"].map({"X": 0, "Y": 1, "Z": 2, "ALL": 3})
    scenario_summary = scenario_summary.sort_values(["_lead", "_sl", "_xyz_order"]).drop(columns=["_lead", "_sl", "_xyz_order"]).reset_index(drop=True)

    # ---------- 3. 质量校验 ----------
    add_check(
        checks,
        "scenario_grid",
        len(scenarios) == EXPECTED["scenario_rows"]
        and scenarios["ScenarioID"].nunique() == EXPECTED["scenarios"]
        and int(scenarios["InventoryPolicyStatus"].eq("computed").sum()) == EXPECTED["scenario_computed"]
        and int(scenarios["InventoryPolicyStatus"].eq("excluded_N_no_window_demand").sum()) == EXPECTED["scenario_N"]
        and set(scenarios["LeadTimeWeeks"].unique()) == set(LEAD_TIMES)
        and set(scenarios["CycleServiceLevel"].unique()) == set(SERVICE_LEVELS)
        and all(abs(float(scenarios.loc[scenarios["CycleServiceLevel"].eq(sl), "ZValue"].iloc[0]) - z) <= 1e-15 for sl, z in Z_MAP.items()),
        {"rows": len(scenarios), "scenarios": int(scenarios["ScenarioID"].nunique()), "computed": int(scenarios["InventoryPolicyStatus"].eq("computed").sum()), "N": int(scenarios["InventoryPolicyStatus"].eq("excluded_N_no_window_demand").sum())},
    )
    # 基准公式检查
    bdef = baseline.loc[baseline["InventoryPolicyStatus"].eq("computed")].copy()
    bN = baseline.loc[baseline["InventoryPolicyStatus"].eq("excluded_N_no_window_demand")]
    add_check(
        checks,
        "baseline_formula",
        len(bdef) == EXPECTED["computed"]
        and len(bN) == EXPECTED["not_computed_N"]
        and bool((bdef["LeadTimeWeeks"].eq(2)).all())
        and bool((bdef["CycleServiceLevel"].eq(0.95)).all())
        and np.allclose(bdef["ZValue"], Z_MAP[0.95], atol=1e-14)
        and np.allclose(bdef["LeadTimeDemandMean"], bdef["MeanWeeklyDemand"] * 2.0, atol=1e-6)
        and np.allclose(bdef["LeadTimeDemandStd"], bdef["StdWeeklyDemand"] * math.sqrt(2.0), atol=1e-6)
        and np.allclose(bdef["SafetyStockRaw"], bdef["ZValue"] * bdef["LeadTimeDemandStd"], atol=1e-6)
        and np.allclose(bdef["ReorderPointRaw"], bdef["LeadTimeDemandMean"] + bdef["SafetyStockRaw"], atol=1e-6)
        and np.array_equal(pd.to_numeric(bdef["SafetyStockUnits"]).to_numpy(), np.ceil(bdef["SafetyStockRaw"].to_numpy()).astype(int))
        and np.array_equal(pd.to_numeric(bdef["ReorderPointUnits"]).to_numpy(), np.ceil(bdef["ReorderPointRaw"].to_numpy()).astype(int))
        and bool((bdef["SafetyStockRaw"] > 0).all())
        and bool(bdef["SafetyStockUnits"].notna().all())
        and bool(bN["SafetyStockRaw"].isna().all())
        and bool(bN["SafetyStockUnits"].isna().all())
        and bool(bN["ReorderPointRaw"].isna().all()),
        {"computed": len(bdef), "N": len(bN), "min_safety_stock_units": int(pd.to_numeric(bdef["SafetyStockUnits"]).min()), "max_safety_stock_units": int(pd.to_numeric(bdef["SafetyStockUnits"]).max())},
    )
    # 敏感性的单调性：同一SKU，L↑或SL↑，SS/ROP不下降。
    ss_piv = scenarios.loc[scenarios["InventoryPolicyStatus"].eq("computed")].pivot_table(index="StockCode", columns=["LeadTimeWeeks", "CycleServiceLevel"], values="SafetyStockRaw")
    rop_piv = scenarios.loc[scenarios["InventoryPolicyStatus"].eq("computed")].pivot_table(index="StockCode", columns=["LeadTimeWeeks", "CycleServiceLevel"], values="ReorderPointRaw")
    monotone = True
    for sl in SERVICE_LEVELS:
        monotone &= bool((ss_piv[(4, sl)] >= ss_piv[(2, sl)]) .all() and (ss_piv[(2, sl)] >= ss_piv[(1, sl)]).all())
        monotone &= bool((rop_piv[(4, sl)] >= rop_piv[(2, sl)]).all() and (rop_piv[(2, sl)] >= rop_piv[(1, sl)]).all())
    for lt in LEAD_TIMES:
        monotone &= bool((ss_piv[(lt, 0.99)] >= ss_piv[(lt, 0.95)]).all() and (ss_piv[(lt, 0.95)] >= ss_piv[(lt, 0.90)]).all())
    add_check(
        checks,
        "sensitivity_monotonic",
        monotone
        and int(scenario_summary["ScenarioID"].nunique()) == 9
        and scenario_summary.groupby("ScenarioID").size().eq(4).all()
        and bool(scenario_summary.loc[scenario_summary["XYZClass"].eq("ALL"), "SKUs"].eq(EXPECTED["computed"]).all())
        and int(scenario_summary.loc[scenario_summary["XYZClass"].eq("ALL"), "SKUs"].sum()) == 9 * EXPECTED["computed"],
        {"stocks": int(ss_piv.shape[0]), "monotone_non_decreasing": monotone},
    )

    # ---------- 4. 写盘、回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(baseline, BASE_PATH, float_format="%.6f")
    atomic_write_csv(scenarios, SCENARIO_PATH, float_format="%.6f")
    atomic_write_csv(scenario_summary, SCENARIO_SUMMARY_PATH, float_format="%.6f")
    read_base = pd.read_csv(BASE_PATH, dtype={"StockCode": "string", "XYZClass": "string"})
    read_scen = pd.read_csv(SCENARIO_PATH, dtype={"StockCode": "string", "XYZClass": "string", "ScenarioID": "string"})
    read_sum = pd.read_csv(SCENARIO_SUMMARY_PATH, dtype={"XYZClass": "string", "ScenarioID": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_base) == EXPECTED["skus"]
        and len(read_scen) == EXPECTED["scenario_rows"]
        and len(read_sum) == len(scenario_summary)
        and read_base["XYZClass"].value_counts().reindex(["X", "Y", "Z", "N"], fill_value=0).to_dict() == EXPECTED["baseline_counts"]
        and int(read_scen.loc[read_scen["InventoryPolicyStatus"].eq("computed")].shape[0]) == EXPECTED["scenario_computed"]
        and abs(float(read_base.loc[read_base["InventoryPolicyStatus"].eq("computed"), "SafetyStockRaw"].median()) - float(bdef["SafetyStockRaw"].median())) <= 1e-6
        and int(read_base.loc[read_base["XYZClass"].eq("ALL"), "StockCode"].nunique()) == 0
        and len(read_sum) == 36,
        {"baseline_rows": len(read_base), "scenario_rows": len(read_scen), "summary_rows": len(read_sum)},
    )
    hashes_after = {"abc_xyz_sku_adj24": sha256_file(SKU_PATH), "weekly_demand_panel_adj24": sha256_file(PANEL_PATH)}
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 5. JSON 汇总、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "09_inventory_policy.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "abc_xyz_sku_adj24": {"path": SKU_PATH.relative_to(ROOT).as_posix(), "rows": len(sku), "sha256": hashes_after["abc_xyz_sku_adj24"]},
            "weekly_demand_panel_adj24": {"path": PANEL_PATH.relative_to(ROOT).as_posix(), "rows": len(panel), "sha256": hashes_after["weekly_demand_panel_adj24"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    rules = {
        "scope": "仅对XYZ∈X/Y/Z的3889个SKU计算；N18个窗口内均值0的SKU不计算安全库存/ROP（字段留空，不把0当正常ROP）。",
        "confirmed_baseline": "连续盘点、固定提前期L=2周、95%周期服务水平（正态）、各周需求独立同分布。",
        "formula": "μL=L×μ周；σL=sqrt(L)×σ周(ddof=0)；SS=z×σL；ROP=μL+SS；raw保留小数，Units=向上取整（ceiling）。",
        "z_values": {"90%": Z_MAP[0.90], "95%": Z_MAP[0.95], "99%": Z_MAP[0.99]},
        "scenarios": "L∈{1,2,4}周 × CSL∈{90%,95%,99%}共9情景；完全基于历史52周统计的假设情景，不是实际业务参数/结果。",
        "limitations": "正态近似、各周独立、历史均值/标准差视为已知、固定提前期、无缺货成本/库存持有成本数据；高CV/间歇需求下可能不可靠，不能声称真实降本或最优。",
    }

    # baseline by class for JSON/report
    def summary_for(sid: str, xyz: str) -> dict:
        r = scenario_summary.loc[scenario_summary["ScenarioID"].eq(sid) & scenario_summary["XYZClass"].eq(xyz)].iloc[0]
        return {k: (None if pd.isna(r[k]) else (str(r[k]) if k == "XYZClass" else (int(r[k]) if k in ["LeadTimeWeeks", "SKUs", "MaxROPUnits"] else float(r[k])))) for k in ["LeadTimeWeeks", "ServiceLevel", "ZValue", "XYZClass", "SKUs", "MedianLeadTimeDemandUnits", "MedianSafetyStockRaw", "MedianSafetyStockUnits", "MedianSSWeeks", "MeanSSWeeks", "P90SSWeeks", "MaxSSWeeks", "MedianROPUnits", "MaxROPUnits"]}

    baseline_by_xyz = {z: summary_for("L2_SL95", z) for z in ["X", "Y", "Z", "ALL"]}
    scenario_overall = scenario_summary.loc[scenario_summary["XYZClass"].eq("ALL")].copy()
    # worked example 22423
    ex = baseline.loc[baseline["StockCode"].eq("22423")].iloc[0]
    worked_example = {
        "stock_code": str(ex["StockCode"]),
        "description": str(ex["PrimaryDescription"]),
        "xyz": str(ex["XYZClass"]),
        "mean_weekly_demand": float(ex["MeanWeeklyDemand"]),
        "std_weekly_demand": float(ex["StdWeeklyDemand"]),
        "lead_time_weeks": int(ex["LeadTimeWeeks"]),
        "service_level": float(ex["CycleServiceLevel"]),
        "z": float(ex["ZValue"]),
        "lead_time_demand_mean": float(ex["LeadTimeDemandMean"]),
        "lead_time_demand_std": float(ex["LeadTimeDemandStd"]),
        "safety_stock_raw": float(ex["SafetyStockRaw"]),
        "safety_stock_units": int(ex["SafetyStockUnits"]),
        "reorder_point_raw": float(ex["ReorderPointRaw"]),
        "reorder_point_units": int(ex["ReorderPointUnits"]),
    }
    top_ss_weeks = bdef.assign(SSWeeks=bdef["SafetyStockRaw"] / bdef["MeanWeeklyDemand"]).nlargest(10, "SSWeeks")[
        ["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "CV", "MeanWeeklyDemand", "SafetyStockRaw", "SafetyStockUnits"]
    ]
    top_ss_weeks_list = []
    for r in top_ss_weeks.itertuples(index=False):
        top_ss_weeks_list.append({"stock_code": str(r.StockCode), "description": str(r.PrimaryDescription), "abc": str(r.ABCClass), "xyz": str(r.XYZClass), "cv": round(float(r.CV), 4), "mean_weekly_demand": round(float(r.MeanWeeklyDemand), 3), "ss_weeks": round(float(r.SafetyStockRaw / r.MeanWeeklyDemand), 3), "safety_stock_units": int(r.SafetyStockUnits)})

    summary = {
        "metadata": metadata,
        "rules": rules,
        "baseline": {
            "scenario_id": "L2_SL95",
            "lead_time_weeks": BASE_LEAD_TIME_WEEKS,
            "service_level": BASE_SERVICE_LEVEL,
            "z": Z_MAP[BASE_SERVICE_LEVEL],
            "computed_skus": int(len(bdef)),
            "not_computed_N_skus": int(len(bN)),
            "by_xyz": baseline_by_xyz,
            "worked_example_22423": worked_example,
            "top_ss_weeks": top_ss_weeks_list,
        },
        "scenario_sensitivity": [
            {k: (None if pd.isna(r[k]) else (str(r[k]) if k == "ScenarioID" else (int(r[k]) if k in ["LeadTimeWeeks", "SKUs", "MaxROPUnits"] else float(r[k])))) for k in ["ScenarioID", "LeadTimeWeeks", "ServiceLevel", "ZValue", "SKUs", "MedianLeadTimeDemandUnits", "MedianSafetyStockRaw", "MedianSafetyStockUnits", "MedianSSWeeks", "MeanSSWeeks", "P90SSWeeks", "MaxSSWeeks", "MedianROPUnits", "MaxROPUnits"]}
            for r in scenario_overall.to_dict("records")
        ],
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [(BASE_PATH, len(baseline)), (SCENARIO_PATH, len(scenarios)), (SCENARIO_SUMMARY_PATH, len(scenario_summary)), (SUMMARY_PATH, None), (REPORT_PATH, None)]:
        manifest_outputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows})
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": SKU_PATH.relative_to(ROOT).as_posix(), "bytes": SKU_PATH.stat().st_size, "sha256": hashes_after["abc_xyz_sku_adj24"], "rows": len(sku)},
            {"path": PANEL_PATH.relative_to(ROOT).as_posix(), "bytes": PANEL_PATH.stat().st_size, "sha256": hashes_after["weekly_demand_panel_adj24"], "rows": len(panel)},
        ],
        "outputs": manifest_outputs,
        "note": "inventory_policy_manifest.json 不列自身哈希；N类不计算安全库存/ROP。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"安全库存/ROP基准完成：计算 {len(bdef):,} SKU；N类 {len(bN)} 个留空未计算")
    print(f"基准 L={BASE_LEAD_TIME_WEEKS}周, CSL={BASE_SERVICE_LEVEL:.0%}, z={Z_MAP[BASE_SERVICE_LEVEL]:.4f}")
    for zcls in ["X", "Y", "Z", "ALL"]:
        r = baseline_by_xyz[zcls]
        print(f"  {zcls}: n={r['SKUs']:,} 中位SS={r['MedianSafetyStockUnits']:,.1f}件 中位SS周数={r['MedianSSWeeks']:.2f} 中位ROP={r['MedianROPUnits']:,.1f}件 P90SS周数={r['P90SSWeeks']:.2f}")
    print("22423示例:", f"μ周={worked_example['mean_weekly_demand']:.3f}, σ周={worked_example['std_weekly_demand']:.3f}, μL={worked_example['lead_time_demand_mean']:.3f}, σL={worked_example['lead_time_demand_std']:.3f}, SSraw={worked_example['safety_stock_raw']:.2f}→{worked_example['safety_stock_units']}, ROPraw={worked_example['reorder_point_raw']:.2f}→{worked_example['reorder_point_units']}")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"基线：{BASE_PATH}")
    print(f"报告：{REPORT_PATH}")


def build_markdown(summary: dict) -> str:
    b = summary["baseline"]
    ex = b["worked_example_22423"]
    quality = summary["quality_summary"]
    meta = summary["metadata"]
    lines = [
        "# 09｜安全库存与再订货点 ROP：基准情景与敏感性",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        "- 输入：调整后主口径 `abc_xyz_sku_adj24.csv`、`weekly_demand_panel_adj24.csv`；输入未改写：**" + str(meta["inputs_unchanged"]) + "**",
        f"- 质量校验：**{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 已确认的基准假设（不是企业真实参数）",
        "",
        "- 对象：调整后 `within_24h` 主口径的实体商品 SKU；XYZ为已确认的P25/P75相对分层；N类窗口内无需求不计算。",
        "- 连续盘点、固定提前期 **L = 2周**、目标**周期服务水平 CSL = 95%**（提前期内不缺货的概率；不是订单满足率 fill rate）。",
        "- 各周需求独立同分布、提前期需求正态近似；历史52周均值/总体标准差视为已知参数，不估计趋势/季节/周间自相关。",
        "",
        "公式：",
        "",
        "```text",
        "μ_L = L × μ_周",
        "σ_L = √L × σ_周      （σ_周为52周总体标准差 ddof=0）",
        "z   = Φ⁻¹(CSL)；CSL=95% → z=1.6448536269514722",
        "安全库存 SS = z × σ_L",
        "再订货点 ROP = μ_L + SS",
        "SafetyStockUnits = ceil(SS)；ReorderPointUnits = ceil(ROP)",
        "```",
        "",
        "### 算例：`22423` REGENCY CAKESTAND 3 TIER（调整后第1名，A-X）",
        "",
        f"- 周均 μ周 = {ex['mean_weekly_demand']:.4f}，周标准差 σ周 = {ex['std_weekly_demand']:.4f}；L=2周。",
        f"- μ_L = 2×{ex['mean_weekly_demand']:.4f} = **{ex['lead_time_demand_mean']:.4f}件**。",
        f"- σ_L = √2×{ex['std_weekly_demand']:.4f} = **{ex['lead_time_demand_std']:.4f}件**。",
        f"- SS = {ex['z']:.6f}×{ex['lead_time_demand_std']:.4f} = **{ex['safety_stock_raw']:.4f}件 → 向上取整 {ex['safety_stock_units']}件**。",
        f"- ROP = {ex['lead_time_demand_mean']:.4f} + {ex['safety_stock_raw']:.4f} = **{ex['reorder_point_raw']:.4f}件 → 向上取整 {ex['reorder_point_units']}件**。",
        "",
        "**解释**：若当前可用库存（现货）降到 ROP，就下补货订单使其覆盖提前期2周的平均需求并保留安全缓冲；在模型假设正确时，提前期缺货概率约为5%。数据没有库存余额、在途、MOQ、成本、交付可靠性等字段，这些只是建议参数，不是执行结果。",
        "",
        "## 2. 基准结果：按 XYZ 看",
        "",
        "同一SKU内件数可比；不同SKU的1件含义不同，**不要把这些中位数相加当成总库存**。安全库存周数 `SS/μ周` 是归一化指标，便于跨SKU比较。",
        "",
        "| XYZ | 计算SKU | 提前期需求中位数(件) | SS中位数(件) | SS中位数(周均需求) | SS P90(周均需求) | SS最大(周均需求) | ROP中位数(件) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for z in ["X", "Y", "Z", "ALL"]:
        r = b["by_xyz"][z]
        lines.append(f"| {z} | {r['SKUs']:,} | {r['MedianLeadTimeDemandUnits']:.2f} | {r['MedianSafetyStockRaw']:.2f}（取整中位 {r['MedianSafetyStockUnits']:.1f}） | {r['MedianSSWeeks']:.2f} | {r['P90SSWeeks']:.2f} | {r['MaxSSWeeks']:.2f} | {r['MedianROPUnits']:.1f} |")
    lines += [
        "",
        f"**最直观的风险**：X/Y/Z中位SS周数分别为 {b['by_xyz']['X']['MedianSSWeeks']:.2f} / {b['by_xyz']['Y']['MedianSSWeeks']:.2f} / {b['by_xyz']['Z']['MedianSSWeeks']:.2f} 周均需求；"
        f"Z类SS P90达到 {b['by_xyz']['Z']['P90SSWeeks']:.2f} 周、最大 {b['by_xyz']['Z']['MaxSSWeeks']:.2f} 周。"
        "在CV中位数近2且高间歇的零售周需求上，正态公式对Z类会给出很大缓冲，现实可能没库存空间/资金承担；不能把公式结果直接当最终执行策略。",
        "",
        "### 2.1 安全库存周数最高的SKU（基准L2/95%）",
        "",
        "| StockCode | 描述 | ABC | XYZ | CV | 周均需求 | SS(件) | SS/周均需求(周) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in b["top_ss_weeks"][:8]:
        lines.append(f"| `{r['stock_code']}` | {str(r['description']).replace('|','/')[:48]} | {r['abc']} | {r['xyz']} | {r['cv']:.2f} | {r['mean_weekly_demand']:.3f} | {r['safety_stock_units']:,} | {r['ss_weeks']:.2f} |")
    lines += [
        "",
        "这些不是建议重点补货的“好SKU”，而是标准公式对高波动/低均值SKU给出大缓冲的警示；例如均值很小而CV很大的SKU，相对安全库存周数会夸张。",
        "",
        "## 3. 提前期×服务水平敏感性（所有XYZ可算SKU汇总）",
        "",
        "仅改变一个/两个假设，历史均值和σ不变；仍假设各周独立、提前期需求正态。表中为跨SKU的典型值（件数中位数，不能相加成总库存）：",
        "",
        "| 情景 | L(周) | CSL | z | 可算SKU | 中位SS(件) | 中位SS(周均) | P90 SS(周均) | 中位ROP(件) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["scenario_sensitivity"]:
        lines.append(f"| {r['ScenarioID']} | {r['LeadTimeWeeks']} | {r['ServiceLevel']*100:.0f}% | {r['ZValue']:.4f} | {r['SKUs']:,} | {r['MedianSafetyStockRaw']:.2f} | {r['MedianSSWeeks']:.2f} | {r['P90SSWeeks']:.2f} | {r['MedianROPUnits']:.1f} |")
    lines += [
        "",
        "读法：固定服务水平时，L由1→2→4周，μL与σL增大，SS和ROP都上升；固定L时，CSL由90%→95%→99%，z增大（1.2816→1.6449→2.3263），缓冲上升更快。"
        "库存—服务权衡必须结合缺货成本/库存持有成本才能决策，这里只给量化情景，不能声称最优或真实降本。",
        "",
        "## 4. 适用边界与下一步",
        "",
        "- 这是**参数化基准/上界探针**，不是最终补货策略。Z类高CV不符合“稳定正态”假设，不能直接照搬；N类不计算；X/Y也仍需滚动回测。",
        "- 正态近似可能低估极端尖峰/长尾的缺货风险，也可能因均值很小给出不切实际的大缓冲；后续应做时间滚动回测（用过去周估计未来周），比较安全库存分位法/经验分位数、以及ABC-XYZ差异化策略。",
        "- 下一步如需提高简历含金量：做预测基线（naive/seasonal-naive等）和时间外样本 WMAPE，再把预测误差/safety stock与实际库存策略联系起来；没有真实库存/成本前不要讲降本结果。",
        "",
        "## 5. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/inventory_policy_baseline.csv` | 基准L2/CSL95下每SKU的μL、σL、SS、ROP（raw+ceil Units），N留空未计算 |",
        "| `data/cleaned/inventory_policy_scenarios.csv` | 9情景×3907 SKU=35,163行情景明细 |",
        "| `data/cleaned/inventory_policy_scenario_summary.csv` | 9情景×XYZ/ALL汇总36行（中位SS/周数/ROP等） |",
        "| `data/cleaned/inventory_policy_summary.json` | 参数、算例、基准/情景、限制、质量校验 |",
        "| `data/cleaned/inventory_policy_manifest.json` | 输入/输出SHA-256清单 |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
