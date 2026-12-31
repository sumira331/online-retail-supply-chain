#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""08｜最终 XYZ 分类、阈值敏感性与 ABC×XYZ 九宫格。

已确认政策：
  - 数据窗口：取消调整主口径 *_adj24；2010-12-06至2011-12-04共52完整自然周；
  - CV = 周需求总体标准差(ddof=0)/均值；
  - 主XYZ：CV<=P25→X；P25<CV<=P75→Y；CV>P75→Z；
  - CV无法定义（窗口内均值0）→N，不强行归入XYZ；
  - 同时输出教科书0.5/1.0、经验1.0/2.0两类阈值敏感性。

输出：
  data/cleaned/abc_xyz_sku_adj24.csv            最终SKU标签表
  data/cleaned/abc_xyz_matrix_adj24.csv         ABC×XYZ×N 矩阵指标（12行）
  data/cleaned/xyz_policy_sensitivity.csv       3种阈值政策的X/Y/Z/N数量与占比
  data/cleaned/xyz_class_sensitivity_adj24.csv  每SKU主标签与两种敏感性标签
  data/cleaned/xyz_summary.json                 规则、阈值、矩阵、playbook、质量校验
  data/cleaned/xyz_manifest.json                输入/输出SHA-256清单
  report/08_XYZ与ABC-XYZ矩阵.md                 教学/解读报告

运行：
  python 08_xyz.py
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
PROFILE_PATH = CLEAN_DIR / "demand_volatility_profile_adj24.csv"
ABC_PATH = CLEAN_DIR / "abc_sku_adj24.csv"
ADJ_SUMMARY_PATH = CLEAN_DIR / "adjusted_base_summary.json"

SKU_PATH = CLEAN_DIR / "abc_xyz_sku_adj24.csv"
MATRIX_PATH = CLEAN_DIR / "abc_xyz_matrix_adj24.csv"
POLICY_PATH = CLEAN_DIR / "xyz_policy_sensitivity.csv"
SENSITIVITY_PATH = CLEAN_DIR / "xyz_class_sensitivity_adj24.csv"
SUMMARY_PATH = CLEAN_DIR / "xyz_summary.json"
MANIFEST_PATH = CLEAN_DIR / "xyz_manifest.json"
REPORT_PATH = ROOT / "report" / "08_XYZ与ABC-XYZ矩阵.md"

EXPECTED_PROFILE_SHA256 = "BA8C1846BFFD530F567BE9D640561B628DD231658C0584C6FDC84E33156A5F54"
EXPECTED_ABC_SHA256 = "E763119B489FF0B97912DA5FC0988632FE3054896269F18C90A3EA55C9B59223"
EXPECTED_ADJ_SUMMARY_SHA256 = "B9053C85F8CC13C5D4B8605949782DCB98EDB288D9139FF20C19C01E27D86487"

ABC_ORDER = ["A", "B", "C"]
XYZ_ORDER = ["X", "Y", "Z", "N"]
XYZ_LABELS = {
    "X": "低波动（本窗口相对稳定）",
    "Y": "中等波动",
    "Z": "高波动",
    "N": "未定义（窗口内无需求，CV为空）",
}

EXPECTED = {
    "skus": 3907,
    "cv_defined": 3889,
    "cv_undefined": 18,
    "p25": 1.358763,
    "p75": 3.148584,
    "main": {"X": 973, "Y": 1945, "Z": 971, "N": 18},
    "classic": {"X": 7, "Y": 391, "Z": 3491, "N": 18},
    "adapted": {"X": 398, "Y": 1552, "Z": 1939, "N": 18},
    "main_to_classic_changed": 2911,
    "main_to_adapted_changed": 1543,
    "sales_amount_3dp": 9979020.32,
    "total_demand_units": 5142529,
    "matrix_counts": {
        "A": {"X": 358, "Y": 180, "Z": 21, "N": 0},
        "B": {"X": 355, "Y": 397, "Z": 40, "N": 0},
        "C": {"X": 260, "Y": 1368, "Z": 910, "N": 18},
    },
}

PLAYBOOK = {
    ("A", "X"): "最高优先级：金额高且相对稳定。周度统计预测+自动补货，按较低CV设安全库存、高频复盘；仍要月度回测偏差。",
    ("A", "Y"): "高优先级：金额高、中等波动。预测+安全库存缓冲，加入促销/季节因素，缩短评审周期。",
    ("A", "Z"): "高金额高波动例外：不能只靠加安全库存。逐SKU排查尖峰/间歇成因，短周期小批、加急/备选供应、例外审批与上限控制。",
    ("B", "X"): "常规标准品：自动统计预测+常规安全库存，双周或月度评审，控制管理成本。",
    ("B", "Y"): "常规标准品：统计预测+安全库存，按周/双周复盘，关注促销和季节。",
    ("B", "Z"): "低优先级例外：小批多频或按单补货，先验证预测是否值得；不要投入和A类相同的补货精力。",
    ("C", "X"): "简化管理：金额低且相对稳定，用最低-最高库存/自动补货、集中采购或供应商寄售，低盘点频率。",
    ("C", "Y"): "低接触：定期批量补货/集中订货，尽量少逐SKU高频操作。",
    ("C", "Z"): "长尾高波动：考虑按单/代发/停售或只留少量；须业务确认，不能只凭52周数据直接砍。",
    ("C", "N"): "窗口内无需求：查是否只在首尾不完整周/季节销售、停售或数据遗漏；本窗口不做常规补货，不归X。",
    ("A", "N"): "本数据无此格；若未来出现A-N，应优先排查数据/下架/交付周期，而不是当稳定需求。",
    ("B", "N"): "本数据无此格；若未来出现B-N，应核查是否有需求或停售，不直接补货。",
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


def assign_xyz(cv: pd.Series, x_upper: float | None, y_upper: float | None, p25: float | None = None, p75: float | None = None) -> pd.Series:
    if x_upper is None:
        x_upper = p25
        y_upper = p75
    out = pd.Series("N", index=cv.index, dtype="string")
    defined = cv.notna()
    out.loc[defined & cv.le(x_upper)] = "X"
    out.loc[defined & cv.gt(x_upper) & cv.le(y_upper)] = "Y"
    out.loc[defined & cv.gt(y_upper)] = "Z"
    return out


def fmt_pct(value: float) -> str:
    return f"{float(value):.2f}%"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for path in [PROFILE_PATH, ABC_PATH, ADJ_SUMMARY_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {
        "demand_volatility_profile_adj24": sha256_file(PROFILE_PATH),
        "abc_sku_adj24": sha256_file(ABC_PATH),
        "adjusted_base_summary": sha256_file(ADJ_SUMMARY_PATH),
    }
    expected_hashes = {
        "demand_volatility_profile_adj24": EXPECTED_PROFILE_SHA256,
        "abc_sku_adj24": EXPECTED_ABC_SHA256,
        "adjusted_base_summary": EXPECTED_ADJ_SUMMARY_SHA256,
    }
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不一致：{hashes_before}")

    profile = pd.read_csv(
        PROFILE_PATH,
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "CVStatus": "string"},
    )
    abc = pd.read_csv(
        ABC_PATH,
        usecols=["StockCode", "ABCRank", "ABCClass", "SalesAmount", "SalesQuantity", "SalesRows"],
        dtype={"StockCode": "string", "ABCClass": "string"},
    )
    adj_summary = json.loads(ADJ_SUMMARY_PATH.read_text(encoding="utf-8"))
    checks: list[dict] = []
    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "input_profile_shape",
        len(profile) == EXPECTED["skus"]
        and len(abc) == EXPECTED["skus"]
        and set(profile["StockCode"]) == set(abc["StockCode"])
        and int(profile["CV"].notna().sum()) == EXPECTED["cv_defined"]
        and int(profile["CV"].isna().sum()) == EXPECTED["cv_undefined"]
        and adj_summary["xyz_status"] == "thresholds_not_selected_not_assigned",
        {"profile": len(profile), "abc": len(abc), "cv_defined": int(profile["CV"].notna().sum()), "cv_undefined": int(profile["CV"].isna().sum())},
    )

    # ---------- 1. 确认政策阈值（派生自调整后3,889个CV的P25/P75） ----------
    cv_defined = profile.loc[profile["CV"].notna(), "CV"].astype(float)
    q25 = float(cv_defined.quantile(0.25))
    q75 = float(cv_defined.quantile(0.75))
    add_check(
        checks,
        "confirmed_quantile_thresholds",
        abs(q25 - EXPECTED["p25"]) <= 1e-6
        and abs(q75 - EXPECTED["p75"]) <= 1e-6,
        {"P25": q25, "P75": q75, "defined_n": len(cv_defined)},
    )

    sku = profile.merge(
        abc[["StockCode", "SalesAmount", "SalesQuantity", "SalesRows"]],
        on="StockCode",
        how="left",
        validate="one_to_one",
    )
    if sku["SalesAmount"].isna().any():
        raise RuntimeError("合并ABC后有SKU缺少金额")
    sku["XYZClass"] = assign_xyz(sku["CV"], None, None, p25=q25, p75=q75)
    sku["XYZLabel"] = sku["XYZClass"].map(XYZ_LABELS)
    sku = sku.sort_values("ABCRank").reset_index(drop=True)
    main_counts = sku["XYZClass"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict()
    add_check(
        checks,
        "main_xyz_counts_and_rules",
        main_counts == EXPECTED["main"]
        and set(main_counts) == set(XYZ_ORDER)
        and sku.loc[sku["XYZClass"].eq("N"), "CV"].isna().all()
        and sku.loc[sku["XYZClass"].isin(["X", "Y", "Z"]), "CV"].notna().all()
        and sku.loc[sku["XYZClass"].eq("X"), "CV"].le(q25).all()
        and sku.loc[sku["XYZClass"].eq("Y"), "CV"].gt(q25).all()
        and sku.loc[sku["XYZClass"].eq("Y"), "CV"].le(q75).all()
        and sku.loc[sku["XYZClass"].eq("Z"), "CV"].gt(q75).all(),
        main_counts,
    )

    # ---------- 2. 三种政策敏感性 ----------
    sku["SensitivityClassicXYZ"] = assign_xyz(sku["CV"], 0.5, 1.0)
    sku["SensitivityAdaptedXYZ"] = assign_xyz(sku["CV"], 1.0, 2.0)
    classic_counts = sku["SensitivityClassicXYZ"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict()
    adapted_counts = sku["SensitivityAdaptedXYZ"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict()
    changed_classic = int(sku["XYZClass"].ne(sku["SensitivityClassicXYZ"]).sum())
    changed_adapted = int(sku["XYZClass"].ne(sku["SensitivityAdaptedXYZ"]).sum())
    add_check(
        checks,
        "sensitivity_counts",
        classic_counts == EXPECTED["classic"]
        and adapted_counts == EXPECTED["adapted"]
        and changed_classic == EXPECTED["main_to_classic_changed"]
        and changed_adapted == EXPECTED["main_to_adapted_changed"],
        {"classic": classic_counts, "adapted": adapted_counts, "changed_vs_main_classic": changed_classic, "changed_vs_main_adapted": changed_adapted},
    )

    policy_specs = [
        ("main_quantile_p25_p75", "主口径：CV≤P25→X，P25<CV≤P75→Y，CV>P75→Z；CV空→N", round(q25, 6), round(q75, 6), "XYZClass"),
        ("sensitivity_classic_0.5_1.0", "敏感性：CV≤0.5→X，0.5<CV≤1.0→Y，CV>1.0→Z；CV空→N", 0.5, 1.0, "SensitivityClassicXYZ"),
        ("sensitivity_adapted_1.0_2.0", "敏感性：CV≤1.0→X，1.0<CV≤2.0→Y，CV>2.0→Z；CV空→N", 1.0, 2.0, "SensitivityAdaptedXYZ"),
    ]
    policy_rows = []
    for policy, rule, xup, yup, col in policy_specs:
        counts = sku[col].value_counts()
        for cls in XYZ_ORDER:
            n = int(counts.get(cls, 0))
            policy_rows.append(
                {
                    "Policy": policy,
                    "Rule": rule,
                    "XUpperCV": xup,
                    "YUpperCV": yup,
                    "XYZClass": cls,
                    "SKUs": n,
                    "ShareOfAllPct": round(n / len(sku) * 100.0, 4),
                    "ShareOfDefinedPct": round(n / len(cv_defined) * 100.0, 4) if cls != "N" else np.nan,
                }
            )
    policy_frame = pd.DataFrame(policy_rows)

    def migration_matrix(old_col: str, new_col: str) -> dict:
        ct = pd.crosstab(sku[old_col], sku[new_col]).reindex(index=XYZ_ORDER, columns=XYZ_ORDER, fill_value=0).astype(int)
        return {old: {new: int(ct.loc[old, new]) for new in XYZ_ORDER} for old in XYZ_ORDER}

    migrations_classic = migration_matrix("XYZClass", "SensitivityClassicXYZ")
    migrations_adapted = migration_matrix("XYZClass", "SensitivityAdaptedXYZ")
    # 敏感性矩阵 (ABC x alternative XYZ)
    sens_by_abc = {}
    for key, col in [("classic", "SensitivityClassicXYZ"), ("adapted", "SensitivityAdaptedXYZ")]:
        ct = pd.crosstab(sku["ABCClass"], sku[col]).reindex(index=ABC_ORDER, columns=XYZ_ORDER, fill_value=0).astype(int)
        sens_by_abc[key] = {a: {z: int(ct.loc[a, z]) for z in XYZ_ORDER} for a in ABC_ORDER}

    # ---------- 3. ABC×XYZ×N 矩阵 ----------
    total_amount = float(sku["SalesAmount"].sum())
    total_demand = int(sku["TotalDemand"].sum())
    matrix_rows = []
    matrix_json = []
    for abc_cls in ABC_ORDER:
        group_abc = sku.loc[sku["ABCClass"].eq(abc_cls)]
        for xyz_cls in XYZ_ORDER:
            part = group_abc.loc[group_abc["XYZClass"].eq(xyz_cls)]
            median_cv = part["CV"].median()
            amount = float(part["SalesAmount"].sum())
            demand = int(part["TotalDemand"].sum())
            row = {
                "ABCClass": abc_cls,
                "XYZClass": xyz_cls,
                "XYZLabel": XYZ_LABELS[xyz_cls],
                "SKUCount": int(len(part)),
                "SKUShareOfAllPct": round(len(part) / len(sku) * 100.0, 4),
                "SKUShareWithinABCPct": round(len(part) / len(group_abc) * 100.0, 4) if len(group_abc) else 0.0,
                "TotalDemandUnits": demand,
                "DemandSharePct": round(demand / total_demand * 100.0, 4) if total_demand else 0.0,
                "SalesAmount3dp": amount3(amount),
                "SalesAmountSharePct": round(amount / total_amount * 100.0, 4) if total_amount else 0.0,
                "MedianCV": round(float(median_cv), 6) if pd.notna(median_cv) else np.nan,
            }
            matrix_rows.append(row)
            matrix_json.append({k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in row.items()})
    matrix_frame = pd.DataFrame(matrix_rows)

    add_check(
        checks,
        "matrix_counts_reconcile",
        len(matrix_frame) == 12
        and sum(row["SKUCount"] for row in matrix_rows) == EXPECTED["skus"]
        and abs(amount3(sum(row["SalesAmount3dp"] for row in matrix_rows)) - EXPECTED["sales_amount_3dp"]) <= 0.0015
        and sum(row["TotalDemandUnits"] for row in matrix_rows) == EXPECTED["total_demand_units"]
        and all(int(matrix_frame.loc[matrix_frame["ABCClass"].eq(a) & matrix_frame["XYZClass"].eq(z), "SKUCount"].iloc[0]) == EXPECTED["matrix_counts"][a][z] for a in ABC_ORDER for z in XYZ_ORDER),
        {"rows": len(matrix_frame), "sku_sum": int(matrix_frame["SKUCount"].sum()), "amount_3dp": amount3(matrix_frame["SalesAmount3dp"].sum()), "demand_sum": int(matrix_frame["TotalDemandUnits"].sum())},
    )

    # ---------- 4. 典型SKU（讲解用） ----------
    top_examples = {}
    for a in ABC_ORDER:
        for z in XYZ_ORDER:
            part = sku.loc[sku["ABCClass"].eq(a) & sku["XYZClass"].eq(z)]
            if part.empty:
                top_examples[f"{a}-{z}"] = []
                continue
            top_examples[f"{a}-{z}"] = [
                {
                    "stock_code": str(r.StockCode),
                    "description": str(r.PrimaryDescription),
                    "cv": None if pd.isna(r.CV) else round(float(r.CV), 4),
                    "total_demand_units": int(r.TotalDemand),
                    "sales_amount_3dp": amount3(r.SalesAmount),
                    "zero_weeks": int(r.ZeroWeeks),
                }
                for r in part.nlargest(3, "SalesAmount").itertuples(index=False)
            ]
    top_az = top_examples["A-Z"]
    top_ax = top_examples["A-X"]

    # ---------- 5. 写盘与回读 ----------
    final_cols = [
        "StockCode", "PrimaryDescription", "ABCClass", "ABCRank",
        "SalesAmount", "SalesQuantity", "SalesRows",
        "TotalDemand", "MeanWeeklyDemand", "StdWeeklyDemand", "CV", "CVStatus",
        "ZeroWeeks", "NonZeroWeeks", "ZeroWeekPct", "XYZClass", "XYZLabel",
    ]
    sku_out = sku[final_cols].copy()
    sku_out["SalesAmount"] = sku_out["SalesAmount"].round(3)
    sens_out = sku[
        ["StockCode", "CV", "XYZClass", "SensitivityClassicXYZ", "SensitivityAdaptedXYZ"]
    ].copy()
    sens_out["ChangedVsClassic"] = sku["XYZClass"].ne(sku["SensitivityClassicXYZ"])
    sens_out["ChangedVsAdapted"] = sku["XYZClass"].ne(sku["SensitivityAdaptedXYZ"])
    sens_out = sens_out.rename(columns={"XYZClass": "MainXYZClass"})

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(sku_out, SKU_PATH, float_format="%.6f")
    atomic_write_csv(matrix_frame, MATRIX_PATH, float_format="%.6f")
    atomic_write_csv(policy_frame, POLICY_PATH, float_format="%.6f")
    atomic_write_csv(sens_out, SENSITIVITY_PATH, float_format="%.6f")

    read_sku = pd.read_csv(SKU_PATH, dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string", "XYZLabel": "string"})
    read_matrix = pd.read_csv(MATRIX_PATH, dtype={"ABCClass": "string", "XYZClass": "string"})
    read_policy = pd.read_csv(POLICY_PATH)
    read_sens = pd.read_csv(SENSITIVITY_PATH, dtype={"StockCode": "string", "MainXYZClass": "string", "SensitivityClassicXYZ": "string", "SensitivityAdaptedXYZ": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_sku) == EXPECTED["skus"]
        and read_sku["StockCode"].nunique() == EXPECTED["skus"]
        and read_sku["XYZClass"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict() == EXPECTED["main"]
        and len(read_matrix) == 12
        and int(read_matrix["SKUCount"].sum()) == EXPECTED["skus"]
        and abs(amount3(read_matrix["SalesAmount3dp"].sum()) - EXPECTED["sales_amount_3dp"]) <= 0.0015
        and int(read_matrix["TotalDemandUnits"].sum()) == EXPECTED["total_demand_units"]
        and len(read_policy) == 12
        and len(read_sens) == EXPECTED["skus"]
        and read_sens["SensitivityClassicXYZ"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict() == EXPECTED["classic"]
        and read_sens["SensitivityAdaptedXYZ"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict() == EXPECTED["adapted"]
        and abs(amount3(read_sku["SalesAmount"].sum()) - EXPECTED["sales_amount_3dp"]) <= 0.0015
        and int(read_sku["TotalDemand"].sum()) == EXPECTED["total_demand_units"],
        {"sku_rows": len(read_sku), "matrix_rows": len(read_matrix), "policy_rows": len(read_policy), "sensitivity_rows": len(read_sens), "main_counts": read_sku["XYZClass"].value_counts().reindex(XYZ_ORDER, fill_value=0).to_dict()},
    )
    hashes_after = {
        "demand_volatility_profile_adj24": sha256_file(PROFILE_PATH),
        "abc_sku_adj24": sha256_file(ABC_PATH),
        "adjusted_base_summary": sha256_file(ADJ_SUMMARY_PATH),
    }
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 6. 汇总 JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "08_xyz.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "demand_volatility_profile_adj24": {"path": PROFILE_PATH.relative_to(ROOT).as_posix(), "rows": len(profile), "sha256": hashes_after["demand_volatility_profile_adj24"]},
            "abc_sku_adj24": {"path": ABC_PATH.relative_to(ROOT).as_posix(), "rows": len(abc), "sha256": hashes_after["abc_sku_adj24"]},
            "adjusted_base_summary": {"path": ADJ_SUMMARY_PATH.relative_to(ROOT).as_posix(), "sha256": hashes_after["adjusted_base_summary"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    rules = {
        "population": "取消调整主口径 within_24h，实体商品3907 SKU；52完整自然周2010-12-06至2011-12-04；需求为调整后周销量（件）。",
        "main_xyz": f"CV<=P25 ({q25:.6f}) → X；P25<CV<=P75 ({q75:.6f}) → Y；CV>P75 → Z；CV为空（窗口内均值0）→ N。",
        "purpose": "主XYZ是对本窗口需求波动的相对分层，便于差异化预测/补货管理，不是绝对的稳定/不稳定定律，也不是SKU质量评级。",
        "cv": "CV=52周总体标准差(ddof=0)/均值；N类不作0、不归X。",
        "sensitivity": "同时保存教科书0.5/1.0、经验1.0/2.0的XYZ标签，不改变主XYZ。",
        "scope": "本步骤只输出ABC-XYZ分层与策略框架；安全库存/ROP数值、预测回测、SQL、看板尚未做，不声称实际降本或提升利润。",
    }
    summary = {
        "metadata": metadata,
        "rules": rules,
        "policy": {
            "status": "confirmed_by_user",
            "name": "empirical_p25_p75",
            "x_upper": round(q25, 6),
            "y_upper": round(q75, 6),
            "threshold_basis": "P25/P75 of the 3,889 defined CV values in adjusted 52-week window",
            "n_defined": int(len(cv_defined)),
            "n_undefined_assigned_N": int(len(sku) - len(cv_defined)),
            "xyz_labels": XYZ_LABELS,
        },
        "main_xyz_counts": {k: {"skus": int(v), "share_of_all_pct": round(int(v) / len(sku) * 100.0, 4), "share_of_defined_pct": round(int(v) / len(cv_defined) * 100.0, 4) if k != "N" else None} for k, v in main_counts.items()},
        "sensitivity": {
            "classic_0.5_1.0": {"counts": classic_counts, "changed_vs_main": changed_classic, "main_to_sensitivity": migrations_classic, "by_abc": sens_by_abc["classic"]},
            "adapted_1.0_2.0": {"counts": adapted_counts, "changed_vs_main": changed_adapted, "main_to_sensitivity": migrations_adapted, "by_abc": sens_by_abc["adapted"]},
        },
        "matrix": matrix_json,
        "matrix_wide_counts": {a: {z: EXPECTED["matrix_counts"][a][z] for z in XYZ_ORDER} for a in ABC_ORDER},
        "top_examples_by_cell": top_examples,
        "top_az": top_az,
        "top_ax": top_ax,
        "playbook": {f"{a}-{z}": text for (a, z), text in PLAYBOOK.items()},
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    atomic_write_text(SUMMARY_PATH, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    report_text = build_markdown(summary)
    atomic_write_text(REPORT_PATH, report_text)

    manifest_outputs = []
    for path, rows in [
        (SKU_PATH, len(sku_out)),
        (MATRIX_PATH, len(matrix_frame)),
        (POLICY_PATH, len(policy_frame)),
        (SENSITIVITY_PATH, len(sens_out)),
        (SUMMARY_PATH, None),
        (REPORT_PATH, None),
    ]:
        manifest_outputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows})
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": PROFILE_PATH.relative_to(ROOT).as_posix(), "bytes": PROFILE_PATH.stat().st_size, "sha256": hashes_after["demand_volatility_profile_adj24"], "rows": len(profile)},
            {"path": ABC_PATH.relative_to(ROOT).as_posix(), "bytes": ABC_PATH.stat().st_size, "sha256": hashes_after["abc_sku_adj24"], "rows": len(abc)},
            {"path": ADJ_SUMMARY_PATH.relative_to(ROOT).as_posix(), "bytes": ADJ_SUMMARY_PATH.stat().st_size, "sha256": hashes_after["adjusted_base_summary"], "rows": None},
        ],
        "outputs": manifest_outputs,
        "note": "xyz_manifest.json 不列自身哈希；XYZ主口径基于*_adj24取消调整主表。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"XYZ 完成：P25={q25:.6f}, P75={q75:.6f}；X/Y/Z/N = {main_counts['X']}/{main_counts['Y']}/{main_counts['Z']}/{main_counts['N']}")
    print("ABC×XYZ SKU 数：")
    for a in ABC_ORDER:
        print(f"  {a}: " + " ".join(f"{z}={EXPECTED['matrix_counts'][a][z]}" for z in XYZ_ORDER))
    print(f"敏感性：classic {classic_counts}；adapted {adapted_counts}")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"最终SKU标签：{SKU_PATH}")
    print(f"报告：{REPORT_PATH}")


def build_markdown(summary: dict) -> str:
    meta = summary["metadata"]
    policy = summary["policy"]
    main = summary["main_xyz_counts"]
    sens = summary["sensitivity"]
    matrix = summary["matrix"]
    quality = summary["quality_summary"]
    wide = summary["matrix_wide_counts"]
    # 便于取矩阵指标
    cell = {(r["ABCClass"], r["XYZClass"]): r for r in matrix}
    total_amount = sum(r["SalesAmount3dp"] for r in matrix)
    total_demand = sum(r["TotalDemandUnits"] for r in matrix)
    total_skus = sum(r["SKUCount"] for r in matrix)

    lines = [
        "# 08｜最终 XYZ 分类与 ABC×XYZ 矩阵",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        f"- 输入：`demand_volatility_profile_adj24.csv` / `abc_sku_adj24.csv`（取消调整主口径）；输入未改写：**{meta['inputs_unchanged']}**",
        f"- 质量校验：**{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 已确认的 XYZ 规则",
        "",
        f"- 本窗口：取消调整主口径下的 **52个完整自然周（2010-12-06 至 2011-12-04）**，需求单位=件，缺周补0。",
        f"- CV = 周需求总体标准差（ddof=0）/ 周均值。",
        f"- **主XYZ阈值由3,889个CV可定义的调整后SKU的P25/P75确定**：",
        "",
        f"  - **X：CV ≤ P25 = {policy['x_upper']:.6f}**；",
        f"  - **Y：{policy['x_upper']:.6f} < CV ≤ P75 = {policy['y_upper']:.6f}**；",
        f"  - **Z：CV > {policy['y_upper']:.6f}**；",
        f"  - **N：CV为空（52周窗口内均值为0）**，共18个SKU，不强行划 X/Y/Z。",
        "- 这是**本窗口内的相对分层**，不是“稳定/不稳定”的绝对定律；阈值和分位会随窗口变动，换期间需要滚动重估。",
        "",
        "## 2. XYZ主结果",
        "",
        "| XYZ | 标签 | SKU数 | 占全部SKU | 占CV可定义SKU |",
        "|---|---|---:|---:|---:|",
        f"| **X** | {policy['xyz_labels']['X']} | {main['X']['skus']:,} | {main['X']['share_of_all_pct']:.2f}% | {main['X']['share_of_defined_pct']:.2f}% |",
        f"| **Y** | {policy['xyz_labels']['Y']} | {main['Y']['skus']:,} | {main['Y']['share_of_all_pct']:.2f}% | {main['Y']['share_of_defined_pct']:.2f}% |",
        f"| **Z** | {policy['xyz_labels']['Z']} | {main['Z']['skus']:,} | {main['Z']['share_of_all_pct']:.2f}% | {main['Z']['share_of_defined_pct']:.2f}% |",
        f"| **N** | {policy['xyz_labels']['N']} | {main['N']['skus']:,} | {main['N']['share_of_all_pct']:.2f}% | — |",
        "",
        "## 3. 阈值敏感性（主XYZ不变）",
        "",
        "| 政策 | X | Y | Z | N | 相对主XYZ改类SKU |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **主口径 P25/P75** | {main['X']['skus']:,} | {main['Y']['skus']:,} | {main['Z']['skus']:,} | {main['N']['skus']:,} | 0 |",
        f"| 教科书 X≤0.5，Y≤1.0 | {sens['classic_0.5_1.0']['counts']['X']:,} | {sens['classic_0.5_1.0']['counts']['Y']:,} | {sens['classic_0.5_1.0']['counts']['Z']:,} | {sens['classic_0.5_1.0']['counts']['N']:,} | {sens['classic_0.5_1.0']['changed_vs_main']:,} |",
        f"| 经验 X≤1.0，Y≤2.0 | {sens['adapted_1.0_2.0']['counts']['X']:,} | {sens['adapted_1.0_2.0']['counts']['Y']:,} | {sens['adapted_1.0_2.0']['counts']['Z']:,} | {sens['adapted_1.0_2.0']['counts']['N']:,} | {sens['adapted_1.0_2.0']['changed_vs_main']:,} |",
        "",
        "- 教科书0.5/1.0在这份周需求下只有7个X、3,491个Z，说明该阈值不适用于这个高间歇零售数据；作为对外基准保留，不能用来讲“大部分SKU稳定”。",
        "- 经验1.0/2.0保留绝对CV含义，但阈值带主观性；主P25/P75相对它改变1,543个SKU的标签，这是相对分层与绝对阈值差异，不代表谁错。",
        "- 主分位法的优点是三层样本均衡、可操作；缺点是阈值依赖本窗口，换年份/换品类需重算，作品集需说明。",
        "",
        "## 4. ABC×XYZ 九宫格（含独立的N列）",
        "",
        "### 4.1 SKU数量矩阵",
        "",
        "| ABC \\ XYZ | X 低波动 | Y 中波动 | Z 高波动 | N 未定义 | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ABC_ORDER:
        total_a = sum(wide[a][z] for z in XYZ_ORDER)
        lines.append(f"| **{a}** | {wide[a]['X']:,} | {wide[a]['Y']:,} | {wide[a]['Z']:,} | {wide[a]['N']:,} | {total_a:,} |")
    lines += [
        f"| 合计 | {main['X']['skus']:,} | {main['Y']['skus']:,} | {main['Z']['skus']:,} | {main['N']['skus']:,} | {total_skus:,} |",
        "",
        "### 4.2 销售金额矩阵（调整后主口径，源货币单位）",
        "",
        "| ABC \\ XYZ | X | Y | Z | N | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ABC_ORDER:
        vals = [cell[(a, z)]["SalesAmount3dp"] for z in XYZ_ORDER]
        lines.append(f"| **{a}** | " + " | ".join(f"{v:,.2f}" for v in vals) + f" | {sum(vals):,.2f} |")
    amount_col_total = [sum(cell[(a, z)]["SalesAmount3dp"] for a in ABC_ORDER) for z in XYZ_ORDER]
    lines += [
        f"| 合计 | {amount_col_total[0]:,.2f} | {amount_col_total[1]:,.2f} | {amount_col_total[2]:,.2f} | {amount_col_total[3]:,.2f} | {total_amount:,.2f} |",
        "",
        "### 4.3 52周需求数量矩阵（件）",
        "",
        "| ABC \\ XYZ | X | Y | Z | N | 合计 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in ABC_ORDER:
        vals = [cell[(a, z)]["TotalDemandUnits"] for z in XYZ_ORDER]
        lines.append(f"| **{a}** | " + " | ".join(f"{v:,}" for v in vals) + f" | {sum(vals):,} |")
    # total line build cleanly
    total_row = [sum(cell[(a, z)]["TotalDemandUnits"] for a in ABC_ORDER) for z in XYZ_ORDER]
    lines += [
        f"| 合计 | {total_row[0]:,} | {total_row[1]:,} | {total_row[2]:,} | {total_row[3]:,} | {total_demand:,} |",
        "",
        "### 4.4 读矩阵：金额重要性与波动不是一回事",
        "",
        f"- **A-X（358个，占A的{cell[('A','X')]['SKUShareWithinABCPct']:.1f}%）** 金额 {cell[('A','X')]['SalesAmount3dp']:,.2f}，"
        f"占全部销售 {cell[('A','X')]['SalesAmountSharePct']:.2f}%，是“金额高且相对稳定”的核心补货群。",
        f"- **A-Y（180个）** 金额 {cell[('A','Y')]['SalesAmount3dp']:,.2f}，高金额中等波动，需要安全库存缓冲和更频繁回顾。",
        f"- **A-Z（21个）** 金额 {cell[('A','Z')]['SalesAmount3dp']:,.2f}、需求 {cell[('A','Z')]['TotalDemandUnits']:,} 件；占比不高但单个金额大且高波动，属于最需要例外管理的组合，不能简单加安全库存了事。",
        f"- **B-X/B-Y** 共 {wide['B']['X']+wide['B']['Y']:,} 个SKU、金额 {cell[('B','X')]['SalesAmount3dp']+cell[('B','Y')]['SalesAmount3dp']:,.2f}，适合常规自动化补货。",
        f"- **C-Z（910个）** 虽SKU多，但金额只占全部销售 {cell[('C','Z')]['SalesAmountSharePct']:.2f}%，应简化管理；不能把C类的全部SKU都当作同等级重点。",
        f"- **C-N（18个）** 在52周窗口内需求0，但全期仍有调整后销售 {cell[('C','N')]['SalesAmount3dp']:,.2f}（来自窗口外），不是全部“从未销售”；需查季节/停售/数据遗漏。",
        "",
        "## 5. 九格（+N）补货策略框架（尚未计算安全库存/ROP数值）",
        "",
        "| ABC | XYZ | SKU | 销售金额 | 需求件数 | 策略建议 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for a in ABC_ORDER:
        for z in XYZ_ORDER:
            c = cell[(a, z)]
            if c["SKUCount"] == 0:
                continue
            key = f"{a}-{z}"
            lines.append(f"| {a} | {z} | {c['SKUCount']:,} | {c['SalesAmount3dp']:,.2f} | {c['TotalDemandUnits']:,} | {summary['playbook'][key]} |")
    lines += [
        "",
        "策略是按组合的相对优先级给出的管理建议，不是已经实现的降本/盈利结果；真正安全库存和ROP数值下一步要用提前期、需求标准差、目标服务水平公式与回测。",
        "",
        "## 6. 高价值波动例外：A-Z 代表SKU（金额最高的前几个）",
        "",
        "| StockCode | 描述 | 调整后金额 | CV | 52周需求件 | 零需求周 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for item in summary["top_az"][:8]:
        lines.append(f"| `{item['stock_code']}` | {str(item['description']).replace('|', '/')[:55]} | {item['sales_amount_3dp']:,.2f} | {item['cv']:.2f} | {item['total_demand_units']:,} | {item['zero_weeks']} |")
    lines += [
        "",
        "这些SKU不是持续高销量，而是偶发尖峰/季节或促销导致高CV；对它们增加安全库存可能放大库存风险，应优先做根因分析和灵活供应。",
        "",
        "## 7. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/abc_xyz_sku_adj24.csv` | 最终3907 SKU标签表：ABC/XYZ/CV/需求/金额等 |",
        "| `data/cleaned/abc_xyz_matrix_adj24.csv` | 12行ABC×XYZ×N矩阵：SKU数、金额、需求、占比、MedianCV |",
        "| `data/cleaned/xyz_policy_sensitivity.csv` | 主P25/P75、教科书0.5/1.0、经验1.0/2.0的X/Y/Z/N数量与占比 |",
        "| `data/cleaned/xyz_class_sensitivity_adj24.csv` | 每SKU的主XYZ与两种敏感性XYZ标签、是否改类 |",
        "| `data/cleaned/xyz_summary.json` | 规则、阈值、矩阵、典型案例、playbook、质量校验 |",
        "| `data/cleaned/xyz_manifest.json` | 本步骤输入/输出SHA-256清单 |",
        "",
        "## 8. 下一步",
        "",
        "ABC×XYZ分类已完成；下一步进入**安全库存与再订货点（ROP）**：先确认提前期、需求窗口（提前期长度）、目标服务水平、盘点周期等假设，再做情景对照；"
        "没有真实库存/成本/提前期字段，只能做“假设下的情景量化”，不能声称企业实际降本效果。",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
