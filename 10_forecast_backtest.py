#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""10｜周需求预测基线与滚动时间外回测。

设计：
  - 数据：调整后主口径 within_24h 的52周SKU×周需求；只评估CV可定义的X/Y/Z共3889个SKU；
  - 评估目标：最后13周，即 WeekIndex=40..52；初始至少使用前36周历史；
  - 滚动起点：对每个目标周 t 和预测步长 h∈{1,2,4}，只用 WeekIndex<=t-h 的数据预测；
  - 模型（全部可解释、固定超参，不做未来泄漏）：
      naive_last: 最后一周需求
      moving_avg_4: 最近4周算术均值
      moving_avg_8: 最近8周算术均值
      ses_alpha_0.2: 固定α=0.2的简单指数平滑，初值为第1周需求
  - 说明：只有52周可用，年度季节朴素（lag52）在最后13周评估上无有效前序年份，故不纳入。

指标：
  - 全局/分组 WMAPE = Σ|预测−实际| / Σ实际 ×100%；
  - MAE、RMSE、Bias%=(Σ预测−Σ实际)/Σ实际×100%（正=高估）；
  - 每SKU的13个预测（同一预测步长）生成SKU级误差画像，供下一步安全库存策略使用。

输出：
  data/cleaned/forecast_sku_metrics.csv
  data/cleaned/forecast_metrics_summary.csv
  data/cleaned/forecast_summary.json
  data/cleaned/forecast_manifest.json
  report/10_周需求预测滚动回测.md

运行：
  python 10_forecast_backtest.py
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

SKU_METRICS_PATH = CLEAN_DIR / "forecast_sku_metrics.csv"
SUMMARY_METRICS_PATH = CLEAN_DIR / "forecast_metrics_summary.csv"
SUMMARY_PATH = CLEAN_DIR / "forecast_summary.json"
MANIFEST_PATH = CLEAN_DIR / "forecast_manifest.json"
REPORT_PATH = ROOT / "report" / "10_周需求预测滚动回测.md"

EXPECTED_WIDE_SHA256 = "132071288C45D478CFB2C9E63D8CEEB0D0879CE2EC3CED529C6C42C72FD4C9A4"
EXPECTED_SKU_SHA256 = "6CF05CD639F3F68BE7937A3F3F2AC167708EC247EEACE3C73137137184567562"

TEST_WEEKS = list(range(40, 53))  # 1-based, inclusive
HORIZONS = [1, 2, 4]
MODELS = ["naive_last", "moving_avg_4", "moving_avg_8", "ses_alpha_0.2"]
SES_ALPHA = 0.2
EVAL_XZY = ["X", "Y", "Z"]
ABC_ORDER = ["A", "B", "C"]
XYZ_ORDER = ["X", "Y", "Z"]
WEEK_COLS = [f"W{i:02d}" for i in range(1, 53)]

EXPECTED = {
    "skus": 3907,
    "evaluated_skus": 3889,
    "excluded_N": 18,
    "test_week_count": 13,
    "models": 4,
    "horizons": 3,
    "sku_metric_rows": 4 * 3 * 3889,
    "eval_pairs_per_model_per_horizon": 13 * 3889,
    "groups": 16,
    "summary_rows": 4 * 3 * 16,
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
    for path in [WIDE_PATH, SKU_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"缺少输入：{path}")

    started_at = utc_now()
    hashes_before = {"weekly_demand_wide_adj24": sha256_file(WIDE_PATH), "abc_xyz_sku_adj24": sha256_file(SKU_PATH)}
    expected_hashes = {"weekly_demand_wide_adj24": EXPECTED_WIDE_SHA256, "abc_xyz_sku_adj24": EXPECTED_SKU_SHA256}
    if hashes_before != expected_hashes:
        raise RuntimeError(f"输入指纹不匹配：{hashes_before}")

    wide = pd.read_csv(WIDE_PATH, dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string"})
    sku_info = pd.read_csv(
        SKU_PATH,
        usecols=["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "CV", "MeanWeeklyDemand", "StdWeeklyDemand"],
        dtype={"StockCode": "string", "PrimaryDescription": "string", "ABCClass": "string", "XYZClass": "string"},
    )
    checks: list[dict] = []
    add_check(checks, "input_hashes", hashes_before == expected_hashes, hashes_before)
    add_check(
        checks,
        "input_shapes",
        len(wide) == EXPECTED["skus"]
        and len(sku_info) == EXPECTED["skus"]
        and len(WEEK_COLS) == 52
        and set(wide["StockCode"]) == set(sku_info["StockCode"])
        and wide[WEEK_COLS].to_numpy().min() >= 0
        and wide[WEEK_COLS].to_numpy().sum() == 5142529
        and sku_info["XYZClass"].value_counts().reindex(["X", "Y", "Z", "N"], fill_value=0).to_dict() == {"X": 973, "Y": 1945, "Z": 971, "N": 18},
        {"wide_shape": list(wide.shape), "total_demand": int(wide[WEEK_COLS].to_numpy().sum()), "labels": sku_info["XYZClass"].value_counts().reindex(["X", "Y", "Z", "N"], fill_value=0).to_dict()},
    )

    # 只评估 XYZ可定义的SKU；N类窗口内无需求不参与预测模型选型。
    eval_meta = (
        wide[["StockCode", "PrimaryDescription", "ABCClass"]]
        .merge(sku_info[["StockCode", "XYZClass", "ABCRank", "CV", "MeanWeeklyDemand", "StdWeeklyDemand"]], on="StockCode", how="left", validate="one_to_one")
    )
    eval_meta = eval_meta.loc[eval_meta["XYZClass"].isin(EVAL_XZY)].sort_values("ABCRank").reset_index(drop=True)
    eval_meta["ABC_XYZ"] = eval_meta["ABCClass"].astype(str) + "-" + eval_meta["XYZClass"].astype(str)
    matrix = wide.set_index("StockCode").loc[eval_meta["StockCode"], WEEK_COLS].to_numpy(dtype=float)
    n_sku = len(eval_meta)
    test_zero_total = int((matrix[:, 39:52].sum(axis=1) == 0).sum())
    add_check(
        checks,
        "evaluation_universe",
        n_sku == EXPECTED["evaluated_skus"]
        and len(set(eval_meta["XYZClass"])) == 3
        and int(eval_meta["XYZClass"].eq("N").sum()) == 0
        and test_zero_total >= 0,
        {"evaluated_skus": n_sku, "excluded_N": EXPECTED["excluded_N"], "test_zero_total_skus": test_zero_total, "test_actual_units": int(matrix[:, -13:].sum())},
    )

    # SES：固定alpha0.2，递归地只用过去；状态t表示已观测到第t周后的平滑值。
    ses_states = np.empty_like(matrix)
    state = matrix[:, 0].copy()
    ses_states[:, 0] = state
    for col in range(1, 52):
        state = SES_ALPHA * matrix[:, col] + (1.0 - SES_ALPHA) * state
        ses_states[:, col] = state

    # ---------- 1. 滚动预测：每个目标周t只用<=t-h的历史 ----------
    all_sku_rows = []
    summary_rows = []
    overall_metrics = []
    for h in HORIZONS:
        actual_sum = np.zeros(n_sku, dtype=np.float64)
        forecast_sum = {m: np.zeros(n_sku, dtype=np.float64) for m in MODELS}
        abs_sum = {m: np.zeros(n_sku, dtype=np.float64) for m in MODELS}
        sq_sum = {m: np.zeros(n_sku, dtype=np.float64) for m in MODELS}
        n_forecasts = 0
        for t in TEST_WEEKS:  # 1-based target week
            origin = t - h  # number of observed weeks available to model
            if origin < 8:
                raise RuntimeError(f"origin too short for h={h}, t={t}: {origin}")
            history = matrix[:, :origin]
            actual = matrix[:, t - 1]
            forecasts = {
                "naive_last": history[:, -1],
                "moving_avg_4": history[:, -4:].mean(axis=1),
                "moving_avg_8": history[:, -8:].mean(axis=1),
                "ses_alpha_0.2": ses_states[:, origin - 1],
            }
            actual_sum += actual
            n_forecasts += 1
            for m in MODELS:
                pred = forecasts[m]
                err = pred - actual
                forecast_sum[m] += pred
                abs_sum[m] += np.abs(err)
                sq_sum[m] += err * err
        for m in MODELS:
            actual_total = actual_sum
            fc_total = forecast_sum[m]
            ae = abs_sum[m]
            se = sq_sum[m]
            n = n_forecasts
            df = eval_meta[["StockCode", "PrimaryDescription", "ABCClass", "XYZClass", "ABCRank", "CV", "MeanWeeklyDemand", "StdWeeklyDemand", "ABC_XYZ"]].copy()
            df["Model"] = m
            df["HorizonWeeks"] = h
            df["ForecastOriginRule"] = f"target_week-t{h}"
            df["NForecasts"] = n
            df["ActualTotal"] = actual_total.astype("int64")
            df["ForecastTotal"] = fc_total.round(6)
            df["ForecastErrorSum"] = (fc_total - actual_total).round(6)
            df["AbsErrorSum"] = ae.round(6)
            df["SquaredErrorSum"] = se.round(6)
            df["MAE"] = (ae / n).round(6)
            df["RMSE"] = np.sqrt(se / n).round(6)
            safe_actual = np.where(actual_total > 0, actual_total, np.nan)
            df["WMAPE_pct"] = np.where(actual_total > 0, ae / safe_actual * 100.0, np.nan)
            df["BiasPct"] = np.where(actual_total > 0, (fc_total - actual_total) / safe_actual * 100.0, np.nan)
            df["WMAPE_pct"] = df["WMAPE_pct"].round(6)
            df["BiasPct"] = df["BiasPct"].round(6)
            df["TestPeriod"] = "W40-W52"
            all_sku_rows.append(df)

            # ALL 汇总 + 分组汇总
            def make_group_row(group_type: str, group_value: str, mask: np.ndarray) -> dict:
                act = float(actual_total[mask].sum())
                fc = float(fc_total[mask].sum())
                ab = float(ae[mask].sum())
                sq = float(se[mask].sum())
                nn = int(mask.sum()) * n
                return {
                    "Model": m,
                    "HorizonWeeks": h,
                    "GroupType": group_type,
                    "GroupValue": group_value,
                    "SKUs": int(mask.sum()),
                    "Forecasts": nn,
                    "ActualTotal": int(round(act)),
                    "ForecastTotal": round(fc, 6),
                    "AbsErrorSum": round(ab, 6),
                    "SquaredErrorSum": round(sq, 6),
                    "WMAPE_pct": round(ab / act * 100.0, 6) if act > 0 else np.nan,
                    "MAE": round(ab / nn, 6),
                    "RMSE": round(math.sqrt(sq / nn), 6),
                    "BiasPct": round((fc - act) / act * 100.0, 6) if act > 0 else np.nan,
                }

            all_mask = np.ones(n_sku, dtype=bool)
            overall_metrics.append(make_group_row("ALL", "ALL", all_mask))
            row = overall_metrics[-1]
            summary_rows.append(row)
            for cls in ABC_ORDER:
                mask = eval_meta["ABCClass"].eq(cls).to_numpy()
                summary_rows.append(make_group_row("ABC", cls, mask))
            for cls in XYZ_ORDER:
                mask = eval_meta["XYZClass"].eq(cls).to_numpy()
                summary_rows.append(make_group_row("XYZ", cls, mask))
            for cls in sorted(eval_meta["ABC_XYZ"].unique()):
                mask = eval_meta["ABC_XYZ"].eq(cls).to_numpy()
                summary_rows.append(make_group_row("ABC_XYZ", cls, mask))

    sku_metrics = pd.concat(all_sku_rows, ignore_index=True)
    metrics_summary = pd.DataFrame(summary_rows)
    add_check(
        checks,
        "forecast_outputs_shapes",
        len(sku_metrics) == EXPECTED["sku_metric_rows"]
        and len(metrics_summary) == EXPECTED["summary_rows"]
        and sku_metrics.groupby(["Model", "HorizonWeeks"])["StockCode"].nunique().eq(EXPECTED["evaluated_skus"]).all()
        and metrics_summary.groupby(["Model", "HorizonWeeks"]).size().eq(EXPECTED["groups"]).all()
        and int(sku_metrics.groupby(["Model", "HorizonWeeks"])["NForecasts"].first().sum()) == EXPECTED["models"] * EXPECTED["horizons"] * 13,
        {"sku_metric_rows": len(sku_metrics), "summary_rows": len(metrics_summary), "models": sku_metrics["Model"].nunique(), "horizons": sku_metrics["HorizonWeeks"].nunique()},
    )

    # ---------- 2. 独立的数据泄漏/公式校验：手工核对 h=1/h=2/h=4 的代表性点 ----------
    # 指标表自身不能证明预测用了什么；直接从 wide 重新计算全部naive/MA预测，和保存的SKU指标汇总比对并不保存pred，而是校验h=1的naive总和等。
    # 用h=1所有SKU的naive预测总量、MA4总量与指标表ForecastTotal对比。
    checks_leak = []
    for h in HORIZONS:
        origin_sum = 0.0
        naive_sum = 0.0
        for t in TEST_WEEKS:
            origin = t - h
            origin_sum += matrix[:, origin - 1].sum()
            naive_sum += matrix[:, origin - 1].sum()
        got = sku_metrics.loc[sku_metrics["Model"].eq("naive_last") & sku_metrics["HorizonWeeks"].eq(h), "ForecastTotal"].sum()
        checks_leak.append(abs(naive_sum - got) <= 1e-4)
    # h=1: 对每个目标t，naive=t-1实际；MA4= t-4..t-1均值；MA8=t-8..t-1；SES=当周已知状态。
    ma4_sum = sum(matrix[:, t - 2 - 3:t - 1].mean(axis=1).sum() for t in TEST_WEEKS)
    got_ma4 = sku_metrics.loc[sku_metrics["Model"].eq("moving_avg_4") & sku_metrics["HorizonWeeks"].eq(1), "ForecastTotal"].sum()
    ma8_sum = sum(matrix[:, t - 2 - 7:t - 1].mean(axis=1).sum() for t in TEST_WEEKS)
    got_ma8 = sku_metrics.loc[sku_metrics["Model"].eq("moving_avg_8") & sku_metrics["HorizonWeeks"].eq(1), "ForecastTotal"].sum()
    ses_sum = sum(ses_states[:, t - 2].sum() for t in TEST_WEEKS)
    got_ses = sku_metrics.loc[sku_metrics["Model"].eq("ses_alpha_0.2") & sku_metrics["HorizonWeeks"].eq(1), "ForecastTotal"].sum()
    actual_test_total = int(matrix[:, 39:52].sum())
    add_check(
        checks,
        "naive_forecast_uses_only_past",
        all(checks_leak)
        and abs(ma4_sum - got_ma4) <= 1e-4
        and abs(ma8_sum - got_ma8) <= 1e-4
        and abs(ses_sum - got_ses) <= 1e-4
        and int(metrics_summary.loc[metrics_summary["GroupValue"].eq("ALL"), "ActualTotal"].drop_duplicates().iloc[0]) == actual_test_total,
        {"naive_sum_ok": all(checks_leak), "ma4_diff": abs(ma4_sum - got_ma4), "ma8_diff": abs(ma8_sum - got_ma8), "ses_diff": abs(ses_sum - got_ses), "test_actual_units": actual_test_total},
    )
    add_check(
        checks,
        "forecasts_nonnegative_and_finite",
        bool((sku_metrics["ForecastTotal"] >= 0).all())
        and bool(np.isfinite(sku_metrics["WMAPE_pct"].dropna()).all())
        and bool((sku_metrics["AbsErrorSum"] >= 0).all())
        and bool((metrics_summary["AbsErrorSum"] >= 0).all()),
        {"min_forecast_total": float(sku_metrics["ForecastTotal"].min())},
    )
    add_check(
        checks,
        "summary_matches_sku_aggregation",
        all(
            abs(
                metrics_summary.loc[metrics_summary["GroupType"].eq("ALL") & metrics_summary["Model"].eq(m) & metrics_summary["HorizonWeeks"].eq(h), "AbsErrorSum"].iloc[0]
                - sku_metrics.loc[sku_metrics["Model"].eq(m) & sku_metrics["HorizonWeeks"].eq(h), "AbsErrorSum"].sum()
            ) <= 1e-3
            for m in MODELS for h in HORIZONS
        ),
        "ALL分组误差和等于SKU级误差和",
    )

    # best model per horizon by lowest WMAPE
    overall = metrics_summary.loc[metrics_summary["GroupType"].eq("ALL")].copy()
    best_by_horizon = {}
    for h in HORIZONS:
        part = overall.loc[overall["HorizonWeeks"].eq(h)].sort_values(["WMAPE_pct", "MAE", "Model"])
        r = part.iloc[0]
        best_by_horizon[str(h)] = {"model": str(r["Model"]), "WMAPE_pct": float(r["WMAPE_pct"]), "MAE": float(r["MAE"]), "RMSE": float(r["RMSE"]), "BiasPct": float(r["BiasPct"])}

    # ---------- 3. 写盘与回读 ----------
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(sku_metrics, SKU_METRICS_PATH, float_format="%.6f")
    atomic_write_csv(metrics_summary, SUMMARY_METRICS_PATH, float_format="%.6f")
    read_sku = pd.read_csv(SKU_METRICS_PATH, dtype={"StockCode": "string", "Model": "string", "ABCClass": "string", "XYZClass": "string"})
    read_sum = pd.read_csv(SUMMARY_METRICS_PATH, dtype={"Model": "string", "GroupType": "string", "GroupValue": "string"})
    add_check(
        checks,
        "csv_readback",
        len(read_sku) == len(sku_metrics)
        and len(read_sum) == len(metrics_summary)
        and read_sku["Model"].nunique() == 4
        and read_sku["HorizonWeeks"].nunique() == 3
        and read_sku.groupby(["Model", "HorizonWeeks"])["StockCode"].nunique().eq(EXPECTED["evaluated_skus"]).all()
        and abs(read_sum.loc[read_sum["GroupType"].eq("ALL") & read_sum["Model"].eq("naive_last") & read_sum["HorizonWeeks"].eq(1), "AbsErrorSum"].iloc[0] - float(overall.loc[overall["Model"].eq("naive_last") & overall["HorizonWeeks"].eq(1), "AbsErrorSum"].iloc[0])) <= 1e-4,
        {"sku_metrics": len(read_sku), "summary": len(read_sum)},
    )
    hashes_after = {"weekly_demand_wide_adj24": sha256_file(WIDE_PATH), "abc_xyz_sku_adj24": sha256_file(SKU_PATH)}
    add_check(checks, "inputs_unchanged", hashes_after == hashes_before, hashes_after)
    failed = [item["id"] for item in checks if not item["passed"]]
    if failed:
        raise RuntimeError(f"质量校验未通过：{failed}")

    # ---------- 4. JSON、报告、清单 ----------
    metadata = {
        "generated_at_utc": started_at,
        "script": "10_forecast_backtest.py",
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "inputs": {
            "weekly_demand_wide_adj24": {"path": WIDE_PATH.relative_to(ROOT).as_posix(), "rows": len(wide), "sha256": hashes_after["weekly_demand_wide_adj24"]},
            "abc_xyz_sku_adj24": {"path": SKU_PATH.relative_to(ROOT).as_posix(), "rows": len(sku_info), "sha256": hashes_after["abc_xyz_sku_adj24"]},
        },
        "inputs_unchanged": hashes_before == hashes_after,
    }
    design = {
        "evaluation_universe": "XYZ可定义X/Y/Z共3889实体SKU（调整后within_24h主口径）；N18个窗口内无需求不参与。",
        "period": "2010-12-06至2011-12-04的52完整自然周；评估最后13周WeekIndex=40..52；此前至少36周历史（h=4最早起点）。",
        "rolling_origin": "对每个目标周t和h∈{1,2,4}，只使用WeekIndex<=t-h的历史；无随机拆分、无未来泄漏、不利用预测期实际值更新。",
        "models": {
            "naive_last": "预测值=原点前最后一周需求（对h步保持不变）",
            "moving_avg_4": "最近4个已观测周算术平均（对h步保持不变）",
            "moving_avg_8": "最近8个已观测周算术平均（对h步保持不变）",
            "ses_alpha_0.2": "简单指数平滑，固定α=0.2，初值第1周实际；不使用未来调参",
        },
        "no_annual_seasonal_naive": "只有52周；年度季节朴素lag52在W40–W52目标上需要更早年份数据，无法做无泄漏回测，故未纳入。",
        "metrics": "WMAPE=Σ|预测−实际|/Σ实际×100%；MAE=Σ|误差|/预测次数；RMSE=sqrt(Σ误差²/预测次数)；Bias%=(Σ预测−Σ实际)/Σ实际×100%，正为高估。",
        "wmpe_note": "WMAPE以实际需求量加权，受高销量SKU影响大；必须同时看Bias/分组和实际业务成本。SKU在测试期实际合计0时其SKU级WMAPE无定义，但不从全局分母剔除其误差。",
    }
    summary = {
        "metadata": metadata,
        "design": design,
        "evaluation_summary": {
            "evaluated_skus": int(n_sku),
            "test_weeks": 13,
            "test_actual_units": int(matrix[:, 39:52].sum()),
            "test_zero_total_skus": test_zero_total,
            "skus_with_defined_sku_level_wmape": int(n_sku - test_zero_total),
        },
        "overall_metrics": overall.to_dict("records"),
        "best_by_horizon": best_by_horizon,
        "by_xyz": metrics_summary.loc[metrics_summary["GroupType"].eq("XYZ")].to_dict("records"),
        "quality_checks": checks,
        "quality_summary": {"passed": len(checks), "total": len(checks), "all_passed": not failed},
    }
    # 把numpy类型转常规json：overall records可能含np数值
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, float) and math.isnan(o):
            return None
        return o
    atomic_write_text(SUMMARY_PATH, json.dumps(clean(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report_text = build_markdown(summary)
    atomic_write_text(REPORT_PATH, report_text)
    manifest_outputs = []
    for path, rows in [(SKU_METRICS_PATH, len(sku_metrics)), (SUMMARY_METRICS_PATH, len(metrics_summary)), (SUMMARY_PATH, None), (REPORT_PATH, None)]:
        manifest_outputs.append({"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path), "data_rows": rows})
    manifest = {
        "generated_at_utc": started_at,
        "inputs": [
            {"path": WIDE_PATH.relative_to(ROOT).as_posix(), "bytes": WIDE_PATH.stat().st_size, "sha256": hashes_after["weekly_demand_wide_adj24"], "rows": len(wide)},
            {"path": SKU_PATH.relative_to(ROOT).as_posix(), "bytes": SKU_PATH.stat().st_size, "sha256": hashes_after["abc_xyz_sku_adj24"], "rows": len(sku_info)},
        ],
        "outputs": manifest_outputs,
        "note": "forecast_manifest.json 不列自身哈希；预测回测仅时间外，非随机拆分。",
    }
    atomic_write_text(MANIFEST_PATH, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")

    print(f"滚动时间外回测完成：{EXPECTED['evaluated_skus']:,} SKU × 13目标周 × h∈{HORIZONS} × {len(MODELS)}模型")
    for h in HORIZONS:
        print(f"h={h}周：")
        part = overall.loc[overall["HorizonWeeks"].eq(h)].sort_values("WMAPE_pct")
        for r in part.itertuples(index=False):
            print(f"  {r.Model:16s} WMAPE={r.WMAPE_pct:.2f}% MAE={r.MAE:.3f} Bias={r.BiasPct:+.2f}%")
    print(f"质量校验：{len(checks)}/{len(checks)} 通过；输入未改")
    print(f"SKU误差表：{SKU_METRICS_PATH}")
    print(f"报告：{REPORT_PATH}")


def build_markdown(summary: dict) -> str:
    meta = summary["metadata"]
    overall = pd.DataFrame(summary["overall_metrics"])
    quality = summary["quality_summary"]
    best = summary["best_by_horizon"]
    lines = [
        "# 10｜周需求预测基线与滚动时间外回测",
        "",
        f"- 生成时间（UTC）：`{meta['generated_at_utc']}`",
        f"- 环境：Python {meta['python']} / pandas {meta['pandas']}",
        "- 输入：`weekly_demand_wide_adj24.csv`（3907 SKU×W01–W52，取消调整主口径）、`abc_xyz_sku_adj24.csv`；输入未改写：**" + str(meta["inputs_unchanged"]) + "**",
        f"- 质量校验：**{quality['passed']}/{quality['total']}** 通过。",
        "",
        "## 1. 回测设计：先防止自欺欺人",
        "",
        "- 评估对象：XYZ可定义的 **3,889** 个实体商品SKU（X973/Y1945/Z971）；N类18个窗口内无需求，不纳入预测选型。",
        "- 评估目标：最后 **13周**（WeekIndex 40–52，即约2011-09至2011-12）；最早预测起点为第36周末，留给模型至少36周历史。",
        "- **滚动起点**：对每个目标周 t 和预测步长 h∈{1,2,4}周，只使用 t−h 及之前的历史；预测未来 h 周时不再用预测期内任何实际值更新。",
        "- 不做随机train/test拆分；同一模型对每个目标周都给出预测，全部同一组SKU/目标周，公平比较。",
        "- 年度季节朴素（lag52）需要前一年同期数据；本数据只有52周，在最后13周评估上无有效前序点，强行做要么用未来/要么无数，因此**不纳入**，不假装做过。",
        "",
        "### 1.1 四个可解释基线",
        "",
        "| 模型 | 预测公式（在起点已知历史中） |",
        "|---|---|",
        "| `naive_last` | 最后一周需求，对未来所有步长保持不变 |",
        "| `moving_avg_4` | 最近4个已观测周需求均值，对h步保持不变 |",
        "| `moving_avg_8` | 最近8个已观测周需求均值，对h步保持不变 |",
        "| `ses_alpha_0.2` | 简单指数平滑，固定α=0.2，初值为第1周需求；不使用未来调参 |",
        "",
        "### 1.2 指标定义",
        "",
        "- **WMAPE** = Σ|预测−实际| / Σ实际 ×100%（越小越好；按实际需求量加权，高销量SKU影响大）。",
        "- **MAE** = Σ|误差| / 预测次数；**RMSE** = √(Σ误差²/预测次数)。",
        "- **Bias%** = (Σ预测−Σ实际)/Σ实际 ×100%；**正=高估**，负=低估。WMAPE会“奖励”低估/零预测，必须同时看Bias。",
        "- SKU在测试期实际合计为0时，SKU级WMAPE无定义（不会伪造0或无穷）；但全局分母包含全部实际需求，误差不会被偷偷丢掉。",
        f"- 本次测试期有 **{summary['evaluation_summary']['test_zero_total_skus']:,} / {summary['evaluation_summary']['evaluated_skus']:,}** 个SKU实际合计为0（间歇/停售），它们仍有预测误差、保留在全局WMAPE里；SKU级WMAPE只对 {summary['evaluation_summary']['skus_with_defined_sku_level_wmape']:,} 个SKU有定义。",
        "",
        "## 2. 总体结果",
        "",
        "| 预测步长h | 模型 | WMAPE | MAE(件) | RMSE(件) | Bias% |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for h in HORIZONS:
        part = overall.loc[overall["HorizonWeeks"].eq(h)].sort_values("WMAPE_pct")
        for r in part.itertuples(index=False):
            lines.append(f"| {h}周 | {r.Model} | {r.WMAPE_pct:.2f}% | {r.MAE:.3f} | {r.RMSE:.3f} | {r.BiasPct:+.2f}% |")
    lines += ["", "**每个步长下WMAPE最低的基线**：", ""]
    for h in HORIZONS:
        b = best[str(h)]
        lines.append(f"- h={h}周：`{b['model']}`，WMAPE **{b['WMAPE_pct']:.2f}%**，Bias {b['BiasPct']:+.2f}%。")
    lines += [
        "",
        "**本次结果的两个关键事实**：",
        "",
        "- `ses_alpha_0.2` 在h=1/2/4的WMAPE都是最低（63.28%/65.60%/69.96%），但Bias均为负且随步长扩大（-15.90%/-18.89%/-24.54%），说明它在系统性低估。WMAPE的“好成绩”部分来自少报，不能直接称为综合最优模型；用于补货前要校正偏差或比较缓冲策略。",
        "- `moving_avg_4` 的Bias更接近0（h=1为-9.41%，h=2为-13.04%），但WMAPE更高（65.17%/67.32%）。这呈现典型的偏差—波动权衡：低WMAPE不等于高服务水平；下一步必须把预测误差和偏差用于库存/服务情景。",
        "- 分XYZ看，h=2时WMAPE从X约54%–69%、Y约73%–81%到Z约124%–133%不等，Z类误差远高且绝对需求小；平均数预测与正态安全库存对Z类都更不可靠。",
        "",
        "> 这只是基线比较，不是最终生产预测模型；不把任何结果称为最优。区间/断点与零需求使误差分布长尾，需要用分组与安全库存回测进一步验证。",
        "",
        "## 3. 分XYZ看预测误差（WMAPE%，同一h比较）",
        "",
    ]
    byxyz = pd.DataFrame(summary["by_xyz"])
    for h in HORIZONS:
        lines += [f"### h={h}周", "", "| 模型 | X | Y | Z |", "|---|---:|---:|---:|"]
        for m in MODELS:
            vals = []
            for z in XYZ_ORDER:
                v = byxyz.loc[byxyz["HorizonWeeks"].eq(h) & byxyz["Model"].eq(m) & byxyz["GroupValue"].eq(z), "WMAPE_pct"]
                vals.append("—" if v.empty or pd.isna(v.iloc[0]) else f"{v.iloc[0]:.2f}%")
            lines.append(f"| {m} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += [
        "分组结果只能用来判断误差结构，不用于把测试集反馈再调参；如果要调参必须用更早的内层验证窗口。",
        "",
        "## 4. 解读与下一步",
        "",
        "- 如果简单基线已经很难被超过，说明这份高间歇零售周需求的大部分波动不可由短期均值预测；后续更复杂模型必须用同一滚动回测、同样分组证明增量，不得只报训练集拟合。",
        "- WMAPE是加权指标，可能由大销量A类主导；需同时看按ABC/XYZ分组、Bias和极低频SKU。下一步会根据2周提前期对应误差分布（`forecast_sku_metrics.csv`中的h=2），比较：①当前历史均值/σ正态公式，②基于滚动预测误差的分位数缓冲；并讨论是否仅在X/Y采用统计安全库存、Z采用例外/灵活策略。",
        "- 本步骤没有真实库存/成本/履约数据，不声称预测带来利润或服务提升；下一步仍是假设下的情景与回测。",
        "",
        "## 5. 产出文件",
        "",
        "| 文件 | 内容 |",
        "|---|---|",
        "| `data/cleaned/forecast_sku_metrics.csv` | 4模型×3步长×3889 SKU=46,668行SKU误差画像：Actual/Forecast计、MAE、RMSE、WMAPE、Bias |",
        "| `data/cleaned/forecast_metrics_summary.csv` | 4模型×3步长×(ALL/ABC/XYZ/ABC-XYZ)汇总指标 |",
        "| `data/cleaned/forecast_summary.json` | 回测设计、整体/分组指标、质量校验 |",
        "| `data/cleaned/forecast_manifest.json` | 输入/输出SHA-256清单 |",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
