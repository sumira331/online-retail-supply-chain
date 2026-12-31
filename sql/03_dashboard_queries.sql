-- Online Retail 供应链看板｜所有数字均从 SQLite 星型仓库查询，不在看板脚本硬编码指标。
-- 查询块以 "-- @name: 名称" 分隔；每块一条 SELECT，以分号结束。

-- @name: kpi_overview
SELECT
    (SELECT COUNT(*) FROM dim_sku) AS entity_skus,
    (SELECT COUNT(*) FROM fact_final_policy WHERE policy_status='calibrated_candidate') AS calibrated_skus,
    (SELECT COUNT(*) FROM fact_final_policy WHERE policy_status='cold_start_insufficient_history') AS cold_start_skus,
    (SELECT COUNT(*) FROM fact_final_policy WHERE policy_status='no_window_demand_review') AS no_window_demand_skus,
    (SELECT ROUND(SUM(line_amount), 2) FROM fact_sales_lines) AS adjusted_sales_amount,
    (SELECT SUM(demand_quantity) FROM fact_weekly_demand) AS demand_units,
    (SELECT ROUND(SUM(hits) * 100.0 / SUM(holdout_observations), 4)
       FROM fact_policy_benchmark
      WHERE group_type='ALL' AND group_value='ALL'
        AND strategy_id='moving_avg_4__empirical_pooled_xyz') AS holdout_csl_pct,
    (SELECT ROUND(service_rate_pct, 4) FROM vw_policy_benchmark_overall
      WHERE strategy_id='normal_preholdout') AS normal_preholdout_csl_pct;

-- @name: abc_xyz_matrix
SELECT abc_class, xyz_class, sku_count, sales_amount, demand_units, avg_cv
FROM vw_abc_xyz_matrix
ORDER BY CASE abc_class WHEN 'A' THEN 1 WHEN 'B' THEN 2 ELSE 3 END,
         CASE xyz_class WHEN 'X' THEN 1 WHEN 'Y' THEN 2 WHEN 'Z' THEN 3 ELSE 4 END;

-- @name: forecast_benchmark_all
SELECT model, horizon_weeks, skus, forecasts, actual_total, wmape_pct, mae, rmse, bias_pct
FROM vw_forecast_benchmark
ORDER BY horizon_weeks,
         CASE model WHEN 'moving_avg_4' THEN 1 WHEN 'ses_alpha_0.2' THEN 2
                    WHEN 'moving_avg_8' THEN 3 ELSE 4 END;

-- @name: policy_benchmark_overall
SELECT strategy_id, family, anchor_model, buffer_scope, is_selected_candidate,
       skus, holdout_observations, hits, service_rate_pct, service_gap_pct, target_csl,
       median_safety_stock_raw, median_safety_stock_units, median_ss_weeks_pre,
       p90_ss_weeks_pre, median_holdout_rop_units
FROM vw_policy_benchmark_overall
ORDER BY service_rate_pct DESC, strategy_id;

-- @name: policy_selected_xyz
SELECT b.group_value AS xyz_class, b.skus, b.hits, b.holdout_observations,
       b.service_rate_pct, b.median_ss_weeks_pre
FROM fact_policy_benchmark b
WHERE b.strategy_id='moving_avg_4__empirical_pooled_xyz'
  AND b.group_type='XYZ'
ORDER BY b.group_value;

-- @name: final_policy_coverage
SELECT policy_status, policy_name, SUM(skus) AS skus
FROM vw_final_policy_coverage
GROUP BY policy_status, policy_name
ORDER BY CASE policy_status
           WHEN 'calibrated_candidate' THEN 1
           WHEN 'cold_start_insufficient_history' THEN 2 ELSE 3 END;

-- @name: top_priority_skus
SELECT s.sku_code, s.description, s.abc_class, s.xyz_class, s.cv,
       f.safety_stock_raw, f.safety_stock_units, f.next_lead_time_forecast_raw,
       f.next_reorder_point_units, f.holdout_service_pct
FROM dim_sku s
JOIN fact_final_policy f ON f.sku_code = s.sku_code
WHERE f.policy_status = 'calibrated_candidate'
ORDER BY s.abc_rank
LIMIT 10;

-- @name: forecast_h2_by_xyz
SELECT f.model, s.xyz_class, COUNT(*) AS skus,
       ROUND(SUM(f.abs_error_sum) * 100.0 / SUM(f.actual_total), 4) AS wmape_pct,
       ROUND((SUM(f.forecast_total) - SUM(f.actual_total)) * 100.0 / SUM(f.actual_total), 4) AS weighted_bias_pct
FROM fact_forecast_sku f
JOIN dim_sku s ON s.sku_code = f.sku_code
WHERE f.horizon_weeks = 2
GROUP BY f.model, s.xyz_class
ORDER BY f.model, s.xyz_class;

-- @name: top_az_exceptions
SELECT s.sku_code, s.description, s.cv, s.abc_rank,
       f.safety_stock_units, f.next_reorder_point_units, f.holdout_service_pct
FROM dim_sku s
JOIN fact_final_policy f ON f.sku_code = s.sku_code
WHERE s.abc_class='A' AND s.xyz_class='Z' AND f.policy_status='calibrated_candidate'
ORDER BY COALESCE(f.safety_stock_units, 0) DESC, s.sku_code
LIMIT 6;
