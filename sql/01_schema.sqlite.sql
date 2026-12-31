-- Online Retail 供应链分析｜SQLite 星型模型
-- 说明：环境无 MySQL 服务/驱动，本文件是实际创建并执行的 SQLite DDL。
-- 口径：销售/商品/周需求使用取消调整主口径 within_24h（*_adj24）。
PRAGMA foreign_keys = OFF;

DROP VIEW IF EXISTS vw_policy_benchmark_overall;
DROP VIEW IF EXISTS vw_final_policy_coverage;
DROP VIEW IF EXISTS vw_forecast_by_segment;
DROP VIEW IF EXISTS vw_forecast_benchmark;
DROP VIEW IF EXISTS vw_abc_xyz_matrix;

DROP TABLE IF EXISTS fact_final_policy;
DROP TABLE IF EXISTS fact_policy_benchmark;
DROP TABLE IF EXISTS fact_inventory_policy;
DROP TABLE IF EXISTS fact_forecast_sku;
DROP TABLE IF EXISTS fact_weekly_demand;
DROP TABLE IF EXISTS fact_sales_lines;
DROP TABLE IF EXISTS dim_strategy;
DROP TABLE IF EXISTS dim_sku;
DROP TABLE IF EXISTS dim_week;
DROP TABLE IF EXISTS dim_date;

PRAGMA foreign_keys = ON;

-- ========== DIMENSIONS ==========
CREATE TABLE dim_date (
    date_key       INTEGER PRIMARY KEY,      -- YYYYMMDD
    full_date      TEXT    NOT NULL UNIQUE,
    year           INTEGER NOT NULL,
    quarter        INTEGER NOT NULL,
    month          INTEGER NOT NULL,
    month_name     TEXT    NOT NULL,
    day_of_week    INTEGER NOT NULL,          -- Monday=0
    day_name       TEXT    NOT NULL
);

CREATE TABLE dim_week (
    week_key       INTEGER PRIMARY KEY,      -- 1..52, aligned with weekly_demand_panel
    week_start     TEXT    NOT NULL,          -- Monday YYYY-MM-DD
    week_end       TEXT    NOT NULL,          -- Sunday YYYY-MM-DD
    iso_year       INTEGER NOT NULL,
    iso_week       INTEGER NOT NULL,
    month_label    TEXT    NOT NULL
);

CREATE TABLE dim_sku (
    sku_code             TEXT    PRIMARY KEY,
    description          TEXT    NOT NULL,
    abc_class            TEXT    NOT NULL CHECK (abc_class IN ('A','B','C')),
    abc_rank             INTEGER NOT NULL UNIQUE,
    xyz_class            TEXT    NOT NULL CHECK (xyz_class IN ('X','Y','Z','N')),
    cv                   REAL,                -- NULL for N: mean=0, CV undefined
    mean_weekly_demand   REAL    NOT NULL,
    std_weekly_demand    REAL    NOT NULL,
    policy_status        TEXT    NOT NULL,
    policy_name          TEXT    NOT NULL
);

CREATE TABLE dim_strategy (
    strategy_id          TEXT PRIMARY KEY,
    family               TEXT NOT NULL,
    anchor_model         TEXT NOT NULL,
    buffer_scope         TEXT NOT NULL,
    is_selected_candidate INTEGER NOT NULL CHECK (is_selected_candidate IN (0,1))
);

-- ========== FACTS ==========
-- Grain: one adjusted sales invoice line (within_24h main口径).
CREATE TABLE fact_sales_lines (
    sale_line_id          INTEGER PRIMARY KEY, -- original Excel SourceRowID
    invoice_no             TEXT    NOT NULL,
    sku_code               TEXT    NOT NULL REFERENCES dim_sku(sku_code),
    invoice_ts             TEXT    NOT NULL,
    date_key               INTEGER NOT NULL REFERENCES dim_date(date_key),
    quantity              INTEGER NOT NULL CHECK (quantity > 0),
    unit_price             REAL    NOT NULL CHECK (unit_price > 0),
    line_amount            REAL    NOT NULL,
    is_exact_duplicate     INTEGER NOT NULL CHECK (is_exact_duplicate IN (0,1)),
    customer_id            INTEGER,
    country                TEXT
);
CREATE INDEX idx_sales_sku_date ON fact_sales_lines(sku_code, date_key);
CREATE INDEX idx_sales_date ON fact_sales_lines(date_key);
CREATE INDEX idx_sales_invoice ON fact_sales_lines(invoice_no);

-- Grain: SKU × complete natural week; zero-sales weeks materialized as 0.
CREATE TABLE fact_weekly_demand (
    sku_code        TEXT    NOT NULL REFERENCES dim_sku(sku_code),
    week_key        INTEGER NOT NULL REFERENCES dim_week(week_key),
    demand_quantity INTEGER NOT NULL CHECK (demand_quantity >= 0),
    PRIMARY KEY (sku_code, week_key)
);
CREATE INDEX idx_weekly_week ON fact_weekly_demand(week_key);

-- Grain: model × forecast horizon × SKU; one row per SKU/h/model from rolling backtest.
CREATE TABLE fact_forecast_sku (
    model              TEXT    NOT NULL,
    horizon_weeks      INTEGER NOT NULL CHECK (horizon_weeks IN (1,2,4)),
    sku_code           TEXT    NOT NULL REFERENCES dim_sku(sku_code),
    n_forecasts        INTEGER NOT NULL,
    actual_total       INTEGER NOT NULL,
    forecast_total     REAL    NOT NULL,
    forecast_error_sum REAL    NOT NULL,
    abs_error_sum      REAL    NOT NULL,
    squared_error_sum  REAL    NOT NULL,
    mae                REAL    NOT NULL,
    rmse               REAL    NOT NULL,
    wmape_pct          REAL,                  -- NULL if actual_total=0
    bias_pct           REAL,
    PRIMARY KEY (model, horizon_weeks, sku_code)
);
CREATE INDEX idx_forecast_model_h ON fact_forecast_sku(model, horizon_weeks);

-- Grain: buffer strategy × mature SKU (18 × 3,809 = 68,562).
CREATE TABLE fact_inventory_policy (
    strategy_id              TEXT    NOT NULL REFERENCES dim_strategy(strategy_id),
    sku_code                 TEXT    NOT NULL REFERENCES dim_sku(sku_code),
    target_csl               REAL    NOT NULL,
    safety_stock_raw         REAL    NOT NULL,
    safety_stock_units       INTEGER NOT NULL,
    ss_weeks_pre_mean        REAL    NOT NULL,
    median_holdout_rop_units INTEGER NOT NULL,
    holdout_observations     INTEGER NOT NULL,
    holdout_hits             INTEGER NOT NULL,
    sku_service_rate_pct     REAL    NOT NULL,
    PRIMARY KEY (strategy_id, sku_code)
);
CREATE INDEX idx_policy_sku ON fact_inventory_policy(sku_code);

-- Grain: strategy × evaluation group (ALL / ABC / XYZ / ABC-XYZ); rolled-up backtest evidence.
CREATE TABLE fact_policy_benchmark (
    strategy_id              TEXT    NOT NULL REFERENCES dim_strategy(strategy_id),
    group_type               TEXT    NOT NULL,
    group_value              TEXT    NOT NULL,
    skus                     INTEGER NOT NULL,
    holdout_observations     INTEGER NOT NULL,
    hits                     INTEGER NOT NULL,
    service_rate_pct         REAL    NOT NULL,
    stockout_rate_pct        REAL    NOT NULL,
    target_csl               REAL    NOT NULL,
    service_gap_pct          REAL    NOT NULL,
    median_safety_stock_raw  REAL    NOT NULL,
    median_safety_stock_units REAL   NOT NULL,
    median_ss_weeks_pre      REAL    NOT NULL,
    p90_ss_weeks_pre         REAL    NOT NULL,
    mean_ss_weeks_pre        REAL    NOT NULL,
    median_holdout_rop_units REAL    NOT NULL,
    max_holdout_rop_units    INTEGER NOT NULL,
    PRIMARY KEY (strategy_id, group_type, group_value)
);

-- Grain: final candidate policy snapshot × SKU (3,907 = 3,809 calibrated + 80 cold start + 18 N).
CREATE TABLE fact_final_policy (
    sku_code                  TEXT    PRIMARY KEY REFERENCES dim_sku(sku_code),
    policy_status             TEXT    NOT NULL,
    policy_name               TEXT    NOT NULL,
    forecast_method           TEXT    NOT NULL,
    lead_time_weeks           INTEGER NOT NULL,
    target_csl                REAL    NOT NULL,
    safety_stock_raw          REAL,              -- NULL for cold-start / N: not applicable
    safety_stock_units        INTEGER,
    next_lead_time_forecast_raw REAL,
    next_reorder_point_raw    REAL,
    next_reorder_point_units  INTEGER,
    holdout_hits              INTEGER,
    holdout_obs               INTEGER,
    holdout_service_pct       REAL
);

-- ========== ANALYTIC VIEWS ==========
CREATE VIEW vw_abc_xyz_matrix AS
WITH sales AS (
    SELECT sku_code, SUM(line_amount) AS sales_amount
    FROM fact_sales_lines
    GROUP BY sku_code
),
demand AS (
    SELECT sku_code, SUM(demand_quantity) AS demand_units
    FROM fact_weekly_demand
    GROUP BY sku_code
)
SELECT s.abc_class,
       s.xyz_class,
       COUNT(*) AS sku_count,
       ROUND(COALESCE(SUM(x.sales_amount), 0), 2) AS sales_amount,
       COALESCE(SUM(d.demand_units), 0) AS demand_units,
       ROUND(AVG(s.cv), 6) AS avg_cv
FROM dim_sku s
LEFT JOIN sales x ON x.sku_code = s.sku_code
LEFT JOIN demand d ON d.sku_code = s.sku_code
GROUP BY s.abc_class, s.xyz_class;

CREATE VIEW vw_forecast_benchmark AS
SELECT model,
       horizon_weeks,
       COUNT(*) AS skus,
       SUM(n_forecasts) AS forecasts,
       SUM(actual_total) AS actual_total,
       ROUND(SUM(forecast_total), 4) AS forecast_total,
       ROUND(SUM(abs_error_sum) * 100.0 / SUM(actual_total), 4) AS wmape_pct,
       ROUND(SUM(abs_error_sum) * 1.0 / SUM(n_forecasts), 4) AS mae,
       ROUND(SQRT(SUM(squared_error_sum) * 1.0 / SUM(n_forecasts)), 4) AS rmse,
       ROUND((SUM(forecast_total) - SUM(actual_total)) * 100.0 / SUM(actual_total), 4) AS bias_pct
FROM fact_forecast_sku
GROUP BY model, horizon_weeks;

CREATE VIEW vw_forecast_by_segment AS
SELECT f.model,
       f.horizon_weeks,
       s.abc_class,
       s.xyz_class,
       COUNT(*) AS skus,
       SUM(f.actual_total) AS actual_total,
       ROUND(SUM(f.abs_error_sum) * 100.0 / SUM(f.actual_total), 4) AS wmape_pct,
       ROUND((SUM(f.forecast_total) - SUM(f.actual_total)) * 100.0 / SUM(f.actual_total), 4) AS bias_pct
FROM fact_forecast_sku f
JOIN dim_sku s ON s.sku_code = f.sku_code
GROUP BY f.model, f.horizon_weeks, s.abc_class, s.xyz_class;

CREATE VIEW vw_policy_benchmark_overall AS
SELECT b.strategy_id,
       d.family,
       d.anchor_model,
       d.buffer_scope,
       d.is_selected_candidate,
       b.skus,
       b.holdout_observations,
       b.hits,
       b.service_rate_pct,
       b.service_gap_pct,
       b.target_csl,
       b.median_safety_stock_raw,
       b.median_safety_stock_units,
       b.median_ss_weeks_pre,
       b.p90_ss_weeks_pre,
       b.median_holdout_rop_units
FROM fact_policy_benchmark b
JOIN dim_strategy d ON d.strategy_id = b.strategy_id
WHERE b.group_type = 'ALL' AND b.group_value = 'ALL';

CREATE VIEW vw_final_policy_coverage AS
SELECT policy_status, policy_name, COUNT(*) AS skus
FROM fact_final_policy
GROUP BY policy_status, policy_name;
