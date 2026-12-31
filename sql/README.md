# SQL 星型仓库

本机没有 MySQL 服务或驱动，因此实际执行的是 Python 内置 **SQLite** 星型模型。约96MB的 `online_retail_dw.sqlite` 数据库文件因体积不直接提交到Git仓库；可按本README末尾命令从上游结果重建，并复核 `warehouse_summary.json` 中的行数、金额与对账。

## 表结构

4个维度：

- `dim_date`：374天，日期键 `YYYYMMDD`，年/季/月/周几。
- `dim_week`：52个完整自然周，周一起始。
- `dim_sku`：3,907个实体SKU，ABC/XYZ、CV、最终策略状态。
- `dim_strategy`：18个误差缓冲策略，标记已确认候选。

6个事实：

| 表 | 粒度 | 行数 |
|---|---|---:|
| `fact_sales_lines` | 取消调整后的销售发票行 | 527,115 |
| `fact_weekly_demand` | SKU×周（缺周补0） | 203,164 |
| `fact_forecast_sku` | 模型×步长×SKU | 46,668 |
| `fact_inventory_policy` | 策略×成熟SKU | 68,562 |
| `fact_policy_benchmark` | 策略×评估分组 | 288 |
| `fact_final_policy` | SKU最终候选策略快照 | 3,907 |

5个分析视图：`vw_abc_xyz_matrix`、`vw_forecast_benchmark`、`vw_forecast_by_segment`、`vw_policy_benchmark_overall`、`vw_final_policy_coverage`。

## 文件

- `01_schema.sqlite.sql`：实际执行的DDL/索引/视图；可重复运行建空库。
- `03_dashboard_queries.sql`：看板9个查询块，以 `-- @name: xxx` 标记。
- `warehouse_summary.json`：表行数、视图、SQL对账（23/23通过）、DB哈希。
- `warehouse_manifest.json`：输入/输出SHA-256。
- `online_retail_dw.sqlite`：已加载的本地数据库（约96MB）；为控制仓库体积未提交，运行下方命令重建。

复现：

```powershell
python ..\13_build_warehouse.py
```

口径：`fact_sales_lines` / `fact_weekly_demand` 均来自取消调整主口径 `within_24h`（`*_adj24`），不是原始毛表。SQLite外键、完整性检查与跨表金额/行数/关键视图对账均通过。

示例：

```sql
-- 查询各策略留出期实际服务水平与缓冲成本
SELECT strategy_id, service_rate_pct, median_ss_weeks_pre, is_selected_candidate
FROM vw_policy_benchmark_overall
ORDER BY service_rate_pct DESC;
```
