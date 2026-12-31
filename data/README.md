# 数据说明

## 原始数据

- 文件：`Online Retail.xlsx`
- 行×列：541,909 × 8
- SHA-256：`43465A06F2CCF7C8B5BD2892BC7DEFB52F97487934FE93B16AE4C3936424676D`
- 时间范围：2010-12-01至2011-12-09
- 来源：UCI Machine Learning Repository — Online Retail  
  <https://archive.ics.uci.edu/dataset/352/online+retail>

原始工作簿因体积/再分发考虑不提交；请从原始发布方下载并放到 `data/Online Retail.xlsx`。脚本只读取，不改原件。使用或再分发请遵循发布方的引用/许可要求。

## 本仓库提交的结果表（`data/cleaned/`）

| 文件 | 说明 |
|---|---|
| `final_sku_policy.csv` | 全3,907 SKU最终策略表：3,809公式候选+80冷启动人工+18 N审查；含候选SS、下一周期预测/ROP与留出命中 |
| `final_strategy_parameters.csv` | X/Y/Z误差缓冲乘数、回看窗口、提前期、留出实际CSL |
| `final_strategy_summary.json` | 候选策略、范围、留出结果、成本代价与限制 |
| `error_buffer_policy_summary.csv` | 18策略×16评估分组（ALL/ABC/XYZ/ABC-XYZ）的实际CSL、中位SS等 |
| `error_buffer_cold_start_skus.csv` | 前46周零需求、最后6周才出现的80个SKU |
| `forecast_metrics_summary.csv` | 4模型×3步长×分组的回测指标汇总 |

## 未提交的大文件

清洗后的约258MB中间CSV、原始XLSX、约96MB的SQLite数据库没有直接放入Git仓库，避免公开作品仓库过大。

重建方式：将原始文件放到 `data/Online Retail.xlsx` 后，在项目根目录按编号运行 `01_profile.py` 到 `15_render_dashboard.py`。所有脚本的输入/输出、哈希与校验细节在各 `report/` 与 `sql/warehouse_summary.json` 中。

核心口径：销售/需求/ABC-XYZ/库存策略均使用取消调整主口径 `within_24h`（`*_adj24`）；毛口径保留用于敏感性对照，不覆盖。
