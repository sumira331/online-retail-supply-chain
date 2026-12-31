# 看板

`index.html` 是零依赖、自包含的 HTML/SVG 看板：不加载CDN、不需要联网、不是截图假页面。指标全部由 `sql/03_dashboard_queries.sql` 查询 SQLite 仓库后生成。

## 看板内容

1. 4个KPI：实体SKU、调整后销售/需求、候选策略留出期CSL、中位安全库存与代价。
2. ABC×XYZ 热力矩阵（SKU数与销售贡献）。
3. 实际CSL × 缓冲成本散点：正态基准、按SKU误差分位、池化误差分位；候选策略高亮。
4. 预测滚动回测折线：4模型×1/2/4周 WMAPE，并醒目标注SES低WMAPE伴随低估偏差。
5. 最终策略覆盖：3,809套用候选公式、80冷启动人工、18 N类审查；X/Y/Z留出CSL。
6. 排名前10成熟SKU的候选安全库存与下一周期预测/ROP。

## 复现

```powershell
python ..\14_build_dashboard.py
python ..\15_render_dashboard.py
```

输出：

- `dashboard/index.html`
- `dashboard/dashboard_data.json`：查询文本与数据库查询结果
- `dashboard/dashboard_manifest.json`：输入/输出哈希、查询SQL哈希、截图元数据
- `screenshots/dashboard.png`：本机Chrome无头渲染的1560×2100截图（可由上面命令重渲染）

依赖：Python标准库（sqlite3/json/html）+ 本机Chrome/Edge。未使用matplotlib/seaborn/仪表板SaaS。

边界：这是公开数据集上的候选策略分析看板，不是生产BI、不是实际订单、不宣称实际企业降本。阈值、提前期、服务水平均为分析假设。
