# 港股通全年四季（331 / 630 / 930 / 1231）量化预测模型

基于**免费公开数据源**（港交所、深交所、SFC、新浪日线、腾讯 A+H、东方财富 F10 数据中心）构建的港股通定期调整与季度快速纳入全自动预测体系，支持一键滚动更新、历史回测与汇报级 PDF 生成，并内置 `AGENT_INSTRUCTIONS.md` 可直接喂给任意 AI Harness 自动运行。

---

## 核心战绩（已全量回测验证）

| 引擎 | 适用窗口 | 考核对象 | 当前动态门槛 | 固化最优判定线 | 实战回测准确度 |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **半年大考引擎** (`run_pipeline.py`) | **630 / 1231**（9 月 / 3 月生效） | 全市场主板老股 + 新股（大进大出） | 小型股 94% 线约 **97 亿港元** | 纳入 **≥ 45%** · 调出 **≥ 50%** | 近两年 4 期纳入准确率 **97.56%**（合并 **97.03%**） |
| **季度快通引擎** (`predict_quarterly_fast_entry.py`) | **331 / 930**（6 月 / 12 月生效） | 仅 Q1 / Q3 上市主板新股（只进不出） | 大中型股线约 **190 亿港元** | 快速纳入 **≥ 55%** | 近 5 年 10 期准确率 **96.12%**（**近 5 期 100% 全中**） |

### 核心机制亮点
- **真实流通比例（FAF）**：接入东方财富 F10 真实主要股东明细并做母子公司去重，按 `FAF >= 25%` 下限保护测算流通换手率。
- **全套 2026 合规排雷**：自动识别并拦截隐性停牌（连续 ≥10 日无成交）、`-PF` 公众持股不足、A+H 对应 A 股 `ST/*ST`、SFC 股权高度集中三档时效、WVR 同股不同权未满 6 个月+20 交易日，以及首日 ≥2,000 亿港元的“10 日特快入通”分流。

---

## 仓库目录结构

```text
hk-connect-predictor/
├── AGENT_INSTRUCTIONS.md              # AI Harness 自动执行指引
├── README.md                          # 项目总览
├── requirements.txt                   # Python 依赖
├── config.py                          # 核心参数与固化阈值（MODEL_CONFIG & QUARTERLY_FAST_ENTRY_CONFIG）
├── run_pipeline.py                    # 630/1231 一键全流程入口
├── fetch_universe.py                  # 主板证券池 / 现行港股通 / SFC / A+H ST / -PF 抓取
├── fetch_market_and_fin.py            # 港股市值 / 真实 F10 FAF / 日线行情 / 财报抓取
├── predict_connect.py                 # 630/1231 双层打分与 Excel 导出
├── predict_quarterly_fast_entry.py    # 331/930 季度快速纳入建模、10 期回测与阈值寻优
├── backtest_2y_real_faf.py            # 近两年真实 FAF 与防停牌回测诊断
├── backtest_5y.py                     # 近五年 10 期长周期回测
├── generate_simple_pdf.py             # 5 页 630/1231 简明图解 PDF 生成器
├── generate_inclusion_detail_pdf.py   # 14 页 >45% 标的逐只五维详析 PDF 生成器
├── generate_quarterly_brief_pdf.py    # 4 页 331/930 季度快通汇报 PDF 生成器
├── docs/                              # 门槛研究、数据清洗排雷记录与 AI Harness 操作说明
├── reports/                           # 已生成的 3 份汇报版 PDF 成品
└── data/
    ├── raw/                           # 全市场最新基础池与核心指标快照
    ├── backtest/                      # 5 年历史真值、门槛与 331/930 季度真值池
    └── output/                        # 5 份最新预测与回测诊断 Excel
```

---

## 快速开始

```bash
# 1. 安装依赖（Python 3.10+）
pip install -r requirements.txt

# 2. 询问个股实时入通概率（默认自动抓取今日最新行情、真实FAF与合规名单，秒级出结果）
python query_latest.py --review 2026_1231 --symbols 03752 01913 06810

# 3. 全市场自动抓取最新数据并刷新 630/1231 预测（非今日缓存自动重抓）
python query_latest.py --review 2026_1231

# 4. 仅改 config.py 参数后快速离线重算（2–3 秒）
python predict_connect.py --review 2026_1231

# 5. 运行 331/930 季度快速纳入模型与 10 期回测
python query_latest.py --mode quarterly

# 6. 重新生成三份汇报版 PDF
python generate_simple_pdf.py
python generate_inclusion_detail_pdf.py
python generate_quarterly_brief_pdf.py
```

详细 AI Harness 零代码用法见 [docs/港股通全年四季模型_AI_Harness操作说明.md](docs/港股通全年四季模型_AI_Harness操作说明.md) 与 [AGENT_INSTRUCTIONS.md](AGENT_INSTRUCTIONS.md)。

> **免责声明**：本仓库所有输出均为基于公开数据的量化研究参考，不构成任何投资建议；最终调整名单以恒生指数公司及沪深港交易所官方公告为准。
