"""
港股通定期调整（630 / 1231）预测模型配置文件
默认考察期：2026-12-31（1231），可一键切换至 2027-06-30（630）或任意历史期。

模型采用两层架构：
- Layer 1：硬规则闸门（A+H 豁免、合规排雷一票否决、WVR 上市时长与大中型股校验、长期停牌熔断）
- Layer 2：连续概率校准层（动态市值偏离度 + 流动性换手率/补充测试 + 停牌风险 + 边缘基本面微调）
"""

from datetime import date
from pathlib import Path

# ==================== 路径配置 ====================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
HIST_DIR = RAW_DIR / "hist"
OUTPUT_DIR = DATA_DIR / "output"

for _d in (DATA_DIR, RAW_DIR, HIST_DIR, OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ==================== 考察期配置（自动滚动支持 2025-2032 全年四季） ====================
def _build_semi_preset(year: int, mmdd: str) -> dict:
    if mmdd == "1231":
        return {
            "label": f"{year}_1231",
            "start_date": f"{year}0101",
            "end_date": f"{year}1231",
            "cutoff_date": f"{year}-12-31",
            "expected_announce": f"{year + 1}年2月中下旬",
            "expected_effective": f"{year + 1}年3月上旬",
        }
    return {
        "label": f"{year}_0630",
        "start_date": f"{year - 1}0701",
        "end_date": f"{year}0630",
        "cutoff_date": f"{year}-06-30",
        "expected_announce": f"{year}年8月中下旬",
        "expected_effective": f"{year}年9月上旬",
    }


REVIEW_PRESETS = {}
for _y in range(2025, 2033):
    REVIEW_PRESETS[f"{_y}_0630"] = _build_semi_preset(_y, "0630")
    REVIEW_PRESETS[f"{_y}_1231"] = _build_semi_preset(_y, "1231")


def get_upcoming_reviews(today: date | None = None, count: int = 4) -> list[dict]:
    """根据当前日期自动滚动返回未来 count 个港股通入通截算日（331 / 630 / 930 / 1231 按时间升序）。"""
    d = today or date.today()
    slots = [
        ("0331", 3, 31, "quarterly_live", 1, 1, 6, "Q1 季度快通"),
        ("0630", 6, 30, "semi", None, None, 9, "半年大考"),
        ("0930", 9, 30, "quarterly_live", 7, 1, 12, "Q3 季度快通"),
        ("1231", 12, 31, "semi", None, None, 3, "半年大考"),
    ]
    out = []
    for y in range(d.year, d.year + 3):
        for mmdd, m, day, engine, qm, qd, eff_m, kind_cn in slots:
            cut = date(y, m, day)
            if cut < d:
                continue
            rid = f"{y}_{mmdd}"
            eff_y = y + 1 if mmdd == "1231" else y
            eff_short = f"{eff_y}.{eff_m:02d} 生效"
            if engine == "semi":
                preset = _build_semi_preset(y, mmdd)
                start_dt = date(int(preset["start_date"][:4]), int(preset["start_date"][4:6]), int(preset["start_date"][6:8]))
                fname = f"semi_{rid}.json"
                expected_eff = preset["expected_effective"]
            else:
                start_dt = date(y, qm, qd)
                fname = f"qtr_{rid}.json"
                expected_eff = f"{eff_y}年{eff_m}月上旬"
            window_open = d >= start_dt
            days_left = (cut - d).days
            days_to_open = max(0, (start_dt - d).days)
            if not window_open:
                status = "upcoming"
                status_cn = f"未开窗（{start_dt.isoformat()} 开启）"
            elif days_left <= 30:
                status = "sprint"
                status_cn = f"冲刺中（距截算 {days_left} 天）"
            else:
                status = "active"
                status_cn = "实时追踪" if engine == "quarterly_live" else "提前布局"
            out.append(
                {
                    "id": rid,
                    "file": fname,
                    "engine": engine,
                    "kind": kind_cn,
                    "label": f"{rid} {kind_cn}（{eff_short}）",
                    "start_date": start_dt.strftime("%Y%m%d"),
                    "start_iso": start_dt.isoformat(),
                    "end_date": cut.strftime("%Y%m%d"),
                    "cutoff_date": cut.isoformat(),
                    "expected_effective": expected_eff,
                    "eff_short": eff_short,
                    "window_open": window_open,
                    "status": status,
                    "status_cn": status_cn,
                    "days_left": days_left,
                    "days_to_open": days_to_open,
                }
            )
            if len(out) >= count:
                return out
    return out


DEFAULT_REVIEW = next(
    (r["id"] for r in get_upcoming_reviews() if r["engine"] == "semi"),
    "2026_1231",
)

# ==================== 规则阈值参数（实证研究校准） ====================
# 恒生综合指数累计市值覆盖率缓冲带
HSCI_IN_COVERAGE = 0.94         # 非现有成份股需进入累计市值前 94%
HSCI_LARGE_MID_COVERAGE = 0.95  # 恒生综合大/中型股边界（WVR 纳入前提）
HSCI_OUT_COVERAGE = 0.96        # 现有成份股跌出累计市值前 96% 触发剔除

# 全市场动态测算最小样本量与抽样试跑兜底参考门槛（港元）
# 依据 2023-2026 历次检讨实证：2026_1231 动态锚定 94% 线 90-95 亿、96% 线 57-62 亿
FULL_MARKET_MIN_SAMPLES = 500
FALLBACK_HSCI_IN_MKTCAP_HKD = 9_200_000_000.0   # 92 亿港元
FALLBACK_HSCI_LM_MKTCAP_HKD = 7_500_000_000.0   # 75 亿港元（95% 大中型股参考）
FALLBACK_HSCI_OUT_MKTCAP_HKD = 5_900_000_000.0  # 59 亿港元

HISTORICAL_THRESHOLD_BANDS = {
    "2023_2026_in_yi": "57.6 ~ 102.7",
    "2023_2026_out_yi": "40.0 ~ 66.9",
    "2026_1231_anchor_in_yi": "90.0 ~ 95.0",
    "2026_1231_anchor_out_yi": "57.0 ~ 62.0",
}

# 流动性（月换手率）门槛（单位：%）
VELOCITY_THRESHOLD_PCT = 0.05   # 单月日成交量中位数 / 自由流通股本 >= 0.05%
VELOCITY_PASS_12M = 10          # 满 12 个月：过去 12 个月至少 10 个月达标
VELOCITY_PASS_6M = 5            # 且最近 6 个月至少 5 个月达标
# 公开行情源无官方自由流通系数(FAF)时，总港股股本口径会系统性低估换手率：
# 0.02% ~ 0.05% 视为 FAF 口径缓冲过渡带，并结合日均成交额交叉区分真实活跃度
VELOCITY_FAF_SOFT_LOW_PCT = 0.02
FAF_SOFT_MIN_DAILY_TURNOVER_HKD = 5_000_000.0   # FAF 缓冲带内日均成交额 >= 500 万港元视为潜在活跃

# SFC 股权高度集中公告三档时效窗口（月）：
# - 近 12 个月内新公告：Layer 1 硬排雷一票否决（hard）
# - 12 ~ 24 个月公告：降级为重度软惩罚（mid），不再一刀切 2%（减少澄清后入选漏报）
# - 超过 24 个月历史旧公告：轻度软风险提示（legacy）
SFC_HARD_BLOCK_MONTHS = 12
SFC_MID_WARN_MONTHS = 24

# 恒指流动性补充测试：单月/考察期总成交额排全市场累计成交额前 90% 视同达标
SUPP_TURNOVER_CUM_PCT = 0.90
# 抽样试跑模式下无法计算全市场累计成交额，使用日均成交额 >= 1000 万港元作为补充测试近似参考
FALLBACK_SUPP_DAILY_TURNOVER_HKD = 10_000_000.0
# 非现有成份股触发补充测试时，仍要求原始换手率达标月数比例 >= 50%；否则仅作弱参考并限幅
SUPP_TURNOVER_NON_CONST_MIN_PASS_RATIO = 0.50

# 沪深交易所港股通小型股市值硬门槛（港元，交易所条款仍按 12 个月月末平均市值核验）
GGT_SMALL_IN_MKTCAP_HKD = 5_000_000_000     # 纳入 >= 50 亿港元
GGT_SMALL_OUT_MKTCAP_HKD = 4_000_000_000    # 调出 < 40 亿港元

# 同股不同权（-W）附加门槛（港元与上市时长）
WVR_MIN_MKTCAP_HKD = 20_000_000_000         # 考察期日均市值 >= 200 亿港元
WVR_MIN_TURNOVER_HKD = 6_000_000_000        # 考察期总成交额 >= 60 亿港元
WVR_MIN_LISTING_MONTHS = 6                  # 须在港上市满 6 个月
WVR_MIN_EXTRA_CALENDAR_DAYS = 28            # 及其后 20 个港股交易日（约 28 个自然日）

# 停牌/零成交风险与年度交易日估算
SUSPENSION_WARN_RATIO = 0.10                # 零成交天数占比 >= 10% 开始扣分
SUSPENSION_RISK_RATIO = 0.30                # 零成交天数占比 >= 30% 标记停牌风险
SUSPENSION_HARD_RATIO = 0.50                # 零成交天数占比 >= 50% 触发严重停牌熔断
ANNUAL_TRADING_DAYS_EST = 245               # 港股全年约 245 个交易日（用于剩余交易日测算）

# 可选：手动指定的 A+H 股代码集合（若输入 CSV 未含 is_ah 列时用于显式豁免调出）
AH_OVERRIDE_SYMBOLS: set[str] = set()

# ==================== 模型因子权重与概率校准配置 ====================
# 恒生综指 12 个月平均市值主口径（2024_1231 检讨起官方新规）：
#   "daily_ex_suspension" = 非停牌交易日日均市值（默认，官方口径）
#   "month_end_avg"       = 12 个月月末平均市值（仅作旧规对照 / 敏感性测试）
# 注：交易所小型股 50 亿纳入 / 40 亿调出硬门槛始终按 12 个月月末平均市值核验。
HSCI_MKTCAP_BASIS = "daily_ex_suspension"

# Layer 2 归一化因子权重（权重之和 = 1.0，遵循：定量硬规则主导，基本面仅作边缘微调）
# 参考 docs/threshold_research.md 第五章推荐区间：
# - 纳入：动态市值 55-60%，流动性 25-30%，停牌风险 8-10%，基本面 <= 5-7%
# - 调出：动态市值 55-60%，流动性 20-25%，停牌风险 12-15%，基本面 <= 5%
MODEL_CONFIG = {
    "in_weights": {
        "mktcap": 0.58,
        "velocity": 0.27,
        "suspension": 0.09,
        "fundamental": 0.06,
    },
    "out_weights": {
        "mktcap": 0.58,
        "velocity": 0.23,
        "suspension": 0.14,
        "fundamental": 0.05,
    },
    # Logit 校准标度、截距与平滑饱和尺度（适配真实 FAF 换手率体系，消除高分段过度自信）
    "in_logit_scale": 4.2,
    "out_logit_scale": 5.0,
    "logit_scale": 5.0,                 # 向后兼容保留字段
    "in_logit_intercept": -0.35,        # 纳入侧门槛摩擦截距（反映审核/FAF/排序边界实际阻力）
    "out_borderline_bias": 0.15,        # 调出侧边缘带温和偏置（按高斯衰减，不影响安全蓝筹低概率）
    "out_borderline_sigma": 0.35,       # 调出侧边缘偏置的高斯衰减带宽
    "mkt_margin_tanh_scale": 0.30,      # 市值偏离 ±30% 时 tanh ≈ ±0.76，避免极端大市值掩盖流动性硬伤
    "fund_borderline_sigma": 0.20,      # 基本面高斯衰减带宽：远离门槛 ±20% 外权重快速衰减至接近 0
    "spot_momentum_weight": 0.30,       # 距离截算日尚有剩余交易日时，现价相对均价动量的修正系数
    # SFC 股权高度集中软风险调整（12-24个月重度软惩罚 / >24个月轻度软提示）
    "sfc_mid_in_penalty": -1.20,
    "sfc_mid_out_boost": 0.80,
    "sfc_legacy_in_penalty": -0.60,
    "sfc_legacy_out_boost": 0.20,
    # 距离截算日进度对不确定性的动态收敛系数：进度 0% -> 0.80x，进度 100% -> 1.20x
    "time_lock_min_scale": 0.80,
    "time_lock_max_scale": 1.20,
    # 分类概率阈值（0~1）
    "decision_in_prob": 0.45,     # 纳入二分类判定阈值（非对称最优：提升超大盘补充测试新贵召回率）
    "decision_out_prob": 0.50,    # 调出二分类判定阈值（守住 50% 防止误伤保级股）
    "high_in_prob": 0.75,
    "high_in_prob_wvr": 0.70,
    "borderline_in_prob": 0.45,
    "high_out_prob": 0.70,
    "borderline_out_prob": 0.35,
    # 硬规则概率上限/下限约束（防止线性打分越权）
    "cap_in_prob_illiquid": 0.25,       # 明确不满足换手率且未通过补充测试的新纳入上限
    "cap_in_prob_supp_weak": 0.45,      # 非现有成份股通过成交额补充测试但达标月数<50%的上限
    "cap_in_prob_wvr_weak_met": 0.50,   # WVR 五项硬条件全满足时，弱参考上限可放到 0.50
    "cap_in_prob_faf_soft_hi": 0.50,    # FAF 缓冲带(成交活跃)允许进入边缘博弈带（实证实际入通率约 45%）
    "cap_in_prob_faf_soft_lo": 0.30,    # FAF 缓冲带且成交偏低(<500万/日)的新纳入上限
    "cap_in_prob_faf_soft": 0.35,       # 向后兼容保留字段
    "cap_in_prob_wvr_low_to": 0.30,     # WVR 成交额不足 60 亿港元的新纳入上限
    "cap_in_prob_severe_susp": 0.10,    # 严重停牌的新纳入上限
    "floor_out_prob_illiquid": 0.45,    # 现行标的明确流动性不达标时的最低调出预警概率
    "floor_out_prob_severe_susp": 0.85, # 现行标的严重停牌时的最低调出概率
    # 5A 高概率档单调上限校准（只校准展示概率，不改变 0.5 命中判定）
    # 训练期 IS6（2021_1231–2024_0630，资格闸门后）在保留 ≥0.90 档的约束下选定 cap=0.90；
    # 映射 q=min(p, cap)：单调不减，且 q(p)>=0.5 当且仅当 p>=0.5。
    "in_prob_cap": 0.90,
    "out_prob_cap": 0.90,
}

# ==================== 抓取性能与防限流配置 ====================
# 为大幅提速，对于“非现行港股通”且“当前港股市值低于该阈值”的微盘股，
# 默认跳过 12 个月日线与多期财报抓取（仍保留其当前市值参与全市场分母计算）。
# 传入 --full-hist 可关闭此加速，对全部主板股拉取完整日线。
MICRO_CAP_SKIP_HKD = 2_000_000_000          # 20 亿港元以下非港股通股默认跳过日线

MAX_WORKERS = 4
REQUEST_SLEEP_RANGE = (0.15, 0.45)
MAX_RETRIES = 3

# ==================== 公开数据源 URL ====================
HKEX_SECURITIES_XLSX_URL = (
    "https://www.hkex.com.hk/eng/services/trading/securities/"
    "securitieslists/ListOfSecurities.xlsx"
)
SZSE_GGT_XLSX_URL = (
    "https://www.szse.cn/api/report/ShowReport?"
    "SHOWTYPE=xlsx&CATALOGID=SGT_GGTBDQD&TABKEY=tab1"
)
SFC_HIGH_CONC_URL = (
    "https://www.sfc.hk/en/News-and-announcements/"
    "High-shareholding-concentration-announcements"
)

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ==================== 历史回测时点规则与防错配置（2026-12-18 沉淀） ====================
# 1. 外国公司正式纳入港股通生效日（此前外国公司不可纳入）
FOREIGN_CONNECT_EFFECTIVE_DATE = "2023-03-13"
KNOWN_FOREIGN_MAIN_LISTED = {"01910", "01913", "02378", "02888", "03918", "00486", "00973", "03668"}
FOREIGN_GGT_EXCLUDED = {"01913", "00486"}  # 外国公司中因税务/监管未获纳入港股通（普拉达、俄铝）

# 2. 历史二次上市（-S / -SW）转双重主要上市的生效截止日（在此之前不可纳入港股通）
HISTORICAL_SECONDARY_UNTIL = {
    "09888": "2026-09-01",  # 百度集团历史为二次上市(-SW)，2026-09-01 正式转主要上市（2026-08-26 公告；2026_0630 审查生效日 2026-09-07 放行）
    "09988": "2024-08-28",  # 阿里巴巴 2024-08-28 正式转双重主要上市
    "02057": "2023-05-01",  # 中通快递-W 2023-05-01 正式转双重主要上市
    "09999": "2026-06-30",  # 网易历史为二次上市(-S)，2026-06-30 起转双重主要上市（6-K/HKEX 公告，同日深交所纳入港股通）
    "09626": "2022-10-03",  # 哔哩哔哩-W 历史为二次上市(-SW)，2022-10-03 起转双重主要上市（HKEX 公告 2022-09-29）
}

# F10 估算 FAF 下限保护（对应港交所主板 25% 公众持股常规底线，防一致行动人重复扣减）
FAF_MIN_FLOOR = 0.25

# ==================== 331 / 930 季度快速纳入模型配置（独立于 630/1231 MODEL_CONFIG） ====================
# 适用对象：Q1(1-3月，对应331/6月生效) 与 Q3(7-9月，对应930/12月生效) 港股主板新上市非A+H非WVR股票
# 门槛口径：恒生综合指数大中型股（Large+MidCap，累计市值前 95%）动态市值线 + 上市后全部观测月份 100% 换手达标
QUARTERLY_FAST_ENTRY_CONFIG = {
    "weights": {
        "mktcap": 0.65,       # 相对大中型股市值线偏离度（核心决定因子）
        "velocity": 0.25,     # 上市后真实 FAF 换手率达标度（<6M 新股要求 100% 达标）
        "suspension": 0.10,   # 零成交/异常停牌惩罚
    },
    "logit_scale": 4.5,
    "logit_intercept": -0.20,
    "mkt_margin_tanh_scale": 0.30,
    # 最优二分类判定阈值（经近 5 年 10 期 0.20~0.85 步长 0.05 扫描与 0.55~0.70 稳健平台防过拟合验证后固化）
    "decision_in_prob": 0.55,
    "high_in_prob": 0.70,
    "borderline_in_prob": 0.35,
    # 硬规则上限约束
    "cap_prob_illiquid": 0.25,
    "cap_prob_faf_soft": 0.50,
    # 大盘新股补充测试门槛：日均成交额 >= 1000 万港元且达标月数>=50%（或日均成交额 >= 5000 万港元超大盘新股）
    "supp_min_daily_turnover_hkd": 10_000_000.0,
    "supp_mega_daily_turnover_hkd": 50_000_000.0,
    # 恒生综指"首日前10%特别快速纳入(10个交易日入通)"门槛代理：首日收盘港股市值 >= 2000 亿港元
    # 触发该规则的巨无霸新股在上市第10个交易日提前入通，不进入331/930季度批次
    "mega_fast_entry_first_day_yi": 2000.0,
}
