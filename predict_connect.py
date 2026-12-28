"""
Step 3: 港股通定期调整（630 / 1231）两层架构概率预测模型。

架构设计（依据 docs/threshold_research.md 实证研究与恒指/交易所最新规则）：
- Layer 1 硬规则闸门：
  * A+H 股调出豁免（不受 96% 线与 40 亿硬底线约束）
  * 合规排雷一票否决（SFC 股权高度集中、二次上市 -S、合订证券 -SS）
  * 同股不同权 WVR(-W) 上市时长（6 个月 + 20 交易日）与大中型股（前 95%）前提校验
  * 严重停牌/零成交熔断
- Layer 2 连续概率校准层（归一化因子权重由 config.MODEL_CONFIG 透明配置）：
  * 动态市值偏离度（非停牌日均港股市值 vs 94%/96% 动态线；交易所 50亿/40亿双口径核验月末均值）
  * 距离截算日剩余交易日所需维持市值 & 进度动态收敛权重
  * 流动性测试（10/12 & 5/6、新股 <6M 100% / 6-12M 最多错1月、月成交额前90%补充测试、FAF分母偏差缓冲带）
  * 停牌/零成交异常风险
  * 财报基本面支撑（仅作边缘博弈带高斯衰减微调；18A(-B)/18C(-P) 豁免未盈利扣分）

输出多 Sheet Excel 研报级结果（完全兼容既有 Sheet 结构）：
- 预测摘要与动态门槛
- 高概率新纳入
- 高概率调出预警
- 边缘博弈观察池
- 合规排雷清单
- 全量明细表
"""

import argparse
from datetime import datetime
import math

import numpy as np
import pandas as pd

from config import (
    AH_OVERRIDE_SYMBOLS,
    ANNUAL_TRADING_DAYS_EST,
    DEFAULT_REVIEW,
    FAF_SOFT_MIN_DAILY_TURNOVER_HKD,
    FALLBACK_HSCI_IN_MKTCAP_HKD,
    FALLBACK_HSCI_LM_MKTCAP_HKD,
    FALLBACK_HSCI_OUT_MKTCAP_HKD,
    FALLBACK_SUPP_DAILY_TURNOVER_HKD,
    FOREIGN_CONNECT_EFFECTIVE_DATE,
    FOREIGN_GGT_EXCLUDED,
    FULL_MARKET_MIN_SAMPLES,
    GGT_SMALL_IN_MKTCAP_HKD,
    GGT_SMALL_OUT_MKTCAP_HKD,
    HSCI_MKTCAP_BASIS,
    HISTORICAL_SECONDARY_UNTIL,
    HISTORICAL_THRESHOLD_BANDS,
    HSCI_IN_COVERAGE,
    HSCI_LARGE_MID_COVERAGE,
    HSCI_OUT_COVERAGE,
    KNOWN_FOREIGN_MAIN_LISTED,
    MODEL_CONFIG,
    OUTPUT_DIR,
    RAW_DIR,
    REVIEW_PRESETS,
    SFC_HARD_BLOCK_MONTHS,
    SFC_MID_WARN_MONTHS,
    SUPP_TURNOVER_CUM_PCT,
    SUPP_TURNOVER_NON_CONST_MIN_PASS_RATIO,
    SUSPENSION_HARD_RATIO,
    SUSPENSION_RISK_RATIO,
    SUSPENSION_WARN_RATIO,
    VELOCITY_FAF_SOFT_LOW_PCT,
    VELOCITY_PASS_6M,
    VELOCITY_PASS_12M,
    VELOCITY_THRESHOLD_PCT,
    WVR_MIN_EXTRA_CALENDAR_DAYS,
    WVR_MIN_LISTING_MONTHS,
    WVR_MIN_MKTCAP_HKD,
    WVR_MIN_TURNOVER_HKD,
)

# 主判定口径由 config.HSCI_MKTCAP_BASIS 控制：默认非停牌交易日日均市值（官方 2024_1231 起）
_MKT_BASIS_MONTH_END = HSCI_MKTCAP_BASIS == "month_end_avg"
_MKT_BASIS_LABEL = "月末均" if _MKT_BASIS_MONTH_END else "日均"
_MKT_COL_CN = "考察期月末平均港股市值(亿港元)" if _MKT_BASIS_MONTH_END else "考察期日均港股市值(亿港元)"


def _safe_float(val, default: float = np.nan) -> float:
    try:
        if val is None or pd.isna(val):
            return default
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _safe_bool(val, default: bool = False) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y", "是"):
            return True
        if s in ("false", "0", "no", "n", "否", ""):
            return False
    try:
        return bool(val)
    except Exception:
        return default


def _sigmoid(x: float) -> float:
    if math.isnan(x):
        return 0.5
    x = max(min(x, 20.0), -20.0)
    return 1.0 / (1.0 + math.exp(-x))


def _is_18a_or_18c(row: pd.Series) -> bool:
    """识别 18A 生物科技（-B）或 18C 特专科技（-P），用于豁免未盈利基本面负向扣分。"""
    if _safe_bool(row.get("is_18a_biotech"), False) or _safe_bool(row.get("is_18c_tech"), False):
        return True
    for col in ("name_cn", "name_display", "name_en"):
        val = row.get(col)
        if pd.notna(val):
            s = str(val).strip().upper()
            if s.endswith("-B") or s.endswith("-P") or s.endswith("-BP") or s.endswith("-BW") or s.endswith("-PW"):
                return True
    return False


def _classify_sfc_status(
    sfc_flag_val, sfc_ann_date_val, cutoff_dt: pd.Timestamp
) -> tuple[str, float]:
    """
    按 SFC 股权高度集中公告日期距截算日的月数三档分级处理：
    - 近 12 个月内（<= SFC_HARD_BLOCK_MONTHS）："hard"（Layer 1 硬排雷一票否决）
    - 12 ~ 24 个月（<= SFC_MID_WARN_MONTHS）："mid"（重度软惩罚，不再一刀切 2%）
    - 超过 24 个月："legacy"（轻度软风险提示）
    - 未标记或公告日期晚于截算日（防穿越）："none"
    返回：(sfc_tier, age_months)
    """
    if not _safe_bool(sfc_flag_val, False):
        return "none", np.nan

    if sfc_ann_date_val is None or pd.isna(sfc_ann_date_val) or str(sfc_ann_date_val).strip() == "":
        return "hard", 0.0

    ann_dt = pd.to_datetime(str(sfc_ann_date_val).strip(), errors="coerce")
    if pd.isna(ann_dt):
        return "hard", 0.0

    if ann_dt > cutoff_dt:
        return "none", np.nan

    age_months = float((cutoff_dt - ann_dt).days) / 30.4375
    if age_months <= float(SFC_HARD_BLOCK_MONTHS):
        return "hard", round(age_months, 1)
    if age_months <= float(SFC_MID_WARN_MONTHS):
        return "mid", round(age_months, 1)
    return "legacy", round(age_months, 1)


def _check_wvr_listing_duration(list_date_val, cutoff_dt: pd.Timestamp) -> tuple[bool, str]:
    """
    校验同股不同权（-W）上市时长：截至考察截止日须满 6 个月及其后 20 个港股交易日（约 28 自然日）。
    若上市日期缺失则默认不误杀（返回 True 并提示需人工复核）。
    """
    if list_date_val is None or pd.isna(list_date_val) or str(list_date_val).strip() == "":
        return True, "上市日期缺失(待复核WVR时长)"
    list_dt = pd.to_datetime(str(list_date_val).strip(), errors="coerce")
    if pd.isna(list_dt):
        return True, "上市日期格式异常(待复核WVR时长)"
    req_dt = list_dt + pd.DateOffset(months=WVR_MIN_LISTING_MONTHS) + pd.Timedelta(
        days=WVR_MIN_EXTRA_CALENDAR_DAYS
    )
    if cutoff_dt < req_dt:
        return False, f"WVR上市未满6个月+20交易日(上市日{list_dt.strftime('%Y-%m-%d')}，需满{req_dt.strftime('%Y-%m-%d')})"
    return True, ""


def _check_velocity_pass(
    row: pd.Series,
    supp_turnover_pass: bool,
    is_constituent: bool = False,
    expected_months: int | None = None,
) -> dict:
    """
    恒生综合指数流动性（换手率 0.05%）测试 + 补充测试 + FAF 分母口径缓冲评估：
    - 满 12 个月：过去 12 个月至少 10 个月达标，且最近 6 个月至少 5 个月达标
    - 满 6 个月不足 12 个月：全部上市月份最多允许 1 个月不达标，且近 6 个月至少 5 个月达标
    - 不足 6 个月新股：全部上市月份须 100% 达标（不允许缺月）
    - 老股防停牌伪装：若 list_date <= start_date，传入 expected_months（如 12），分母不低于应有完整月数
    - 补充测试分级：
      * 现有成份股：成交额前 90% 视同达标（保护现行蓝筹/公用事业股）
      * 非现有成份股：仅当原始换手达标月数比例 >= 50% 时视同通过；否则仅作弱参考并限制概率上限
    - FAF 缓冲带：无官方自由流通系数时，总港股股本换手率落于 [0.02%, 0.05%) 视为缓冲过渡带
    """
    m12 = _safe_float(row.get("months_observed"), np.nan)
    p12 = _safe_float(row.get("velocity_pass_months_12m"), np.nan)
    m6 = _safe_float(row.get("months_observed_6m"), np.nan)
    p6 = _safe_float(row.get("velocity_pass_months_6m"), np.nan)
    med_vel = _safe_float(row.get("median_monthly_velocity_pct"), np.nan)

    if math.isnan(m12) or m12 <= 0 or math.isnan(p12):
        raw_pass = False
        pass_ratio = 0.0
    else:
        m12_i, p12_i = int(round(m12)), int(round(p12))
        if expected_months is not None and expected_months > m12_i:
            m12_eff = int(expected_months)
        else:
            m12_eff = m12_i
        m6_i = int(round(m6)) if not math.isnan(m6) else min(m12_eff, 6)
        p6_i = int(round(p6)) if not math.isnan(p6) else min(p12_i, m6_i)

        if m12_eff >= 12:
            raw_pass = (p12_i >= VELOCITY_PASS_12M) and (p6_i >= VELOCITY_PASS_6M)
        elif m12_eff >= 6:
            # 满 6 个月不足 12 个月：最多允许 1 个月不达标，且近 6 月 >= 5 月
            raw_pass = (p12_i >= (m12_eff - 1)) and (p6_i >= VELOCITY_PASS_6M)
        else:
            # 不足 6 个月新股：须 100% 月份达标
            raw_pass = p12_i >= m12_eff

        pass_ratio = min(1.0, max(0.0, p12_i / max(1, m12_eff)))

    if raw_pass:
        return {
            "effective_pass": True,
            "raw_pass": True,
            "supp_weak": False,
            "faf_soft": False,
            "faf_soft_active": False,
            "pass_ratio": round(pass_ratio, 3),
            "pass_type": "常规达标",
        }

    if supp_turnover_pass:
        if is_constituent or (pass_ratio >= SUPP_TURNOVER_NON_CONST_MIN_PASS_RATIO):
            return {
                "effective_pass": True,
                "raw_pass": False,
                "supp_weak": False,
                "faf_soft": False,
                "faf_soft_active": False,
                "pass_ratio": round(max(pass_ratio, 0.85), 3),
                "pass_type": "补充测试通过(成交额达标)",
            }
        # 非现有成份股达标月数不足 50%：不给全额通过，仅作弱参考并限幅
        return {
            "effective_pass": False,
            "raw_pass": False,
            "supp_weak": True,
            "faf_soft": False,
            "faf_soft_active": False,
            "pass_ratio": round(pass_ratio, 3),
            "pass_type": "补充测试弱参考(达标月数<50%)",
        }

    # 检查是否处于自由流通系数(FAF)分母偏差软缓冲带，并结合日均成交额交叉区分活跃度
    in_faf_soft = (not math.isnan(med_vel)) and (VELOCITY_FAF_SOFT_LOW_PCT <= med_vel < VELOCITY_THRESHOLD_PCT)
    if in_faf_soft:
        avg_daily_to = _safe_float(row.get("avg_daily_turnover_hkd"), 0.0)
        faf_hi_to = avg_daily_to >= FAF_SOFT_MIN_DAILY_TURNOVER_HKD
        return {
            "effective_pass": False,
            "raw_pass": False,
            "supp_weak": False,
            "faf_soft": True,
            "faf_soft_active": faf_hi_to,
            "pass_ratio": round(pass_ratio, 3),
            "pass_type": "FAF缓冲带(成交活跃)" if faf_hi_to else "FAF缓冲带(成交偏低)",
        }

    return {
        "effective_pass": False,
        "raw_pass": False,
        "supp_weak": False,
        "faf_soft": False,
        "faf_soft_active": False,
        "pass_ratio": round(pass_ratio, 3),
        "pass_type": "未达标",
    }


def _calc_fundamental_score(row: pd.Series, is_18a_18c: bool) -> float:
    """
    计算 0~100 的财报基本面支撑得分（仅用于边缘博弈带概率微调与研究排序，不构成准入硬规则）。

    关键改进：
    - 18A 生物科技（-B）与 18C 特专科技（-P）监管零盈利要求，豁免 ROE<0、净利率<0、PE<0、
      归母净利同比下滑等负向扣分；仅评估商业化营收增长、资产负债稳健度与估值合理性。
    - 普通主板股综合评估成长性、盈利能力、估值/股息与财务杠杆。
    """
    score = 50.0  # 中性基准

    rev_yoy = _safe_float(row.get("revenue_yoy_pct"))
    np_yoy = _safe_float(row.get("holder_profit_yoy_pct"))
    roe = _safe_float(row.get("roe_pct"))
    net_margin = _safe_float(row.get("net_margin_pct"))
    div_y = _safe_float(row.get("div_yield_ttm_pct"))
    pe = _safe_float(row.get("pe_ttm"))
    pb = _safe_float(row.get("pb"))
    debt = _safe_float(row.get("debt_asset_ratio_pct"))

    if is_18a_18c:
        # 18A/18C 专属评分：不因未盈利扣分，侧重商业化进展与资产负债表安全
        if not math.isnan(rev_yoy):
            if rev_yoy >= 30:
                score += 12
            elif rev_yoy >= 10:
                score += 6
            elif rev_yoy < -30:
                score -= 3  # 里程碑收入波动常见，仅轻微扣分

        # 若已实现盈利则给予正向加分，亏损不扣分
        if not math.isnan(roe) and roe >= 10:
            score += 8
        if not math.isnan(net_margin) and net_margin >= 10:
            score += 5

        if not math.isnan(pb) and 0 < pb <= 5.0:
            score += 4

        if not math.isnan(debt):
            if debt <= 40:
                score += 6
            elif debt >= 80:
                score -= 6

        return float(max(0.0, min(100.0, round(score, 1))))

    # 普通主板股评分
    if not math.isnan(rev_yoy):
        if rev_yoy >= 20:
            score += 12
        elif rev_yoy >= 5:
            score += 6
        elif rev_yoy < -15:
            score -= 10
        elif rev_yoy < 0:
            score -= 4

    if not math.isnan(np_yoy):
        if np_yoy >= 25:
            score += 12
        elif np_yoy >= 5:
            score += 6
        elif np_yoy < -25:
            score -= 10
        elif np_yoy < 0:
            score -= 4

    if not math.isnan(roe):
        if roe >= 15:
            score += 10
        elif roe >= 8:
            score += 5
        elif roe < 0:
            score -= 8

    if not math.isnan(net_margin):
        if net_margin >= 15:
            score += 6
        elif net_margin < 0:
            score -= 5

    if not math.isnan(div_y) and div_y >= 4.0:
        score += 5

    if not math.isnan(pe):
        if 0 < pe <= 25:
            score += 5
        elif pe < 0:
            score -= 4

    if not math.isnan(debt) and debt >= 80:
        score -= 5

    return float(max(0.0, min(100.0, round(score, 1))))


def _estimate_remaining_trading_days(df: pd.DataFrame, start_date: str, cutoff_date: str) -> tuple[int, str]:
    """根据数据抓取日期（或当前日期）估算距离考察截算日剩余的港股交易日数。"""
    start_dt = pd.to_datetime(start_date)
    cutoff_dt = pd.to_datetime(cutoff_date)

    ref_dt = None
    # 优先用全市场最新交易日（last_trade_date）作为数据截止日；不能用 max(fetched_at)，
    # 否则盘中/单股刷新/陈旧日线只要“抓取时间”是今天，就会把旧行情标成今天。
    if "last_trade_date" in df.columns:
        parsed = pd.to_datetime(df["last_trade_date"], errors="coerce").dropna()
        if not parsed.empty:
            ref_dt = parsed.max().normalize()
    if ref_dt is None or pd.isna(ref_dt):
        if "fetched_at" in df.columns:
            parsed = pd.to_datetime(df["fetched_at"], errors="coerce").dropna()
            if not parsed.empty:
                ref_dt = parsed.max().normalize()
    if ref_dt is None or pd.isna(ref_dt):
        ref_dt = pd.Timestamp.today().normalize()

    if ref_dt < start_dt:
        ref_dt = start_dt
    if ref_dt >= cutoff_dt:
        return 0, cutoff_dt.strftime("%Y-%m-%d")

    rem_cal_days = max(0, int((cutoff_dt - ref_dt).days))
    rem_trading_days = int(round(rem_cal_days * (ANNUAL_TRADING_DAYS_EST / 365.0)))
    return rem_trading_days, ref_dt.strftime("%Y-%m-%d")


def _calc_suspension_subscore(zero_vol_ratio: float, for_exclusion: bool) -> float:
    """
    将零成交/停牌天数占比映射为归一化因子得分：
    - 纳入模型（for_exclusion=False）：返回 [-1.0, 0.0]，负值表示扣分
    - 调出模型（for_exclusion=True）：返回 [0.0, +1.0]，正值表示推高调出风险
    """
    if zero_vol_ratio < SUSPENSION_WARN_RATIO:
        mag = 0.0
    elif zero_vol_ratio < SUSPENSION_RISK_RATIO:
        span = max(1e-6, SUSPENSION_RISK_RATIO - SUSPENSION_WARN_RATIO)
        mag = 0.5 * (zero_vol_ratio - SUSPENSION_WARN_RATIO) / span
    else:
        mag = 1.0
    return mag if for_exclusion else -mag


def _apply_prob_cap(prob: float, cap: float | None) -> float:
    """5A 高概率档单调上限校准：q = min(p, cap)。

    只校准展示/返回概率，不参与 0.5 命中判定与 action 分类（cap 高于各档位阈值）。
    该映射单调不减，且对 cap>=0.5 保持 q(p)>=0.5 当且仅当 p>=0.5。
    """
    if cap is None:
        return float(prob)
    return float(min(float(prob), float(cap)))


def score_stock_row(
    *,
    in_ggt: bool,
    mkt: float,
    month_end_mkt: float,
    in_threshold_hkd: float,
    out_threshold_hkd: float,
    lm_threshold_hkd: float,
    is_full_market: bool,
    cum_mkt_pct: float,
    is_wvr: bool,
    is_ah: bool,
    is_18_special: bool,
    is_secondary: bool,
    is_stapled: bool,
    sfc_tier: str,
    sfc_age_m: float,
    curr_susp: bool,
    days_gap: float,
    last_trade_date_str: str,
    zero_vol_ratio: float,
    susp_risk: bool,
    severe_susp: bool,
    vel_info: dict,
    turnover: float,
    f_score: float,
    list_date_val,
    cutoff_dt: pd.Timestamp,
    progress: float,
    mom_delta: float,
    sec_type: str = "",
    issued_shares_total: float = 0.0,
    issued_shares_hk: float = 0.0,
    is_ah_st: bool = False,
    is_pf_issue: bool = False,
    is_foreign_main_listed: bool = False,
    is_foreign_excluded: bool = False,
    turnover_183d: float | None = None,
    review_effective_dt: pd.Timestamp | None = None,
    symbol: str = "",
) -> dict:
    """
    单只股票统一打分核心函数（供 predict_connect.py 与回测脚本共用，杜绝口径漂移）。
    返回：{"in_prob": 0~1, "out_prob": 0~1, "action": str, "reason": str}
    """
    w_in = MODEL_CONFIG["in_weights"]
    w_out = MODEL_CONFIG["out_weights"]
    in_logit_scale = MODEL_CONFIG["in_logit_scale"]
    out_logit_scale = MODEL_CONFIG["out_logit_scale"]
    in_intercept = MODEL_CONFIG["in_logit_intercept"]
    out_border_bias = MODEL_CONFIG["out_borderline_bias"]
    out_border_sigma = MODEL_CONFIG["out_borderline_sigma"]
    tanh_scale = MODEL_CONFIG["mkt_margin_tanh_scale"]
    fund_sigma = MODEL_CONFIG["fund_borderline_sigma"]
    t_min = MODEL_CONFIG["time_lock_min_scale"]
    t_max = MODEL_CONFIG["time_lock_max_scale"]
    time_lock = t_min + (t_max - t_min) * progress

    sfc_hard = sfc_tier == "hard"
    sfc_mid = sfc_tier == "mid"
    sfc_legacy = sfc_tier == "legacy"
    blocked = sfc_hard or is_secondary or is_stapled or is_pf_issue
    foreign_effective_dt = pd.to_datetime(FOREIGN_CONNECT_EFFECTIVE_DATE)
    foreign_ref_dt = review_effective_dt if review_effective_dt is not None else cutoff_dt
    review_ref_dt = foreign_ref_dt
    foreign_block = is_foreign_main_listed and (
        foreign_ref_dt < foreign_effective_dt or is_foreign_excluded
    )
    # 历史二次上市（-S/-SW）转双重主要上市的时点资格闸门：
    # 以审查生效日（与 2A 外国闸门同一 review_ref_dt 口径）早于转换生效日 => 尚未转主要上市，不可纳入；
    # 转换生效日当天起放行。仅作用于非现行港股通（纳入预测）分支，不改变调出预测逻辑。
    sym_key = str(symbol).zfill(5) if symbol not in (None, "") else ""
    secondary_until_raw = HISTORICAL_SECONDARY_UNTIL.get(sym_key) if sym_key else None
    secondary_hist_block = False
    secondary_until_txt = ""
    if secondary_until_raw and not in_ggt:
        secondary_until_dt = pd.to_datetime(secondary_until_raw, errors="coerce")
        secondary_until_txt = (
            secondary_until_dt.strftime("%Y-%m-%d")
            if pd.notna(secondary_until_dt)
            else str(secondary_until_raw)
        )
        if (
            pd.notna(secondary_until_dt)
            and pd.notna(review_ref_dt)
            and pd.to_datetime(review_ref_dt) < secondary_until_dt
        ):
            secondary_hist_block = True

    v_pass = bool(vel_info.get("effective_pass", False))
    v_ratio = float(vel_info.get("pass_ratio", 0.0))
    v_supp_weak = bool(vel_info.get("supp_weak", False))
    v_faf_soft = bool(vel_info.get("faf_soft", False))
    v_faf_active = bool(vel_info.get("faf_soft_active", False))
    v_type = str(vel_info.get("pass_type", "未达标"))

    reasons = []
    if sfc_hard:
        reasons.append(
            f"SFC股权高度集中(近{SFC_HARD_BLOCK_MONTHS}个月新公告)"
            if not math.isnan(sfc_age_m)
            else "SFC股权高度集中"
        )
    elif sfc_mid:
        reasons.append(f"SFC公告(已满{sfc_age_m:.0f}个月，重度软惩罚)")
    elif sfc_legacy:
        reasons.append(f"历史SFC公告(已满{sfc_age_m:.0f}个月，降级为软提示)")

    if is_secondary:
        reasons.append("二次上市(-S)暂不纳入")
    if secondary_hist_block:
        reasons.append(
            f"二次上市(-S)暂不纳入(尚未转主要上市，转换生效日{secondary_until_txt})"
        )
    if is_stapled:
        reasons.append("合订证券(-SS)暂不纳入")
    if is_pf_issue:
        reasons.append("公众持股不足(-PF，2026新规18个月补救/除牌风险)")
    if curr_susp:
        gap_txt = f"，已停{int(days_gap)}天" if not math.isnan(days_gap) else ""
        reasons.append(f"当前持续停牌(最后交易日{last_trade_date_str}{gap_txt})")
    elif severe_susp:
        reasons.append(f"严重停牌/零成交(占比{zero_vol_ratio*100:.0f}%)")
    elif susp_risk:
        reasons.append(f"零成交/停牌天数占比高({zero_vol_ratio*100:.0f}%)")

    sfc_in_pen = (
        MODEL_CONFIG["sfc_mid_in_penalty"]
        if sfc_mid
        else (MODEL_CONFIG["sfc_legacy_in_penalty"] if sfc_legacy else 0.0)
    )
    sfc_out_boost = (
        MODEL_CONFIG["sfc_mid_out_boost"]
        if sfc_mid
        else (MODEL_CONFIG["sfc_legacy_out_boost"] if sfc_legacy else 0.0)
    )

    if is_foreign_main_listed:
        if foreign_ref_dt < foreign_effective_dt:
            reasons.append(f"{FOREIGN_CONNECT_EFFECTIVE_DATE}前外国公司未纳入港股通")
        elif is_foreign_excluded:
            reasons.append("外国公司税务/资格未纳入港股通")

    if not in_ggt:
        # ==================== 非现行港股通：预测“纳入概率” ====================
        if secondary_hist_block:
            in_prob = 0.02
            action = "合规排雷(二次上市(-S)暂不纳入)"
        elif foreign_block:
            in_prob = 0.02
            action = "合规排雷(外国公司资格未纳入港股通)"
        elif blocked or curr_susp:
            in_prob = 0.02
            if is_pf_issue and not (sfc_hard or is_secondary or is_stapled):
                action = "合规排雷(公众持股不足-PF)"
            elif curr_susp and not blocked:
                action = "合规排雷(当前停牌不予纳入)"
            else:
                action = "合规排雷(不予纳入)"
        elif mkt <= 0:
            in_prob = 0.01
            action = "暂不达标"
            reasons.append("港股市值数据缺失或为0")
        elif is_wvr:
            dur_ok, dur_msg = _check_wvr_listing_duration(list_date_val, cutoff_dt)
            lm_ok = (cum_mkt_pct <= HSCI_LARGE_MID_COVERAGE) if is_full_market else (mkt >= lm_threshold_hkd)
            if not dur_ok:
                in_prob = 0.02
                action = "暂不达标(WVR上市未满期)"
                reasons.append(dur_msg)
            elif not lm_ok:
                in_prob = 0.05
                action = "暂不达标(WVR未达大中型股)"
                reasons.append("WVR(-W)未进入恒生综指大中型股(累计市值前95%)")
            else:
                if dur_msg:
                    reasons.append(dur_msg)
                raw_margin = (mkt - WVR_MIN_MKTCAP_HKD) / WVR_MIN_MKTCAP_HKD
                eff_margin = raw_margin + mom_delta
                s_mkt = math.tanh(eff_margin / tanh_scale)
                wvr_turnover = (
                    float(turnover_183d)
                    if turnover_183d is not None and not (isinstance(turnover_183d, float) and math.isnan(turnover_183d))
                    else turnover
                )
                to_ok = wvr_turnover >= WVR_MIN_TURNOVER_HKD

                if v_pass and to_ok:
                    s_vel = 0.15
                elif to_ok and v_supp_weak:
                    s_vel = -0.35
                elif to_ok and v_faf_active:
                    s_vel = -0.20
                elif to_ok and v_faf_soft:
                    s_vel = -0.65
                else:
                    s_vel = -1.0

                s_susp = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=False)
                fund_decay = math.exp(-((raw_margin / fund_sigma) ** 2)) * (1.0 - 0.4 * progress)
                s_fund = ((f_score - 50.0) / 50.0) * fund_decay

                linear_score = (
                    w_in["mktcap"] * s_mkt
                    + w_in["velocity"] * s_vel
                    + w_in["suspension"] * s_susp
                    + w_in["fundamental"] * s_fund
                )
                in_prob = _sigmoid(in_logit_scale * time_lock * linear_score + in_intercept + sfc_in_pen)

                if not to_ok:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_wvr_low_to"])
                    reasons.append(f"WVR 183日成交额不足60亿(当前{wvr_turnover/1e8:.1f}亿)")
                if not v_pass:
                    wvr_hard_met = (
                        dur_ok and lm_ok and to_ok and (mkt >= WVR_MIN_MKTCAP_HKD) and not severe_susp
                    )
                    if v_supp_weak:
                        weak_cap = (
                            MODEL_CONFIG["cap_in_prob_wvr_weak_met"]
                            if wvr_hard_met
                            else MODEL_CONFIG["cap_in_prob_supp_weak"]
                        )
                        in_prob = min(in_prob, weak_cap)
                        reasons.append("成交额达标但换手达标月数<50%(弱参考)")
                    elif v_faf_active:
                        in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_faf_soft_hi"])
                        reasons.append("换手率处于FAF缓冲带(成交活跃，需复核自由流通股本)")
                    elif v_faf_soft:
                        in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_faf_soft_lo"])
                        reasons.append("换手率处于FAF缓冲带(成交偏低)")
                    else:
                        in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_illiquid"])
                        reasons.append("换手率测试未达标")
                if severe_susp:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_severe_susp"])

                if mkt >= WVR_MIN_MKTCAP_HKD and to_ok and v_pass and not susp_risk:
                    reasons.append(f"WVR市值/成交额/流动性均达标({v_type})")
                elif mkt < WVR_MIN_MKTCAP_HKD:
                    reasons.append(f"WVR市值低于200亿线({mkt/1e8:.1f}亿)")

                if in_prob >= MODEL_CONFIG["high_in_prob_wvr"]:
                    action = "高概率新纳入(WVR)"
                elif in_prob >= MODEL_CONFIG["borderline_in_prob"]:
                    action = "边缘博弈(冲击纳入)"
                else:
                    action = "暂不达标"
        else:
            # 恒指 94% 线（大中型/小型股指数准入）与交易所 50 亿硬底线并行：本分支比较恒指线，
            # 交易所 50 亿/40 亿硬门槛另由 month_end_mkt（12 个月月末均值）核验，二者不可混用。
            raw_margin = (mkt - in_threshold_hkd) / in_threshold_hkd
            eff_margin = raw_margin + mom_delta
            s_mkt = math.tanh(eff_margin / tanh_scale)

            if v_pass:
                s_vel = 0.15
            elif v_supp_weak:
                s_vel = -0.35
            elif v_faf_active:
                s_vel = -0.20
            elif v_faf_soft:
                s_vel = -0.65
            else:
                s_vel = -1.0

            s_susp = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=False)
            fund_decay = math.exp(-((raw_margin / fund_sigma) ** 2)) * (1.0 - 0.4 * progress)
            s_fund = ((f_score - 50.0) / 50.0) * fund_decay

            below_50_month_end = month_end_mkt < GGT_SMALL_IN_MKTCAP_HKD
            me_pen = -0.6 if below_50_month_end else 0.0

            linear_score = (
                w_in["mktcap"] * s_mkt
                + w_in["velocity"] * s_vel
                + w_in["suspension"] * s_susp
                + w_in["fundamental"] * s_fund
            )
            in_prob = _sigmoid(in_logit_scale * time_lock * linear_score + in_intercept + me_pen + sfc_in_pen)

            if not v_pass:
                if v_supp_weak:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_supp_weak"])
                    reasons.append("成交额达标但换手达标月数<50%(弱参考)")
                elif v_faf_active:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_faf_soft_hi"])
                    reasons.append("换手率处于FAF缓冲带(成交活跃，需复核自由流通股本)")
                elif v_faf_soft:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_faf_soft_lo"])
                    reasons.append("换手率处于FAF缓冲带(成交偏低)")
                else:
                    in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_illiquid"])
                    reasons.append("换手率测试未达标")
            if severe_susp:
                in_prob = min(in_prob, MODEL_CONFIG["cap_in_prob_severe_susp"])

            if mkt >= in_threshold_hkd and v_pass and not susp_risk and not below_50_month_end:
                reasons.append(f"市值与流动性均达标({v_type})")
            else:
                if mkt < in_threshold_hkd:
                    reasons.append(f"{_MKT_BASIS_LABEL}市值低于入围线({mkt/1e8:.1f}/{in_threshold_hkd/1e8:.1f}亿)")
                if below_50_month_end and mkt >= in_threshold_hkd:
                    reasons.append(f"月末均市值低于交易所50亿线({month_end_mkt/1e8:.1f}亿)")

            if is_18_special:
                reasons.append("18A/18C豁免未盈利扣分")

            if in_prob >= MODEL_CONFIG["high_in_prob"]:
                action = "高概率新纳入"
            elif in_prob >= MODEL_CONFIG["borderline_in_prob"]:
                action = "边缘博弈(冲击纳入)"
            else:
                action = "暂不达标"

        return {
            "in_prob": _apply_prob_cap(in_prob, MODEL_CONFIG.get("in_prob_cap")),
            "out_prob": 0.0,
            "action": action,
            "reason": "；".join(reasons),
        }

    # ==================== 现行港股通：预测“调出概率” ====================
    if blocked:
        out_prob = 0.90 if not is_pf_issue else 0.85
        action = "高概率调出(公众持股不足-PF)" if (is_pf_issue and not (sfc_hard or is_secondary or is_stapled)) else "高概率调出(合规风险)"
    elif is_ah and (not is_ah_st) and (not severe_susp):
        out_prob = 0.02
        action = "安全保留(A+H豁免)"
        reasons.append("A+H股豁免96%线及40亿调出规则(仅需关注A股ST/退市风险)")
    else:
        if is_ah and is_ah_st:
            reasons.append("A+H对应A股被实施ST/*ST，取消调出豁免")
        raw_margin_out = (out_threshold_hkd - mkt) / out_threshold_hkd
        eff_margin_out = raw_margin_out - mom_delta
        s_mkt_out = math.tanh(eff_margin_out / tanh_scale)

        if v_pass:
            s_vel_out = -0.15
        elif v_faf_active:
            s_vel_out = 0.15
        elif v_faf_soft:
            s_vel_out = 0.45
        else:
            s_vel_out = 1.0

        s_susp_out = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=True)
        fund_decay = math.exp(-((raw_margin_out / fund_sigma) ** 2)) * (1.0 - 0.4 * progress)
        s_fund_out = -((f_score - 50.0) / 50.0) * fund_decay

        hard_below_40 = month_end_mkt < GGT_SMALL_OUT_MKTCAP_HKD
        hard_40_boost = (
            1.0 + 0.5 * math.tanh((GGT_SMALL_OUT_MKTCAP_HKD - month_end_mkt) / 5e8)
            if hard_below_40
            else 0.0
        )
        border_bias = out_border_bias * math.exp(-((raw_margin_out / out_border_sigma) ** 2))

        linear_score = (
            w_out["mktcap"] * s_mkt_out
            + w_out["velocity"] * s_vel_out
            + w_out["suspension"] * s_susp_out
            + w_out["fundamental"] * s_fund_out
        )
        out_prob = _sigmoid(
            out_logit_scale * time_lock * linear_score + border_bias + hard_40_boost + sfc_out_boost
        )

        if severe_susp:
            out_prob = max(out_prob, MODEL_CONFIG["floor_out_prob_severe_susp"])
        elif is_ah and is_ah_st:
            out_prob = max(out_prob, 0.85)
        elif (not v_pass) and (not v_faf_soft) and (v_ratio < 0.5):
            out_prob = max(out_prob, MODEL_CONFIG["floor_out_prob_illiquid"])

        has_risk_reason = False
        if hard_below_40:
            reasons.append(f"月末均市值跌破40亿硬红线({month_end_mkt/1e8:.1f}亿)")
            has_risk_reason = True
        elif mkt < out_threshold_hkd:
            reasons.append(f"{_MKT_BASIS_LABEL}市值跌破96%保留线({mkt/1e8:.1f}/{out_threshold_hkd/1e8:.1f}亿)")
            has_risk_reason = True

        if not v_pass:
            if v_faf_active:
                reasons.append("换手率处于FAF缓冲带(成交活跃，需复核自由流通股本)")
            elif v_faf_soft:
                reasons.append("换手率处于FAF缓冲带(成交偏低)")
            else:
                reasons.append("换手率测试不达标")
            has_risk_reason = True
        elif v_type.startswith("补充测试"):
            reasons.append("流动性通过补充测试(成交额达标)")

        if (not is_ah) and str(sec_type).strip() == "H股" and mkt < out_threshold_hkd:
            if issued_shares_hk > 0 and issued_shares_total > issued_shares_hk * 1.05:
                reasons.append("提示:H股含非港股股本(若属A+H股则豁免调出，请复核)")

        if not has_risk_reason and not susp_risk:
            reasons.append("市值与流动性安全")
        if is_18_special:
            reasons.append("18A/18C豁免未盈利扣分")

        if out_prob >= MODEL_CONFIG["high_out_prob"]:
            action = "高概率调出"
        elif out_prob >= MODEL_CONFIG["borderline_out_prob"]:
            action = "边缘博弈(调出预警)"
        else:
            action = "安全保留"

    return {
        "in_prob": 0.0,
        "out_prob": _apply_prob_cap(out_prob, MODEL_CONFIG.get("out_prob_cap")),
        "action": action,
        "reason": "；".join(reasons),
    }


def _load_turnover_183d(review_label: str, sym: str, cutoff_dt: pd.Timestamp) -> float | None:
    """从原始日线缓存计算考察截止日前 183 个自然日内的港股总成交额（WVR 硬条件使用）。"""
    p = RAW_DIR / "hist" / f"{review_label}_{sym}.csv"
    if not p.exists():
        return None
    try:
        h = pd.read_csv(p)
        dcol = "日期" if "日期" in h.columns else "date"
        acol = "成交额" if "成交额" in h.columns else "amount"
        if dcol not in h.columns or acol not in h.columns:
            return None
        h[dcol] = pd.to_datetime(h[dcol], errors="coerce")
        sub = h[(h[dcol] > cutoff_dt - pd.Timedelta(days=183)) & (h[dcol] <= cutoff_dt)]
        if sub.empty:
            return None
        vals = pd.to_numeric(sub[acol], errors="coerce").dropna()
        return float(vals.sum()) if len(vals) else None
    except Exception:
        return None


def run_prediction(review_key: str = DEFAULT_REVIEW) -> pd.DataFrame:
    cfg = REVIEW_PRESETS[review_key]
    in_path = RAW_DIR / f"stock_metrics_{cfg['label']}.csv"
    if not in_path.exists():
        raise FileNotFoundError(f"未找到指标文件 {in_path}，请先运行 fetch_market_and_fin.py")

    df = pd.read_csv(in_path, dtype={"symbol": str})
    df["symbol"] = df["symbol"].astype(str).str.zfill(5)
    df["name_display"] = (
        df["name_cn"].fillna(df.get("name_cn_ggt")).fillna(df.get("name_en"))
    )

    cutoff_dt = pd.to_datetime(cfg["cutoff_date"])
    rem_trading_days, ref_date_str = _estimate_remaining_trading_days(
        df, cfg["start_date"], cfg["cutoff_date"]
    )

    # 1. 合规排雷与停牌风险标记（Layer 1 输入；SFC 按 12/24 个月三档时效窗口分级）
    sfc_status = [
        _classify_sfc_status(
            r.get("sfc_high_conc_flag"),
            r.get("sfc_ann_date"),
            cutoff_dt,
        )
        for _, r in df.iterrows()
    ]
    df["sfc_tier"] = [x[0] for x in sfc_status]
    df["sfc_hard_block"] = [x[0] == "hard" for x in sfc_status]
    df["sfc_legacy_warn"] = [x[0] in ("mid", "legacy") for x in sfc_status]
    df["sfc_age_months"] = [x[1] for x in sfc_status]

    df["compliance_block"] = (
        df["sfc_hard_block"]
        | df["is_secondary_listing"].apply(_safe_bool)
        | df["is_stapled"].apply(_safe_bool)
        | (
            df["is_public_float_issue"].apply(_safe_bool)
            if "is_public_float_issue" in df.columns
            else False
        )
    )
    trading_days_arr = pd.to_numeric(df.get("trading_days"), errors="coerce").fillna(0.0)
    active_days_arr = pd.to_numeric(df.get("active_days"), errors="coerce").fillna(trading_days_arr)
    zero_vol_arr = pd.to_numeric(df.get("zero_vol_days"), errors="coerce").fillna(0.0)

    # 基于全市场基准最新交易日与总交易日数，识别“当前持续停牌”与“日线缺行导致的真实停牌天数”
    if "last_trade_date" in df.columns:
        ltd = pd.to_datetime(df["last_trade_date"], errors="coerce")
        mkt_latest_dt = ltd.max()
        df["days_since_last_trade"] = (
            (mkt_latest_dt - ltd).dt.days if pd.notna(mkt_latest_dt) else np.nan
        )
    else:
        df["days_since_last_trade"] = np.nan

    hist_ok_s = df["hist_ok"].apply(_safe_bool) if "hist_ok" in df.columns else pd.Series(False, index=df.index)
    df["is_currently_suspended"] = (
        hist_ok_s & df["days_since_last_trade"].notna() & (df["days_since_last_trade"] >= 10)
    )
    df["is_long_suspended"] = (
        hist_ok_s & df["days_since_last_trade"].notna() & (df["days_since_last_trade"] >= 60)
    )

    mkt_max_days = float(trading_days_arr.max()) if len(trading_days_arr) else 0.0
    start_dt = pd.to_datetime(cfg["start_date"])
    list_dt_s = pd.to_datetime(df.get("list_date"), errors="coerce")
    is_old_stock = list_dt_s.notna() & (list_dt_s <= start_dt)

    df["is_old_stock"] = is_old_stock
    mkt_max_months = int(round(pd.to_numeric(df.get("months_observed"), errors="coerce").max() or 0))
    expected_days_arr = np.where(
        is_old_stock & (mkt_max_days > 0) & hist_ok_s,
        mkt_max_days,
        trading_days_arr,
    )
    missing_days_arr = np.where(
        expected_days_arr > 0,
        np.maximum(zero_vol_arr, expected_days_arr - active_days_arr),
        zero_vol_arr,
    )
    ratio_arr = np.zeros_like(missing_days_arr, dtype=float)
    np.divide(missing_days_arr, expected_days_arr, out=ratio_arr, where=expected_days_arr > 0)
    df["zero_vol_ratio"] = np.clip(ratio_arr, 0.0, 1.0)
    df["suspension_risk"] = (df["zero_vol_ratio"] >= SUSPENSION_RISK_RATIO) | df["is_currently_suspended"]
    df["severe_suspension"] = (df["zero_vol_ratio"] >= SUSPENSION_HARD_RATIO) | df["is_long_suspended"]

    # 2. 计算恒生综合指数选股池累计市值覆盖率（94% / 95% / 96% 动态线）与成交额累计前 90% 补充测试
    df["effective_hk_mktcap_hkd"] = pd.to_numeric(df["effective_hk_mktcap_hkd"], errors="coerce")
    if "avg_month_end_hk_mktcap_hkd" in df.columns:
        df["avg_month_end_hk_mktcap_hkd"] = pd.to_numeric(
            df["avg_month_end_hk_mktcap_hkd"], errors="coerce"
        )
    else:
        df["avg_month_end_hk_mktcap_hkd"] = np.nan
    # 主口径开关：默认保持恒指官方非停牌日均市值；仅敏感性测试时切到月末平均市值，
    # 切换后 94%/96% 动态门槛也会基于同一口径的横截面重新计算，避免“公式换了、门槛没换”。
    if _MKT_BASIS_MONTH_END:
        df["effective_hk_mktcap_hkd"] = df["avg_month_end_hk_mktcap_hkd"].fillna(
            df["effective_hk_mktcap_hkd"]
        )

    df["mktcap_hkd_b"] = df["effective_hk_mktcap_hkd"] / 1e9
    df["mktcap_hkd_yi"] = (df["effective_hk_mktcap_hkd"] / 1e8).round(2)
    df["avg_month_end_hk_mktcap_yi"] = (
        df["avg_month_end_hk_mktcap_hkd"].fillna(df["effective_hk_mktcap_hkd"]) / 1e8
    ).round(2)

    eligible_for_hsci = df[
        (~df["compliance_block"]) & (df["effective_hk_mktcap_hkd"].fillna(0) > 0)
    ].copy()
    eligible_for_hsci = eligible_for_hsci.sort_values("effective_hk_mktcap_hkd", ascending=False)
    total_mktcap = float(eligible_for_hsci["effective_hk_mktcap_hkd"].sum())
    eligible_for_hsci["cum_mktcap_pct"] = (
        eligible_for_hsci["effective_hk_mktcap_hkd"].cumsum() / total_mktcap
        if total_mktcap > 0
        else 1.0
    )
    eligible_for_hsci["mktcap_rank"] = range(1, len(eligible_for_hsci) + 1)

    # 成交额累计占比（用于恒指流动性补充测试：累计前 90% 视同达标）
    is_full_market = len(eligible_for_hsci) >= FULL_MARKET_MIN_SAMPLES
    eligible_for_hsci["total_turnover_num"] = pd.to_numeric(
        eligible_for_hsci.get("total_turnover_hkd"), errors="coerce"
    ).fillna(0.0)
    eligible_to = eligible_for_hsci.sort_values("total_turnover_num", ascending=False).copy()
    total_market_turnover = float(eligible_to["total_turnover_num"].sum())
    eligible_to["cum_turnover_pct"] = (
        eligible_to["total_turnover_num"].cumsum() / total_market_turnover
        if total_market_turnover > 0
        else 1.0
    )

    df = df.merge(
        eligible_for_hsci[["symbol", "cum_mktcap_pct", "mktcap_rank"]],
        on="symbol",
        how="left",
    ).merge(
        eligible_to[["symbol", "cum_turnover_pct"]],
        on="symbol",
        how="left",
    )

    # 动态提取 94% / 95%(大中型股) / 96% 对应的市值阈值
    if is_full_market:
        in_cut_rows = eligible_for_hsci[eligible_for_hsci["cum_mktcap_pct"] <= HSCI_IN_COVERAGE]
        lm_cut_rows = eligible_for_hsci[eligible_for_hsci["cum_mktcap_pct"] <= HSCI_LARGE_MID_COVERAGE]
        out_cut_rows = eligible_for_hsci[eligible_for_hsci["cum_mktcap_pct"] <= HSCI_OUT_COVERAGE]

        hsci_in_cutoff_hkd = (
            float(in_cut_rows["effective_hk_mktcap_hkd"].min())
            if not in_cut_rows.empty
            else FALLBACK_HSCI_IN_MKTCAP_HKD
        )
        hsci_lm_cutoff_hkd = (
            float(lm_cut_rows["effective_hk_mktcap_hkd"].min())
            if not lm_cut_rows.empty
            else FALLBACK_HSCI_LM_MKTCAP_HKD
        )
        hsci_out_cutoff_hkd = (
            float(out_cut_rows["effective_hk_mktcap_hkd"].min())
            if not out_cut_rows.empty
            else FALLBACK_HSCI_OUT_MKTCAP_HKD
        )
    else:
        # 抽样试跑模式采用实证锚定参考值（2026_1231：92 亿 / 75 亿 / 59 亿）
        hsci_in_cutoff_hkd = FALLBACK_HSCI_IN_MKTCAP_HKD
        hsci_lm_cutoff_hkd = FALLBACK_HSCI_LM_MKTCAP_HKD
        hsci_out_cutoff_hkd = FALLBACK_HSCI_OUT_MKTCAP_HKD

    # 港股通实际生效门槛 = max(恒生综指动态门槛, 交易所小型股硬底线)
    effective_in_threshold_hkd = max(hsci_in_cutoff_hkd, float(GGT_SMALL_IN_MKTCAP_HKD))
    effective_out_threshold_hkd = max(hsci_out_cutoff_hkd, float(GGT_SMALL_OUT_MKTCAP_HKD))

    # 读取配置化权重与校准参数
    w_in = MODEL_CONFIG["in_weights"]
    w_out = MODEL_CONFIG["out_weights"]
    in_logit_scale = MODEL_CONFIG["in_logit_scale"]
    out_logit_scale = MODEL_CONFIG["out_logit_scale"]
    in_intercept = MODEL_CONFIG["in_logit_intercept"]
    out_border_bias = MODEL_CONFIG["out_borderline_bias"]
    out_border_sigma = MODEL_CONFIG["out_borderline_sigma"]
    tanh_scale = MODEL_CONFIG["mkt_margin_tanh_scale"]
    fund_sigma = MODEL_CONFIG["fund_borderline_sigma"]
    spot_mom_w = MODEL_CONFIG["spot_momentum_weight"]
    t_min = MODEL_CONFIG["time_lock_min_scale"]
    t_max = MODEL_CONFIG["time_lock_max_scale"]
    sfc_legacy_in_pen = MODEL_CONFIG["sfc_legacy_in_penalty"]
    sfc_legacy_out_boost = MODEL_CONFIG["sfc_legacy_out_boost"]

    # 3. 逐股执行 Layer 1 硬规则闸门 + Layer 2 概率校准
    vel_passed_list, vel_ratio_list, vel_type_list = [], [], []
    is_18a_18c_list, fund_score_list = [], []
    req_mktcap_rem_list = []
    pred_action_list = []
    in_prob_list, out_prob_list = [], []
    reason_list = []

    has_is_ah_col = "is_ah" in df.columns

    for _, r in df.iterrows():
        sym = str(r["symbol"]).zfill(5)
        in_ggt = _safe_bool(r.get("in_current_ggt"), False)
        is_wvr = _safe_bool(r.get("is_wvr"), False)
        blocked = _safe_bool(r.get("compliance_block"), False)
        susp_risk = _safe_bool(r.get("suspension_risk"), False)
        severe_susp = _safe_bool(r.get("severe_suspension"), False)
        curr_susp = _safe_bool(r.get("is_currently_suspended"), False)
        days_gap = _safe_float(r.get("days_since_last_trade"), np.nan)
        zero_vol_ratio = _safe_float(r.get("zero_vol_ratio"), 0.0)
        is_18_special = _is_18a_or_18c(r)
        is_18a_18c_list.append(is_18_special)

        # A+H 显式识别（支持输入表 is_ah 列或 config.AH_OVERRIDE_SYMBOLS）及 A 股 ST 风险
        is_ah = (_safe_bool(r.get("is_ah"), False) if has_is_ah_col else False) or (
            sym in AH_OVERRIDE_SYMBOLS
        )
        is_ah_st = _safe_bool(r.get("is_ah_st"), False)
        is_pf_issue = _safe_bool(r.get("is_public_float_issue"), False)

        mkt = _safe_float(r.get("effective_hk_mktcap_hkd"), 0.0)
        month_end_mkt = _safe_float(r.get("avg_month_end_hk_mktcap_hkd"), mkt)
        latest_mkt = _safe_float(r.get("latest_hk_mktcap_hkd"), mkt)
        turnover = _safe_float(r.get("total_turnover_hkd"), 0.0)
        avg_daily_to = _safe_float(r.get("avg_daily_turnover_hkd"), 0.0)
        cum_mkt_pct = _safe_float(r.get("cum_mktcap_pct"), 1.0)
        cum_to_pct = _safe_float(r.get("cum_turnover_pct"), 1.0)
        med_vel = _safe_float(r.get("median_monthly_velocity_pct"), np.nan)
        obs_days = _safe_float(r.get("trading_days"), 0.0)
        is_foreign_main_listed = sym in KNOWN_FOREIGN_MAIN_LISTED
        is_foreign_excluded = sym in FOREIGN_GGT_EXCLUDED
        turnover_183d = _load_turnover_183d(cfg["label"], sym, cutoff_dt) if is_wvr else None

        # 流动性补充测试判定（老股按考察期应有完整月数校验，防长期停牌老股伪装新股）
        if is_full_market:
            supp_to_pass = (not blocked) and (cum_to_pct <= SUPP_TURNOVER_CUM_PCT) and (turnover > 0)
        else:
            supp_to_pass = (not blocked) and (avg_daily_to >= FALLBACK_SUPP_DAILY_TURNOVER_HKD)

        exp_months = mkt_max_months if (_safe_bool(r.get("is_old_stock"), False) and mkt_max_months > 0) else None
        vel_info = _check_velocity_pass(
            r,
            supp_turnover_pass=supp_to_pass,
            is_constituent=in_ggt,
            expected_months=exp_months,
        )
        v_pass = vel_info["effective_pass"]
        v_ratio = vel_info["pass_ratio"]
        v_type = vel_info["pass_type"]

        vel_passed_list.append(v_pass)
        vel_ratio_list.append(v_ratio)
        vel_type_list.append(v_type)

        f_score = _calc_fundamental_score(r, is_18a_18c=is_18_special)
        fund_score_list.append(f_score)

        # 计算考察期进度与剩余交易日所需维持市值
        if obs_days > 0 and (obs_days + rem_trading_days) > 0:
            progress = obs_days / (obs_days + rem_trading_days)
        else:
            progress = 1.0 if rem_trading_days == 0 else 0.5

        target_mkt_for_req = (
            effective_out_threshold_hkd
            if in_ggt
            else (float(WVR_MIN_MKTCAP_HKD) if is_wvr else effective_in_threshold_hkd)
        )
        if rem_trading_days > 0 and obs_days > 0 and mkt > 0:
            req_rem_hkd = (
                target_mkt_for_req * (obs_days + rem_trading_days) - mkt * obs_days
            ) / rem_trading_days
            req_mktcap_rem_list.append(round(max(0.0, req_rem_hkd) / 1e8, 2))
        else:
            req_mktcap_rem_list.append(np.nan)

        # 现价相对均价动量（仅在仍有剩余交易日时生效，截算日当天自动归零）
        if rem_trading_days > 0 and mkt > 0 and latest_mkt > 0:
            spot_mom = max(-0.30, min(0.30, (latest_mkt - mkt) / mkt))
            mom_delta = (1.0 - progress) * spot_mom_w * spot_mom
        else:
            mom_delta = 0.0

        scored = score_stock_row(
            in_ggt=in_ggt,
            mkt=mkt,
            month_end_mkt=month_end_mkt,
            in_threshold_hkd=effective_in_threshold_hkd,
            out_threshold_hkd=effective_out_threshold_hkd,
            lm_threshold_hkd=hsci_lm_cutoff_hkd,
            is_full_market=is_full_market,
            cum_mkt_pct=cum_mkt_pct,
            is_wvr=is_wvr,
            is_ah=is_ah,
            is_ah_st=is_ah_st,
            is_18_special=is_18_special,
            is_secondary=_safe_bool(r.get("is_secondary_listing"), False),
            is_stapled=_safe_bool(r.get("is_stapled"), False),
            is_pf_issue=is_pf_issue,
            sfc_tier=str(r.get("sfc_tier", "none")),
            sfc_age_m=_safe_float(r.get("sfc_age_months"), np.nan),
            curr_susp=curr_susp,
            days_gap=days_gap,
            last_trade_date_str=str(r.get("last_trade_date", ""))[:10],
            zero_vol_ratio=zero_vol_ratio,
            susp_risk=susp_risk,
            severe_susp=severe_susp,
            vel_info=vel_info,
            turnover=turnover,
            f_score=f_score,
            list_date_val=r.get("list_date"),
            cutoff_dt=cutoff_dt,
            progress=progress,
            mom_delta=mom_delta,
            sec_type=str(r.get("sec_type", "")),
            issued_shares_total=_safe_float(r.get("issued_shares_total"), 0.0),
            issued_shares_hk=_safe_float(r.get("issued_shares_hk"), 0.0),
            is_foreign_main_listed=is_foreign_main_listed,
            is_foreign_excluded=is_foreign_excluded,
            turnover_183d=turnover_183d,
            review_effective_dt=cutoff_dt,
            symbol=sym,
        )
        in_prob_list.append(round(scored["in_prob"] * 100, 1))
        out_prob_list.append(round(scored["out_prob"] * 100, 1))
        pred_action_list.append(scored["action"])
        reason_list.append(scored["reason"])

    df["velocity_pass"] = vel_passed_list
    df["velocity_pass_ratio"] = vel_ratio_list
    df["velocity_pass_type"] = vel_type_list
    df["is_18a_18c"] = is_18a_18c_list
    df["fundamental_score"] = fund_score_list
    df["req_mktcap_rem_yi"] = req_mktcap_rem_list
    df["pred_in_prob_pct"] = in_prob_list
    df["pred_out_prob_pct"] = out_prob_list
    df["pred_category"] = pred_action_list
    df["pred_reason"] = reason_list

    # 4. 导出多 Sheet Excel 报告（保持既有 Sheet 名称与核心列完全兼容）
    out_xlsx = OUTPUT_DIR / f"港股通预测报告_{cfg['label']}.xlsx"
    summary_df = pd.DataFrame(
        [
            {"指标": "考察期标签", "数值": cfg["label"]},
            {"指标": "考察区间", "数值": f"{cfg['start_date']} ~ {cfg['end_date']}"},
            {"指标": "测算基准日 / 预计剩余交易日", "数值": f"{ref_date_str} / 约 {rem_trading_days} 个交易日"},
            {"指标": "预计公布/生效时间", "数值": f"{cfg['expected_announce']} / {cfg['expected_effective']}"},
            {
                "指标": "运行模式",
                "数值": "全市场动态测算" if is_full_market else "抽样试跑（采用2026_1231实证锚定门槛）",
            },
            {
                "指标": "HSCI 主市值口径",
                "数值": "12个月月末平均市值（敏感性对比，非当前官方主口径）"
                if _MKT_BASIS_MONTH_END
                else "非停牌交易日日均市值（官方 2024_1231 起）",
            },
            {"指标": "交易所小型股硬门槛口径", "数值": "12个月月末平均市值（50亿纳入 / 40亿调出）"},
            {"指标": "选股池样本总数", "数值": len(df)},
            {"指标": "现行港股通样本数", "数值": int(df["in_current_ggt"].apply(_safe_bool).sum())},
            {"指标": "动态 94% 纳入市值线（亿港元）", "数值": round(effective_in_threshold_hkd / 1e8, 2)},
            {"指标": "动态 96% 保留市值线（亿港元）", "数值": round(effective_out_threshold_hkd / 1e8, 2)},
            {
                "指标": "历次实证参考区间(2023-2026，亿港元)",
                "数值": f"纳入 {HISTORICAL_THRESHOLD_BANDS['2023_2026_in_yi']} / 剔除 {HISTORICAL_THRESHOLD_BANDS['2023_2026_out_yi']}",
            },
            {
                "指标": "Layer2 纳入权重(市值/换手/停牌/基本面)",
                "数值": f"{round(w_in['mktcap']*100)}% / {round(w_in['velocity']*100)}% / {round(w_in['suspension']*100)}% / {round(w_in['fundamental']*100)}%",
            },
            {
                "指标": "Layer2 调出权重(市值/换手/停牌/基本面)",
                "数值": f"{round(w_out['mktcap']*100)}% / {round(w_out['velocity']*100)}% / {round(w_out['suspension']*100)}% / {round(w_out['fundamental']*100)}%",
            },
            {"指标": "高概率新纳入家数", "数值": int(df["pred_category"].str.startswith("高概率新纳入").sum())},
            {"指标": "高概率调出预警家数", "数值": int(df["pred_category"].str.startswith("高概率调出").sum())},
            {"指标": "边缘博弈观察家数", "数值": int(df["pred_category"].str.startswith("边缘博弈").sum())},
            {"指标": "合规排雷家数", "数值": int(df["compliance_block"].sum())},
        ]
    )

    display_cols = [
        "symbol",
        "name_display",
        "in_current_ggt",
        "pred_category",
        "pred_in_prob_pct",
        "pred_out_prob_pct",
        "mktcap_hkd_yi",
        "avg_month_end_hk_mktcap_yi",
        "req_mktcap_rem_yi",
        "cum_mktcap_pct",
        "velocity_pass",
        "velocity_pass_type",
        "velocity_pass_months_12m",
        "months_observed",
        "median_monthly_velocity_pct",
        "is_18a_18c",
        "fundamental_score",
        "revenue_yoy_pct",
        "holder_profit_yoy_pct",
        "roe_pct",
        "pe_ttm",
        "pb",
        "div_yield_ttm_pct",
        "sec_type",
        "list_date",
        "sfc_high_conc_flag",
        "pred_reason",
    ]
    display_cols = [c for c in display_cols if c in df.columns]

    rename_cn = {
        "symbol": "代码",
        "name_display": "简称",
        "in_current_ggt": "现行港股通",
        "pred_category": "预测分类",
        "pred_in_prob_pct": "纳入概率(%)",
        "pred_out_prob_pct": "调出概率(%)",
        "mktcap_hkd_yi": _MKT_COL_CN,
        "avg_month_end_hk_mktcap_yi": "12个月月末平均市值(亿港元)",
        "req_mktcap_rem_yi": "剩余交易日需维持市值(亿港元)",
        "cum_mktcap_pct": "累计市值占比",
        "velocity_pass": "换手率达标",
        "velocity_pass_type": "流动性判定口径",
        "velocity_pass_months_12m": "换手达标月数",
        "months_observed": "观测月数",
        "median_monthly_velocity_pct": "月换手率中位数(%)",
        "is_18a_18c": "18A/18C豁免盈利",
        "fundamental_score": "财报基本面得分(0-100)",
        "revenue_yoy_pct": "营收同比(%)",
        "holder_profit_yoy_pct": "归母净利同比(%)",
        "roe_pct": "ROE(%)",
        "pe_ttm": "PE(TTM)",
        "pb": "PB",
        "div_yield_ttm_pct": "股息率(%)",
        "sec_type": "证券类型",
        "list_date": "上市日期",
        "sfc_high_conc_flag": "SFC股权高度集中",
        "pred_reason": "核心判定依据",
    }

    df_view = df[display_cols].rename(columns=rename_cn)

    high_in = df_view[df_view["预测分类"].str.startswith("高概率新纳入")].sort_values(
        ["纳入概率(%)", _MKT_COL_CN], ascending=False
    )
    high_out = df_view[df_view["预测分类"].str.startswith("高概率调出")].sort_values(
        ["调出概率(%)", _MKT_COL_CN], ascending=[False, True]
    )
    borderline = df_view[df_view["预测分类"].str.startswith("边缘博弈")].sort_values(
        ["纳入概率(%)", "调出概率(%)"], ascending=False
    )
    blocked_df = df_view[
        df["compliance_block"].values
        | df_view["预测分类"].str.contains("排雷|合规")
    ]

    target_xlsx = out_xlsx
    try:
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="预测摘要与动态门槛", index=False)
            high_in.to_excel(writer, sheet_name="高概率新纳入", index=False)
            high_out.to_excel(writer, sheet_name="高概率调出预警", index=False)
            borderline.to_excel(writer, sheet_name="边缘博弈观察池", index=False)
            blocked_df.to_excel(writer, sheet_name="合规排雷清单", index=False)
            df_view.sort_values(_MKT_COL_CN, ascending=False).to_excel(
                writer, sheet_name="全量明细表", index=False
            )
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_xlsx = out_xlsx.with_name(f"{out_xlsx.stem}_{ts}{out_xlsx.suffix}")
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="预测摘要与动态门槛", index=False)
            high_in.to_excel(writer, sheet_name="高概率新纳入", index=False)
            high_out.to_excel(writer, sheet_name="高概率调出预警", index=False)
            borderline.to_excel(writer, sheet_name="边缘博弈观察池", index=False)
            blocked_df.to_excel(writer, sheet_name="合规排雷清单", index=False)
            df_view.sort_values(_MKT_COL_CN, ascending=False).to_excel(
                writer, sheet_name="全量明细表", index=False
            )
        print(f"[警告] 原文件被 Excel 占用，已自动回退保存至：{target_xlsx}")

    print(f"[完成] 港股通预测报告已导出至：{target_xlsx}")
    print(summary_df.to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行港股通纳入/调出概率预测模型")
    parser.add_argument("--review", default=DEFAULT_REVIEW, choices=list(REVIEW_PRESETS.keys()))
    args = parser.parse_args()
    run_prediction(review_key=args.review)
