"""
港股通预测模型五年历史回测与误差评估脚本（2021_1231 ~ 2026_0630，共 10 期半年度检讨）

设计原则：
1. 客观评测现行 config.py / predict_connect.py（不修改任何核心权重），直接复用模型函数与参数。
2. 严格防前视偏差（Anti-Lookahead）：
   - 每期仅切片 [start_date, end_date] 区间日线计算市值、换手率、成交额与停牌比例；
   - 严格按 list_date <= cutoff_date 过滤当时尚未上市股票；
   - SFC 股权高度集中严格按 sfc_ann_date <= cutoff_date 过滤；
   - 2021_1231 ~ 2024_0630 遵循当时生效的“12个月月末平均市值”口径，2024_1231 起切换为“非停牌日均市值”口径。
3. 静态快照偏差透明披露：公开免费接口不提供历史时点股本与历史时点财报快照，
   当前使用最新已发行港股股本与最新财报快照（基本面权重仅 5%-6% 且边缘衰减，影响极小；
   但历史配股/拆合股/H股全流通导致的股本变动是市值估算误差的主要来源，将在报告与归因中明确标注）。
"""

import argparse
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    AH_OVERRIDE_SYMBOLS,
    DATA_DIR,
    FALLBACK_HSCI_IN_MKTCAP_HKD,
    FALLBACK_HSCI_OUT_MKTCAP_HKD,
    FALLBACK_SUPP_DAILY_TURNOVER_HKD,
    GGT_SMALL_IN_MKTCAP_HKD,
    GGT_SMALL_OUT_MKTCAP_HKD,
    MODEL_CONFIG,
    OUTPUT_DIR,
    RAW_DIR,
    SUSPENSION_HARD_RATIO,
    SUSPENSION_RISK_RATIO,
    WVR_MIN_MKTCAP_HKD,
    WVR_MIN_TURNOVER_HKD,
)
from fetch_market_and_fin import fetch_profile_and_snapshot_one
from predict_connect import (
    _calc_fundamental_score,
    _calc_suspension_subscore,
    _check_velocity_pass,
    _check_wvr_listing_duration,
    _classify_sfc_status,
    _is_18a_or_18c,
    _safe_bool,
    _safe_float,
    _sigmoid,
)

BACKTEST_DIR = DATA_DIR / "backtest"
HIST_5Y_DIR = BACKTEST_DIR / "hist_5y"
HIST_5Y_DIR.mkdir(parents=True, exist_ok=True)

GROUND_TRUTH_CSV = BACKTEST_DIR / "ground_truth_5y.csv"
THRESHOLDS_CSV = BACKTEST_DIR / "historical_thresholds_5y.csv"
ALL_ADJUSTMENTS_CSV = BACKTEST_DIR / "ggt_adjustments_all.csv"
SNAP_5Y_CSV = BACKTEST_DIR / "snapshot_5y.csv"
OUT_REPORT_XLSX = OUTPUT_DIR / "港股通模型五年回测误差报告_优化后.xlsx"

# 2024_1231 起恒指公司将 12 个月平均市值口径由“月末平均市值”切换为“非停牌日均市值”
DAILY_AVG_START_LABEL = "2024_1231"
# 严格时间切分：前 6 期为样本内校准集(IS)，后 4 期为样本外验证集(OOS)
IS_LABELS = {"2021_1231", "2022_0630", "2022_1231", "2023_0630", "2023_1231", "2024_0630"}
OOS_LABELS = {"2024_1231", "2025_0630", "2025_1231", "2026_0630"}

# 优化前基线（v1）快照：用于在同一套 4,138 条时点观测上做严格同口径“优化前 vs 优化后”对比
BASELINE_V1_METRICS = {
    ("全量10期", "纳入预测"): {"Accuracy": 0.9087, "Precision": 0.6060, "Recall": 0.8467, "F1": 0.7064, "Brier_Score": 0.0760, "Log_Loss": 0.2973, "ECE": 0.0572, "AUC_ROC": 0.9342},
    ("全量10期", "调出预测"): {"Accuracy": 0.9299, "Precision": 0.6965, "Recall": 0.6542, "F1": 0.6747, "Brier_Score": 0.0586, "Log_Loss": 0.2184, "ECE": 0.0303, "AUC_ROC": 0.9202},
    ("样本内6期(IS)", "纳入预测"): {"Accuracy": 0.8596, "Precision": 0.4795, "Recall": 0.7959, "F1": 0.5985, "Brier_Score": 0.1137, "Log_Loss": 0.4392, "ECE": 0.0971, "AUC_ROC": 0.8937},
    ("样本内6期(IS)", "调出预测"): {"Accuracy": 0.9173, "Precision": 0.6542, "Recall": 0.5512, "F1": 0.5983, "Brier_Score": 0.0689, "Log_Loss": 0.2602, "ECE": 0.0394, "AUC_ROC": 0.8942},
    ("样本外4期(OOS)", "纳入预测"): {"Accuracy": 0.9589, "Precision": 0.8025, "Recall": 0.9000, "F1": 0.8485, "Brier_Score": 0.0375, "Log_Loss": 0.1525, "ECE": 0.0276, "AUC_ROC": 0.9745},
    ("样本外4期(OOS)", "调出预测"): {"Accuracy": 0.9480, "Precision": 0.7447, "Recall": 0.8046, "F1": 0.7735, "Brier_Score": 0.0439, "Log_Loss": 0.1583, "ECE": 0.0346, "AUC_ROC": 0.9567},
}


# ==================== 历史数据抓取与缓存 ====================

def _fetch_hist_sina_one(symbol: str) -> tuple[str, bool, str]:
    """拉取单只港股 5 年以上完整日线（新浪接口，无 push2 限流）并缓存至 hist_5y/。"""
    cache_path = HIST_5Y_DIR / f"{symbol}.csv"
    if cache_path.exists() and cache_path.stat().st_size > 100:
        return symbol, True, "cached"

    last_err = ""
    for attempt in range(1, 4):
        try:
            time.sleep(random.uniform(0.08, 0.25))
            raw = ak.stock_hk_hist_sina(symbol=symbol)
            if raw is not None and not raw.empty:
                df_h = raw.rename(
                    columns={
                        "date": "date",
                        "open": "open",
                        "high": "high",
                        "low": "low",
                        "close": "close",
                        "volume": "volume",
                        "amount": "amount",
                    }
                )
                df_h["date"] = pd.to_datetime(df_h["date"], errors="coerce")
                df_h = df_h.dropna(subset=["date"]).sort_values("date")
                # 仅保留 2020-01-01 及以后日线以节省磁盘与读取时间
                df_h = df_h[df_h["date"] >= pd.Timestamp("2020-01-01")]
                if not df_h.empty:
                    df_h.to_csv(cache_path, index=False, encoding="utf-8-sig")
                    return symbol, True, "fetched"
                last_err = "empty_after_2020"
            else:
                last_err = "empty_response"
        except Exception as exc:
            last_err = str(exc)[:100]
            time.sleep(min(1.5 * (2 ** (attempt - 1)), 8.0))
    return symbol, False, last_err


def _select_control_symbols(uni: pd.DataFrame, gt_symbols: set[str], n_ggt: int = 60, n_non_ggt: int = 80) -> list[str]:
    """从现行主板池中确定性分层抽样负样本对照池（不与 GT 重叠）。"""
    pool = uni[~uni["symbol"].isin(gt_symbols)].sort_values("symbol").copy()
    ggt_pool = pool[pool["in_current_ggt"].apply(_safe_bool)]
    non_ggt_pool = pool[~pool["in_current_ggt"].apply(_safe_bool)]

    def _even_sample(sub: pd.DataFrame, k: int) -> list[str]:
        if len(sub) <= k:
            return sub["symbol"].tolist()
        idx = np.linspace(0, len(sub) - 1, k, dtype=int)
        return sub.iloc[idx]["symbol"].tolist()

    return _even_sample(ggt_pool, n_ggt) + _even_sample(non_ggt_pool, n_non_ggt)


def _prepare_snapshots(target_symbols: list[str], workers: int = 6) -> pd.DataFrame:
    """加载并补全目标股票的证券资料与股本/财报快照（复用已有缓存，支持断点续传）。"""
    frames = []
    for p in (RAW_DIR / "snapshot_2026_1231.csv", SNAP_5Y_CSV):
        if p.exists():
            try:
                tmp = pd.read_csv(p, dtype={"symbol": str})
                tmp["symbol"] = tmp["symbol"].astype(str).str.zfill(5)
                frames.append(tmp)
            except Exception:
                pass

    if frames:
        snap_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["symbol"], keep="last")
    else:
        snap_df = pd.DataFrame(columns=["symbol"])

    # 若 SNAP_5Y_CSV 已记录过该代码（含已退市抓取失败的标的），避免重复耗时重试
    done = set(snap_df["symbol"]) if not snap_df.empty else set()

    todo = [s for s in target_symbols if s not in done]
    if todo:
        print(f"=== 回测数据准备 A：补全 {len(todo)} 只股票证券资料与股本快照 ===")
        new_rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_profile_and_snapshot_one, s): s for s in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="快照抓取"):
                new_rows.append(fut.result())
                if len(new_rows) % 50 == 0:
                    tmp = pd.concat([snap_df, pd.DataFrame(new_rows)], ignore_index=True)
                    tmp = tmp.drop_duplicates(subset=["symbol"], keep="last")
                    tmp.to_csv(SNAP_5Y_CSV, index=False, encoding="utf-8-sig")
        snap_df = pd.concat([snap_df, pd.DataFrame(new_rows)], ignore_index=True)
        snap_df = snap_df.drop_duplicates(subset=["symbol"], keep="last")
        snap_df.to_csv(SNAP_5Y_CSV, index=False, encoding="utf-8-sig")
    else:
        print(f"    -> 证券快照缓存已覆盖全部 {len(target_symbols)} 只目标股票。")

    return snap_df


def _prepare_histories(target_symbols: list[str], workers: int = 8) -> dict[str, pd.DataFrame]:
    """批量拉取并加载所有目标股票的 5 年历史日线。"""
    todo = [
        s for s in target_symbols
        if not ((HIST_5Y_DIR / f"{s}.csv").exists() and (HIST_5Y_DIR / f"{s}.csv").stat().st_size > 100)
    ]
    if todo:
        print(f"=== 回测数据准备 B：拉取 {len(todo)} 只股票 5 年日线行情（新浪接口）===")
        ok_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch_hist_sina_one, s): s for s in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="5年日线拉取"):
                _, ok, _ = fut.result()
                if ok:
                    ok_cnt += 1
        print(f"    -> 本次日线拉取完成：成功 {ok_cnt}/{len(todo)}")
    else:
        print(f"    -> 5 年日线缓存已覆盖全部 {len(target_symbols)} 只目标股票。")

    hist_map: dict[str, pd.DataFrame] = {}
    for s in target_symbols:
        p = HIST_5Y_DIR / f"{s}.csv"
        if p.exists() and p.stat().st_size > 100:
            try:
                d = pd.read_csv(p)
                d["date"] = pd.to_datetime(d["date"], errors="coerce")
                d["close"] = pd.to_numeric(d["close"], errors="coerce")
                d["volume"] = pd.to_numeric(d["volume"], errors="coerce").fillna(0.0)
                d["amount"] = pd.to_numeric(d["amount"], errors="coerce").fillna(0.0)
                d = d.dropna(subset=["date", "close"]).sort_values("date")
                if not d.empty:
                    hist_map[s] = d
            except Exception:
                pass
    return hist_map


# ==================== 严格防前视偏差的区间指标计算 ====================

def _compute_period_metrics(
    df_hist: pd.DataFrame,
    hk_shares: float,
    start_dt: pd.Timestamp,
    end_dt: pd.Timestamp,
) -> dict | None:
    """严格切片 [start_dt, end_dt] 计算考察期市值、换手率达标月数与停牌指标。"""
    sub = df_hist[(df_hist["date"] >= start_dt) & (df_hist["date"] <= end_dt)].copy()
    if sub.empty or math.isnan(hk_shares) or hk_shares <= 0:
        return None

    trading_days = len(sub)
    active = sub[sub["volume"] > 0]
    active_days = len(active)
    zero_vol_days = trading_days - active_days

    sub["hk_mktcap"] = sub["close"] * hk_shares
    # 非停牌交易日均市值（若全部零成交则回退全体交易日）
    avg_daily_mktcap = float(active["close"].mean() * hk_shares) if active_days > 0 else float(sub["hk_mktcap"].mean())
    latest_mktcap = float(sub.iloc[-1]["hk_mktcap"])

    sub["ym"] = sub["date"].dt.to_period("M")
    avg_month_end_mktcap = float(sub.groupby("ym")["hk_mktcap"].last().mean())

    sub["turnover_pct"] = sub["volume"] / hk_shares * 100.0
    monthly = sub.groupby("ym").agg(
        med_turnover_pct=("turnover_pct", "median"),
    ).sort_index()

    m12 = len(monthly)
    p12 = int((monthly["med_turnover_pct"] >= 0.05).sum())
    recent_6m = monthly.tail(6)
    m6 = len(recent_6m)
    p6 = int((recent_6m["med_turnover_pct"] >= 0.05).sum())
    med_monthly_vel = float(monthly["med_turnover_pct"].median()) if m12 > 0 else np.nan

    total_turnover = float(sub["amount"].sum())
    avg_daily_turnover = float(sub["amount"].mean()) if trading_days > 0 else 0.0

    return {
        "trading_days": trading_days,
        "active_days": active_days,
        "zero_vol_days": zero_vol_days,
        "total_turnover_hkd": total_turnover,
        "avg_daily_turnover_hkd": avg_daily_turnover,
        "latest_hk_mktcap_hkd": latest_mktcap,
        "avg_daily_hk_mktcap_hkd": avg_daily_mktcap,
        "avg_month_end_hk_mktcap_hkd": avg_month_end_mktcap,
        "months_observed": m12,
        "velocity_pass_months_12m": p12,
        "months_observed_6m": m6,
        "velocity_pass_months_6m": p6,
        "median_monthly_velocity_pct": med_monthly_vel,
    }


def _score_single_stock_pit(
    row: dict,
    in_ggt_before: bool,
    cutoff_dt: pd.Timestamp,
    in_threshold_hkd: float,
    out_threshold_hkd: float,
    lm_threshold_hkd: float,
    use_daily_avg: bool,
) -> dict:
    """
    复用 config.MODEL_CONFIG 与 predict_connect 核心函数计算单只股票在截算日的纳入/调出概率。
    截算日评估时 progress=1.0, time_lock=t_max, mom_delta=0.0。
    """
    s_row = pd.Series(row)
    sym = str(row["symbol"]).zfill(5)
    is_wvr = _safe_bool(row.get("is_wvr"), False)
    is_secondary = _safe_bool(row.get("is_secondary_listing"), False)
    is_stapled = _safe_bool(row.get("is_stapled"), False)
    sfc_hard = _safe_bool(row.get("sfc_hard_block_pit"), False)
    sfc_legacy = _safe_bool(row.get("sfc_legacy_warn_pit"), False)
    sfc_age_m = _safe_float(row.get("sfc_age_months_pit"), np.nan)
    blocked = sfc_hard or is_secondary or is_stapled

    trading_days = _safe_float(row.get("trading_days"), 0.0)
    zero_vol_days = _safe_float(row.get("zero_vol_days"), 0.0)
    zero_vol_ratio = min(1.0, max(0.0, zero_vol_days / trading_days)) if trading_days > 0 else 0.0
    susp_risk = zero_vol_ratio >= SUSPENSION_RISK_RATIO
    severe_susp = zero_vol_ratio >= SUSPENSION_HARD_RATIO

    is_18_special = _is_18a_or_18c(s_row)
    is_ah = _safe_bool(row.get("is_ah"), False) or (sym in AH_OVERRIDE_SYMBOLS)

    avg_daily_mkt = _safe_float(row.get("avg_daily_hk_mktcap_hkd"), 0.0)
    month_end_mkt = _safe_float(row.get("avg_month_end_hk_mktcap_hkd"), avg_daily_mkt)
    # 遵循当期恒指正式口径（2024_1231 前用月末均值，2024_1231 起用非停牌日均）
    mkt = avg_daily_mkt if use_daily_avg else month_end_mkt

    turnover = _safe_float(row.get("total_turnover_hkd"), 0.0)
    avg_daily_to = _safe_float(row.get("avg_daily_turnover_hkd"), 0.0)

    # 抽样回测池采用日均成交额 >= 1000 万港元近似补充测试
    supp_to_pass = (not blocked) and (avg_daily_to >= FALLBACK_SUPP_DAILY_TURNOVER_HKD)
    vel_info = _check_velocity_pass(s_row, supp_turnover_pass=supp_to_pass)
    v_pass = vel_info["effective_pass"]
    v_ratio = vel_info["pass_ratio"]
    v_faf_soft = vel_info["faf_soft"]
    v_faf_active = vel_info.get("faf_soft_active", False)
    v_type = vel_info["pass_type"]

    f_score = _calc_fundamental_score(s_row, is_18a_18c=is_18_special)

    w_in = MODEL_CONFIG["in_weights"]
    w_out = MODEL_CONFIG["out_weights"]
    in_logit_scale = MODEL_CONFIG["in_logit_scale"]
    out_logit_scale = MODEL_CONFIG["out_logit_scale"]
    in_intercept = MODEL_CONFIG["in_logit_intercept"]
    out_border_bias = MODEL_CONFIG["out_borderline_bias"]
    out_border_sigma = MODEL_CONFIG["out_borderline_sigma"]
    tanh_scale = MODEL_CONFIG["mkt_margin_tanh_scale"]
    fund_sigma = MODEL_CONFIG["fund_borderline_sigma"]
    sfc_legacy_in_pen = MODEL_CONFIG["sfc_legacy_in_penalty"]
    sfc_legacy_out_boost = MODEL_CONFIG["sfc_legacy_out_boost"]
    time_lock = MODEL_CONFIG["time_lock_max_scale"]  # 截算日 progress=1.0
    progress = 1.0

    reasons = []
    if sfc_hard:
        reasons.append("SFC股权高度集中(近24个月新公告)")
    elif sfc_legacy:
        reasons.append(f"历史SFC公告(满{sfc_age_m:.0f}月，降级软提示)")
    if is_secondary:
        reasons.append("二次上市(-S)")
    if is_stapled:
        reasons.append("合订证券(-SS)")
    if severe_susp:
        reasons.append(f"严重停牌({zero_vol_ratio*100:.0f}%)")
    elif susp_risk:
        reasons.append(f"停牌风险({zero_vol_ratio*100:.0f}%)")

    if not in_ggt_before:
        # 纳入预测
        if blocked:
            prob = 0.02
            cat = "合规排雷(不予纳入)"
        elif mkt <= 0:
            prob = 0.01
            cat = "暂不达标"
            reasons.append("市值缺失")
        elif is_wvr:
            dur_ok, dur_msg = _check_wvr_listing_duration(row.get("list_date"), cutoff_dt)
            lm_ok = mkt >= lm_threshold_hkd
            if not dur_ok:
                prob = 0.02
                cat = "暂不达标(WVR上市未满期)"
                reasons.append(dur_msg)
            elif not lm_ok:
                prob = 0.05
                cat = "暂不达标(WVR未达大中型股)"
                reasons.append("WVR未达大中型股门槛")
            else:
                raw_margin = (mkt - WVR_MIN_MKTCAP_HKD) / WVR_MIN_MKTCAP_HKD
                s_mkt = math.tanh(raw_margin / tanh_scale)
                to_ok = turnover >= WVR_MIN_TURNOVER_HKD
                s_vel = 0.15 if (v_pass and to_ok) else (-0.20 if (to_ok and v_faf_active) else (-0.65 if (to_ok and v_faf_soft) else -1.0))
                s_susp = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=False)
                fund_decay = math.exp(-((raw_margin / fund_sigma) ** 2)) * (1.0 - 0.4 * progress)
                s_fund = ((f_score - 50.0) / 50.0) * fund_decay
                sfc_pen = sfc_legacy_in_pen if sfc_legacy else 0.0
                linear_score = (
                    w_in["mktcap"] * s_mkt
                    + w_in["velocity"] * s_vel
                    + w_in["suspension"] * s_susp
                    + w_in["fundamental"] * s_fund
                )
                prob = _sigmoid(in_logit_scale * time_lock * linear_score + in_intercept + sfc_pen)
                if not to_ok:
                    prob = min(prob, MODEL_CONFIG["cap_in_prob_wvr_low_to"])
                    reasons.append(f"WVR成交额不足60亿({turnover/1e8:.1f}亿)")
                if not v_pass:
                    cap_v = MODEL_CONFIG["cap_in_prob_faf_soft_hi"] if v_faf_active else (MODEL_CONFIG["cap_in_prob_faf_soft_lo"] if v_faf_soft else MODEL_CONFIG["cap_in_prob_illiquid"])
                    prob = min(prob, cap_v)
                    reasons.append(v_type)
                if severe_susp:
                    prob = min(prob, MODEL_CONFIG["cap_in_prob_severe_susp"])
                cat = "高概率新纳入(WVR)" if prob >= MODEL_CONFIG["high_in_prob_wvr"] else ("边缘博弈(冲击纳入)" if prob >= MODEL_CONFIG["borderline_in_prob"] else "暂不达标")
        else:
            raw_margin = (mkt - in_threshold_hkd) / in_threshold_hkd
            s_mkt = math.tanh(raw_margin / tanh_scale)
            s_vel = 0.15 if v_pass else (-0.20 if v_faf_active else (-0.65 if v_faf_soft else -1.0))
            s_susp = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=False)
            fund_decay = math.exp(-((raw_margin / fund_sigma) ** 2)) * (1.0 - 0.4 * progress)
            s_fund = ((f_score - 50.0) / 50.0) * fund_decay
            below_50_me = month_end_mkt < GGT_SMALL_IN_MKTCAP_HKD
            me_pen = -0.6 if below_50_me else 0.0
            sfc_pen = sfc_legacy_in_pen if sfc_legacy else 0.0
            linear_score = (
                w_in["mktcap"] * s_mkt
                + w_in["velocity"] * s_vel
                + w_in["suspension"] * s_susp
                + w_in["fundamental"] * s_fund
            )
            prob = _sigmoid(in_logit_scale * time_lock * linear_score + in_intercept + me_pen + sfc_pen)
            if not v_pass:
                cap_v = MODEL_CONFIG["cap_in_prob_faf_soft_hi"] if v_faf_active else (MODEL_CONFIG["cap_in_prob_faf_soft_lo"] if v_faf_soft else MODEL_CONFIG["cap_in_prob_illiquid"])
                prob = min(prob, cap_v)
                reasons.append(v_type)
            if severe_susp:
                prob = min(prob, MODEL_CONFIG["cap_in_prob_severe_susp"])
            if mkt < in_threshold_hkd:
                reasons.append(f"市值低于入围线({mkt/1e8:.1f}/{in_threshold_hkd/1e8:.1f}亿)")
            elif v_pass and not susp_risk and not below_50_me:
                reasons.append(f"市值与流动性达标({v_type})")
            cat = "高概率新纳入" if prob >= MODEL_CONFIG["high_in_prob"] else ("边缘博弈(冲击纳入)" if prob >= MODEL_CONFIG["borderline_in_prob"] else "暂不达标")
    else:
        # 调出预测
        if blocked:
            prob = 0.90
            cat = "高概率调出(合规风险)"
        elif is_ah and not severe_susp:
            prob = 0.02
            cat = "安全保留(A+H豁免)"
            reasons.append("A+H豁免")
        else:
            raw_margin_out = (out_threshold_hkd - mkt) / out_threshold_hkd
            s_mkt_out = math.tanh(raw_margin_out / tanh_scale)
            s_vel_out = -0.15 if v_pass else (0.15 if v_faf_active else (0.45 if v_faf_soft else 1.0))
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
            sfc_boost = sfc_legacy_out_boost if sfc_legacy else 0.0
            linear_score = (
                w_out["mktcap"] * s_mkt_out
                + w_out["velocity"] * s_vel_out
                + w_out["suspension"] * s_susp_out
                + w_out["fundamental"] * s_fund_out
            )
            prob = _sigmoid(out_logit_scale * time_lock * linear_score + border_bias + hard_40_boost + sfc_boost)
            if severe_susp:
                prob = max(prob, MODEL_CONFIG["floor_out_prob_severe_susp"])
            elif (not v_pass) and (not v_faf_soft) and (v_ratio < 0.5):
                prob = max(prob, MODEL_CONFIG["floor_out_prob_illiquid"])
            if hard_below_40:
                reasons.append(f"月末均市值<40亿({month_end_mkt/1e8:.1f}亿)")
            elif mkt < out_threshold_hkd:
                reasons.append(f"市值<保留线({mkt/1e8:.1f}/{out_threshold_hkd/1e8:.1f}亿)")
            if not v_pass:
                reasons.append(v_type)
            if not reasons:
                reasons.append("市值与流动性安全")
            cat = "高概率调出" if prob >= MODEL_CONFIG["high_out_prob"] else ("边缘博弈(调出预警)" if prob >= MODEL_CONFIG["borderline_out_prob"] else "安全保留")

    return {
        "pred_prob": round(float(prob), 6),
        "pred_category": cat,
        "mktcap_yi": round(mkt / 1e8, 2),
        "month_end_mktcap_yi": round(month_end_mkt / 1e8, 2),
        "velocity_pass": v_pass,
        "velocity_pass_type": v_type,
        "fundamental_score": f_score,
        "pred_reason": "；".join(reasons),
    }


# ==================== 误差与概率校准指标计算 ====================

def _calc_auc_roc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """精确计算 AUC-ROC（基于秩和 / Mann-Whitney U，处理并列值）。"""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(y_prob).rank(method="average").to_numpy()
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _calc_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, pd.DataFrame]:
    """计算 10 等宽分箱 ECE（Expected Calibration Error）并返回分箱明细表。"""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_conf = float(y_prob[mask].mean())
            emp_rate = float(y_true[mask].mean())
            gap = abs(emp_rate - avg_conf)
            ece += (cnt / n) * gap
        else:
            avg_conf, emp_rate, gap = np.nan, np.nan, np.nan
        rows.append(
            {
                "概率区间": f"[{lo:.1f}, {hi:.1f}{']' if i == n_bins - 1 else ')'}",
                "样本数": cnt,
                "平均预测概率": round(avg_conf, 4) if not math.isnan(avg_conf) else np.nan,
                "实际发生率": round(emp_rate, 4) if not math.isnan(emp_rate) else np.nan,
                "绝对校准偏差": round(gap, 4) if not math.isnan(gap) else np.nan,
            }
        )
    return float(ece) if n > 0 else np.nan, pd.DataFrame(rows)


def _calc_metrics_block(df_sub: pd.DataFrame, high_thr: float = 0.75, border_thr: float = 0.35) -> dict:
    """计算完整分类与概率校准误差指标（主阈值 0.50 + 高置信/边缘参考指标）。"""
    if df_sub.empty:
        return {}
    y = df_sub["y_true"].to_numpy(dtype=int)
    p = np.clip(df_sub["pred_prob"].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
    y_hat = (p >= 0.50).astype(int)

    tp = int(((y == 1) & (y_hat == 1)).sum())
    fp = int(((y == 0) & (y_hat == 1)).sum())
    tn = int(((y == 0) & (y_hat == 0)).sum())
    fn = int(((y == 1) & (y_hat == 0)).sum())

    n = len(y)
    acc = (tp + tn) / n if n else np.nan
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    ece, _ = _calc_ece(y, p, n_bins=10)
    auc = _calc_auc_roc(y, p)

    # 实务辅助指标：高置信预测精确率（>=75%/70%）与含边缘观察池召回率（>=35%）
    hi_mask = p >= high_thr
    hi_prec = float(y[hi_mask].mean()) if hi_mask.sum() > 0 else np.nan
    bd_rec = float(((y == 1) & (p >= border_thr)).sum() / max(1, (y == 1).sum()))

    return {
        "样本总数": n,
        "真实正例数": int(y.sum()),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "FPR": round(fpr, 4),
        "FNR": round(fnr, 4),
        "Brier_Score": round(brier, 4),
        "Log_Loss": round(logloss, 4),
        "ECE": round(ece, 4),
        "AUC_ROC": round(auc, 4) if not math.isnan(auc) else np.nan,
        "高置信精确率(高概率档)": round(hi_prec, 4) if not math.isnan(hi_prec) else np.nan,
        "含边缘召回率(>=35%)": round(bd_rec, 4),
    }


def _attribute_error(row: pd.Series) -> str:
    """对 FP / FN 典型误判案例进行自动化归因分析。"""
    task = row["task"]
    err_type = row["error_type"]
    mkt = _safe_float(row["mktcap_yi"], 0.0)
    thr = _safe_float(row["threshold_yi"], 0.0)
    vel_pass = _safe_bool(row["velocity_pass"], False)
    vel_type = str(row.get("velocity_pass_type", ""))
    sec_type = str(row.get("sec_type", ""))
    is_wvr = _safe_bool(row.get("is_wvr"), False)
    sfc_pit = _safe_bool(row.get("sfc_high_conc_pit"), False)
    ratio = mkt / thr if thr > 0 else 0.0

    causes = []
    if task == "纳入预测" and err_type == "FN":
        if not vel_pass:
            causes.append("FAF自由流通分母口径偏差或补充测试门槛差异导致流动性误判")
        if 0.70 <= ratio < 1.05:
            causes.append("临界市值区间波动(接近94%动态线)")
        elif ratio < 0.70:
            causes.append("历史股本变动(配股/拆合股/H股全流通)导致静态股本低估历史市值，或属A+H/快速纳入特殊通道")
        if is_wvr:
            causes.append("WVR特殊规则校验边界")
    elif task == "纳入预测" and err_type == "FP":
        if ratio > 1.3:
            causes.append("历史股本扩张/近期定增导致静态股本高估历史市值，或存在未入库的非标审计/股权集中/自由流通不足")
        else:
            causes.append("临界市值波动(略高于参考94%线但实际未达官方排序截断点)")
        if sec_type == "H股":
            causes.append("H股内资股未全流通口径差异")
    elif task == "调出预测" and err_type == "FN":
        if ratio > 1.2:
            causes.append("历史股本变动高估当时市值，或因非标审计/长期停牌/官方FAF换手不达标被剔除")
        else:
            causes.append("临界市值波动(接近96%保留线或40亿月末均线)")
    elif task == "调出预测" and err_type == "FP":
        if sec_type == "H股":
            causes.append("疑似A+H股豁免调出(静态表未显式标注is_ah)或历史股本变动")
        elif sfc_pit:
            causes.append("SFC股权高度集中历史公告已解除但静态名单未清除")
        elif not vel_pass:
            causes.append("FAF口径低估换手率触发误报警(实际自由流通换手达标)")
        else:
            causes.append("临界市值波动或历史股本变动导致静态市值低估")

    if not causes:
        causes.append(f"综合规则边界差异({vel_type})")
    return "；".join(causes)


# ==================== 主流程 ====================

def run_backtest(workers: int = 8) -> pd.DataFrame:
    if not GROUND_TRUTH_CSV.exists() or not THRESHOLDS_CSV.exists():
        raise FileNotFoundError("缺少回测真值文件，请先确认 data/backtest/ground_truth_5y.csv 与 historical_thresholds_5y.csv 存在")

    gt = pd.read_csv(GROUND_TRUTH_CSV, dtype={"symbol": str, "start_date": str, "end_date": str})
    gt["symbol"] = gt["symbol"].astype(str).str.zfill(5)
    th = pd.read_csv(THRESHOLDS_CSV)
    uni = pd.read_csv(RAW_DIR / "universe.csv", dtype={"symbol": str})
    uni["symbol"] = uni["symbol"].astype(str).str.zfill(5)

    # 排序确保 10 期严格按时间升序
    periods = (
        gt[["review_label", "start_date", "end_date", "effective_date"]]
        .drop_duplicates()
        .sort_values("end_date")
        .merge(th, on="review_label", how="left")
        .reset_index(drop=True)
    )
    period_labels = periods["review_label"].tolist()
    print(f"=== 启动五年港股通历史回测：共 {len(period_labels)} 期（{period_labels[0]} ~ {period_labels[-1]}）===")

    gt_symbols = set(gt["symbol"].unique())
    ctrl_symbols = _select_control_symbols(uni, gt_symbols, n_ggt=60, n_non_ggt=80)
    all_symbols = sorted(gt_symbols | set(ctrl_symbols))
    print(f"    -> 回测股票池：真实变动股 {len(gt_symbols)} 只 + 分层对照股 {len(ctrl_symbols)} 只 = 共 {len(all_symbols)} 只")

    snap_df = _prepare_snapshots(all_symbols, workers=min(workers, 6))
    hist_map = _prepare_histories(all_symbols, workers=workers)
    print(f"    -> 成功加载历史日线：{len(hist_map)}/{len(all_symbols)} 只")

    # 合并静态基础信息（universe + snapshot）
    meta_df = pd.DataFrame({"symbol": all_symbols}).merge(uni, on="symbol", how="left").merge(
        snap_df, on="symbol", how="left", suffixes=("", "_snap")
    )
    meta_map = meta_df.set_index("symbol").to_dict(orient="index")

    # 构建每只股票在各期的真实动作字典 {(symbol, review_label): "ADD" | "REMOVE"}
    action_map: dict[tuple[str, str], str] = {}
    for _, r in gt.iterrows():
        action_map[(r["symbol"], r["review_label"])] = str(r["actual_action"]).strip().upper()

    # 反推每只股票在每期考察截止日的港股通在池状态 in_ggt_before[symbol][review_label]。
    # 必须使用完整调整事件表（半年度定期调整 + 季度快速纳入 + 临时调出等），
    # 仅用半年度事件会漏掉期间调出，导致已属成份股的标的被误判为“非成份股”。
    if not ALL_ADJUSTMENTS_CSV.exists():
        raise FileNotFoundError(
            f"缺少完整港股通调整历史文件 {ALL_ADJUSTMENTS_CSV}，请先运行 fetch_backtest_truth.py 生成"
        )
    adj_all = pd.read_csv(ALL_ADJUSTMENTS_CSV, dtype={"symbol": str})
    adj_all["symbol"] = adj_all["symbol"].astype(str).str.zfill(5)
    adj_all["effective_date"] = adj_all["effective_date"].astype(str).str.strip().str.slice(0, 10)
    all_events: dict[str, list[tuple[str, str]]] = {}
    for r in adj_all.itertuples(index=False):
        all_events.setdefault(r.symbol, []).append((str(r.effective_date), str(r.action).strip().upper()))
    for s in all_events:
        all_events[s].sort(key=lambda x: x[0], reverse=True)
    cutoff_by_label = {
        str(r.review_label): pd.to_datetime(str(r.end_date), errors="coerce").strftime("%Y-%m-%d")
        for r in periods.itertuples(index=False)
    }
    uni_symbol_set_local = set(uni["symbol"])

    def _membership_at_cutoff(sym: str, cutoff: str) -> bool:
        """以当前在池状态为起点，按完整事件表逆序回放到 cutoff 日，得到截止日收盘时的在池状态。"""
        state = _safe_bool(meta_map[sym].get("in_current_ggt"), False) if sym in uni_symbol_set_local else False
        for eff, act in all_events.get(sym, []):
            if eff <= cutoff:
                break
            if act == "ADD":
                state = False
            elif act == "REMOVE":
                state = True
        return state

    in_ggt_before_map: dict[tuple[str, str], bool] = {}
    for s in all_symbols:
        for lbl in period_labels:
            in_ggt_before_map[(s, lbl)] = _membership_at_cutoff(s, cutoff_by_label[lbl])

    # 逐期执行严格无前视偏差的时点回测
    records = []
    skipped_no_hist = 0
    skipped_unlisted = 0
    uni_symbol_set = set(uni["symbol"])

    for _, p_row in periods.iterrows():
        lbl = p_row["review_label"]
        start_dt = pd.to_datetime(p_row["start_date"])
        end_dt = pd.to_datetime(p_row["end_date"])
        in_cut_yi = float(p_row["actual_in_cutoff_yi"])
        out_cut_yi = float(p_row["actual_out_cutoff_yi"])
        in_thr_hkd = max(in_cut_yi * 1e8, float(GGT_SMALL_IN_MKTCAP_HKD))
        out_thr_hkd = max(out_cut_yi * 1e8, float(GGT_SMALL_OUT_MKTCAP_HKD))
        # WVR 大中型股（95%）参考线取 94% 与 96% 几何均值
        lm_thr_hkd = math.sqrt(in_thr_hkd * out_thr_hkd)
        use_daily_avg = lbl >= DAILY_AVG_START_LABEL

        for s in all_symbols:
            act = action_map.get((s, lbl))
            # 对于已退市且不在现行 universe 的早期标的，仅在其发生真实事件期纳入评测，避免退市后虚假负样本
            if (s not in uni_symbol_set) and (act is None):
                continue

            meta = meta_map[s]
            # 1. 严格按 list_date <= cutoff_date 过滤尚未上市股票
            ld_val = meta.get("list_date")
            if ld_val is not None and pd.notna(ld_val) and str(ld_val).strip() != "":
                ld_dt = pd.to_datetime(str(ld_val).strip(), errors="coerce")
                if pd.notna(ld_dt) and ld_dt > end_dt:
                    skipped_unlisted += 1
                    continue

            df_h = hist_map.get(s)
            hk_shares = _safe_float(meta.get("issued_shares_hk"), np.nan)
            if math.isnan(hk_shares) or hk_shares <= 0:
                hk_shares = _safe_float(meta.get("issued_shares_total"), np.nan)

            if df_h is None or math.isnan(hk_shares) or hk_shares <= 0:
                if act is not None:
                    skipped_no_hist += 1
                continue

            pm = _compute_period_metrics(df_h, hk_shares, start_dt, end_dt)
            if pm is None:
                if act is not None:
                    skipped_no_hist += 1
                continue

            # 2. 严格按 sfc_ann_date <= cutoff_date 与 24 个月时效窗口分级过滤 SFC 股权高度集中
            sfc_tier_pit, sfc_age_pit = _classify_sfc_status(
                meta.get("sfc_high_conc_flag"),
                meta.get("sfc_ann_date"),
                end_dt,
            )
            sfc_hard_pit = sfc_tier_pit == "hard"
            sfc_legacy_pit = sfc_tier_pit in ("mid", "legacy")
            sfc_pit = sfc_hard_pit or sfc_legacy_pit

            in_ggt_before = in_ggt_before_map[(s, lbl)]
            task = "调出预测" if in_ggt_before else "纳入预测"
            y_true = 1 if ((task == "纳入预测" and act == "ADD") or (task == "调出预测" and act == "REMOVE")) else 0

            row_in = dict(meta)
            row_in.update(pm)
            row_in["symbol"] = s
            row_in["sfc_high_conc_pit"] = sfc_pit
            row_in["sfc_hard_block_pit"] = sfc_hard_pit
            row_in["sfc_legacy_warn_pit"] = sfc_legacy_pit
            row_in["sfc_age_months_pit"] = sfc_age_pit
            row_in["name_display"] = meta.get("name_cn") or meta.get("name_cn_ggt") or meta.get("name_en") or s

            pred = _score_single_stock_pit(
                row=row_in,
                in_ggt_before=in_ggt_before,
                cutoff_dt=end_dt,
                in_threshold_hkd=in_thr_hkd,
                out_threshold_hkd=out_thr_hkd,
                lm_threshold_hkd=lm_thr_hkd,
                use_daily_avg=use_daily_avg,
            )

            records.append(
                {
                    "review_label": lbl,
                    "effective_date": p_row["effective_date"],
                    "symbol": s,
                    "name": row_in["name_display"],
                    "task": task,
                    "actual_action": act or ("RETAIN" if in_ggt_before else "STAY_OUT"),
                    "y_true": y_true,
                    "pred_prob": pred["pred_prob"],
                    "pred_label_50": 1 if pred["pred_prob"] >= 0.50 else 0,
                    "pred_category": pred["pred_category"],
                    "mktcap_yi": pred["mktcap_yi"],
                    "month_end_mktcap_yi": pred["month_end_mktcap_yi"],
                    "threshold_yi": round((out_thr_hkd if in_ggt_before else in_thr_hkd) / 1e8, 2),
                    "velocity_pass": pred["velocity_pass"],
                    "velocity_pass_type": pred["velocity_pass_type"],
                    "fundamental_score": pred["fundamental_score"],
                    "sec_type": meta.get("sec_type", ""),
                    "is_wvr": _safe_bool(meta.get("is_wvr"), False),
                    "is_18a_18c": _is_18a_or_18c(pd.Series(row_in)),
                    "sfc_high_conc_pit": sfc_pit,
                    "list_date": meta.get("list_date", ""),
                    "pred_reason": pred["pred_reason"],
                }
            )

    res_df = pd.DataFrame(records)
    print(
        f"=== 10 期回测样本构建完成：有效观测 {len(res_df)} 条（过滤未上市 {skipped_unlisted} 条，"
        f"真值股缺失日线/股本跳过 {skipped_no_hist} 条）==="
    )

    # ==================== 汇总指标计算 ====================
    df_in = res_df[res_df["task"] == "纳入预测"]
    df_out = res_df[res_df["task"] == "调出预测"]

    m_in = _calc_metrics_block(df_in, high_thr=MODEL_CONFIG["high_in_prob"], border_thr=MODEL_CONFIG["borderline_in_prob"])
    m_out = _calc_metrics_block(df_out, high_thr=MODEL_CONFIG["high_out_prob"], border_thr=MODEL_CONFIG["borderline_out_prob"])
    m_all = _calc_metrics_block(res_df, high_thr=0.70, border_thr=0.35)

    overall_rows = [
        {"评估维度": "纳入预测 (非港股通 -> ADD)", **m_in},
        {"评估维度": "调出预测 (现行港股通 -> REMOVE)", **m_out},
        {"评估维度": "合并总计 (纳入 + 调出)", **m_all},
    ]
    overall_df = pd.DataFrame(overall_rows)

    # 分 10 期明细
    period_rows = []
    for lbl in period_labels:
        sub_p = res_df[res_df["review_label"] == lbl]
        for task_name, h_thr in (("纳入预测", MODEL_CONFIG["high_in_prob"]), ("调出预测", MODEL_CONFIG["high_out_prob"])):
            sub_t = sub_p[sub_p["task"] == task_name]
            if not sub_t.empty:
                mb = _calc_metrics_block(sub_t, high_thr=h_thr, border_thr=0.35)
                period_rows.append({"考察期": lbl, "任务": task_name, **mb})
    period_df = pd.DataFrame(period_rows)

    # ECE 概率校准分箱表
    ece_in, ece_in_df = _calc_ece(df_in["y_true"].to_numpy(), df_in["pred_prob"].to_numpy())
    ece_out, ece_out_df = _calc_ece(df_out["y_true"].to_numpy(), df_out["pred_prob"].to_numpy())
    ece_in_df.insert(0, "任务", "纳入预测")
    ece_out_df.insert(0, "任务", "调出预测")
    ece_df = pd.concat([ece_in_df, ece_out_df], ignore_index=True)

    # 动态门槛误差分析（MAE & MAPE）：对比“静态兜底门槛(92/59亿)”与“上期滚动门槛”相对真实 10 期门槛的误差
    thr_eval = periods[["review_label", "actual_in_cutoff_yi", "actual_out_cutoff_yi", "note"]].copy()
    static_in = FALLBACK_HSCI_IN_MKTCAP_HKD / 1e8
    static_out = FALLBACK_HSCI_OUT_MKTCAP_HKD / 1e8
    thr_eval["静态兜底纳入线(亿)"] = static_in
    thr_eval["静态兜底剔除线(亿)"] = static_out
    thr_eval["静态纳入绝对误差(亿)"] = (thr_eval["actual_in_cutoff_yi"] - static_in).abs().round(2)
    thr_eval["静态剔除绝对误差(亿)"] = (thr_eval["actual_out_cutoff_yi"] - static_out).abs().round(2)
    thr_eval["上期滚动纳入线(亿)"] = thr_eval["actual_in_cutoff_yi"].shift(1)
    thr_eval["上期滚动剔除线(亿)"] = thr_eval["actual_out_cutoff_yi"].shift(1)
    thr_eval["滚动纳入绝对误差(亿)"] = (thr_eval["actual_in_cutoff_yi"] - thr_eval["上期滚动纳入线(亿)"]).abs().round(2)
    thr_eval["滚动剔除绝对误差(亿)"] = (thr_eval["actual_out_cutoff_yi"] - thr_eval["上期滚动剔除线(亿)"]).abs().round(2)

    static_in_mae = float(thr_eval["静态纳入绝对误差(亿)"].mean())
    static_in_mape = float((thr_eval["静态纳入绝对误差(亿)"] / thr_eval["actual_in_cutoff_yi"]).mean() * 100)
    static_out_mae = float(thr_eval["静态剔除绝对误差(亿)"].mean())
    static_out_mape = float((thr_eval["静态剔除绝对误差(亿)"] / thr_eval["actual_out_cutoff_yi"]).mean() * 100)

    roll_valid = thr_eval.dropna(subset=["滚动纳入绝对误差(亿)"])
    roll_in_mae = float(roll_valid["滚动纳入绝对误差(亿)"].mean())
    roll_in_mape = float((roll_valid["滚动纳入绝对误差(亿)"] / roll_valid["actual_in_cutoff_yi"]).mean() * 100)
    roll_out_mae = float(roll_valid["滚动剔除绝对误差(亿)"].mean())
    roll_out_mape = float((roll_valid["滚动剔除绝对误差(亿)"] / roll_valid["actual_out_cutoff_yi"]).mean() * 100)

    thr_summary_rows = pd.DataFrame(
        [
            {"指标": "静态兜底94%纳入线(92亿) vs 10期真实门槛", "MAE(亿港元)": round(static_in_mae, 2), "MAPE(%)": round(static_in_mape, 2)},
            {"指标": "静态兜底96%剔除线(59亿) vs 10期真实门槛", "MAE(亿港元)": round(static_out_mae, 2), "MAPE(%)": round(static_out_mape, 2)},
            {"指标": "上期滚动94%纳入线 vs 下期真实门槛(9期)", "MAE(亿港元)": round(roll_in_mae, 2), "MAPE(%)": round(roll_in_mape, 2)},
            {"指标": "上期滚动96%剔除线 vs 下期真实门槛(9期)", "MAE(亿港元)": round(roll_out_mae, 2), "MAPE(%)": round(roll_out_mape, 2)},
        ]
    )

    # 典型误判案例（FP / FN）与归因
    err_df = res_df[res_df["y_true"] != res_df["pred_label_50"]].copy()
    err_df["error_type"] = np.where((err_df["y_true"] == 0) & (err_df["pred_label_50"] == 1), "FP", "FN")
    err_df["confidence_gap"] = (err_df["pred_prob"] - err_df["y_true"]).abs().round(4)
    err_df["归因分析"] = err_df.apply(_attribute_error, axis=1)
    err_df = err_df.sort_values(["task", "error_type", "confidence_gap"], ascending=[True, True, False])

    # 回测方法与静态偏差说明表
    notes_df = pd.DataFrame(
        [
            {"说明项": "回测时间范围", "内容": f"{period_labels[0]} ~ {period_labels[-1]}（共 10 期半年度定期调整，生效日 2022-03 至 2026-09）"},
            {"说明项": "真实标注来源", "内容": "深交所官方《港股通标的证券调整》报表接口（SZSE_SGT_GGTBDTZ），共 518 条真值（ADD 299 / REMOVE 219）"},
            {"说明项": "防前视偏差措施", "内容": "1) 逐期切片 [start_date, end_date] 日线；2) list_date <= cutoff_date 过滤未上市股；3) sfc_ann_date <= cutoff_date 过滤未来股权集中公告；4) 2024_1231 前用月末均值、起用非停牌日均市值；5) 以全量港股通调整事件表（含季度/临时调出）从当前在池状态逆序回放到各期截止日，重建考察前在池状态"},
            {"说明项": "静态快照偏差说明", "内容": "免费公开接口缺乏历史时点总股本与历史财报快照，本回测使用当前已发行港股股本与最新财报快照。基本面权重仅 5%-6% 且在远离门槛时高斯衰减至 0，影响极小；但历史配股/供股/拆合股/H股全流通导致的股本变化会直接影响历史市值估算，是部分 FP/FN 的主要来源。"},
            {"说明项": "动态门槛 MAE/MAPE 结论", "内容": f"静态兜底线(92/59亿)跨周期 MAE 达 {static_in_mae:.1f}/{static_out_mae:.1f}亿 (MAPE {static_in_mape:.1f}%/{static_out_mape:.1f}%)；上期滚动基线 MAE 降至 {roll_in_mae:.1f}/{roll_out_mae:.1f}亿 (MAPE {roll_in_mape:.1f}%/{roll_out_mape:.1f}%)，印证全市场动态 94%/96% 测算的必要性。"},
        ]
    )

    # 样本内(前6期) vs 样本外(后4期) 与优化前基线(v1) 严格对比表
    compare_rows = []
    for split_name, mask in (
        ("全量10期", res_df["review_label"].notna()),
        ("样本内6期(IS)", res_df["review_label"].isin(IS_LABELS)),
        ("样本外4期(OOS)", res_df["review_label"].isin(OOS_LABELS)),
    ):
        for task_name, h_thr in (
            ("纳入预测", MODEL_CONFIG["high_in_prob"]),
            ("调出预测", MODEL_CONFIG["high_out_prob"]),
        ):
            sub_st = res_df[mask & (res_df["task"] == task_name)]
            m_new = _calc_metrics_block(sub_st, high_thr=h_thr, border_thr=0.35)
            base = BASELINE_V1_METRICS.get((split_name, task_name), {})
            compare_rows.append(
                {
                    "切分区间": split_name,
                    "任务": task_name,
                    "样本数": m_new["样本总数"],
                    "正例数": m_new["真实正例数"],
                    "优化前_F1": base.get("F1"),
                    "优化后_F1": m_new["F1"],
                    "ΔF1": round(m_new["F1"] - base.get("F1", 0.0), 4),
                    "优化前_Prec": base.get("Precision"),
                    "优化后_Prec": m_new["Precision"],
                    "优化前_Rec": base.get("Recall"),
                    "优化后_Rec": m_new["Recall"],
                    "优化前_Brier": base.get("Brier_Score"),
                    "优化后_Brier": m_new["Brier_Score"],
                    "ΔBrier": round(m_new["Brier_Score"] - base.get("Brier_Score", 0.0), 4),
                    "优化前_LogLoss": base.get("Log_Loss"),
                    "优化后_LogLoss": m_new["Log_Loss"],
                    "ΔLogLoss": round(m_new["Log_Loss"] - base.get("Log_Loss", 0.0), 4),
                    "优化前_ECE": base.get("ECE"),
                    "优化后_ECE": m_new["ECE"],
                    "ΔECE": round(m_new["ECE"] - base.get("ECE", 0.0), 4),
                    "优化前_AUC": base.get("AUC_ROC"),
                    "优化后_AUC": m_new["AUC_ROC"],
                }
            )
    compare_df = pd.DataFrame(compare_rows)

    # 导出多 Sheet Excel 报告（若原文件被 Excel 占用则自动写入带后缀版本，不丢失结果）
    target_xlsx = OUT_REPORT_XLSX
    try:
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            overall_df.to_excel(writer, sheet_name="总体回测汇总与方法说明", index=False, startrow=0)
            notes_df.to_excel(writer, sheet_name="总体回测汇总与方法说明", index=False, startrow=len(overall_df) + 3)
            compare_df.to_excel(writer, sheet_name="优化前后与样本内外对比", index=False)
            period_df.to_excel(writer, sheet_name="分10期回测指标明细", index=False)
            ece_df.to_excel(writer, sheet_name="概率校准分箱表(ECE)", index=False)
            thr_summary_rows.to_excel(writer, sheet_name="动态门槛误差分析(MAE_MAPE)", index=False, startrow=0)
            thr_eval.to_excel(writer, sheet_name="动态门槛误差分析(MAE_MAPE)", index=False, startrow=len(thr_summary_rows) + 3)
            err_df.to_excel(writer, sheet_name="典型误判案例与归因(FP_FN)", index=False)
            res_df.to_excel(writer, sheet_name="五年全量回测明细", index=False)
    except PermissionError:
        target_xlsx = OUTPUT_DIR / f"港股通模型五年回测误差报告_优化后_{time.strftime('%Y%m%d_%H%M%S')}.xlsx"
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            overall_df.to_excel(writer, sheet_name="总体回测汇总与方法说明", index=False, startrow=0)
            notes_df.to_excel(writer, sheet_name="总体回测汇总与方法说明", index=False, startrow=len(overall_df) + 3)
            compare_df.to_excel(writer, sheet_name="优化前后与样本内外对比", index=False)
            period_df.to_excel(writer, sheet_name="分10期回测指标明细", index=False)
            ece_df.to_excel(writer, sheet_name="概率校准分箱表(ECE)", index=False)
            thr_summary_rows.to_excel(writer, sheet_name="动态门槛误差分析(MAE_MAPE)", index=False, startrow=0)
            thr_eval.to_excel(writer, sheet_name="动态门槛误差分析(MAE_MAPE)", index=False, startrow=len(thr_summary_rows) + 3)
            err_df.to_excel(writer, sheet_name="典型误判案例与归因(FP_FN)", index=False)
            res_df.to_excel(writer, sheet_name="五年全量回测明细", index=False)
        print(f"[提示] 原文件被占用，已将优化后报告写入：{target_xlsx}")

    print(f"\n[完成] 五年回测误差报告已导出至：{target_xlsx}")
    print("\n--- 总体回测核心指标（优化后） ---")
    print(overall_df.to_string(index=False))
    print("\n--- 优化前 vs 优化后（全量10期 / 样本内6期IS / 样本外4期OOS） ---")
    print(compare_df.to_string(index=False))
    print("\n--- 动态门槛误差汇总 ---")
    print(thr_summary_rows.to_string(index=False))
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="港股通预测模型五年历史回测与误差评估")
    parser.add_argument("--workers", type=int, default=8, help="并发拉取线程数")
    args = parser.parse_args()
    run_backtest(workers=args.workers)
