"""
港股通 331（6 月生效）与 930（12 月生效）季度快速纳入预测模型、近 5 年 10 期历史回测与最优阈值寻优。

核心规则（严格区别于 630/1231 半年度常规检讨）：
1. 对象过滤：仅限当季（Q1 对 331、Q3 对 930）港股主板新上市股票。
2. Layer 1 硬规则闸门：
   - A+H 股（走稳价期 + 10 交易日绿色通道，不走 331/930 季度快速纳入）→ 硬过滤；
   - WVR 同股不同权（`-W`，港股通硬性要求上市满 6 个月 + 20 交易日，当季新股无法通过 331/930 入通）→ 硬拦截并标注；
   - 二次上市（`-S`）、合订证券（`-SS`）、公众持股不足（`-PF`）、近 12 个月 SFC 股权高度集中、期末持续停牌 → 硬拦截。
3. 市值口径（严格防前视偏差）：
   - 仅切片 [list_date, quarter_end] 区间活跃交易日行情，按在港上市股本（issued_shares_hk）计算日均港股市值；
   - 对标恒生综合指数大中型股（Large+MidCap，前 95% 累计市值）动态门槛（large_mid_cutoff_yi）。
4. 流动性口径：
   - 接入本地真实 F10 FAF（下限 0.25）计算上市后每月日成交量中位数换手率（>= 0.05%）；
   - 上市不足 6 个月新股原则上须 100% 观测月份达标，辅以大盘新股成交额补充测试与零成交天数校验。
5. 10 期回测与 0.20~0.85（步长 0.05）阈值扫描寻优，输出多 Sheet Excel 报告与最新一期 2026_0930 复盘。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import math
import random
import time

import akshare as ak
import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    FAF_MIN_FLOOR,
    HIST_DIR,
    OUTPUT_DIR,
    QUARTERLY_FAST_ENTRY_CONFIG,
    SUSPENSION_HARD_RATIO,
    SUSPENSION_RISK_RATIO,
    VELOCITY_FAF_SOFT_LOW_PCT,
    VELOCITY_THRESHOLD_PCT,
)
from fetch_market_and_fin import fetch_faf_one
from predict_connect import (
    _calc_suspension_subscore,
    _classify_sfc_status,
    _safe_bool,
    _safe_float,
    _sigmoid,
)

BT_DIR = DATA_DIR / "backtest"
HIST_5Y_DIR = BT_DIR / "hist_5y"
HIST_5Y_DIR.mkdir(parents=True, exist_ok=True)

Q_TRUTH_CSV = BT_DIR / "quarterly_truth.csv"
Q_CAND_CSV = BT_DIR / "quarterly_candidates.csv"
FAF_CORE_CSV = BT_DIR / "faf_cache_core.csv"
FAF_2Y_CSV = BT_DIR / "faf_cache_2y.csv"
OUT_XLSX = OUTPUT_DIR / "港股通331与930季度快速纳入回测与阈值优化报告.xlsx"


# ==================== 数据加载与增量补全 ====================

def _fetch_hist_sina_cached(symbol: str, refresh: bool = False) -> tuple[str, bool]:
    """拉取单只港股历史日线并缓存至 data/backtest/hist_5y/{symbol}.csv（refresh=True 时强制重拉最新日线）。"""
    cache_p = HIST_5Y_DIR / f"{symbol}.csv"
    if (not refresh) and cache_p.exists() and cache_p.stat().st_size > 100:
        return symbol, True
    # 若本地 raw/hist 有 2026_1231 日线且覆盖上市首日也可先查，否则拉新浪完整日线
    for attempt in range(1, 4):
        try:
            time.sleep(random.uniform(0.06, 0.18))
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
                df_h = df_h[df_h["date"] >= pd.Timestamp("2021-12-01")]
                if not df_h.empty:
                    df_h.to_csv(cache_p, index=False, encoding="utf-8-sig")
                    return symbol, True
        except Exception:
            time.sleep(min(1.2 * (2 ** (attempt - 1)), 6.0))
    return symbol, False


def _load_histories(symbols: list[str], workers: int = 8, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """并发补全并加载所有候选新股的日线数据（refresh=True 时对全部候选强制重拉最新日线，用于季度末实盘）。"""
    need_fetch = []
    for s in symbols:
        p5 = HIST_5Y_DIR / f"{s}.csv"
        if refresh or not (p5.exists() and p5.stat().st_size > 100):
            need_fetch.append(s)

    if need_fetch:
        print(f"=== 补拉 {len(need_fetch)} 只季度候选新股历史日线（新浪接口{'，强制刷新' if refresh else ''}）===")
        ok = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch_hist_sina_cached, s, refresh): s for s in need_fetch}
            for fut in as_completed(futs):
                _, flag = fut.result()
                if flag:
                    ok += 1
        print(f"    -> 日线补拉完成：成功 {ok}/{len(need_fetch)}")

    hist_map: dict[str, pd.DataFrame] = {}
    for s in symbols:
        p = HIST_5Y_DIR / f"{s}.csv"
        if not (p.exists() and p.stat().st_size > 100):
            p_alt = HIST_DIR / f"2026_1231_{s}.csv"
            p = p_alt if (p_alt.exists() and p_alt.stat().st_size > 100) else p
        if p.exists() and p.stat().st_size > 100:
            try:
                h = pd.read_csv(p)
                dcol = "date" if "date" in h.columns else "日期"
                ccol = "close" if "close" in h.columns else "收盘"
                vcol = "volume" if "volume" in h.columns else "成交量"
                acol = "amount" if "amount" in h.columns else "成交额"
                h["_dt"] = pd.to_datetime(h[dcol], errors="coerce")
                h["_close"] = pd.to_numeric(h[ccol], errors="coerce")
                h["_vol"] = pd.to_numeric(h[vcol], errors="coerce").fillna(0.0)
                h["_amt"] = pd.to_numeric(h[acol], errors="coerce").fillna(0.0) if acol in h.columns else 0.0
                h = h[["_dt", "_close", "_vol", "_amt"]].dropna(subset=["_dt", "_close"]).sort_values("_dt")
                if not h.empty:
                    hist_map[s] = h
            except Exception:
                pass
    return hist_map


def _load_faf_map() -> dict[str, float]:
    """从本地 faf_cache_core.csv 与 faf_cache_2y.csv 复用真实 F10 FAF（下限保护 0.25）。"""
    faf_map: dict[str, float] = {}
    for cp in (FAF_2Y_CSV, FAF_CORE_CSV):
        if cp.exists():
            try:
                fc = pd.read_csv(cp, dtype=str)
                col_s = "symbol" if "symbol" in fc.columns else "code5"
                fc[col_s] = fc[col_s].astype(str).str.zfill(5)
                for _, r in fc.iterrows():
                    ok = str(r.get("faf_ok", "")).strip().lower() in ("true", "1")
                    fv = pd.to_numeric(r.get("estimated_faf"), errors="coerce")
                    if ok and pd.notna(fv) and float(fv) > 0:
                        faf_map[r[col_s]] = max(float(FAF_MIN_FLOOR), min(1.0, float(fv)))
            except Exception:
                pass
    return faf_map


# ==================== 单股季度快速纳入打分引擎 ====================

def score_quarterly_candidate(
    row: pd.Series,
    df_hist: pd.DataFrame | None,
    faf: float,
    mkt_quarter_end_dt: pd.Timestamp,
    cfg: dict = QUARTERLY_FAST_ENTRY_CONFIG,
) -> dict:
    """
    严格基于 [list_date, quarter_end] 区间数据计算单只 Q1/Q3 新股的季度快速纳入概率。
    绝不引入任何截算日之后的数据（无未来函数）。
    """
    q_start = pd.to_datetime(str(row["quarter_start"]))
    q_end = pd.to_datetime(str(row["quarter_end"]))
    list_dt = pd.to_datetime(str(row["list_date"]), errors="coerce")
    eff_start = max(q_start, list_dt) if pd.notna(list_dt) else q_start

    hk_shares = _safe_float(row.get("issued_shares_hk"), np.nan)
    lm_cut_yi = _safe_float(row.get("large_mid_cutoff_yi"), 160.0)
    lm_cut_hkd = lm_cut_yi * 1e8

    is_ah = _safe_bool(row.get("is_ah"), False)
    is_wvr = _safe_bool(row.get("is_wvr"), False)
    is_sec = _safe_bool(row.get("is_secondary_listing"), False)
    is_stap = _safe_bool(row.get("is_stapled"), False)
    is_pf = _safe_bool(row.get("is_public_float_issue"), False)

    sfc_tier, sfc_age_m = _classify_sfc_status(
        row.get("sfc_high_conc_flag"),
        row.get("sfc_ann_date"),
        q_end,
    )

    # 1. 切片 [eff_start, q_end] 计算区间日均港股市值、FAF 换手率与停牌情况
    avg_mkt_hkd = 0.0
    first_day_mkt_hkd = 0.0
    avg_daily_to = 0.0
    trading_days = 0
    zero_vol_ratio = 0.0
    curr_susp = False
    m_obs = 0
    pass_m = 0
    med_vel = np.nan
    vel_pass = False
    vel_faf_soft = False
    vel_type = "无行情数据"

    if df_hist is not None and not df_hist.empty and (not math.isnan(hk_shares)) and hk_shares > 0:
        sub = df_hist[(df_hist["_dt"] >= eff_start) & (df_hist["_dt"] <= q_end)].copy()
        if not sub.empty:
            trading_days = len(sub)
            active = sub[sub["_vol"] > 0]
            active_days = len(active)
            zero_vol_ratio = float(trading_days - active_days) / float(trading_days)
            last_dt = sub["_dt"].max()
            curr_susp = (mkt_quarter_end_dt - last_dt).days >= 10

            # 恒生综指口径：非停牌交易日日均港股市值
            first_day_mkt_hkd = float(sub.iloc[0]["_close"]) * hk_shares
            avg_price = float(active["_close"].mean()) if active_days > 0 else float(sub["_close"].mean())
            avg_mkt_hkd = avg_price * hk_shares
            avg_daily_to = float(sub["_amt"].mean())

            sub["ym"] = sub["_dt"].dt.to_period("M")
            sub["faf_vel"] = (sub["_vol"] / (hk_shares * faf)) * 100.0
            m_vel = sub.groupby("ym")["faf_vel"].median().dropna()
            m_obs = len(m_vel)
            if m_obs > 0:
                pass_m = int((m_vel >= VELOCITY_THRESHOLD_PCT).sum())
                med_vel = float(m_vel.median())
                # <6 个月新股官方规则：全部上市观测月份 100% 达标
                raw_pass = pass_m >= m_obs
                pass_ratio = float(pass_m) / float(m_obs)
                supp_pass = (
                    (avg_daily_to >= cfg["supp_mega_daily_turnover_hkd"])
                    or (avg_daily_to >= cfg["supp_min_daily_turnover_hkd"] and pass_ratio >= 0.50)
                )
                if raw_pass:
                    vel_pass = True
                    vel_type = f"常规达标({pass_m}/{m_obs}月)"
                elif supp_pass:
                    vel_pass = True
                    vel_type = f"补充测试通过({pass_m}/{m_obs}月)"
                elif VELOCITY_FAF_SOFT_LOW_PCT <= med_vel < VELOCITY_THRESHOLD_PCT:
                    vel_faf_soft = True
                    vel_type = f"FAF缓冲带({pass_m}/{m_obs}月)"
                else:
                    vel_type = f"未达标({pass_m}/{m_obs}月)"

    # 2. Layer 1 硬规则闸门（严格区分 331/930 与 630/1231）
    reasons = []
    if is_ah:
        return _pack_score(0.01, "硬过滤(A+H走稳价期快通)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "A+H股走稳价期+10交易日通道，不属331/930季度快速纳入")
    if is_wvr:
        return _pack_score(0.01, "硬拦截(WVR未满6个月+20日)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "同股不同权(-W)入通须上市满6个月+20交易日，331/930季度无法快速纳入")
    if is_sec:
        return _pack_score(0.01, "硬拦截(二次上市-S)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "二次上市(-S)暂不可纳入港股通")
    if is_stap or is_pf:
        lbl = "合订证券(-SS)" if is_stap else "公众持股不足(-PF)"
        return _pack_score(0.01, f"硬拦截({lbl})", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, f"{lbl}不予纳入")
    if sfc_tier == "hard":
        return _pack_score(0.02, "硬拦截(SFC股权高度集中)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "近12个月SFC股权高度集中公告一票否决")
    if curr_susp or zero_vol_ratio >= SUSPENSION_HARD_RATIO:
        return _pack_score(0.02, "硬拦截(停牌/零成交)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "期末持续停牌或严重零成交不予纳入")
    if avg_mkt_hkd <= 0 or trading_days == 0:
        return _pack_score(0.01, "暂不达标(缺行情)", avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "考察区间无有效日线行情")
    mega_cut_yi = float(cfg.get("mega_fast_entry_first_day_yi", 2000.0))
    if first_day_mkt_hkd >= mega_cut_yi * 1e8:
        return _pack_score(
            0.01,
            "硬分流(首日前10%·10日特快入通)",
            avg_mkt_hkd,
            lm_cut_yi,
            faf,
            vel_pass,
            vel_type,
            trading_days,
            zero_vol_ratio,
            f"上市首日收盘港股市值{first_day_mkt_hkd/1e8:.0f}亿(≥{mega_cut_yi:.0f}亿，触发恒生综指前10%特别快速纳入，第10交易日提前入通，不属331/930季度批次)",
        )

    # 3. Layer 2 连续概率打分
    w = cfg["weights"]
    raw_margin = (avg_mkt_hkd - lm_cut_hkd) / lm_cut_hkd
    s_mkt = math.tanh(raw_margin / cfg["mkt_margin_tanh_scale"])
    s_vel = 0.15 if vel_pass else (-0.30 if vel_faf_soft else -1.0)
    s_susp = _calc_suspension_subscore(zero_vol_ratio, for_exclusion=False)

    sfc_pen = -1.2 if sfc_tier == "mid" else (-0.6 if sfc_tier == "legacy" else 0.0)
    linear = w["mktcap"] * s_mkt + w["velocity"] * s_vel + w["suspension"] * s_susp
    prob = _sigmoid(cfg["logit_scale"] * linear + cfg["logit_intercept"] + sfc_pen)

    if not vel_pass:
        cap_v = cfg["cap_prob_faf_soft"] if vel_faf_soft else cfg["cap_prob_illiquid"]
        prob = min(prob, cap_v)
        reasons.append(f"流动性{vel_type}")
    else:
        reasons.append(f"流动性{vel_type}")

    if avg_mkt_hkd >= lm_cut_hkd:
        reasons.append(f"日均港股市值达大中型股线({avg_mkt_hkd/1e8:.1f}/{lm_cut_yi:.1f}亿)")
    else:
        reasons.append(f"日均港股市值低于大中型股线({avg_mkt_hkd/1e8:.1f}/{lm_cut_yi:.1f}亿)")

    if zero_vol_ratio >= SUSPENSION_RISK_RATIO:
        reasons.append(f"零成交占比偏高({zero_vol_ratio*100:.0f}%)")
    if _safe_bool(row.get("is_18a_biotech"), False) or _safe_bool(row.get("is_18c_tech"), False):
        reasons.append("18A/18C豁免盈利要求")

    dec_thr = cfg["decision_in_prob"]
    if prob >= cfg["high_in_prob"]:
        cat = "高概率季度快速纳入"
    elif prob >= dec_thr:
        cat = "达标预计快速纳入"
    elif prob >= cfg["borderline_in_prob"]:
        cat = "边缘博弈(冲刺大中型股)"
    else:
        cat = "暂不达标"

    return _pack_score(prob, cat, avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, "；".join(reasons))


def _pack_score(prob, cat, avg_mkt_hkd, lm_cut_yi, faf, vel_pass, vel_type, trading_days, zero_vol_ratio, reason) -> dict:
    return {
        "pred_prob": round(float(prob), 4),
        "pred_category": cat,
        "avg_mktcap_yi": round(avg_mkt_hkd / 1e8, 2),
        "mktcap_to_cutoff_ratio": round((avg_mkt_hkd / 1e8) / lm_cut_yi, 3) if lm_cut_yi > 0 else 0.0,
        "faf_used": round(faf, 3),
        "velocity_pass": bool(vel_pass),
        "velocity_type": vel_type,
        "trading_days": int(trading_days),
        "zero_vol_ratio": round(zero_vol_ratio, 3),
        "pred_reason": reason,
    }


# ==================== 指标与阈值扫描 ====================

def _calc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(y_prob).rank(method="average").to_numpy()
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict:
    y_pred = (y_prob >= thr).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2)) if n else 0.0
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logloss = float(-np.mean(y_true * np.log(p_clip) + (1 - y_true) * np.log(1 - p_clip))) if n else 0.0
    # 5-bin ECE
    bins = np.linspace(0.0, 1.0001, 6)
    ece = 0.0
    for i in range(5):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_prob[mask].mean()) - float(y_true[mask].mean()))
    auc = _calc_auc(y_true, y_prob)
    return {
        "阈值": round(thr, 2),
        "样本数": n,
        "正例数": int(y_true.sum()),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "总误判": fp + fn,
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
    }


def run_quarterly_backtest(workers: int = 8, refresh: bool = False) -> pd.DataFrame:
    if not Q_CAND_CSV.exists() or not Q_TRUTH_CSV.exists():
        raise FileNotFoundError("缺少 quarterly_candidates.csv 或 quarterly_truth.csv")
    if Q_CAND_CSV.exists():
        age_days = (time.time() - Q_CAND_CSV.stat().st_mtime) / 86400.0
        if age_days > 14:
            print(f"[提示] quarterly_candidates.csv 已 {age_days:.0f} 天未更新，如需纳入当季最新新股请重新整理候选池后再运行")

    cand = pd.read_csv(Q_CAND_CSV, dtype={"symbol": str, "quarter_start": str, "quarter_end": str})
    cand["symbol"] = cand["symbol"].astype(str).str.zfill(5)

    uniq_syms = sorted(cand["symbol"].unique().tolist())
    # 确保 00001 在内以校准每期市场最后交易日
    hist_map = _load_histories(sorted(set(uniq_syms) | {"00001"}), workers=workers, refresh=refresh)
    faf_map = _load_faf_map()

    # 仅对缺失真实 FAF 且市值较大的潜在候选做少量增量抓取（避免无效网络请求）
    need_faf = []
    for _, r in cand.iterrows():
        s = r["symbol"]
        if s in faf_map or _safe_bool(r.get("is_ah"), False) or _safe_bool(r.get("is_wvr"), False):
            continue
        hk_sh = _safe_float(r.get("issued_shares_hk"), np.nan)
        h = hist_map.get(s)
        if h is not None and not h.empty and (not math.isnan(hk_sh)) and hk_sh > 0:
            sub = h[(h["_dt"] >= pd.to_datetime(r["quarter_start"])) & (h["_dt"] <= pd.to_datetime(r["quarter_end"]))]
            if not sub.empty and float(sub["_close"].mean()) * hk_sh >= float(r["large_mid_cutoff_yi"]) * 0.45 * 1e8:
                need_faf.append((s, hk_sh))
    need_faf = list({s: sh for s, sh in need_faf}.items())
    if need_faf:
        print(f"=== 增量补全 {len(need_faf)} 只大中盘新股真实 F10 FAF ===")
        with ThreadPoolExecutor(max_workers=min(workers, 6)) as ex:
            futs = {ex.submit(fetch_faf_one, s, sh): s for s, sh in need_faf}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    res = fut.result()
                    fv = _safe_float(res.get("estimated_faf"), np.nan)
                    if res.get("faf_ok") and (not math.isnan(fv)) and fv > 0:
                        faf_map[s] = max(float(FAF_MIN_FLOOR), min(1.0, fv))
                except Exception:
                    pass

    # 计算每期市场最后交易日
    href = hist_map.get("00001", pd.DataFrame())
    mkt_end_map: dict[str, pd.Timestamp] = {}
    for lbl, g in cand.groupby("review_label"):
        qs = pd.to_datetime(g["quarter_start"].iloc[0])
        qe = pd.to_datetime(g["quarter_end"].iloc[0])
        if not href.empty:
            s_h = href[(href["_dt"] >= qs) & (href["_dt"] <= qe)]
            mkt_end_map[lbl] = s_h["_dt"].max() if not s_h.empty else qe
        else:
            mkt_end_map[lbl] = qe

    # 逐只打分
    rows = []
    for _, r in cand.iterrows():
        s = r["symbol"]
        faf = faf_map.get(s, 1.0)
        sc = score_quarterly_candidate(
            row=r,
            df_hist=hist_map.get(s),
            faf=faf,
            mkt_quarter_end_dt=mkt_end_map[r["review_label"]],
            cfg=QUARTERLY_FAST_ENTRY_CONFIG,
        )
        rows.append(
            {
                "review_label": r["review_label"],
                "effective_date": r["effective_date"],
                "symbol": s,
                "name_cn": r["name_cn"],
                "list_date": r["list_date"],
                "sec_type": r["sec_type"],
                "is_ah": _safe_bool(r.get("is_ah"), False),
                "is_wvr": _safe_bool(r.get("is_wvr"), False),
                "is_18a_18c": _safe_bool(r.get("is_18a_biotech"), False) or _safe_bool(r.get("is_18c_tech"), False),
                "large_mid_cutoff_yi": float(r["large_mid_cutoff_yi"]),
                "y_true": int(r["actual_fast_entry"]),
                **sc,
            }
        )

    res_df = pd.DataFrame(rows)
    dec_thr = float(QUARTERLY_FAST_ENTRY_CONFIG["decision_in_prob"])
    res_df["pred_label"] = (res_df["pred_prob"] >= dec_thr).astype(int)

    # 阈值扫描（0.20 ~ 0.85，步长 0.05）
    y_all = res_df["y_true"].to_numpy(dtype=int)
    p_all = res_df["pred_prob"].to_numpy(dtype=float)
    elig_df = res_df[(~res_df["is_ah"]) & (~res_df["is_wvr"])].copy()
    y_elig = elig_df["y_true"].to_numpy(dtype=int)
    p_elig = elig_df["pred_prob"].to_numpy(dtype=float)

    sweep_rows = []
    for t_int in range(20, 90, 5):
        thr = t_int / 100.0
        m = _eval_at_threshold(y_all, p_all, thr)
        sweep_rows.append(m)
    sweep_df = pd.DataFrame(sweep_rows)

    # 当前固化阈值与默认 0.50 对比汇总
    m_cur_all = _eval_at_threshold(y_all, p_all, dec_thr)
    m_def_all = _eval_at_threshold(y_all, p_all, 0.50)
    m_cur_elig = _eval_at_threshold(y_elig, p_elig, dec_thr)
    summary_df = pd.DataFrame(
        [
            {"评估口径": f"全量候选池（固化阈值 {dec_thr:.2f}）", **m_cur_all},
            {"评估口径": "全量候选池（默认阈值 0.50）", **m_def_all},
            {"评估口径": f"剔除A+H/WVR后可入围池（固化阈值 {dec_thr:.2f}）", **m_cur_elig},
        ]
    )

    # 分 10 期明细
    period_rows = []
    for lbl in sorted(res_df["review_label"].unique()):
        sub_p = res_df[res_df["review_label"] == lbl]
        mp = _eval_at_threshold(sub_p["y_true"].to_numpy(dtype=int), sub_p["pred_prob"].to_numpy(dtype=float), dec_thr)
        period_rows.append(
            {
                "考察期": lbl,
                "生效日": sub_p["effective_date"].iloc[0],
                "大中型股门槛(亿)": sub_p["large_mid_cutoff_yi"].iloc[0],
                "预测入通数": int((sub_p["pred_prob"] >= dec_thr).sum()),
                **mp,
            }
        )
    period_df = pd.DataFrame(period_rows)

    # 最新一期 2026_0930 复盘
    review_2609 = res_df[res_df["review_label"] == "2026_0930"].sort_values(
        ["pred_prob", "avg_mktcap_yi"], ascending=False
    )

    # 误判明细（基于固化阈值）
    fails_df = res_df[res_df["pred_label"] != res_df["y_true"]].copy()
    fails_df["error_type"] = np.where(fails_df["pred_label"] == 1, "误报(FP)", "漏报(FN)")
    fails_df = fails_df.sort_values(["error_type", "pred_prob"], ascending=[True, False])

    # 导出多 Sheet Excel（带 PermissionError 容错）
    target_xlsx = OUT_XLSX
    try:
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="总体回测与最优阈值结论", index=False)
            sweep_df.to_excel(writer, sheet_name="阈值扫描寻优(0.20-0.85)", index=False)
            period_df.to_excel(writer, sheet_name="分10期回测明细", index=False)
            review_2609.to_excel(writer, sheet_name="最新一期2026_0930复盘", index=False)
            fails_df.to_excel(writer, sheet_name="误判案例诊断(FP_FN)", index=False)
            res_df.sort_values(["review_label", "pred_prob"], ascending=[True, False]).to_excel(
                writer, sheet_name="10期全量候选打分明细", index=False
            )
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_xlsx = OUT_XLSX.with_name(f"{OUT_XLSX.stem}_{ts}{OUT_XLSX.suffix}")
        with pd.ExcelWriter(target_xlsx, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="总体回测与最优阈值结论", index=False)
            sweep_df.to_excel(writer, sheet_name="阈值扫描寻优(0.20-0.85)", index=False)
            period_df.to_excel(writer, sheet_name="分10期回测明细", index=False)
            review_2609.to_excel(writer, sheet_name="最新一期2026_0930复盘", index=False)
            fails_df.to_excel(writer, sheet_name="误判案例诊断(FP_FN)", index=False)
            res_df.sort_values(["review_label", "pred_prob"], ascending=[True, False]).to_excel(
                writer, sheet_name="10期全量候选打分明细", index=False
            )
        print(f"[警告] 原文件被占用，已回退保存至：{target_xlsx}")

    print(f"\n[完成] 331/930 季度快速纳入回测报告已导出至：{target_xlsx}")
    print("\n--- 总体回测汇总 ---")
    print(summary_df.to_string(index=False))
    print("\n--- 阈值扫描表（0.20 ~ 0.85，步长 0.05）---")
    print(sweep_df[["阈值", "TP", "FP", "FN", "总误判", "Accuracy", "Precision", "Recall", "F1", "Brier_Score", "ECE"]].to_string(index=False))
    print(f"\n--- 误判案例明细（当前阈值 {dec_thr:.2f}，共 {len(fails_df)} 条）---")
    if not fails_df.empty:
        print(fails_df[["review_label", "symbol", "name_cn", "error_type", "y_true", "pred_prob", "avg_mktcap_yi", "large_mid_cutoff_yi", "velocity_type", "pred_reason"]].to_string(index=False))
    print("\n--- 最新一期 2026_0930 复盘（Top 8）---")
    print(review_2609[["symbol", "name_cn", "y_true", "pred_prob", "pred_category", "avg_mktcap_yi", "large_mid_cutoff_yi", "velocity_type", "pred_reason"]].head(8).to_string(index=False))
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="港股通 331/930 季度快速纳入预测模型与 10 期回测")
    parser.add_argument("--workers", type=int, default=8, help="并发拉取线程数")
    parser.add_argument("--refresh", action="store_true", help="强制重拉全部候选新股最新日线（季度末实盘使用）")
    args = parser.parse_args()
    run_quarterly_backtest(workers=args.workers, refresh=args.refresh)
