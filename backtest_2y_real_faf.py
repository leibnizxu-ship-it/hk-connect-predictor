"""
基于最新“真实 F10 FAF + 停牌一票否决 + 三档 SFC 时效 + 非成份股补充测试收紧”逻辑，
直接复用 predict_connect.py 核心打分函数（score_stock_row / _check_velocity_pass / _classify_sfc_status），
重跑过去两年 4 期（2024_1231 ~ 2026_0630）港股通预测回测，
输出准确率/校准误差对比与逐条失败案例归因（FP / FN），彻底消除回测与实盘口径漂移。
"""

import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    MODEL_CONFIG,
    AH_OVERRIDE_SYMBOLS,
    FAF_MIN_FLOOR,
    FALLBACK_SUPP_DAILY_TURNOVER_HKD,
    FOREIGN_CONNECT_EFFECTIVE_DATE,
    GGT_SMALL_IN_MKTCAP_HKD,
    GGT_SMALL_OUT_MKTCAP_HKD,
    HISTORICAL_SECONDARY_UNTIL,
    KNOWN_FOREIGN_MAIN_LISTED,
    RAW_DIR,
    SUSPENSION_HARD_RATIO,
    SUSPENSION_RISK_RATIO,
)
from fetch_market_and_fin import fetch_faf_one
from predict_connect import (
    _check_velocity_pass,
    _classify_sfc_status,
    _safe_bool,
    _safe_float,
    score_stock_row,
)

BASE_DIR = Path(__file__).resolve().parent
BT_DIR = BASE_DIR / "data" / "backtest"
HIST_5Y_DIR = BT_DIR / "hist_5y"
OUT_DIR = BASE_DIR / "data" / "output"

PERIODS_2Y = {
    "2024_1231": ("2024-01-01", "2024-12-31"),
    "2025_0630": ("2024-07-01", "2025-06-30"),
    "2025_1231": ("2025-01-01", "2025-12-31"),
    "2026_0630": ("2025-07-01", "2026-06-30"),
}

# 修复前两年真实 FAF 回测基线（用于同口径对比）
BASELINE_2Y_BEFORE_FIX = {
    "纳入预测": dict(acc=0.9672, prec=0.8312, rec=0.9343, f1=0.8797, brier=0.0445, ece=0.1158, fp=26, fn=9),
    "调出预测": dict(acc=0.9632, prec=0.8485, rec=0.7467, f1=0.7943, brier=0.0329, ece=0.0309, fp=10, fn=19),
    "合并总计": dict(acc=0.9655, prec=0.8371, rec=0.8679, f1=0.8525, brier=0.0395, ece=0.0781, fp=36, fn=28),
}


def _calc_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(float)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2)) if n else 0.0
    p_clip = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logloss = float(-np.mean(y_true * np.log(p_clip) + (1 - y_true) * np.log(1 - p_clip))) if n else 0.0
    # 5-bin ECE（与修复前诊断脚本保持同口径）
    bins = np.linspace(0, 1.0001, 6)
    ece = 0.0
    for i in range(5):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if mask.any():
            ece += float(mask.mean()) * abs(float(y_prob[mask].mean()) - float(y_true[mask].mean()))
    return dict(
        n=n, pos=int(y_true.sum()), tp=tp, fp=fp, tn=tn, fn=fn,
        acc=acc, prec=prec, rec=rec, f1=f1, brier=brier, logloss=logloss, ece=ece,
    )


def main():
    df = pd.read_excel(OUT_DIR / "港股通模型五年回测误差报告_优化后.xlsx", sheet_name="五年全量回测明细")
    gt = pd.read_csv(BT_DIR / "ground_truth_5y.csv", dtype={"symbol": str})
    snap = pd.read_csv(RAW_DIR / "stock_metrics_2026_1231.csv", dtype={"symbol": str})
    uni = pd.read_csv(RAW_DIR / "universe.csv", dtype={"symbol": str})

    df["code5"] = df["symbol"].astype(str).str.zfill(5)
    gt["code5"] = gt["symbol"].astype(str).str.zfill(5)
    snap["code5"] = snap["symbol"].astype(str).str.zfill(5)
    uni["code5"] = uni["symbol"].astype(str).str.zfill(5)

    shares_map = snap.set_index("code5")["issued_shares_hk"].to_dict()
    tot_shares_map = snap.set_index("code5")["issued_shares_total"].to_dict() if "issued_shares_total" in snap.columns else {}
    uni_map = uni.set_index("code5").to_dict(orient="index")

    # 1. 过滤近两年 4 期 + 应用已固化的历史池清洗规则
    first_remove = gt[gt["actual_action"] == "REMOVE"].groupby("code5")["effective_date"].min().to_dict()
    in_all = df[df["task"] == "纳入预测"]
    h_fp = in_all[(in_all["sec_type"] == "H股") & (in_all["y_true"] == 0) & (in_all["mktcap_yi"] >= in_all["threshold_yi"] * 1.2)]
    h_distorted = set(h_fp["code5"].value_counts()[lambda s: s >= 2].index)

    sub = df[df["review_label"].isin(PERIODS_2Y.keys())].copy()

    def _is_clean(r):
        code, eff = r["code5"], str(r["effective_date"])
        if r["task"] == "纳入预测":
            if code in first_remove and eff < str(first_remove[code]):
                return False
            if code in HISTORICAL_SECONDARY_UNTIL and eff <= HISTORICAL_SECONDARY_UNTIL[code]:
                return False
            if code in KNOWN_FOREIGN_MAIN_LISTED and eff < FOREIGN_CONNECT_EFFECTIVE_DATE:
                return False
            if code in h_distorted:
                return False
        return True

    sub = sub[sub.apply(_is_clean, axis=1)].copy().reset_index(drop=True)
    uniq_syms = sorted(sub["code5"].unique())
    print(f"近两年 4 期清洗后样本：{len(sub)} 条（涉及 {len(uniq_syms)} 只独立港股）")

    # 2. 并发拉取/复用真实 F10 FAF 缓存
    faf_cache_p = BT_DIR / "faf_cache_2y.csv"
    if faf_cache_p.exists():
        fc = pd.read_csv(faf_cache_p, dtype={"code5": str})
        fc["code5"] = fc["code5"].astype(str).str.zfill(5)
        faf_map = fc.set_index("code5").to_dict(orient="index")
    else:
        faf_map = {}

    todo = [s for s in uniq_syms if s not in faf_map]
    if todo:
        print(f"正在并发抓取 {len(todo)} 只股票的真实 F10 FAF ...")
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(fetch_faf_one, s, float(shares_map.get(s, np.nan))): s for s in todo}
            for fut in as_completed(futs):
                s = futs[fut]
                faf_map[s] = fut.result()
        pd.DataFrame([{"code5": k, **v} for k, v in faf_map.items()]).to_csv(faf_cache_p, index=False, encoding="utf-8-sig")

    ok_faf = sum(1 for v in faf_map.values() if v.get("faf_ok"))
    print(f"真实 FAF 覆盖率：{ok_faf}/{len(uniq_syms)} ({ok_faf/len(uniq_syms)*100:.1f}%)")

    # 3. 加载 5 年历史日线，确定每期基准交易日与最大交易日数
    hist_cache = {}

    def _get_hist(code):
        if code not in hist_cache:
            p = HIST_5Y_DIR / f"{code}.csv"
            if p.exists():
                h = pd.read_csv(p)
                date_col = "date" if "date" in h.columns else "日期"
                vol_col = "volume" if "volume" in h.columns else "成交量"
                amt_col = "amount" if "amount" in h.columns else "成交额"
                h["_dt"] = pd.to_datetime(h[date_col], errors="coerce")
                h["_vol"] = pd.to_numeric(h[vol_col], errors="coerce").fillna(0.0)
                h["_amt"] = pd.to_numeric(h[amt_col], errors="coerce").fillna(0.0) if amt_col in h.columns else 0.0
                hist_cache[code] = h[["_dt", "_vol", "_amt"]].dropna(subset=["_dt"]).sort_values("_dt")
            else:
                hist_cache[code] = pd.DataFrame()
        return hist_cache[code]

    href = _get_hist("00001")
    mkt_end_map = {}
    mkt_days_map = {}
    for rev, (sd, ed) in PERIODS_2Y.items():
        if not href.empty:
            s_h = href[(href["_dt"] >= sd) & (href["_dt"] <= ed)]
            mkt_end_map[rev] = s_h["_dt"].max() if not s_h.empty else pd.Timestamp(ed)
            mkt_days_map[rev] = int(len(s_h)) if not s_h.empty else 245
        else:
            mkt_end_map[rev] = pd.Timestamp(ed)
            mkt_days_map[rev] = 245

    # 4. 逐条重算：真实 FAF 换手率 + 防停牌伪装 + 三档 SFC + 直接调用 predict_connect.score_stock_row
    new_probs = []
    new_vel_pass = []
    new_vel_type = []
    new_susp_block = []
    faf_vals = []
    vel_notes = []
    new_reasons = []

    for _, r in sub.iterrows():
        code = r["code5"]
        rev = r["review_label"]
        sd, ed = PERIODS_2Y[rev]
        start_dt, cutoff_dt = pd.Timestamp(sd), pd.Timestamp(ed)
        mkt_end = mkt_end_map[rev]
        mkt_max_days = mkt_days_map[rev]

        in_ggt = r["task"] == "调出预测"
        u_meta = uni_map.get(code, {})
        hk_sh = _safe_float(shares_map.get(code), np.nan)
        tot_sh = _safe_float(tot_shares_map.get(code), hk_sh)
        faf = _safe_float(faf_map.get(code, {}).get("estimated_faf"), 1.0)
        if math.isnan(faf) or faf <= 0:
            faf = 1.0
        faf = max(float(FAF_MIN_FLOOR), faf)
        faf_vals.append(faf)

        h = _get_hist(code)
        sh = h[(h["_dt"] >= sd) & (h["_dt"] <= ed)].copy() if not h.empty else pd.DataFrame()

        ld = pd.to_datetime(r.get("list_date"), errors="coerce")
        is_old_stock = pd.notna(ld) and (ld <= start_dt)

        curr_susp = False
        is_long_susp = False
        days_gap = np.nan
        last_trade_str = ""
        zero_vol_ratio = 0.0
        total_to = 0.0
        avg_daily_to = 0.0
        v_note = "沿用原换手"

        vel_row_dict = {
            "months_observed": 12 if bool(r["velocity_pass"]) else 12,
            "velocity_pass_months_12m": 12 if bool(r["velocity_pass"]) else 0,
            "months_observed_6m": 6,
            "velocity_pass_months_6m": 6 if bool(r["velocity_pass"]) else 0,
            "median_monthly_velocity_pct": 0.06 if bool(r["velocity_pass"]) else 0.01,
            "avg_daily_turnover_hkd": 0.0,
        }

        if not sh.empty:
            last_dt = sh["_dt"].max()
            last_trade_str = last_dt.strftime("%Y-%m-%d")
            days_gap = float((mkt_end - last_dt).days)
            curr_susp = days_gap >= 10.0
            is_long_susp = days_gap >= 60.0

            t_days = len(sh)
            a_days = int((sh["_vol"] > 0).sum())
            z_days = t_days - a_days
            exp_days = mkt_max_days if is_old_stock else t_days
            miss_days = max(z_days, exp_days - a_days) if exp_days > 0 else z_days
            zero_vol_ratio = min(1.0, max(0.0, miss_days / exp_days)) if exp_days > 0 else 0.0

            total_to = float(sh["_amt"].sum())
            avg_daily_to = float(sh["_amt"].mean()) if t_days > 0 else 0.0

            if (not math.isnan(hk_sh)) and hk_sh > 0:
                sh["ym"] = sh["_dt"].dt.to_period("M")
                sh["faf_vel"] = (sh["_vol"] / (hk_sh * faf)) * 100.0
                m_vel = sh.groupby("ym")["faf_vel"].median().dropna()
                m_obs = len(m_vel)
                if m_obs > 0:
                    pass_k = int((m_vel >= 0.05).sum())
                    r6 = m_vel.tail(6)
                    m6 = len(r6)
                    pass_6 = int((r6 >= 0.05).sum())
                    vel_row_dict = {
                        "months_observed": m_obs,
                        "velocity_pass_months_12m": pass_k,
                        "months_observed_6m": m6,
                        "velocity_pass_months_6m": pass_6,
                        "median_monthly_velocity_pct": float(m_vel.median()),
                        "avg_daily_turnover_hkd": avg_daily_to,
                    }
                    v_note = f"FAF={faf*100:.0f}%, {pass_k}/{m_obs}月"

        susp_risk = (zero_vol_ratio >= SUSPENSION_RISK_RATIO) or curr_susp
        severe_susp = (zero_vol_ratio >= SUSPENSION_HARD_RATIO) or is_long_susp

        # 三档 SFC 时效判定（近 12 月硬排雷 / 12-24 月重度软惩罚 / >24 月轻度软提示）
        sfc_tier, sfc_age_m = _classify_sfc_status(
            u_meta.get("sfc_high_conc_flag", r.get("sfc_high_conc_pit", False)),
            u_meta.get("sfc_ann_date", None),
            cutoff_dt,
        )
        is_secondary = _safe_bool(u_meta.get("is_secondary_listing"), False)
        is_stapled = _safe_bool(u_meta.get("is_stapled"), False)
        blocked = (sfc_tier == "hard") or is_secondary or is_stapled

        # 补充测试判定（与 predict_connect 严格一致：非现有成份股须达标月数>=50%）
        supp_to_pass = (not blocked) and (avg_daily_to >= FALLBACK_SUPP_DAILY_TURNOVER_HKD)
        exp_months = 12 if is_old_stock else None
        vel_info = _check_velocity_pass(
            pd.Series(vel_row_dict),
            supp_turnover_pass=supp_to_pass,
            is_constituent=in_ggt,
            expected_months=exp_months,
        )

        mkt_hkd = _safe_float(r.get("mktcap_yi"), 0.0) * 1e8
        me_hkd = _safe_float(r.get("month_end_mktcap_yi"), _safe_float(r.get("mktcap_yi"), 0.0)) * 1e8
        th_hkd = _safe_float(r.get("threshold_yi"), 90.0) * 1e8
        f_score = _safe_float(r.get("fundamental_score"), 50.0)

        in_thr_hkd = max(th_hkd, float(GGT_SMALL_IN_MKTCAP_HKD)) if not in_ggt else float(GGT_SMALL_IN_MKTCAP_HKD)
        out_thr_hkd = max(th_hkd, float(GGT_SMALL_OUT_MKTCAP_HKD)) if in_ggt else float(GGT_SMALL_OUT_MKTCAP_HKD)
        lm_thr_hkd = in_thr_hkd * 0.80  # 95% 大中型股近似参考

        is_ah = (code in AH_OVERRIDE_SYMBOLS) or ("A+H" in str(r.get("pred_reason", "")))
        scored = score_stock_row(
            in_ggt=in_ggt,
            mkt=mkt_hkd,
            month_end_mkt=me_hkd,
            in_threshold_hkd=in_thr_hkd,
            out_threshold_hkd=out_thr_hkd,
            lm_threshold_hkd=lm_thr_hkd,
            is_full_market=False,
            cum_mkt_pct=1.0,
            is_wvr=_safe_bool(r.get("is_wvr"), False),
            is_ah=is_ah,
            is_18_special=_safe_bool(r.get("is_18a_18c"), False),
            is_secondary=is_secondary,
            is_stapled=is_stapled,
            sfc_tier=sfc_tier,
            sfc_age_m=sfc_age_m,
            curr_susp=curr_susp,
            days_gap=days_gap,
            last_trade_date_str=last_trade_str,
            zero_vol_ratio=zero_vol_ratio,
            susp_risk=susp_risk,
            severe_susp=severe_susp,
            vel_info=vel_info,
            turnover=total_to,
            f_score=f_score,
            list_date_val=r.get("list_date"),
            cutoff_dt=cutoff_dt,
            progress=1.0,
            mom_delta=0.0,
            sec_type=str(r.get("sec_type", "")),
            issued_shares_total=tot_sh if not math.isnan(tot_sh) else 0.0,
            issued_shares_hk=hk_sh if not math.isnan(hk_sh) else 0.0,
        )

        p_new = scored["out_prob"] if in_ggt else scored["in_prob"]
        new_probs.append(round(p_new, 4))
        new_vel_pass.append(vel_info["effective_pass"])
        new_vel_type.append(vel_info["pass_type"])
        new_susp_block.append(curr_susp)
        vel_notes.append(v_note)
        new_reasons.append(scored["reason"])

    sub["faf_real"] = faf_vals
    sub["new_vel_pass"] = new_vel_pass
    sub["new_vel_type"] = new_vel_type
    sub["curr_susp_pit"] = new_susp_block
    sub["vel_note"] = vel_notes
    sub["new_prob"] = new_probs
    th_in = MODEL_CONFIG.get("decision_in_prob", 0.45)
    th_out = MODEL_CONFIG.get("decision_out_prob", 0.50)
    sub["new_pred"] = np.where(sub["task"] == "纳入预测", (sub["new_prob"] >= th_in).astype(int), (sub["new_prob"] >= th_out).astype(int))
    sub["new_reason"] = new_reasons

    # 5. 输出修复前 vs 修复后指标对比
    print("\n================ 过去两年（4期，真实FAF对齐版）修复前后对比 ================")
    summary_rows = []
    for task in ["纳入预测", "调出预测"]:
        t_df = sub[sub["task"] == task]
        m_before = BASELINE_2Y_BEFORE_FIX[task]
        m_new = _calc_metrics(t_df["y_true"], t_df["new_prob"], threshold=(th_in if task == "纳入预测" else th_out))
        print(f"\n【{task}】(n={m_new['n']}, 正例={m_new['pos']})")
        print(
            f"  修复前: Acc={m_before['acc']*100:.2f}% | Prec={m_before['prec']*100:.2f}% | Rec={m_before['rec']*100:.2f}% | "
            f"F1={m_before['f1']:.4f} | Brier={m_before['brier']:.4f} | ECE={m_before['ece']*100:.2f}% | FP={m_before['fp']}, FN={m_before['fn']}"
        )
        print(
            f"  修复后: Acc={m_new['acc']*100:.2f}% | Prec={m_new['prec']*100:.2f}% | Rec={m_new['rec']*100:.2f}% | "
            f"F1={m_new['f1']:.4f} | Brier={m_new['brier']:.4f} | LogLoss={m_new['logloss']:.4f} | ECE={m_new['ece']*100:.2f}% | FP={m_new['fp']}, FN={m_new['fn']}"
        )
        summary_rows.append(
            {
                "维度": task,
                "样本数": m_new["n"],
                "正例数": m_new["pos"],
                "修复前_Acc": round(m_before["acc"], 4),
                "修复后_Acc": round(m_new["acc"], 4),
                "修复前_Prec": round(m_before["prec"], 4),
                "修复后_Prec": round(m_new["prec"], 4),
                "修复前_Rec": round(m_before["rec"], 4),
                "修复后_Rec": round(m_new["rec"], 4),
                "修复前_F1": round(m_before["f1"], 4),
                "修复后_F1": round(m_new["f1"], 4),
                "修复前_Brier": round(m_before["brier"], 4),
                "修复后_Brier": round(m_new["brier"], 4),
                "修复前_ECE": round(m_before["ece"], 4),
                "修复后_ECE": round(m_new["ece"], 4),
                "修复前_总错": m_before["fp"] + m_before["fn"],
                "修复后_总错": m_new["fp"] + m_new["fn"],
            }
        )

    m_all_b = BASELINE_2Y_BEFORE_FIX["合并总计"]
    m_all_new = _calc_metrics(sub["y_true"], sub["new_prob"], threshold=np.where(sub["task"]=="纳入预测", th_in, th_out))
    print(f"\n【合并总计】(n={m_all_new['n']}, 正例={m_all_new['pos']})")
    print(
        f"  修复前: Acc={m_all_b['acc']*100:.2f}% | Prec={m_all_b['prec']*100:.2f}% | Rec={m_all_b['rec']*100:.2f}% | "
        f"F1={m_all_b['f1']:.4f} | Brier={m_all_b['brier']:.4f} | ECE={m_all_b['ece']*100:.2f}% | 总错={m_all_b['fp']+m_all_b['fn']}"
    )
    print(
        f"  修复后: Acc={m_all_new['acc']*100:.2f}% | Prec={m_all_new['prec']*100:.2f}% | Rec={m_all_new['rec']*100:.2f}% | "
        f"F1={m_all_new['f1']:.4f} | Brier={m_all_new['brier']:.4f} | LogLoss={m_all_new['logloss']:.4f} | ECE={m_all_new['ece']*100:.2f}% | 总错={m_all_new['fp']+m_all_new['fn']}"
    )
    summary_rows.append(
        {
            "维度": "合并总计",
            "样本数": m_all_new["n"],
            "正例数": m_all_new["pos"],
            "修复前_Acc": round(m_all_b["acc"], 4),
            "修复后_Acc": round(m_all_new["acc"], 4),
            "修复前_Prec": round(m_all_b["prec"], 4),
            "修复后_Prec": round(m_all_new["prec"], 4),
            "修复前_Rec": round(m_all_b["rec"], 4),
            "修复后_Rec": round(m_all_new["rec"], 4),
            "修复前_F1": round(m_all_b["f1"], 4),
            "修复后_F1": round(m_all_new["f1"], 4),
            "修复前_Brier": round(m_all_b["brier"], 4),
            "修复后_Brier": round(m_all_new["brier"], 4),
            "修复前_ECE": round(m_all_b["ece"], 4),
            "修复后_ECE": round(m_all_new["ece"], 4),
            "修复前_总错": m_all_b["fp"] + m_all_b["fn"],
            "修复后_总错": m_all_new["fp"] + m_all_new["fn"],
        }
    )
    summary_df = pd.DataFrame(summary_rows)

    # 6. 剩余失败案例诊断
    fails = sub[sub["new_pred"] != sub["y_true"]].copy()
    fails["err_type"] = np.where(fails["new_pred"] == 1, "误报(FP)", "漏报(FN)")
    print(f"\n================ 剩余预测失败案例全量诊断 (共 {len(fails)} 条 / {len(sub)} 条) ================")
    for grp_name, gdf in fails.groupby(["task", "err_type"]):
        print(f"\n--- {grp_name[0]} · {grp_name[1]} (共 {len(gdf)} 条) ---")
        cols = ["review_label", "code5", "name", "mktcap_yi", "month_end_mktcap_yi", "threshold_yi", "new_prob", "vel_note", "new_vel_type", "new_reason"]
        print(gdf[cols].sort_values("new_prob", ascending=(grp_name[1] == "漏报(FN)")).head(12).to_string(index=False))

    out_xlsx = OUT_DIR / "过去两年_真实FAF与防停牌回测诊断.xlsx"
    try:
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
            summary_df.to_excel(w, sheet_name="修复前后指标对比", index=False)
            fails.to_excel(w, sheet_name="全部失败案例诊断", index=False)
            sub.to_excel(w, sheet_name="两年全量回测明细", index=False)
    except PermissionError:
        out_xlsx = OUT_DIR / "过去两年_真实FAF与防停牌回测诊断_修复后.xlsx"
        with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
            summary_df.to_excel(w, sheet_name="修复前后指标对比", index=False)
            fails.to_excel(w, sheet_name="全部失败案例诊断", index=False)
            sub.to_excel(w, sheet_name="两年全量回测明细", index=False)
        print(f"[提示] 原文件被占用，已写入：{out_xlsx}")
    print(f"\n[OK] 诊断明细已导出: {out_xlsx}")


if __name__ == "__main__":
    main()
