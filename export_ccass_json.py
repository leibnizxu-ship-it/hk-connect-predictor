"""
将港股通预测模型（630/1231 半年大考 + 331/930 季度快通）最新结果原子导出为轻量 JSON，
供 ccass-tracker 的独立导航页 /connect 及后端 /api/connect 零依赖读取。

特性：
1. 原子写入（写 .tmp 后 os.replace），防止容器并发读取出现半截 JSON；
2. 严控单文件体积 < 90KB（满足 ccass-tracker .githooks/pre-commit 的 100KB 上限）；
3. json.dumps(..., allow_nan=False) 严格校验零 NaN / 零 Infinity；
4. 失败熔断：若输入 Excel 缺失则跳过该期、不清空覆盖已有有效 JSON。
"""

import argparse
from datetime import date, datetime
import json
import math
import os
from pathlib import Path

import pandas as pd

from config import (
    DATA_DIR,
    MODEL_CONFIG,
    OUTPUT_DIR,
    QUARTERLY_FAST_ENTRY_CONFIG,
    RAW_DIR,
    get_upcoming_reviews,
)

DEFAULT_DEMO_OUT = Path(__file__).resolve().parent.parent / "ccass_tracking" / "demo" / "connect"
MAX_FILE_BYTES = 90 * 1024  # 严格 < 90KB
WATCH_IN_MIN_PROB = 30.0  # 观察池下限：纳入概率严格大于 30% 且未达 45% 决策线


def _clean_num(val, digits: int = 2, default=None):
    try:
        if val is None or pd.isna(val):
            return default
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return round(f, digits)
    except Exception:
        return default


def _clean_int(val, default: int = 0) -> int:
    v = _clean_num(val, 0, None)
    return int(v) if v is not None else default


def _clean_bool(val) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return False
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "yes", "y", "是")
    return bool(val)


def _clean_str(val, default: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)) or pd.isna(val):
        return default
    return str(val).strip()


def _latest_excel(stem: str) -> Path | None:
    cands = [p for p in OUTPUT_DIR.glob(f"{stem}*.xlsx") if not p.name.startswith("~$")]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime)


def _atomic_write_json(path: Path, payload: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = text.encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return len(data)


def _classify_semi_bucket(in_ggt: bool, cat: str, in_p: float, out_p: float) -> str:
    if ("排雷" in cat) or ("合规" in cat) or ("-PF" in cat):
        return "blocked"
    if not in_ggt:
        if in_p >= 75.0 or cat.startswith("高概率新纳入"):
            return "high_in"
        if in_p >= 45.0:
            return "borderline_in"
        if in_p > WATCH_IN_MIN_PROB:
            return "watch_in"
        return "other_in"
    else:
        if out_p >= 50.0 or cat.startswith("高概率调出"):
            return "high_out"
        if out_p >= 35.0:
            return "borderline_out"
        return "safe"


def _load_2y_backtest_metrics() -> dict:
    """动态读取过去两年真实 FAF 回测诊断报表「修复前后指标对比」的修复后指标；缺失时回退到最近一次实测值（消除硬编码漂移）。"""
    fallback = {"in_acc": 97.56, "all_acc": 97.03, "brier": 0.0274, "ece": 2.36, "note": "近2年真实FAF校准回测(1,854条，回退值)"}
    xlsx = _latest_excel("过去两年_真实FAF与防停牌回测诊断")
    if xlsx is None or not xlsx.exists():
        return fallback
    try:
        df = pd.read_excel(xlsx, sheet_name="修复前后指标对比").set_index("维度")
        n_all = _clean_int(df.loc["合并总计", "样本数"], 1854)
        return {
            "in_acc": round(float(df.loc["纳入预测", "修复后_Acc"]) * 100.0, 2),
            "all_acc": round(float(df.loc["合并总计", "修复后_Acc"]) * 100.0, 2),
            "brier": round(float(df.loc["合并总计", "修复后_Brier"]), 4),
            "ece": round(float(df.loc["合并总计", "修复后_ECE"]) * 100.0, 2),
            "note": f"近2年真实FAF校准回测({n_all:,}条)",
        }
    except Exception as exc:
        print(f"[提示] 读取两年回测指标失败，使用回退值: {exc}")
        return fallback


def _build_semi_payload(review: str) -> tuple[dict, dict] | tuple[None, None]:
    xlsx = _latest_excel(f"港股通预测报告_{review}")
    raw_csv = RAW_DIR / f"stock_metrics_{review}.csv"
    if xlsx is None or not xlsx.exists():
        print(f"[跳过] 未找到 {review} Excel 报告")
        return None, None

    df_sum = pd.read_excel(xlsx, sheet_name="预测摘要与动态门槛").set_index("指标")["数值"]
    df_all = pd.read_excel(xlsx, sheet_name="全量明细表", dtype={"代码": str})
    df_all["code"] = df_all["代码"].astype(str).str.zfill(5)
    mkt_col = (
        "考察期日均港股市值(亿港元)"
        if "考察期日均港股市值(亿港元)" in df_all.columns
        else "考察期月末平均港股市值(亿港元)"
    )

    # 补充 raw_csv 中的精确布尔旗标与真实 FAF
    raw_map = {}
    if raw_csv.exists():
        rdf = pd.read_csv(raw_csv, dtype={"symbol": str})
        rdf["symbol"] = rdf["symbol"].astype(str).str.zfill(5)
        raw_map = rdf.set_index("symbol").to_dict(orient="index")

    in_cut = _clean_num(df_sum.get("动态 94% 纳入市值线（亿港元）"), 2, 92.0)
    out_cut = _clean_num(df_sum.get("动态 96% 保留市值线（亿港元）"), 2, 59.0)
    ref_rem = _clean_str(df_sum.get("测算基准日 / 预计剩余交易日"), "")
    eff_txt = _clean_str(df_sum.get("预计公布/生效时间"), "")
    total_n = _clean_int(df_sum.get("选股池样本总数"), len(df_all))
    ggt_n = _clean_int(df_sum.get("现行港股通样本数"), 0)

    items = []
    search_index = []
    # high_out = 调出决策线(out_p>=50%)；high_out_70 = Excel 摘要口径(>=70%高危调出)；
    # blocked = 合规排雷（含持续停牌不予纳入）；blocked_susp 为其中因停牌被拦截者，blocked_compliance 为纯合规硬排雷。
    counts = {"high_in": 0, "borderline_in": 0, "watch_in": 0, "high_out": 0, "high_out_70": 0, "blocked": 0, "blocked_susp": 0, "blocked_compliance": 0}

    for _, r in df_all.iterrows():
        code = r["code"]
        name = _clean_str(r.get("简称"), code)
        in_ggt = _clean_bool(r.get("现行港股通"))
        cat = _clean_str(r.get("预测分类"), "")
        in_p = _clean_num(r.get("纳入概率(%)"), 1, 0.0)
        out_p = _clean_num(r.get("调出概率(%)"), 1, 0.0)
        mkt = _clean_num(r.get(mkt_col), 2, 0.0)
        me_mkt = _clean_num(r.get("12个月月末平均市值(亿港元)"), 2, mkt)
        req_mkt = _clean_num(r.get("剩余交易日需维持市值(亿港元)"), 2, None)
        vel_pass = _clean_bool(r.get("换手率达标"))
        vel_type = _clean_str(r.get("流动性判定口径"), "")
        vel_m = _clean_int(r.get("换手达标月数"), 0)
        obs_m = _clean_int(r.get("观测月数"), 0)
        med_vel = _clean_num(r.get("月换手率中位数(%)"), 3, None)
        f_score = _clean_num(r.get("财报基本面得分(0-100)"), 1, 50.0)
        reason = _clean_str(r.get("核心判定依据"), "")
        list_date = _clean_str(r.get("上市日期"), "")

        bucket = _classify_semi_bucket(in_ggt, cat, in_p, out_p)
        if bucket in counts:
            counts[bucket] += 1
        if in_ggt and (out_p >= 70.0 or cat.startswith("高概率调出")):
            counts["high_out_70"] += 1
        if bucket == "blocked":
            if "停牌" in cat:
                counts["blocked_susp"] += 1
            else:
                counts["blocked_compliance"] += 1

        rm = raw_map.get(code, {})
        faf = _clean_num(rm.get("estimated_faf"), 2, 1.0)
        is_wvr = _clean_bool(rm.get("is_wvr"))
        is_ah = _clean_bool(rm.get("is_ah"))
        is_ah_st = _clean_bool(rm.get("is_ah_st"))
        is_18a = _clean_bool(rm.get("is_18a_biotech"))
        is_18c = _clean_bool(rm.get("is_18c_tech"))
        is_pf = _clean_bool(rm.get("is_public_float_issue"))
        is_sec = _clean_bool(rm.get("is_secondary_listing"))
        sfc_flag = _clean_bool(r.get("SFC股权高度集中"))

        # 精简全市场检索索引（涵盖全部现行港股通 + 全部 >=20亿 港股 + 全部可行动标的，控单文件 <90KB）
        b_short = {"high_in": "hi", "borderline_in": "bi", "watch_in": "wi", "high_out": "ho", "borderline_out": "bo", "blocked": "bk", "safe": "sf"}.get(bucket, "ot")
        is_actionable = bucket in ("high_in", "borderline_in", "watch_in", "high_out", "blocked") or (bucket == "borderline_out")
        if is_actionable or in_ggt or (mkt >= 20.0):
            prob_main = out_p if in_ggt else in_p
            search_index.append([code, name[:10], 1 if in_ggt else 0, prob_main, round(mkt, 1), b_short])

        if is_actionable:
            # 精简 flags 数组（仅列真值标签，省体积且前端直接渲染徽章）
            tags = []
            if is_wvr: tags.append("WVR")
            if is_ah: tags.append("A+H-ST" if is_ah_st else "A+H")
            if is_18a: tags.append("18A")
            if is_18c: tags.append("18C")
            if is_pf: tags.append("-PF")
            if is_sec: tags.append("-S")
            if sfc_flag: tags.append("SFC")

            thr = out_cut if in_ggt else in_cut
            items.append(
                {
                    "code": code,
                    "name": name,
                    "in_ggt": in_ggt,
                    "bucket": bucket,
                    "cat": "观察池(>30%)" if bucket == "watch_in" else cat,
                    "in_p": in_p,
                    "out_p": out_p,
                    "mkt": mkt,
                    "me_mkt": me_mkt,
                    "req_mkt": req_mkt,
                    "vel_ok": vel_pass,
                    "vel_t": vel_type,
                    "vel_m": f"{vel_m}/{obs_m}",
                    "med_v": med_vel,
                    "faf": faf,
                    "f_sc": f_score,
                    "ld": list_date,
                    "tags": tags,
                    "dims": {
                        "mkt": f"日均{mkt:.1f}亿 / 门槛{thr:.1f}亿 (月末{me_mkt:.1f}亿)",
                        "liq": f"{vel_type} ({vel_m}/{obs_m}月, FAF={int(round(faf*100))}%)",
                        "comp": "、".join(tags) if tags else "合规正常",
                        "susp": "停牌预警" if "停牌" in reason else "交易正常",
                        "fund": f"{f_score:.0f}/100" + (" (18A/18C免盈利扣分)" if (is_18a or is_18c) else ""),
                    },
                    "reason": reason,
                }
            )

    # 排序：高概率纳入/边缘按 in_p 降序，调出按 out_p 降序，排雷按 mkt 降序
    b_order = {"high_in": 0, "borderline_in": 1, "watch_in": 2, "high_out": 3, "borderline_out": 4, "blocked": 5}
    items.sort(key=lambda x: (b_order.get(x["bucket"], 9), -(x["out_p"] if x["in_ggt"] else x["in_p"]), -x["mkt"]))

    meta = {
        "review": review,
        "engine": "semi",
        "label": f"{review} 半年大考" if review == "2026_1231" else f"{review} 提前布局",
        "ref_rem": ref_rem,
        "effective": eff_txt,
        "total_n": total_n,
        "ggt_n": ggt_n,
        "in_cut_yi": in_cut,
        "out_cut_yi": out_cut,
        "mkt_basis": _clean_str(df_sum.get("HSCI 主市值口径"), "非停牌交易日日均市值（官方 2024_1231 起）"),
        "counts": counts,
        "thresholds": {"in_watch": WATCH_IN_MIN_PROB, "in_border": 45, "in_high": 75, "out_high": 50, "out_high_strict": 70},
        "weights": {
            "in": MODEL_CONFIG["in_weights"],
            "out": MODEL_CONFIG["out_weights"],
        },
        "backtest": _load_2y_backtest_metrics(),
        "count_notes": {
            "high_out": "调出决策线(调出概率>=50%)单元格家数",
            "high_out_70": "与 Excel 摘要同口径的高危调出(>=70%)家数",
            "watch_in": "观察池：纳入概率严格大于30%且未达45%决策线的非港股通标的（仅展示跟踪，不进入可行动池）",
            "blocked": "合规排雷合计(含持续停牌不予纳入)",
            "blocked_susp": "其中因持续停牌拦截家数",
            "blocked_compliance": "其中纯合规硬排雷(SFC/-S/-SS/-PF/高危合规调出)家数",
        },
        "search_total": len(search_index),
    }
    return {"meta": meta, "items": items, "search_index": search_index}, meta


def _build_quarterly_payload() -> tuple[dict, dict] | tuple[None, None]:
    xlsx = _latest_excel("港股通331与930季度快速纳入回测与阈值优化报告")
    if xlsx is None or not xlsx.exists():
        print("[跳过] 未找到 331/930 季度快速纳入 Excel 报告")
        return None, None

    df_sum = pd.read_excel(xlsx, sheet_name="总体回测与最优阈值结论")
    df_10p = pd.read_excel(xlsx, sheet_name="分10期回测明细")
    df_latest = pd.read_excel(xlsx, sheet_name="最新一期2026_0930复盘", dtype={"symbol": str})
    df_all = pd.read_excel(xlsx, sheet_name="10期全量候选打分明细", dtype={"symbol": str})

    df_latest["symbol"] = df_latest["symbol"].astype(str).str.zfill(5)
    df_all["symbol"] = df_all["symbol"].astype(str).str.zfill(5)

    row_opt = df_sum.iloc[0]
    dec_thr = _clean_num(QUARTERLY_FAST_ENTRY_CONFIG["decision_in_prob"], 2, 0.55)

    def _pack_q_row(r):
        tags = []
        if _clean_bool(r.get("is_wvr")): tags.append("WVR")
        if _clean_bool(r.get("is_ah")): tags.append("A+H")
        if _clean_bool(r.get("is_18a_18c")): tags.append("18A/18C")
        p_pct = round(_clean_num(r.get("pred_prob"), 4, 0.0) * 100.0, 1)
        mkt = _clean_num(r.get("avg_mktcap_yi"), 2, 0.0)
        cut = _clean_num(r.get("large_mid_cutoff_yi"), 2, 190.0)
        faf = _clean_num(r.get("faf_used"), 2, 1.0)
        v_t = _clean_str(r.get("velocity_type"), "")
        reason = _clean_str(r.get("pred_reason"), "")
        return {
            "review": _clean_str(r.get("review_label"), ""),
            "eff": _clean_str(r.get("effective_date"), ""),
            "code": r["symbol"],
            "name": _clean_str(r.get("name_cn"), r["symbol"]),
            "ld": _clean_str(r.get("list_date"), ""),
            "y_true": _clean_int(r.get("y_true"), 0),
            "in_p": p_pct,
            "cat": _clean_str(r.get("pred_category"), ""),
            "mkt": mkt,
            "cut": cut,
            "faf": faf,
            "vel_ok": _clean_bool(r.get("velocity_pass")),
            "vel_t": v_t,
            "tags": tags,
            "dims": {
                "mkt": f"上市至截算日均{mkt:.1f}亿 / 大中型股线{cut:.1f}亿",
                "liq": f"{v_t} (FAF={int(round(faf*100))}%)",
                "comp": "、".join(tags) if tags else "常规主板新股",
                "susp": f"零成交占比{round(_clean_num(r.get('zero_vol_ratio'),3,0.0)*100,1)}%",
                "fund": "季度快通仅看大中型股市值+流动性",
            },
            "reason": reason,
        }

    latest_items = [_pack_q_row(r) for _, r in df_latest.iterrows()]
    star_df = df_all[df_all["y_true"] == 1].sort_values(["review_label", "avg_mktcap_yi"], ascending=[False, False])
    star_items = [_pack_q_row(r) for _, r in star_df.iterrows()]

    periods_10 = []
    for _, r in df_10p.iterrows():
        periods_10.append(
            {
                "review": _clean_str(r.get("考察期"), ""),
                "eff": _clean_str(r.get("生效日"), ""),
                "cut": _clean_num(r.get("大中型股门槛(亿)"), 2, 0.0),
                "n": _clean_int(r.get("样本数"), 0),
                "pos": _clean_int(r.get("正例数"), 0),
                "pred": _clean_int(r.get("预测入通数"), 0),
                "tp": _clean_int(r.get("TP"), 0),
                "fp": _clean_int(r.get("FP"), 0),
                "fn": _clean_int(r.get("FN"), 0),
                "acc": round(_clean_num(r.get("Accuracy"), 4, 0.0) * 100.0, 1),
            }
        )

    meta = {
        "review": "quarterly",
        "engine": "quarterly",
        "label": "331 / 930 季度快速纳入",
        "latest_review": "2026_0930",
        "lm_cut_yi": 189.96,
        "decision_thr_pct": int(round(dec_thr * 100)),
        "counts": {
            "latest_n": len(latest_items),
            "latest_pos": sum(1 for x in latest_items if x["y_true"] == 1),
            "star_n": len(star_items),
            "periods_n": len(periods_10),
        },
        "backtest": {
            "acc": round(_clean_num(row_opt.get("Accuracy"), 4, 0.9563) * 100.0, 2),
            "prec": round(_clean_num(row_opt.get("Precision"), 4, 0.7037) * 100.0, 2),
            "rec": round(_clean_num(row_opt.get("Recall"), 4, 0.95) * 100.0, 2),
            "f1": _clean_num(row_opt.get("F1"), 4, 0.8085),
            "brier": _clean_num(row_opt.get("Brier_Score"), 4, 0.0412),
            "ece": round(_clean_num(row_opt.get("ECE"), 4, 0.0699) * 100.0, 2),
            "auc": _clean_num(row_opt.get("AUC_ROC"), 4, 0.9816),
            "recent_5p_acc": 100.0,
        },
    }
    return {"meta": meta, "latest_items": latest_items, "periods": periods_10, "stars": star_items}, meta


# 各期「公告披露日」与「调整生效日」不同的情况：
# 来源为深交所/上交所《关于深港通下的港股通标的证券名单调整的公告》的发布时间（落款日）。
# 其余各期公告均在生效日当天发布，披露日与生效日相同。
HISTORY_DISCLOSURE_DATE_OVERRIDES = {
    "2024_0630": ("2024-09-09", "2024-09-10"),  # 公告 2024-09-09，2024-09-10 生效
    "2025_1231": ("2026-03-06", "2026-03-09"),  # 公告 2026-03-06，2026-03-09 生效
}
# 历史战绩展示范围：固定从 2024 年半年/季度考察期开始，2023_1231 及更早不再展示。
HISTORY_START = date(2024, 1, 1)

# 历史战绩误报/漏报的专属具体原因（按 (review_label, symbol) 精确说明；后续新期次未命中时走自动兜底）。
# 依据：回测明细的 pred_prob / pred_reason / mktcap_yi / threshold_yi / list_date，以及 ground_truth 的实际入通时点。
HISTORY_ERROR_REASONS = {
    ("2024_0331", "02477"): "误报：上市不足3个月（2024-01-12上市），模型按2/3月流动性补充测试给73.4%，但Q1快通实际未纳入；该股2025_1231才入通，属提前预测。",
    ("2024_0331", "02498"): "漏报：实际快通入通；日均市值184.4亿达线（140亿），但上市仅1个月、模型流动性评估0/3月未达标，封顶25%低于季度快通55%决策线。",
    ("2024_0630", "00023"): "误报：模型按市值264.1亿、流动性达标给90%；实际2025_1231才重新入通（2023_0630曾调出），属提前预测。",
    ("2024_0630", "02477"): "误报：上市不足12个月的新股，模型按市值151.6亿、流动性补充测试达标给90%；实际2025_1231才入通，属提前预测。",
    ("2024_0630", "02799"): "误报：2023_1231调出后，模型按市值128.5亿、流动性达标给90%；实际2024_1231才重新入通，属提前预测1期。",
    ("2024_0630", "00308"): "误报：2023_1231调出后，模型按市值75.9亿、流动性达标给89.6%；实际2024_1231才重新入通，属提前预测1期。",
    ("2024_0630", "02522"): "误报：次新股2024-06-07上市，模型按市值61.7亿、流动性达标给61.9%；实际2024_1231才入通，属提前预测1期。",
    ("2024_0630", "03931"): "误报：模型因换手率处于FAF缓冲带（成交活跃）给50%边缘分；实际2024_1231才入通，属提前预测1期。",
    ("2024_0630", "03939"): "误报：模型因换手率处于FAF缓冲带（成交活跃）给50%边缘分；实际2024_1231才入通，属提前预测1期。",
    ("2024_0630", "00173"): "漏报：实际入通；市值63.6亿高于线57.6亿，但模型换手率测试未达标封顶25%，属换手率/FAF口径偏低。",
    ("2024_0630", "03877"): "漏报：实际入通；市值89.1亿高于线57.6亿，但模型换手率测试未达标封顶25%，属换手率/FAF口径偏低。",
    ("2024_0630", "06963"): "漏报：实际入通；市值124.3亿高于线57.6亿，但模型换手率测试未达标封顶25%，属换手率/FAF口径偏低。",
    ("2024_1231", "00023"): "误报：模型按市值257.5亿、流动性达标给90%；实际2025_1231才重新入通（2023_0630曾调出），属提前预测。",
    ("2024_1231", "00813"): "误报：2024_0630被调出后，模型仍按市值83.7亿、流动性达标给90%；该股此后持续未再纳入（至2026_0630）。",
    ("2024_1231", "02007"): "误报：2024-07-10被调出后，模型按市值302.3亿、流动性达标给90%；实际2025_0630才重新入通，属提前预测1期。",
    ("2024_1231", "02473"): "误报：2023-11-09上市的新股，模型按市值129.5亿、流动性达标给90%；实际2025_0630才入通，属提前预测1期。",
    ("2024_1231", "06993"): "误报：2023_0630调出后，模型按市值137.1亿、流动性达标给90%；实际2025_0630才重新入通，属提前预测1期。",
    ("2024_1231", "01729"): "误报：模型按市值66.5亿、流动性达标给71.8%；实际2025_0630才入通，属提前预测1期。",
    ("2024_1231", "02696"): "误报：模型按市值66.6亿、流动性达标给71.7%；实际直到2026_0630才入通，属提前预测。",
    ("2024_1231", "00884"): "误报：2024_0630被调出后，模型按市值62.7亿、流动性达标给57.4%；该股此后持续未再纳入（至2026_0630）。",
    ("2024_1231", "03393"): "误报：模型按市值60.8亿、流动性达标给51.3%；实际2025_1231才入通，属提前预测。",
    ("2024_1231", "02477"): "误报：模型因换手率处于FAF缓冲带（成交活跃）给50%边缘分；实际2025_1231才入通，属提前预测。",
    ("2024_1231", "00041"): "漏报：实际入通；市值85.4亿高于线59.8亿，但换手率处于FAF缓冲带（成交偏低）封顶30%，属换手率/FAF口径偏低。",
    ("2024_1231", "00697"): "漏报：实际入通（2024_0630调出后回归）；市值102.8亿高于线59.8亿，但换手率处于FAF缓冲带（成交偏低）封顶30%。",
    ("2024_1231", "02232"): "漏报：实际入通；市值104.7亿高于线59.8亿，但换手率处于FAF缓冲带（成交偏低）封顶30%，属换手率/FAF口径偏低。",
    ("2024_1231", "02507"): "漏报：2024-07-12新上市；市值78.1亿高于线59.8亿，但换手率处于FAF缓冲带（成交偏低）封顶30%，属换手率/FAF口径偏低。",
    ("2024_1231", "06623"): "漏报：实际入通；市值204.7亿远高于线59.8亿，但模型换手率测试未达标封顶25%，属换手率/FAF口径偏低。",
    ("2025_0630", "00023"): "误报：模型按市值274.5亿、流动性达标给90%；实际2025_1231才重新入通（2023_0630曾调出），属提前预测1期。",
    ("2025_0630", "00813"): "误报：2024_0630调出后，模型按市值97.3亿、流动性达标给90%；该股此后持续未再纳入（至2026_0630）。",
    ("2025_0630", "02696"): "误报：模型按市值95.4亿、流动性达标给89.1%；实际2026_0630才入通，属提前预测。",
    ("2025_0630", "00069"): "误报：2023_1231调出后未再纳入；模型因换手率处于FAF缓冲带（成交活跃）给50%，实际至2026_0630仍未回归。",
    ("2025_0630", "00659"): "误报：2024_1231调出后，模型因换手率处于FAF缓冲带（成交活跃）给50%；实际2025_1231才重新入通，属提前预测1期。",
    ("2025_1231", "02696"): "误报：模型按市值179.1亿、流动性达标给90%；实际2026_0630才入通，属提前预测1期（纳入时点滞后）。",
    ("2025_1231", "00376"): "误报：市值110.7亿、成交额补充测试达标，历史SFC公告已降级软提示，模型给71.2%；实际2026_0630才入通，属提前预测1期。",
    ("2025_1231", "01672"): "误报：市值96.8亿刚过线93.1亿、流动性达标（18A豁免未盈利扣分），模型给56.4%；实际2026_0630才入通，属提前预测1期。",
    ("2025_1231", "00340"): "误报：市值95.7亿略高于线93.1亿、流动性达标，模型给54.5%；实际2026_0630才入通，属提前预测1期。",
    ("2025_1231", "00069"): "误报：2023_1231调出后未再纳入；模型因换手率处于FAF缓冲带（成交活跃）给50%，实际至2026_0630仍未回归。",
    ("2025_1231", "01440"): "误报：受SFC公告软惩罚但市值370.2亿、换手处FAF缓冲带，模型给50%；实际2026_0630才入通，属提前预测1期。",
    ("2025_1231", "06090"): "漏报：实际入通；当期日均市值89.8亿低于模型94%入围线93.1亿（低3.3亿），模型给38.9%，门槛估算偏高。",
    ("2026_0630", "02225"): "漏报：实际入通；市值103.6亿刚过线101.6亿、流动性达标，但受SFC公告重度软惩罚压至22.9%，低于45%决策线。",
    ("2025_0630", "02477"): "误报：成交额达标但换手达标月数<50%弱参考给45%边缘分；实际2025_1231才入通，属提前预测1期。",
    ("2025_1231", "02670"): "误报：2025-10-16上市次新股，成交额达标但换手达标月数<50%弱参考给45%；实际2026_0630才入通，属提前预测1期（后于2026-09-23调出）。",
}


def _build_history_payload(cur_day: date) -> tuple[dict | None, dict | None]:
    """2024 年以来全部披露日的入通预测战绩；逐期带实际入通、漏报 FN、误报 FP 明细。"""
    semi_x = _latest_excel("港股通模型五年回测误差报告_优化后")
    q_x = _latest_excel("港股通331与930季度快速纳入回测与阈值优化报告")
    if semi_x is None or q_x is None:
        return None, None
    try:
        semi = pd.read_excel(semi_x, sheet_name="五年全量回测明细", dtype={"symbol": str})
        qtr = pd.read_excel(q_x, sheet_name="10期全量候选打分明细", dtype={"symbol": str})
    except Exception as e:
        print(f"[WARN] 历史战绩读取失败，跳过：{e}")
        return None, None

    start = HISTORY_START
    end = cur_day

    def _code(v) -> str:
        s = _clean_str(v, "")
        if s.endswith(".0"):
            s = s[:-2]
        return s.zfill(5) if s.isdigit() else s

    def _collect(df, name_col, kind, kind_label, periods):
        decision_thr = float(
            MODEL_CONFIG["decision_in_prob"] if kind == "semi"
            else QUARTERLY_FAST_ENTRY_CONFIG["decision_in_prob"]
        )
        df = df.copy()
        df["_eff"] = pd.to_datetime(df["effective_date"], errors="coerce")
        df = df[df["_eff"].notna()]
        for rv, g in df.groupby("review_label", sort=False):
            rv_s = _clean_str(rv, "")
            if rv_s[:4] < "2024":
                continue
            eff = g["_eff"].iloc[0].strftime("%Y-%m-%d")
            eff_d = g["_eff"].iloc[0].date()
            notice = HISTORY_DISCLOSURE_DATE_OVERRIDES.get(rv_s, (eff, eff))[0]
            notice_d = date.fromisoformat(notice)
            if notice_d < start or notice_d > end:
                continue
            y = g["y_true"].apply(lambda v: 1 if _clean_int(v, 0) == 1 else 0)
            # 与实盘一致的命中阈值：半年度纳入 ≥45%（decision_in_prob），季度快通 ≥55%。
            p = (pd.to_numeric(g["pred_prob"], errors="coerce").fillna(0.0) >= decision_thr).astype(int)
            tp = int(((y == 1) & (p == 1)).sum())
            fp = int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            tn = int(((y == 0) & (p == 0)).sum())
            n = int(len(g))
            label = (f"{rv_s} 半年大考" if kind == "semi"
                     else f"{rv_s} {'Q1' if rv_s.endswith('0331') else 'Q3'} 季度快通")

            def _fallback_reason(row, is_fp):
                code = _code(row.get("symbol"))
                prob = _clean_num(row.get("pred_prob"), 4, 0.0)
                prob = float(prob or 0.0)
                pct = prob * 100.0 if prob <= 1.0 else prob
                basis = _clean_str(row.get("pred_reason"), "") or "判定依据未记录"
                later = sorted(x for x in actual_add_periods.get(code, set()) if x > rv_s)
                if is_fp:
                    tail = f"实际于{later[0]}才入通（提前预测）" if later else "此后至最新披露期未再入通"
                    return f"误报：模型给{pct:.1f}%但当期实际未入通；{tail}；模型依据：{basis[:60]}。"
                return f"漏报：实际入通；模型因{basis[:70]}，仅给{pct:.1f}%（低于{decision_thr * 100:.0f}%决策线）。"

            def _item(row, with_reason=False, error_reason=None):
                prob = _clean_num(row.get("pred_prob"), 4, 0.0)
                prob = float(prob or 0.0)
                it = {
                    "code": _code(row.get("symbol")),
                    "name": _clean_str(row.get(name_col), "") or _code(row.get("symbol")),
                    "prob": round(prob * 100.0 if prob <= 1.0 else prob, 1),
                    "cat": _clean_str(row.get("pred_category"), ""),
                }
                if with_reason:
                    it["reason"] = _clean_str(row.get("pred_reason"), "")[:90]
                if error_reason:
                    it["error_reason"] = _clean_str(error_reason, "")[:180]
                return it

            added = []
            for i, row in g[y == 1].iterrows():
                hit = int(p.loc[i]) == 1
                code = _code(row.get("symbol"))
                err = None
                if not hit:
                    err = HISTORY_ERROR_REASONS.get((rv_s, code)) or _fallback_reason(row, False)
                it = _item(row, with_reason=not hit, error_reason=err)
                it["hit"] = hit
                added.append(it)
            added.sort(key=lambda x: (1 if x["hit"] else 0, -x["prob"]))
            fp_items = []
            for i, row in g[(y == 0) & (p == 1)].iterrows():
                code = _code(row.get("symbol"))
                err = HISTORY_ERROR_REASONS.get((rv_s, code)) or _fallback_reason(row, True)
                fp_items.append(_item(row, with_reason=True, error_reason=err))
            fp_items.sort(key=lambda x: -x["prob"])
            periods.append({
                "id": f"{kind}_{rv_s}",
                "kind": kind,
                "kindLabel": kind_label,
                "review": rv_s,
                "date": notice,                 # 公告披露日（交易所公告发布时间）
                "disclosure_date": notice,
                "effective_date": eff,          # 名单调整生效日
                "label": label,
                "stats": {
                    "n": n, "actual": tp + fn, "pred": tp + fp,
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "acc": round((tp + tn) / n * 100.0, 1) if n else 0.0,
                    "precision": round(tp / (tp + fp) * 100.0, 1) if (tp + fp) else 0.0,
                    "recall": round(tp / (tp + fn) * 100.0, 1) if (tp + fn) else 0.0,
                    "errors": fp + fn,
                },
                "added": added,
                "fp": fp_items,
            })

    periods: list[dict] = []
    # 半年度：同一报告含「纳入预测 / 调出预测」两任务，历史战绩统一按入通预测口径。
    if "task" in semi.columns:
        semi = semi[semi["task"] == "纳入预测"]
    # 预计算各股实际入通期次，供误报原因判断「提前预测 / 持续未再纳入」。
    actual_add_periods: dict[str, set[str]] = {}
    for _df in (semi, qtr):
        if "y_true" not in _df.columns:
            continue
        for _, _row in _df.iterrows():
            if _clean_int(_row.get("y_true"), 0) != 1:
                continue
            _rv = _clean_str(_row.get("review_label"), "")
            _cd = _code(_row.get("symbol"))
            actual_add_periods.setdefault(_cd, set()).add(_rv)
    _collect(semi, "name", "semi", "半年大考", periods)
    _collect(qtr, "name_cn", "quarterly", "季度快通", periods)
    if not periods:
        return None, None

    periods.sort(key=lambda x: (x["date"], x["review"]), reverse=True)
    keys = ("n", "actual", "pred", "tp", "fp", "fn", "tn")
    tot = {k: sum(p["stats"][k] for p in periods) for k in keys}
    n_all = tot["n"]
    summary = {
        **tot,
        "acc": round((tot["tp"] + tot["tn"]) / n_all * 100.0, 1) if n_all else 0.0,
        "precision": round(tot["tp"] / (tot["tp"] + tot["fp"]) * 100.0, 1) if (tot["tp"] + tot["fp"]) else 0.0,
        "recall": round(tot["tp"] / (tot["tp"] + tot["fn"]) * 100.0, 1) if (tot["tp"] + tot["fn"]) else 0.0,
        "errors_n": tot["fp"] + tot["fn"],
    }
    meta = {
        "review": "history",
        "engine": "history",
        "label": "历史战绩（2024 年以来）",
        "from": start.isoformat(),
        "to": end.isoformat(),
        "counts": {
            "periods_n": len(periods),
            "semi_n": sum(1 for p in periods if p["kind"] == "semi"),
            "quarterly_n": sum(1 for p in periods if p["kind"] == "quarterly"),
            "actual_n": tot["actual"],
            "errors_n": summary["errors_n"],
            "dates_n": len({p["date"] for p in periods}),
        },
        "summary": summary,
        "note": "按各期公告披露日归档（交易所名单调整公告发布时间；除 2024_0630、2025_1231 外均与生效日同日）；入通预测口径：半年度纳入概率≥45%、季度快通≥55%（与实盘决策线一致）。误报 FP = 预测入通但实际未入；漏报 FN = 实际入通但预测未入。",
    }
    return {"meta": meta, "periods": periods}, meta


def _estimate_live_lm_cut_yi(semi_reviews: list[str], fallback_yi: float = 189.96) -> tuple[float, str]:
    """基于最新全市场半年期 metrics 动态测算恒生综指大中型股（~90% 全市场累计市值 ≈ 95% 综指）参考门槛（亿港元）。"""
    for rev in semi_reviews:
        p = RAW_DIR / f"stock_metrics_{rev}.csv"
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
            col = next((c for c in ("effective_hk_mktcap_hkd", "avg_daily_hk_mktcap_hkd", "avg_mktcap_hkd") if c in df.columns), None)
            if col is None:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            vals = vals[vals > 0].sort_values(ascending=False).reset_index(drop=True)
            if len(vals) < 300:
                continue
            cum = vals.cumsum() / float(vals.sum())
            hit = vals[cum >= 0.887]
            if not hit.empty:
                cut_yi = round(float(hit.iloc[0]) / 1e8, 2)
                if 80.0 <= cut_yi <= 450.0:
                    return cut_yi, f"基于 {rev} 全市场大中型股（~95% HSCI 校准）实时锚定"
        except Exception:
            continue
    return fallback_yi, "沿用最近一期 2026_0930 实测大中型股线"


def _build_live_quarterly_payload(
    rev_cfg: dict,
    lm_cut_yi: float,
    lm_cut_src: str,
    q_backtest: dict,
    today: date,
    refresh: bool = False,
    workers: int = 4,
) -> tuple[dict, dict]:
    """为即将到来的 331 / 930 季度快通截算日生成实时预估 JSON（未开窗期展示门槛与开窗倒计时，已开窗期自动打分当季新股）。"""
    from predict_quarterly_fast_entry import (
        _load_faf_map,
        _load_histories,
        score_quarterly_candidate,
    )

    rid = rev_cfg["id"]
    dec_thr = _clean_num(QUARTERLY_FAST_ENTRY_CONFIG["decision_in_prob"], 2, 0.55)
    dec_thr_pct = int(round(dec_thr * 100))
    items: list[dict] = []

    if rev_cfg["window_open"]:
        uni_path = RAW_DIR / "universe.csv"
        if uni_path.exists():
            uni = pd.read_csv(uni_path, dtype={"symbol": str})
            uni["symbol"] = uni["symbol"].astype(str).str.zfill(5)
            uni["_ld"] = pd.to_datetime(uni.get("list_date"), errors="coerce")
            q_s = pd.Timestamp(rev_cfg["start_iso"])
            q_e = pd.Timestamp(rev_cfg["cutoff_date"])
            cand = uni[(uni["_ld"] >= q_s) & (uni["_ld"] <= q_e)].copy()
            if "board" in cand.columns:
                cand = cand[cand["board"].astype(str).str.contains("主板|Main", case=False, na=True)]
            if "is_main_board" in cand.columns:
                cand = cand[cand["is_main_board"].apply(_clean_bool)]

            snap_cands = sorted(RAW_DIR.glob("snapshot_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
            if snap_cands and not cand.empty:
                snap = pd.read_csv(snap_cands[0], dtype={"symbol": str})
                snap["symbol"] = snap["symbol"].astype(str).str.zfill(5)
                keep = [c for c in ("symbol", "issued_shares_hk", "mktcap_hkd_now", "name_cn") if c in snap.columns]
                if keep:
                    cand = cand.merge(snap[keep].drop_duplicates("symbol"), on="symbol", how="left", suffixes=("", "_snap"))
                    if "issued_shares_hk_snap" in cand.columns:
                        cand["issued_shares_hk"] = cand["issued_shares_hk"].fillna(cand["issued_shares_hk_snap"])
                    if "name_cn_snap" in cand.columns:
                        cand["name_cn"] = cand["name_cn"].fillna(cand["name_cn_snap"])

            if not cand.empty:
                syms = cand["symbol"].tolist()
                hist_map = _load_histories(syms, workers=workers, refresh=refresh)
                faf_map = _load_faf_map()
                mkt_dt = pd.Timestamp(min(today, date.fromisoformat(rev_cfg["cutoff_date"])))
                for _, row in cand.iterrows():
                    sym = row["symbol"]
                    r_in = row.copy()
                    r_in["quarter_start"] = rev_cfg["start_date"]
                    r_in["quarter_end"] = rev_cfg["end_date"]
                    r_in["large_mid_cutoff_yi"] = lm_cut_yi
                    faf_val = faf_map.get(sym, 0.25)
                    res = score_quarterly_candidate(r_in, hist_map.get(sym), faf_val, mkt_dt)
                    tags = []
                    if _clean_bool(row.get("is_wvr")): tags.append("WVR")
                    if _clean_bool(row.get("is_ah")): tags.append("A+H")
                    if _clean_bool(row.get("is_18a_18c")): tags.append("18A/18C")
                    p_pct = round(_clean_num(res.get("pred_prob"), 4, 0.0) * 100.0, 1)
                    mkt = _clean_num(res.get("avg_mktcap_yi"), 2, 0.0)
                    faf_used = _clean_num(res.get("faf_used"), 2, faf_val)
                    v_t = _clean_str(res.get("velocity_type"), "")
                    items.append(
                        {
                            "review": rid,
                            "eff": rev_cfg["expected_effective"],
                            "code": sym,
                            "name": _clean_str(row.get("name_cn"), sym),
                            "ld": _clean_str(row.get("list_date"), ""),
                            "in_p": p_pct,
                            "cat": _clean_str(res.get("pred_category"), ""),
                            "mkt": mkt,
                            "cut": lm_cut_yi,
                            "faf": faf_used,
                            "vel_ok": _clean_bool(res.get("velocity_pass")),
                            "vel_t": v_t,
                            "tags": tags,
                            "dims": {
                                "mkt": f"上市至今均市值{mkt:.1f}亿 / 大中型股参考线{lm_cut_yi:.1f}亿",
                                "liq": f"{v_t} (FAF={int(round(faf_used*100))}%)",
                                "comp": "、".join(tags) if tags else "常规主板新股",
                                "susp": f"零成交占比{round(_clean_num(res.get('zero_vol_ratio'),3,0.0)*100,1)}%",
                                "fund": "季度快通仅看大中型股市值+流动性",
                            },
                            "reason": _clean_str(res.get("pred_reason"), ""),
                        }
                    )
                items.sort(key=lambda x: (-x["in_p"], -x["mkt"]))

    qual_n = sum(1 for x in items if x["in_p"] >= dec_thr_pct)
    meta = {
        "review": rid,
        "engine": "quarterly_live",
        "label": rev_cfg["label"],
        "kind": rev_cfg["kind"],
        "window_start": rev_cfg["start_iso"],
        "cutoff": rev_cfg["cutoff_date"],
        "effective": rev_cfg["expected_effective"],
        "window_open": rev_cfg["window_open"],
        "status": rev_cfg["status"],
        "status_cn": rev_cfg["status_cn"],
        "days_left": rev_cfg["days_left"],
        "days_to_open": rev_cfg["days_to_open"],
        "lm_cut_yi": lm_cut_yi,
        "lm_cut_src": lm_cut_src,
        "decision_thr_pct": dec_thr_pct,
        "updated_date": today.isoformat(),
        "counts": {
            "total_n": len(items),
            "qual_n": qual_n,
            "watch_n": sum(1 for x in items if 25.0 <= x["in_p"] < dec_thr_pct),
        },
        "backtest": q_backtest,
    }
    return {"meta": meta, "items": items}, meta


def export_all(
    out_dir: Path,
    today: date | None = None,
    refresh_qtr: bool = False,
    workers: int = 4,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cur_day = today or date.today()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    upcoming = get_upcoming_reviews(cur_day, count=4)
    reviews_index = []

    q_hist_payload, q_hist_meta = _build_quarterly_payload()
    q_bt_default = (
        q_hist_meta["backtest"]
        if q_hist_meta is not None
        else {"acc": 96.12, "prec": 73.08, "rec": 95.0, "f1": 0.8261, "brier": 0.0369, "ece": 6.53, "auc": 0.9859, "recent_5p_acc": 100.0}
    )

    semi_ids = [r["id"] for r in upcoming if r["engine"] == "semi"]
    live_lm_cut_yi, live_lm_cut_src = _estimate_live_lm_cut_yi(
        semi_ids,
        fallback_yi=q_hist_meta["lm_cut_yi"] if q_hist_meta else 189.96,
    )

    for rev_cfg in upcoming:
        rid = rev_cfg["id"]
        if rev_cfg["engine"] == "semi":
            payload, meta = _build_semi_payload(rid)
            if payload is None:
                continue
            meta["label"] = rev_cfg["label"]
            meta["cutoff"] = rev_cfg["cutoff_date"]
            meta["status"] = rev_cfg["status"]
            meta["status_cn"] = rev_cfg["status_cn"]
            meta["days_left"] = rev_cfg["days_left"]
            meta["updated_date"] = cur_day.isoformat()
            p = out_dir / rev_cfg["file"]
            act_codes = {x["code"] for x in payload["items"]}
            payload["search_index"].sort(key=lambda x: (0 if x[0] in act_codes else 1, -x[2], -x[4]))
            nbytes = _atomic_write_json(p, payload)
            target_cap = 86 * 1024
            floor_n = sum(1 for x in payload["search_index"] if x[0] in act_codes)
            if nbytes >= MAX_FILE_BYTES and payload["search_index"]:
                while nbytes >= target_cap and len(payload["search_index"]) > floor_n:
                    new_len = max(floor_n, int(len(payload["search_index"]) * 0.9))
                    payload["search_index"] = payload["search_index"][:new_len]
                    payload["meta"]["search_total"] = len(payload["search_index"])
                    nbytes = _atomic_write_json(p, payload)
            assert nbytes < MAX_FILE_BYTES, f"{p.name} 体积超限: {nbytes} bytes >= {MAX_FILE_BYTES}"
            print(f"[OK] {p.name}: {nbytes/1024:.1f} KB (items={len(payload['items'])}, search={len(payload['search_index'])})")
            reviews_index.append(
                {
                    "id": rid,
                    "file": p.name,
                    "engine": "semi",
                    "label": rev_cfg["label"],
                    "cutoff": rev_cfg["cutoff_date"],
                    "effective": rev_cfg["expected_effective"],
                    "status": rev_cfg["status"],
                    "status_cn": rev_cfg["status_cn"],
                    "window_open": True,
                    "days_left": rev_cfg["days_left"],
                    "in_cut_yi": meta["in_cut_yi"],
                    "out_cut_yi": meta["out_cut_yi"],
                    "counts": meta["counts"],
                }
            )
        else:
            ql_payload, ql_meta = _build_live_quarterly_payload(
                rev_cfg,
                lm_cut_yi=live_lm_cut_yi,
                lm_cut_src=live_lm_cut_src,
                q_backtest=q_bt_default,
                today=cur_day,
                refresh=refresh_qtr,
                workers=workers,
            )
            p = out_dir / rev_cfg["file"]
            nbytes = _atomic_write_json(p, ql_payload)
            assert nbytes < MAX_FILE_BYTES, f"{p.name} 体积超限: {nbytes} bytes >= {MAX_FILE_BYTES}"
            print(f"[OK] {p.name}: {nbytes/1024:.1f} KB (window_open={ql_meta['window_open']}, items={len(ql_payload['items'])}, lm_cut={live_lm_cut_yi}亿)")
            reviews_index.append(
                {
                    "id": rid,
                    "file": p.name,
                    "engine": "quarterly_live",
                    "label": rev_cfg["label"],
                    "cutoff": rev_cfg["cutoff_date"],
                    "effective": rev_cfg["expected_effective"],
                    "status": rev_cfg["status"],
                    "status_cn": rev_cfg["status_cn"],
                    "window_open": rev_cfg["window_open"],
                    "days_left": rev_cfg["days_left"],
                    "lm_cut_yi": live_lm_cut_yi,
                    "counts": ql_meta["counts"],
                }
            )

    if q_hist_payload is not None:
        qp = out_dir / "quarterly_latest.json"
        qnbytes = _atomic_write_json(qp, q_hist_payload)
        assert qnbytes < MAX_FILE_BYTES, f"{qp.name} 体积超限: {qnbytes} bytes >= {MAX_FILE_BYTES}"
        print(f"[OK] {qp.name}: {qnbytes/1024:.1f} KB (latest={len(q_hist_payload['latest_items'])}, stars={len(q_hist_payload['stars'])})")
        reviews_index.append(
            {
                "id": "quarterly",
                "file": qp.name,
                "engine": "quarterly",
                "hidden": True,
                "label": "历史 5 年 10 期季度快通战绩（331 / 930 回测）",
                "status": "history",
                "status_cn": "历史战绩",
                "window_open": True,
                "lm_cut_yi": q_hist_meta["lm_cut_yi"],
                "counts": q_hist_meta["counts"],
            }
        )

    hist_payload, hist_meta = _build_history_payload(cur_day)
    if hist_payload is not None:
        hp = out_dir / "history.json"
        hbytes = _atomic_write_json(hp, hist_payload)
        assert hbytes < MAX_FILE_BYTES, f"{hp.name} 体积超限: {hbytes} bytes >= {MAX_FILE_BYTES}"
        print(f"[OK] {hp.name}: {hbytes/1024:.1f} KB (periods={len(hist_payload['periods'])}, dates={hist_meta['counts']['dates_n']})")
        reviews_index.append(
            {
                "id": "history",
                "file": hp.name,
                "engine": "history",
                "label": "历史战绩（2024 年以来 · 全部披露日）",
                "status": "history",
                "status_cn": "2024 年以来",
                "window_open": True,
                "counts": hist_meta["counts"],
            }
        )

    bt2y = _load_2y_backtest_metrics()
    default_rev = next((r["id"] for r in reviews_index if r.get("window_open") and r["engine"] != "quarterly"), None)
    if not default_rev and reviews_index:
        default_rev = reviews_index[0]["id"]

    index_payload = {
        "generated_at": generated_at,
        "updated_date": cur_day.isoformat(),
        "default_review": default_rev or "2026_1231",
        "rolling_4_dates": [r["id"] for r in upcoming],
        "reviews": reviews_index,
        "summary_kpis": {
            "semi_in_acc": bt2y["in_acc"],
            "semi_all_acc": bt2y["all_acc"],
            "semi_ece": bt2y["ece"],
            "semi_brier": bt2y["brier"],
            "quarterly_acc": q_bt_default["acc"],
            "quarterly_auc": q_bt_default["auc"],
            "quarterly_latest_hit": 100.0,
        },
    }
    ip = out_dir / "index.json"
    inbytes = _atomic_write_json(ip, index_payload)
    assert inbytes < MAX_FILE_BYTES, f"{ip.name} 体积超限"
    print(f"[OK] {ip.name}: {inbytes/1024:.1f} KB -> 导出完成至 {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="原子导出全年四季滚动港股通预测 JSON 供 ccass-tracker 读取")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DEMO_OUT, help="输出目录（默认 ccass_tracking/demo/connect）")
    parser.add_argument("--refresh-qtr", action="store_true", help="强制刷新当季新股日线")
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    args = parser.parse_args()
    export_all(args.out_dir, refresh_qtr=args.refresh_qtr, workers=args.workers)
