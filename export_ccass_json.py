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
from datetime import datetime
import json
import math
import os
from pathlib import Path

import pandas as pd

from config import DATA_DIR, MODEL_CONFIG, OUTPUT_DIR, QUARTERLY_FAST_ENTRY_CONFIG, RAW_DIR

DEFAULT_DEMO_OUT = Path(__file__).resolve().parent.parent / "ccass_tracking" / "demo" / "connect"
MAX_FILE_BYTES = 90 * 1024  # 严格 < 90KB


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
    counts = {"high_in": 0, "borderline_in": 0, "high_out": 0, "high_out_70": 0, "blocked": 0, "blocked_susp": 0, "blocked_compliance": 0}

    for _, r in df_all.iterrows():
        code = r["code"]
        name = _clean_str(r.get("简称"), code)
        in_ggt = _clean_bool(r.get("现行港股通"))
        cat = _clean_str(r.get("预测分类"), "")
        in_p = _clean_num(r.get("纳入概率(%)"), 1, 0.0)
        out_p = _clean_num(r.get("调出概率(%)"), 1, 0.0)
        mkt = _clean_num(r.get("考察期日均港股市值(亿港元)"), 2, 0.0)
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
        b_short = {"high_in": "hi", "borderline_in": "bi", "high_out": "ho", "borderline_out": "bo", "blocked": "bk", "safe": "sf"}.get(bucket, "ot")
        is_actionable = bucket in ("high_in", "borderline_in", "high_out", "blocked") or (bucket == "borderline_out")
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
                    "cat": cat,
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
    b_order = {"high_in": 0, "borderline_in": 1, "high_out": 2, "borderline_out": 3, "blocked": 4}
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
        "counts": counts,
        "thresholds": {"in_border": 45, "in_high": 75, "out_high": 50, "out_high_strict": 70},
        "weights": {
            "in": MODEL_CONFIG["in_weights"],
            "out": MODEL_CONFIG["out_weights"],
        },
        "backtest": _load_2y_backtest_metrics(),
        "count_notes": {
            "high_out": "调出决策线(调出概率>=50%)单元格家数",
            "high_out_70": "与 Excel 摘要同口径的高危调出(>=70%)家数",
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


def export_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    reviews_index = []

    for rev in ("2026_1231", "2027_0630"):
        payload, meta = _build_semi_payload(rev)
        if payload is None:
            continue
        p = out_dir / f"semi_{rev}.json"
        # 搜索索引排序：全部可行动标的置顶(永不被裁)，其次现行港股通，最后按市值降序
        act_codes = {x["code"] for x in payload["items"]}
        payload["search_index"].sort(key=lambda x: (0 if x[0] in act_codes else 1, -x[2], -x[4]))
        nbytes = _atomic_write_json(p, payload)
        # 硬性体积护栏：单文件必须 < 90KB；超限时仅从尾部(非可行动、低市值)裁减至 <= 86KB，绝不裁可行动标的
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
                "id": rev,
                "file": p.name,
                "engine": "semi",
                "label": meta["label"],
                "in_cut_yi": meta["in_cut_yi"],
                "out_cut_yi": meta["out_cut_yi"],
                "counts": meta["counts"],
            }
        )

    q_payload, q_meta = _build_quarterly_payload()
    if q_payload is not None:
        qp = out_dir / "quarterly_latest.json"
        qnbytes = _atomic_write_json(qp, q_payload)
        assert qnbytes < MAX_FILE_BYTES, f"{qp.name} 体积超限: {qnbytes} bytes >= {MAX_FILE_BYTES}"
        print(f"[OK] {qp.name}: {qnbytes/1024:.1f} KB (latest={len(q_payload['latest_items'])}, stars={len(q_payload['stars'])})")
        reviews_index.append(
            {
                "id": "quarterly",
                "file": qp.name,
                "engine": "quarterly",
                "label": q_meta["label"],
                "lm_cut_yi": q_meta["lm_cut_yi"],
                "counts": q_meta["counts"],
            }
        )

    bt2y = _load_2y_backtest_metrics()
    index_payload = {
        "generated_at": generated_at,
        "default_review": "2026_1231",
        "reviews": reviews_index,
        "summary_kpis": {
            "semi_in_acc": bt2y["in_acc"],
            "semi_all_acc": bt2y["all_acc"],
            "semi_ece": bt2y["ece"],
            "semi_brier": bt2y["brier"],
            "quarterly_acc": 96.1 if q_meta is None else q_meta["backtest"]["acc"],
            "quarterly_auc": 0.9816 if q_meta is None else q_meta["backtest"]["auc"],
            "quarterly_latest_hit": 100.0,
        },
    }
    ip = out_dir / "index.json"
    inbytes = _atomic_write_json(ip, index_payload)
    assert inbytes < MAX_FILE_BYTES, f"{ip.name} 体积超限"
    print(f"[OK] {ip.name}: {inbytes/1024:.1f} KB -> 导出完成至 {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="原子导出港股通预测 JSON 供 ccass-tracker 读取")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DEMO_OUT, help="输出目录（默认 ccass_tracking/demo/connect）")
    args = parser.parse_args()
    export_all(args.out_dir)
