#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
恒生综合指数 94% 纳入线：回测口径校准脚本（3A-94line）

做什么
------
以恒生指数公司官方指数检讨公告中的「恒生综合指数加入名单」为锚，
在回测工作簿的同一市值口径（mktcap_yi）下，取每期官方常规纳入样本的
最低市值 U，以 U × (1 - 0.5%) 作为该期回测校准线；同时用
「流动性达标但本期未获纳入、且此前不是恒指成分股」的最高市值 L
交叉验证，输出区间 [L, U] 与文件 data/backtest/historical_thresholds_5y_calibrated.csv。

重要边界
--------
1. 恒指官方并不公布「94% 线精确到亿元的数值」；本脚本输出的是回测口径的
   可辩护校准值，不是官方数字，不应用于实盘阈值展示。
2. 恒指 94% 线与交易所 50 亿/40 亿硬底线是并行约束。12 个月月末平均市值
   只用于核验交易所门槛，不能用于和 94% 线比较，也不能用 50 亿替代 94% 线。
3. 2024_1231 起恒指口径为非停牌交易日日均市值；此前为 12 个月月末平均市值。
   本脚本沿用回测工作簿已有的 mktcap_yi（已按上述口径计算），不再二次换算。
4. 仅用于历史回测校准；有前视成分（用到了实际纳入结果），禁止用于在线预测。
5. 仅校准 94% 纳入线；96% 剔除线（actual_out_cutoff_yi）沿用原表，未校准。

依赖
----
- 基线工作簿（只读）：ccass_tracking/artifacts/agent-shared-baseline-1A2A4A.xlsx
- 官方公告解析件：ccass_tracking/artifacts/agent-94line/hsci_additions.json
  （由 parse_adds.py 从恒指公司 10 期官方检讨公告 PDF 解析得到）
- 官方公告解析件：ccass_tracking/artifacts/agent-94line/hsci_deletions.json
  （由 parse_dels.py 从同一批公告解析得到，用于判断非调入样本是否已是恒指成分股）

运行
----
.venv\\Scripts\\python.exe scripts\\calibrate_94line.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT_DIR.parent
EVIDENCE_DIR = WORKSPACE / "ccass_tracking" / "artifacts" / "agent-94line"
DEFAULT_BASELINE = WORKSPACE / "ccass_tracking" / "artifacts" / "agent-shared-baseline-1A2A4A.xlsx"
DEFAULT_ADDITIONS = EVIDENCE_DIR / "hsci_additions.json"
DEFAULT_DELETIONS = EVIDENCE_DIR / "hsci_deletions.json"
DEFAULT_ORIGINAL_THRESHOLDS = PROJECT_DIR / "data" / "backtest" / "historical_thresholds_5y.csv"
DEFAULT_OUT = PROJECT_DIR / "data" / "backtest" / "historical_thresholds_5y_calibrated.csv"
DEFAULT_EVIDENCE_OUT = EVIDENCE_DIR / "calibration_evidence.csv"

LABELS = [
    "2021_1231", "2022_0630", "2022_1231", "2023_0630", "2023_1231",
    "2024_0630", "2024_1231", "2025_0630", "2025_1231", "2026_0630",
]

# 恒指公司官方检讨公告（中文版 PDF），检索日期 2026-12-28
PRESS_RELEASE = {
    "2021_1231": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20220218T000000.pdf",
    "2022_0630": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20220819T000000.pdf",
    "2022_1231": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20230224T163000.pdf",
    "2023_0630": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20230818T183005.pdf",
    "2023_1231": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20240216T000000.pdf",
    "2024_0630": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20240816T180003.pdf",
    "2024_1231": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20250221T174505.pdf",
    "2025_0630": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20250822T174500.pdf",
    "2025_1231": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20260213T174500.pdf",
    "2026_0630": "https://www.hsi.com.hk/content/dam/wpb/hsil/zh_cn/press_releases/content/20260821T174500.pdf",
}

METHODOLOGY_URL = "https://www.hsi.com.hk/static/uploads/contents/zh_hk/dl_centre/methodologies/IM_hscic.pdf"
RULE_CHANGE_URL = "https://www.aastocks.com/sc/stocks/news/infocast-news/IC4333196/1"
LIVEREPORT_2024_URL = "https://finance.sina.cn/cj/2025-01-02/detail-inecqsvr0248739.d.html"
LIVEREPORT_2025_URL = "https://dxpress.gelonghui.com/p/3488171"
XINGZHENG_2025_URL = "https://stock.jrj.com.cn/2026/01/09131054985734.shtml"
SOUTH21_2026_URL = "https://m.sfccn.com/2026/9-24/3MMDE0MDRfMjI1MTI3Mw.html"

RETRIEVAL_DATE = "2026-12-28"
SAFETY_MARGIN = 0.005  # 0.5%，仅防浮点/四舍五入把最低官方纳入样本挡在线外

# 回测口径下的极小/事件型样本：不得用于反推 94% 线。
# 共同特征：回测用「当前股本 × 历史未复权价」，而这些标的在检讨日之后发生合股/
# 股本重组，历史市值被系统性低估；或属事件型调入，与常规 94% 排序无关。
EXCLUDED_ARTIFACTS = {
    "01909": "2025-03-31生效每20股合1股，回测用当前股本低估历史市值",
    "00185": "事件型/低置信特殊样本：45.39亿与同批正常加入最低83.72亿差距过大",
    "02246": "2025-03-31生效每10股合1股，回测用当前股本低估历史市值",
    "01250": "2023-06-26生效每50股合1股，回测用当前股本低估历史市值（修正约×50≈84亿）",
    "06610": "2025-12-05生效每20股合1股，回测用当前股本低估历史市值",
    "01468": "检讨日后发生股本重组/合股，回测历史股本口径失真",
    "00120": "事件型/数据异常样本：21.64亿远低于同批正常加入最低59.99亿",
}

# 每期置信度与公开测算对照（公开值仅作对照，不直接作为回测口径值）
CONFIDENCE = {
    "2021_1231": ("中", "旧月末口径期；官方正常加入最低83.72亿与公开估算70亿存在口径/样本差异，特殊样本多"),
    "2022_0630": ("中高", "旧月末口径期；官方正常加入最低73.55亿，公开估算65-67亿，区间较宽"),
    "2022_1231": ("高", "回测口径下官方加入下界67.13、未调入上界66.65，夹逼仅0.48亿；公开LiveReport 60.4亿的系统差异见报告"),
    "2023_0630": ("高", "官方加入下界59.99、未调入上界57.64，夹逼2.35亿；原线62.05把易点云59.99错挡在线外"),
    "2023_1231": ("高", "官方加入下界58.16（恒大物业）；未调入上界52.81；原线61.41略高3.25亿"),
    "2024_0630": ("中高", "官方加入下界58.98、未调入上界约51.06；公开LiveReport 57.57落在区间内"),
    "2024_1231": ("高（方向）/中高（精确值）", "回测口径夹逼[56.75,57.83]；公开LiveReport 59.76亿，证实原74.50亿为口径/估算错误；口径差约2亿"),
    "2025_0630": ("中高", "官方加入下界76.74、未调入上界71.15；公开LiveReport 73.13落在区间内"),
    "2025_1231": ("高", "官方加入下界89.80、未调入上界85.08；公开估算90-93.07亿，校准值89.35贴近兴证90亿"),
    "2026_0630": ("中高", "官方加入下界103.55、未调入上界93.92，区间较宽；公开LiveReport 101.56落在区间内"),
}

PUBLIC_ESTIMATE = {
    "2021_1231": (70.0, "原表机构估算约70亿；无公开精确值"),
    "2022_0630": (66.0, "原表机构估算约65-67亿；无公开精确值"),
    "2022_1231": (60.4, "LiveReport测算约60.4亿（原表）"),
    "2023_0630": (62.05, "LiveReport测算约62.05亿（原表）"),
    "2023_1231": (61.41, "LiveReport测算约61.41亿（原表）"),
    "2024_0630": (57.57, "LiveReport测算约57.57亿（原表）"),
    "2024_1231": (59.76, "LiveReport测算约59.76亿（新浪财经转载活报告，2025-01-02）；原表74.5为误记/误算"),
    "2025_0630": (73.13, "LiveReport测算约73.13亿（原表）"),
    "2025_1231": (93.07, "LiveReport测算约93.07亿；兴证研报称约90亿；公开测算取LiveReport"),
    "2026_0630": (101.56, "LiveReport/机构测算约101.56亿（原表、南方财经2026-09-24）"),
}

PUBLIC_SOURCE = {
    "2021_1231": "docs/threshold_research.md; data/backtest/historical_thresholds_5y.csv",
    "2022_0630": "docs/threshold_research.md; data/backtest/historical_thresholds_5y.csv",
    "2022_1231": "data/backtest/historical_thresholds_5y.csv",
    "2023_0630": "data/backtest/historical_thresholds_5y.csv",
    "2023_1231": "data/backtest/historical_thresholds_5y.csv",
    "2024_0630": "data/backtest/historical_thresholds_5y.csv",
    "2024_1231": LIVEREPORT_2024_URL,
    "2025_0630": "data/backtest/historical_thresholds_5y.csv",
    "2025_1231": f"{LIVEREPORT_2025_URL}; {XINGZHENG_2025_URL}",
    "2026_0630": f"data/backtest/historical_thresholds_5y.csv; {SOUTH21_2026_URL}",
}


def _load_records(path: Path) -> dict[str, list[list[str]]]:
    if not path.exists():
        raise FileNotFoundError(
            f"缺少官方公告解析件 {path}。请先运行 ccass_tracking/artifacts/agent-94line/parse_adds.py 与 parse_dels.py。"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _fnum(x: Any) -> float:
    return float(x)


def calibrate(
    baseline_path: Path,
    additions_path: Path,
    deletions_path: Path,
    original_thresholds_path: Path,
    out_path: Path,
    evidence_out: Path,
) -> pd.DataFrame:
    adds = _load_records(additions_path)
    dels = _load_records(deletions_path)

    # 只读基线工作簿；不写回、不依赖可能被重跑的 data/output 报告
    df = pd.read_excel(baseline_path, sheet_name="五年全量回测明细", dtype={"symbol": str})
    df["symbol"] = df["symbol"].str.zfill(5)
    inc = df[df["task"] == "纳入预测"].copy()
    orig_thr = pd.read_csv(original_thresholds_path, dtype={"review_label": str}).set_index("review_label")

    # 以官方加入/剔除名单还原每期检讨「之前」的恒指成分状态
    membership: dict[str, bool] = {}
    state_before: dict[str, dict[str, bool]] = {}
    for lbl in LABELS:
        state_before[lbl] = dict(membership)
        for code, _name in adds.get(lbl, []):
            membership[str(code).zfill(5)] = True
        for code, _name in dels.get(lbl, []):
            membership[str(code).zfill(5)] = False

    out_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    for lbl in LABELS:
        if lbl not in adds:
            raise KeyError(f"官方加入名单缺少期次 {lbl}")
        g = inc[inc["review_label"] == lbl].copy()
        if g.empty:
            raise ValueError(f"基线工作簿缺少期次 {lbl}")
        g["symbol"] = g["symbol"].str.zfill(5)
        ga = g.set_index("symbol")
        original_in = float(g["threshold_yi"].iloc[0])
        out_cut = float(orig_thr.loc[lbl, "actual_out_cutoff_yi"]) if lbl in orig_thr.index else None
        off_codes = [str(c).zfill(5) for c, _ in adds[lbl]]
        off_set = set(off_codes)

        # 1) 官方常规纳入样本中，回测口径市值最低者 = 上界 U
        matched_adds: list[dict[str, Any]] = []
        for code, off_name in adds[lbl]:
            code = str(code).zfill(5)
            if code not in ga.index:
                evidence_rows.append({
                    "review_label": lbl, "role": "official_add_universe_missing", "symbol": code,
                    "name": off_name, "mktcap_yi": None, "note": "不在基线工作簿股票池，无法取值",
                })
                continue
            r = ga.loc[code]
            mk = _fnum(r["mktcap_yi"])
            is_artifact = code in EXCLUDED_ARTIFACTS
            matched_adds.append({"symbol": code, "name": str(r["name"]), "mktcap_yi": mk, "artifact": is_artifact})
            evidence_rows.append({
                "review_label": lbl, "role": "official_add_artifact" if is_artifact else "official_add_normal",
                "symbol": code, "name": str(r["name"]), "mktcap_yi": round(mk, 4),
                "note": EXCLUDED_ARTIFACTS.get(code, ""),
            })
        normal_adds = sorted([x for x in matched_adds if not x["artifact"]], key=lambda x: x["mktcap_yi"])
        if not normal_adds:
            raise ValueError(f"{lbl} 无可用官方纳入样本")
        u_row = normal_adds[0]
        U = u_row["mktcap_yi"]
        calibrated = round(U * (1.0 - SAFETY_MARGIN), 2)
        # 防御：校准线必须严格低于最低官方纳入样本，且不得低于下界
        if calibrated >= U:
            calibrated = round(U - 0.01, 2)

        # 2) 下界 L：流动性达标、本期未纳入、检讨前不是恒指成分股、市值低于 U 的最高者
        sb = state_before[lbl]
        lower_candidates: list[dict[str, Any]] = []
        for code, r in ga.iterrows():
            if code in off_set or int(r["y_true"]) == 1:
                continue
            if not bool(r["velocity_pass"]):
                continue
            cat = str(r.get("pred_category", ""))
            if "合规" in cat or "WVR" in cat:
                continue
            if sb.get(code) is True:
                continue
            mk = _fnum(r["mktcap_yi"])
            if mk < U * 0.70 or mk >= U:
                continue
            lower_candidates.append({"symbol": code, "name": str(r["name"]), "mktcap_yi": mk})
        lower_candidates.sort(key=lambda x: x["mktcap_yi"], reverse=True)
        L = lower_candidates[0]["mktcap_yi"] if lower_candidates else None
        l_row = lower_candidates[0] if lower_candidates else None
        if L is not None and calibrated <= L:
            # 理论上不会发生；若发生取区间内靠上界的两位小数
            calibrated = round((L + U) / 2.0, 2)
        if L is not None:
            evidence_rows.append({
                "review_label": lbl, "role": "bracket_lower_nonadd", "symbol": l_row["symbol"],
                "name": l_row["name"], "mktcap_yi": round(L, 4), "note": "流动性达标且未纳入，作为下界",
            })

        action = "下调" if calibrated < original_in else ("上调" if calibrated > original_in else "维持")
        delta = round(calibrated - original_in, 2)
        conf, conf_note = CONFIDENCE[lbl]
        public_val, public_note = PUBLIC_ESTIMATE[lbl]
        rule_basis = "非停牌交易日日均市值" if lbl >= "2024_1231" else "12个月月末平均市值（旧法）"
        error_range = f"[{L:.2f}, {U:.2f}]" if L is not None else f"[-, {U:.2f}]"
        note = (
            f"回测口径校准（非恒指官方公布值）：官方常规纳入样本最低市值U={U:.2f}亿"
            f"（{u_row['symbol']} {u_row['name']}），校准线=U×(1-0.5%)={calibrated:.2f}亿；"
            f"夹逼区间{error_range}；{action}{abs(delta):.2f}亿（原估算{original_in:.2f}亿）。"
            f"96%剔除线沿用原表未校准；恒指94%线与交易所50亿/40亿硬底线并行，不得以50亿替代。"
        )
        source_urls = f"{PRESS_RELEASE[lbl]}; {METHODOLOGY_URL}; 基线工作簿:agent-shared-baseline-1A2A4A.xlsx"
        out_rows.append({
            "review_label": lbl,
            "actual_in_cutoff_yi": calibrated,
            "actual_out_cutoff_yi": out_cut,
            "note": note,
            "original_estimated_in_yi": original_in,
            "calibration_action": action,
            "delta_yi": delta,
            "official_min_regular_add_yi": round(U, 4),
            "official_min_add_symbol": u_row["symbol"],
            "official_min_add_name": u_row["name"],
            "bracket_lower_yi": round(L, 4) if L is not None else None,
            "bracket_lower_symbol": l_row["symbol"] if l_row else None,
            "bracket_lower_name": l_row["name"] if l_row else None,
            "bracket_upper_yi": round(U, 4),
            "error_range_yi": error_range,
            "confidence": conf,
            "confidence_note": conf_note,
            "rule_mktcap_basis": rule_basis,
            "basis_method": "官方公告加入名单最低回测口径市值×99.5%，并用流动性达标未纳入样本作下界交叉核验",
            "public_estimate_yi": public_val,
            "public_estimate_note": public_note,
            "public_estimate_source": PUBLIC_SOURCE[lbl],
            "source_urls": source_urls,
            "retrieval_date": RETRIEVAL_DATE,
            "out_line_status": "沿用原表，本轮仅校准94%纳入线",
            "recommended_scope": "仅回测阈值校准；不得用于实盘显示或在线预测",
        })
        print(
            f"{lbl}: 原{original_in:.2f} -> 校准{calibrated:.2f} ({action}{delta:+.2f}) | "
            f"U={U:.2f}({u_row['symbol']}) L={f'{L:.2f}' if L is not None else '-'} | 区间{error_range} | 置信度 {conf}"
        )

    out_df = pd.DataFrame(out_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    ev_df = pd.DataFrame(evidence_rows, columns=["review_label", "role", "symbol", "name", "mktcap_yi", "note"])
    evidence_out.parent.mkdir(parents=True, exist_ok=True)
    ev_df.to_csv(evidence_out, index=False, encoding="utf-8-sig")
    print(f"\n已写出：{out_path}")
    print(f"已写出证据明细：{evidence_out}")
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser(description="恒指94%纳入线回测口径校准")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--additions", type=Path, default=DEFAULT_ADDITIONS)
    ap.add_argument("--deletions", type=Path, default=DEFAULT_DELETIONS)
    ap.add_argument("--original-thresholds", type=Path, default=DEFAULT_ORIGINAL_THRESHOLDS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--evidence-out", type=Path, default=DEFAULT_EVIDENCE_OUT)
    args = ap.parse_args()
    calibrate(
        args.baseline, args.additions, args.deletions, args.original_thresholds, args.out, args.evidence_out
    )


if __name__ == "__main__":
    main()
