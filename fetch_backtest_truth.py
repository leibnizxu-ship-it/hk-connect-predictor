"""
抓取并整理过去五年（2021_1231 至 2026_0630，共 10 期半年度定期调整）
港股通真实调入/调出名单及历期恒生综合指数 94%/96% 动态市值门槛参考值。

数据来源：
1. 真实名单：深圳证券交易所官方《港股通标的证券调整》报表（CATALOGID=SGT_GGTBDTZ）
2. 历史门槛：恒生指数公司定期检讨口径 + LiveReport大数据/主流券商实测回溯值

输出文件：
- data/backtest/ground_truth_5y.csv
- data/backtest/historical_thresholds_5y.csv
- data/backtest/ggt_adjustments_all.csv（全量港股通调整事件，用于时点回测的历期在池状态重建）
"""

from __future__ import annotations

import io
import re
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
BACKTEST_DIR = BASE_DIR / "data" / "backtest"
BACKTEST_DIR.mkdir(parents=True, exist_ok=True)

SZSE_ADJUST_XLSX_URL = (
    "https://www.szse.cn/api/report/ShowReport?"
    "SHOWTYPE=xlsx&CATALOGID=SGT_GGTBDTZ&TABKEY=tab1"
)

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.szse.cn/szhk/hkbussiness/underlylist/index.html",
}

# 过去五年（2021_1231 ~ 2026_0630）共 10 期半年度定期调整映射表
SEMI_ANNUAL_REVIEWS = [
    {
        "review_label": "2021_1231",
        "start_date": "20210101",
        "end_date": "20211231",
        "effective_date": "2022-03-07",
        "actual_in_cutoff_yi": 70.00,
        "actual_out_cutoff_yi": 45.00,
        "note": "月末平均市值口径；2021年港股高基数期，市场机构估算94%纳入线约70亿港元、96%剔除线约45亿港元",
    },
    {
        "review_label": "2022_0630",
        "start_date": "20210701",
        "end_date": "20220630",
        "effective_date": "2022-09-05",
        "actual_in_cutoff_yi": 66.00,
        "actual_out_cutoff_yi": 43.00,
        "note": "月末平均市值口径；2022H1港股回调，机构测算94%纳入线约65-67亿港元、96%剔除线约43亿港元",
    },
    {
        "review_label": "2022_1231",
        "start_date": "20220101",
        "end_date": "20221231",
        "effective_date": "2023-03-13",
        "actual_in_cutoff_yi": 60.40,
        "actual_out_cutoff_yi": 40.00,
        "note": "月末平均市值口径；LiveReport测算纳入线约60.4亿港元，剔除警戒线约38.7-40亿港元（40亿缓冲线明确落地）",
    },
    {
        "review_label": "2023_0630",
        "start_date": "20220701",
        "end_date": "20230630",
        "effective_date": "2023-09-05",
        "actual_in_cutoff_yi": 62.05,
        "actual_out_cutoff_yi": 41.50,
        "note": "月末平均市值口径；LiveReport测算纳入线约62.05亿港元，剔除警戒线约40-43亿港元",
    },
    {
        "review_label": "2023_1231",
        "start_date": "20230101",
        "end_date": "20231231",
        "effective_date": "2024-03-04",
        "actual_in_cutoff_yi": 61.41,
        "actual_out_cutoff_yi": 42.25,
        "note": "月末平均市值口径；LiveReport测算纳入线约61.41亿港元，剔除警戒线约42.25亿港元",
    },
    {
        "review_label": "2024_0630",
        "start_date": "20230701",
        "end_date": "20240630",
        "effective_date": "2024-09-10",
        "actual_in_cutoff_yi": 57.57,
        "actual_out_cutoff_yi": 40.00,
        "note": "月末平均市值口径；LiveReport测算纳入线约57.57亿港元（近年低谷），剔除警戒线与40亿硬底线重合",
    },
    {
        "review_label": "2024_1231",
        "start_date": "20240101",
        "end_date": "20241231",
        "effective_date": "2025-03-10",
        "actual_in_cutoff_yi": 74.50,
        "actual_out_cutoff_yi": 45.50,
        "note": "首次切换为非停牌交易日日均市值口径+2024Q4反弹；机构测算纳入线约74-75亿港元，剔除警戒线约45-46亿港元",
    },
    {
        "review_label": "2025_0630",
        "start_date": "20240701",
        "end_date": "20250630",
        "effective_date": "2025-09-08",
        "actual_in_cutoff_yi": 73.13,
        "actual_out_cutoff_yi": 46.36,
        "note": "非停牌交易日日均市值口径；LiveReport测算纳入线73.13亿港元，剔除警戒线46.36亿港元",
    },
    {
        "review_label": "2025_1231",
        "start_date": "20250101",
        "end_date": "20251231",
        "effective_date": "2026-03-09",
        "actual_in_cutoff_yi": 93.07,
        "actual_out_cutoff_yi": 61.15,
        "note": "非停牌交易日日均市值口径；LiveReport测算纳入线93.07亿港元，剔除警戒线61.15亿港元",
    },
    {
        "review_label": "2026_0630",
        "start_date": "20250701",
        "end_date": "20260630",
        "effective_date": "2026-09-07",
        "actual_in_cutoff_yi": 101.56,
        "actual_out_cutoff_yi": 66.69,
        "note": "非停牌交易日日均市值口径；LiveReport测算纳入线101.56亿港元（历史首破百亿），剔除警戒线66.69亿港元",
    },
]

ACTION_MAP = {
    "调入": "ADD",
    "调出": "REMOVE",
}

# 港交所并行买卖临时柜台识别（02900-02999 或名称带 （新）/（旧）/-NEW/-OLD）
TEMP_NAME_RE = re.compile(r"（新）|（旧）|\(新\)|\(旧\)|-NEW$|-OLD$", re.IGNORECASE)


def _is_temp_counter(symbol: str, name_cn: str, name_en: str) -> bool:
    if symbol.startswith("029"):
        return True
    if TEMP_NAME_RE.search(name_cn or "") or TEMP_NAME_RE.search(name_en or ""):
        return True
    return False


def _download_szse_raw() -> pd.DataFrame:
    resp = requests.get(SZSE_ADJUST_XLSX_URL, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    raw = pd.read_excel(io.BytesIO(resp.content), dtype=str)
    raw.columns = [str(c).strip() for c in raw.columns]

    required_cols = {"证券代码", "中文简称", "调整内容", "调整生效日期"}
    missing = required_cols - set(raw.columns)
    if missing:
        raise ValueError(f"深交所报表缺少预期列: {missing}，实际列为 {list(raw.columns)}")
    return raw


def fetch_szse_adjustments(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    if raw is None:
        raw = _download_szse_raw()
    raw = raw.copy()

    date_to_meta = {item["effective_date"]: item for item in SEMI_ANNUAL_REVIEWS}
    raw["调整生效日期"] = raw["调整生效日期"].astype(str).str.strip().str.slice(0, 10)
    sub = raw[raw["调整生效日期"].isin(date_to_meta.keys())].copy()

    records = []
    skipped_temp = []
    for _, row in sub.iterrows():
        sym = str(row["证券代码"]).strip().zfill(5)
        raw_cn = row["中文简称"]
        raw_en = row.get("英文简称", "")
        name_cn = "" if pd.isna(raw_cn) else str(raw_cn).strip()
        name_en = "" if pd.isna(raw_en) else str(raw_en).strip()
        name_display = name_cn if name_cn and name_cn.lower() != "nan" else name_en
        action_cn = str(row["调整内容"]).strip()
        eff_date = str(row["调整生效日期"]).strip()

        if action_cn not in ACTION_MAP:
            continue
        if _is_temp_counter(sym, name_cn, name_en):
            skipped_temp.append((eff_date, sym, name_display, action_cn))
            continue

        meta = date_to_meta[eff_date]
        records.append(
            {
                "review_label": meta["review_label"],
                "start_date": meta["start_date"],
                "end_date": meta["end_date"],
                "effective_date": eff_date,
                "symbol": sym,
                "name": name_display,
                "actual_action": ACTION_MAP[action_cn],
                "source": "SZSE_SGT_GGTBDTZ",
            }
        )

    if skipped_temp:
        print(f"[过滤] 已剔除 {len(skipped_temp)} 条港交所并行买卖临时柜台记录: {skipped_temp}")

    df = pd.DataFrame(records)
    df = df.drop_duplicates(subset=["review_label", "symbol"], keep="first")
    df = df.sort_values(
        ["review_label", "actual_action", "symbol"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    return df


def fetch_all_adjustments(raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """全量港股通调整事件（2016-12 至今，含半年度定期调整、季度快速纳入、临时调出等）。"""
    if raw is None:
        raw = _download_szse_raw()
    raw = raw.copy()
    raw["调整生效日期"] = raw["调整生效日期"].astype(str).str.strip().str.slice(0, 10)
    records = []
    for _, row in raw.iterrows():
        sym = str(row["证券代码"]).strip().zfill(5)
        action_cn = str(row["调整内容"]).strip()
        if action_cn not in ACTION_MAP:
            continue
        raw_cn = row["中文简称"]
        raw_en = row.get("英文简称", "")
        name_cn = "" if pd.isna(raw_cn) else str(raw_cn).strip()
        name_en = "" if pd.isna(raw_en) else str(raw_en).strip()
        if _is_temp_counter(sym, name_cn, name_en):
            continue
        name_display = name_cn if name_cn and name_cn.lower() != "nan" else name_en
        records.append(
            {
                "symbol": sym,
                "name": name_display,
                "action": ACTION_MAP[action_cn],
                "effective_date": str(row["调整生效日期"]).strip(),
            }
        )
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df = (
        df.drop_duplicates(subset=["symbol", "effective_date", "action"], keep="first")
        .sort_values(["effective_date", "symbol", "action"])
        .reset_index(drop=True)
    )
    return df


def build_thresholds_df() -> pd.DataFrame:
    rows = [
        {
            "review_label": item["review_label"],
            "actual_in_cutoff_yi": item["actual_in_cutoff_yi"],
            "actual_out_cutoff_yi": item["actual_out_cutoff_yi"],
            "note": item["note"],
        }
        for item in SEMI_ANNUAL_REVIEWS
    ]
    return pd.DataFrame(rows)


def main() -> None:
    raw = _download_szse_raw()
    gt_df = fetch_szse_adjustments(raw)
    all_df = fetch_all_adjustments(raw)
    th_df = build_thresholds_df()

    gt_path = BACKTEST_DIR / "ground_truth_5y.csv"
    th_path = BACKTEST_DIR / "historical_thresholds_5y.csv"
    all_path = BACKTEST_DIR / "ggt_adjustments_all.csv"

    gt_df.to_csv(gt_path, index=False, encoding="utf-8-sig")
    th_df.to_csv(th_path, index=False, encoding="utf-8-sig")
    all_df.to_csv(all_path, index=False, encoding="utf-8-sig")

    print(f"[完成] 真实调整名单已保存: {gt_path} (共 {len(gt_df)} 条记录)")
    print(f"[完成] 历期动态门槛已保存: {th_path} (共 {len(th_df)} 期)")
    print(f"[完成] 全量调整事件已保存: {all_path} (共 {len(all_df)} 条记录，覆盖 {all_df['effective_date'].min()} ~ {all_df['effective_date'].max()})")
    print("\n=== 各期真实调入/调出家数汇总 ===")
    summary = (
        gt_df.groupby(["review_label", "effective_date", "actual_action"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    summary["TOTAL"] = summary.get("ADD", 0) + summary.get("REMOVE", 0)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
