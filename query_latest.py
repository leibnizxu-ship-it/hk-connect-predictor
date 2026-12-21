"""
港股通全年四季模型 —— 询问即自动抓取最新数据一键入口（query_latest.py）

设计目的：
  每当用户或 AI Harness 询问某只/某批港股的入通概率、或要求更新最新一期全市场名单时，
  默认自动抓取最新公开数据（HKEX 主板名单、深交所港股通名单、SFC 股权集中名单、
  腾讯 A+H 与 ST 标识、新浪最新日线至今日、东方财富 F10 真实 FAF 与最新财报），
  再结合全市场动态门槛给出实时测算结果。

用法示例：
  # 1. 秒级实时查询指定股票（自动刷新这几只的最新行情/FAF/股本，并按全市场动态门槛重算）：
  python query_latest.py --symbols 03752 01913 06810

  # 2. 全市场实时刷新 2026_1231（或 2027_0630）并导出最新 Excel：
  python query_latest.py --review 2026_1231

  # 3. 运行 331/930 季度快速纳入模型（自动刷新并输出回测/复盘报告）：
  python query_latest.py --mode quarterly
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from config import DEFAULT_REVIEW, MAX_WORKERS, OUTPUT_DIR, RAW_DIR, REVIEW_PRESETS
from fetch_market_and_fin import run_fetch
from fetch_universe import build_universe
from predict_connect import run_prediction


def _is_today(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    m = time.localtime(path.stat().st_mtime)
    n = time.localtime()
    return (m.tm_year, m.tm_mon, m.tm_mday) == (n.tm_year, n.tm_mon, n.tm_mday)


def _latest_report(review_key: str) -> Path:
    lbl = REVIEW_PRESETS[review_key]["label"]
    cands = [p for p in OUTPUT_DIR.glob(f"港股通预测报告_{lbl}*.xlsx") if not p.name.startswith("~$")]
    if not cands:
        return OUTPUT_DIR / f"港股通预测报告_{lbl}.xlsx"
    return max(cands, key=lambda p: p.stat().st_mtime)


def query_semi_annual(review_key: str, symbols: list[str] | None, workers: int, force_all: bool, use_cache: bool):
    uni_path = RAW_DIR / "universe.csv"
    metrics_path = RAW_DIR / f"stock_metrics_{REVIEW_PRESETS[review_key]['label']}.csv"

    # 1. 自动保证全市场证券池（含最新港股通名单、SFC、-PF、A+H ST）为今日最新
    if force_all or ((not use_cache) and (not _is_today(uni_path))):
        build_universe()
    else:
        print(f"[INFO] 证券池已是今日最新：{uni_path}")

    # 2. 自动抓取最新行情、港股股本、真实 F10 FAF 与财报
    need_refresh = bool(force_all or (not use_cache and (bool(symbols) or not _is_today(metrics_path))))
    run_fetch(
        review_key=review_key,
        workers=workers,
        symbols=symbols,
        refresh=need_refresh,
    )

    # 3. 运行全市场动态门槛测算并导出最新 Excel
    run_prediction(review_key=review_key)

    # 4. 若用户查询了指定股票，直接打印最核心的实时结果表
    if symbols:
        target = [str(s).strip().zfill(5) for s in symbols]
        xl_path = _latest_report(review_key)
        df = pd.read_excel(xl_path, sheet_name="全量明细表")
        df["代码"] = df["代码"].astype(str).str.zfill(5)
        sub = df[df["代码"].isin(target)].copy()
        cols = [
            "代码",
            "简称",
            "现行港股通",
            "预测分类",
            "纳入概率(%)",
            "调出概率(%)",
            "考察期日均港股市值(亿港元)",
            "剩余交易日需维持市值(亿港元)",
            "月换手率中位数(%)",
            "换手达标月数",
            "观测月数",
            "核心判定依据",
        ]
        avail = [c for c in cols if c in sub.columns]
        print(f"\n=== 实时抓取测算结果（{review_key} | 数据基准：今日最新 | 报告：{xl_path.name}）===")
        if sub.empty:
            print(f"[提示] 未在港股主板证券池中找到：{target}")
        else:
            print(sub[avail].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="港股通询问即自动抓取最新数据统一入口")
    parser.add_argument("--mode", default="semi", choices=["semi", "quarterly"], help="semi=630/1231半年大考, quarterly=331/930季度快通")
    parser.add_argument("--review", default=DEFAULT_REVIEW, choices=list(REVIEW_PRESETS.keys()), help="半年大考考察期")
    parser.add_argument("--symbols", nargs="+", default=None, help="指定查询股票代码（如 03752 01913），秒级实时刷新")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="抓取并发数")
    parser.add_argument("--force", action="store_true", help="强制忽略当日缓存，重新抓取全套最新数据")
    parser.add_argument("--use-cache", action="store_true", help="明确使用本地缓存（离线模式）")
    parser.add_argument("--sync-web", action="store_true", help="刷新完成后自动联动 export_ccass_json.py，同步 ccass-tracker /connect 页面 JSON 快照")
    args = parser.parse_args()

    if args.mode == "quarterly":
        from predict_quarterly_fast_entry import run_quarterly_backtest

        print("=== 运行 331 / 930 季度快速纳入模型 ===")
        run_quarterly_backtest(workers=max(args.workers, 4), refresh=args.force)
    else:
        query_semi_annual(
            review_key=args.review,
            symbols=args.symbols,
            workers=args.workers,
            force_all=args.force,
            use_cache=args.use_cache,
        )

    if args.sync_web:
        from export_ccass_json import DEFAULT_DEMO_OUT, export_all

        print("=== 联动导出 ccass-tracker /connect JSON 快照 ===")
        export_all(DEFAULT_DEMO_OUT)


if __name__ == "__main__":
    main()
