"""
港股通定期调整（630 / 1231）数据抓取与预测模型 —— 一键串行入口（默认自动抓取最新数据）

用法示例：
  1. 询问并实时测算指定股票（自动拉取最新行情、真实FAF、股本与合规状态，秒级出结果）：
     python run_pipeline.py --review 2026_1231 --symbols 03752 01913 06810
  2. 全市场实时刷新并出报告（若本地缓存非今日生成，自动拉取最新数据）：
     python run_pipeline.py --review 2026_1231
  3. 明确使用本地缓存离线复算（跳过重新抓取）：
     python run_pipeline.py --review 2026_1231 --use-cache
  4. 切换至明年 630 考察期：
     python run_pipeline.py --review 2027_0630
"""

import argparse
import time
from pathlib import Path

from config import DEFAULT_REVIEW, MAX_WORKERS, RAW_DIR, REVIEW_PRESETS
from fetch_market_and_fin import run_fetch
from fetch_universe import build_universe
from predict_connect import run_prediction


def _is_today(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    m = time.localtime(path.stat().st_mtime)
    n = time.localtime()
    return (m.tm_year, m.tm_mon, m.tm_mday) == (n.tm_year, n.tm_mon, n.tm_mday)


def main():
    parser = argparse.ArgumentParser(description="港股通纳入/调出预测全流程脚本（默认自动抓取最新数据）")
    parser.add_argument("--review", default=DEFAULT_REVIEW, choices=list(REVIEW_PRESETS.keys()))
    parser.add_argument("--skip-universe", action="store_true", help="跳过第一步，直接复用已有 universe.csv")
    parser.add_argument("--use-cache", action="store_true", help="明确复用本地历史缓存（不强制抓取最新数据）")
    parser.add_argument("--refresh", action="store_true", help="强制无视当日缓存，立刻全量重新抓取")
    parser.add_argument("--limit", type=int, default=None, help="试跑前 N 只股票")
    parser.add_argument("--full-hist", action="store_true", help="关闭微盘加速，全量抓取所有主板股日线")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="抓取并发线程数（默认 4）")
    parser.add_argument("--symbols", nargs="+", default=None, help="仅抓取并测算指定股票代码")
    args = parser.parse_args()

    uni_path = RAW_DIR / "universe.csv"
    metrics_path = RAW_DIR / f"stock_metrics_{REVIEW_PRESETS[args.review]['label']}.csv"

    # 默认策略：非 --use-cache 模式下，若 universe.csv 非今日生成则自动刷新；
    # 若指定 --symbols 或本地指标非今日生成（或显式 --refresh），则强制抓取最新行情/股本/FAF
    if not args.skip_universe:
        if args.refresh or ((not args.use_cache) and (not _is_today(uni_path))):
            build_universe()
        else:
            print(f"=== universe.csv 为今日最新（或已启用 --use-cache），直接复用：{uni_path} ===")

    need_refresh = bool(
        args.refresh
        or ((not args.use_cache) and (bool(args.symbols) or (not _is_today(metrics_path))))
    )
    if need_refresh:
        print(f"=== 自动启用实时抓取模式（review={args.review}, symbols={args.symbols or '全市场'}）===")

    run_fetch(
        review_key=args.review,
        limit=args.limit,
        full_hist=args.full_hist,
        workers=args.workers,
        symbols=args.symbols,
        refresh=need_refresh,
    )

    run_prediction(review_key=args.review)


if __name__ == "__main__":
    main()
