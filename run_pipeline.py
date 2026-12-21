"""
港股通定期调整（630 / 1231）数据抓取与预测模型 —— 一键串行入口

用法示例：
  1. 快速试跑 20 只股票验证全链路：
     .venv\\Scripts\\python.exe run_pipeline.py --review 2026_1231 --limit 20
  2. 指定若干关注股票（如边缘股）单独测算：
     .venv\\Scripts\\python.exe run_pipeline.py --review 2026_1231 --symbols 00700 09988 02450
  3. 全市场正式跑数（支持断点续传，中断后重跑自动接着跑）：
     .venv\\Scripts\\python.exe run_pipeline.py --review 2026_1231
  4. 切换至明年 630 考察期：
     .venv\\Scripts\\python.exe run_pipeline.py --review 2027_0630
"""

import argparse

from config import DEFAULT_REVIEW, MAX_WORKERS, REVIEW_PRESETS
from fetch_market_and_fin import run_fetch
from fetch_universe import build_universe
from predict_connect import run_prediction


def main():
    parser = argparse.ArgumentParser(description="港股通纳入/调出预测全流程脚本")
    parser.add_argument("--review", default=DEFAULT_REVIEW, choices=list(REVIEW_PRESETS.keys()))
    parser.add_argument("--skip-universe", action="store_true", help="跳过第一步，直接复用已有 universe.csv")
    parser.add_argument("--limit", type=int, default=None, help="试跑前 N 只股票")
    parser.add_argument("--full-hist", action="store_true", help="关闭微盘加速，全量抓取所有主板股日线")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="抓取并发线程数（默认 4）")
    parser.add_argument("--symbols", nargs="+", default=None, help="仅抓取并测算指定股票代码")
    args = parser.parse_args()

    if not args.skip_universe:
        build_universe()

    run_fetch(
        review_key=args.review,
        limit=args.limit,
        full_hist=args.full_hist,
        workers=args.workers,
        symbols=args.symbols,
    )

    run_prediction(review_key=args.review)


if __name__ == "__main__":
    main()
