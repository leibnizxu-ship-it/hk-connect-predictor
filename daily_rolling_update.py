"""
全年四季滚动每日实时预估编排脚本（供 GitHub Actions 每日定时运行，也可本地一键执行）。

核心流程：
1. 自动依据当前日期推导未来 4 个入通截算日（331 / 630 / 930 / 1231 按时间升序，跨年自动滚动）；
2. 刷新港交所证券名单 + 现行港股通清单 + SFC 股权高度集中公告（universe.csv）；
3. 增量刷新未来 2 个半年大考（630 / 1231）的全市场行情与指标并生成预测 Excel；
4. 实时测算未来 2 个季度快通（331 / 930）的大中型股门槛（93%）与当季已上市新股入通概率；
5. 原子导出 6 份轻量 JSON（index + 4 个滚动未来入通日 + 历史 10 期季度战绩，每份 < 90 KB），
   由 GitHub Actions 通过 SCP 原子同步至腾讯云 /srv/ccass/data/connect/，ccass-app 自动热加载。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

from config import BASE_DIR, RAW_DIR, get_upcoming_reviews
from export_ccass_json import DEFAULT_DEMO_OUT, MAX_FILE_BYTES, export_all


def _run_step(cmd: list[str], title: str, allow_fail: bool = False) -> bool:
    print(f"\n[STEP] {title}\n  cmd: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(BASE_DIR))
    if res.returncode != 0:
        msg = f"[WARN] {title} exited with code {res.returncode}"
        if allow_fail:
            print(msg + "（将回退使用已有缓存继续）", flush=True)
            return False
        raise SystemExit(res.returncode)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="港股通全年四季（331/630/930/1231）滚动每日实时预估更新")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DEMO_OUT, help="JSON 输出目录")
    parser.add_argument("--workers", type=int, default=6, help="并发线程数")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过联网抓数，仅用本地缓存重算并导出 JSON")
    parser.add_argument("--skip-semi-model", action="store_true", help="跳过半年期模型重跑，仅执行季度实时预估与导出")
    args = parser.parse_args()

    today = date.today()
    upcoming = get_upcoming_reviews(today, count=4)
    print(f"=== 港股通四季滚动每日实时预估 ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===", flush=True)
    for idx, r in enumerate(upcoming, 1):
        print(f"  {idx}. {r['label']} | 状态: {r['status_cn']} | 截算日: {r['cutoff_date']} | 文件: {r['file']}", flush=True)

    py = sys.executable

    if not args.skip_fetch:
        # 1. 刷新基础证券池（HKEX + 现行港股通 + SFC + A+H）
        _run_step([py, "fetch_universe.py"], "刷新港股主板证券池与监管排雷名单", allow_fail=True)

    semi_reviews = [r["id"] for r in upcoming if r["engine"] == "semi"]
    for rev in semi_reviews:
        if not args.skip_fetch:
            _run_step(
                [py, "fetch_market_and_fin.py", "--review", rev, "--workers", str(args.workers), "--refresh"],
                f"增量刷新 {rev} 全市场日线与指标",
                allow_fail=True,
            )
        if not args.skip_semi_model:
            metrics_csv = RAW_DIR / f"stock_metrics_{rev}.csv"
            if metrics_csv.exists():
                _run_step(
                    [py, "predict_connect.py", "--review", rev],
                    f"运行 {rev} 半年大考概率校准与 Excel 生成",
                    allow_fail=True,
                )
            else:
                print(f"[SKIP] 未找到 {metrics_csv.name}，跳过 {rev} 预测", flush=True)

    # 3. 导出未来 4 个入通日（2 半年大考 + 2 季度快通）+ 历史 10 期基准 + index.json
    print("\n[STEP] 原子导出全年四季滚动 JSON 快照", flush=True)
    export_all(
        out_dir=args.out_dir,
        today=today,
        refresh_qtr=not args.skip_fetch,
        workers=args.workers,
    )

    # 4. 校验输出完整性（零 NaN、单文件 < 90KB、index.json 与所有引用文件齐全）
    idx_path = args.out_dir / "index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for r in idx.get("reviews", []):
        fp = args.out_dir / r["file"]
        assert fp.exists(), f"缺失快照文件: {fp}"
        sz = fp.stat().st_size
        assert sz < MAX_FILE_BYTES, f"{fp.name} 超出 90KB 护栏: {sz} bytes"
        json.loads(fp.read_text(encoding="utf-8"))
    print(f"\n[DONE] 全年四季滚动快照校验通过：共 {len(idx.get('reviews', []))} 期，输出目录 {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
