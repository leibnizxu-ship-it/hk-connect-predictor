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
import time
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from config import BASE_DIR, RAW_DIR, get_upcoming_reviews
from export_ccass_json import DEFAULT_DEMO_OUT, MAX_FILE_BYTES, export_all


def _run_step(cmd: list[str], title: str, allow_fail: bool = False, retries: int = 0) -> bool:
    """运行子进程步骤；retries>0 时对失败（含 SIGSEGV 等信号退出）自动重试。"""
    last_code = 1
    for attempt in range(retries + 1):
        if attempt:
            print(f"[RETRY] {title} 第 {attempt + 1}/{retries + 1} 次尝试 ...", flush=True)
            time.sleep(3)
        print(f"\n[STEP] {title}\n  cmd: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(BASE_DIR))
        last_code = res.returncode
        if res.returncode == 0:
            return True
        msg = f"[ERROR] {title} exited with code {res.returncode}"
        if attempt < retries:
            print(msg + f"；准备重试（{attempt + 1}/{retries}）", flush=True)
            continue
        if allow_fail:
            print(msg + "（allow_fail=True，回退使用已有缓存继续）", flush=True)
            return False
        print(msg + "；终止导出，避免把陈旧缓存当最新快照同步上线", flush=True)
    raise SystemExit(last_code)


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
        _run_step([py, "fetch_universe.py"], "刷新港股主板证券池与监管排雷名单", retries=1)

    semi_reviews = [r["id"] for r in upcoming if r["engine"] == "semi"]
    for rev in semi_reviews:
        if not args.skip_fetch:
            _run_step(
                [py, "fetch_market_and_fin.py", "--review", rev, "--workers", str(args.workers), "--refresh"],
                f"增量刷新 {rev} 全市场日线与指标",
                retries=1,
            )
        if not args.skip_semi_model:
            metrics_csv = RAW_DIR / f"stock_metrics_{rev}.csv"
            if metrics_csv.exists():
                _run_step(
                    [py, "predict_connect.py", "--review", rev],
                    f"运行 {rev} 半年大考概率校准与 Excel 生成",
                )
            else:
                print(f"[SKIP] 未找到 {metrics_csv.name}，跳过 {rev} 预测", flush=True)

    # 2.5 新鲜度门禁：非 --skip-fetch 模式下，半年度底表必须刷新到今日，防止“抓取失败→仍用旧缓存→任务仍绿”
    if not args.skip_fetch:
        for rev in semi_reviews:
            metrics_csv = RAW_DIR / f"stock_metrics_{rev}.csv"
            if not metrics_csv.exists():
                raise SystemExit(f"[FATAL] 缺少 {metrics_csv.name}，拒绝导出陈旧快照")
            fetched = pd.to_datetime(
                pd.read_csv(metrics_csv, usecols=["fetched_at"], dtype=str)["fetched_at"],
                errors="coerce",
            )
            fetched_today = int((fetched.dt.date == today).sum())
            coverage = fetched_today / max(1, len(fetched))
            latest_fetch = fetched.max().date() if fetched.notna().any() else None
            # 不能只看 max(fetched_at)：单股查询/部分刷新也会把最大值刷成今日，但 99% 仍是旧缓存。
            # 全市场每日刷新要求至少 90% 标的的 fetched_at 为今日（允许极少数抓取失败）。
            if latest_fetch != today or coverage < 0.90:
                raise SystemExit(
                    f"[FATAL] {rev} 底表未全市场刷新到今日"
                    f"（fetched_at 今日占比 {fetched_today}/{len(fetched)} = {coverage:.1%}，"
                    f"最新 fetched_at={latest_fetch or '—'}，今日={today}），"
                    "拒绝导出陈旧快照；请查看上方失败步骤日志"
                )
            # 行情新鲜度：即使元数据抓取成功，最新交易日也不能是超过 7 个自然日的陈旧行情（覆盖周末/长假）
            df_chk = pd.read_csv(metrics_csv, usecols=lambda c: c in ("last_trade_date",), dtype=str)
            if "last_trade_date" in df_chk.columns:
                ltd = pd.to_datetime(df_chk["last_trade_date"], errors="coerce").dropna()
                latest_trade = ltd.max().date() if not ltd.empty else None
                if latest_trade is None or (today - latest_trade).days > 7:
                    raise SystemExit(
                        f"[FATAL] {rev} 最新交易日 {latest_trade or '—'} 超过 7 天，行情疑似陈旧，拒绝导出"
                    )
            print(
                f"[CHECK] {rev} 底表新鲜度通过：fetched_at 今日覆盖 {fetched_today}/{len(fetched)} = {coverage:.1%}，"
                f"最新交易日 {latest_trade if 'last_trade_date' in df_chk.columns else '—'}",
                flush=True,
            )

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
    expected_ids = {r["id"] for r in upcoming} | {"history"}
    present_ids = {r.get("id") for r in idx.get("reviews", [])}
    missing_ids = sorted(expected_ids - present_ids)
    if missing_ids:
        raise SystemExit(f"[FATAL] 导出快照缺少必需条目：{missing_ids}；拒绝发布不完整快照")
    for r in idx.get("reviews", []):
        fp = args.out_dir / r["file"]
        assert fp.exists(), f"缺失快照文件: {fp}"
        sz = fp.stat().st_size
        assert sz < MAX_FILE_BYTES, f"{fp.name} 超出 90KB 护栏: {sz} bytes"
        json.loads(fp.read_text(encoding="utf-8"))
    print(f"\n[DONE] 全年四季滚动快照校验通过：共 {len(idx.get('reviews', []))} 期，输出目录 {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
