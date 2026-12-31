"""
Step 2: 抓取个股证券资料、港股股本/市值、考察期日线行情（含换手率）及多期财报指标。
特性：
- 绕开易限流的 push2 实时接口，全部使用东方财富数据中心 + 历史日线接口
- 内置断点续传（已抓取个股落盘缓存，中断重跑自动跳过）
- 内置温和并发 + 随机休眠 + 指数退避重试
- 支持 --limit N 快速试跑，也支持 --full-hist 全量拉取
"""

import argparse
import math
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak
import numpy as np
import pandas as pd
import requests
from akshare.stock.cons import hk_js_decode, hk_sina_stock_hist_url
from py_mini_racer import MiniRacer
from tqdm import tqdm

from config import (
    DEFAULT_REVIEW,
    FAF_MIN_FLOOR,
    HIST_DIR,
    HTTP_HEADERS,
    MAX_RETRIES,
    MAX_WORKERS,
    MICRO_CAP_SKIP_HKD,
    RAW_DIR,
    REQUEST_SLEEP_RANGE,
    REVIEW_PRESETS,
)

# 新浪港股日线的 JS 解密依赖 py_mini_racer(V8)。akshare 原实现每次调用都新建 MiniRacer，
# 在 ThreadPoolExecutor 并发下会触发 V8 FATAL: Check failed: !IsConfigurablePoolInitialized()，
# 导致全市场抓取进程直接崩溃（GitHub Actions 2026-12-23~25 每日任务失败但被 allow_fail 掩盖的根因）。
# 这里网络请求仍可并发，只把 MiniRacer 的创建与 JS 解码用锁串行化。
_SINA_JS_LOCK = threading.Lock()


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    """CSV 原子落盘：先写同目录临时文件再 os.replace，避免进程崩溃留下半截缓存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def fetch_hk_hist_sina_safe(symbol: str, timeout: int = 20) -> pd.DataFrame:
    """线程安全地抓取新浪港股不复权日线，返回与 ak.stock_hk_hist_sina 相同结构的 DataFrame。"""
    url = hk_sina_stock_hist_url.format(symbol)
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.text.split("=")[1].split(";")[0].replace('"', "")
    with _SINA_JS_LOCK:
        # 创建、调用与销毁必须全部在锁内：V8 isolate 的析构若在锁外发生，
        # 会与其他线程创建 isolate 冲突并触发 FATAL/段错误（-11）。
        ctx = MiniRacer()
        try:
            ctx.eval(hk_js_decode)
            dict_list = ctx.call("d", payload)
        finally:
            del ctx
    data_df = pd.DataFrame(dict_list)
    if data_df.empty:
        return data_df
    data_df.index = pd.to_datetime(data_df["date"], errors="coerce").dt.tz_localize(None)
    data_df.index.name = "date"
    data_df = data_df.drop(columns=["date"]).astype("float")
    data_df = data_df[~data_df.index.duplicated(keep="first")].sort_index()
    data_df = data_df.reset_index()
    data_df["date"] = pd.to_datetime(data_df["date"]).dt.date
    return data_df


def fetch_faf_one(symbol: str, issued_shares_hk: float) -> dict:
    """
    通过东方财富港股 F10 主要股东明细（RPT_HKF10_EQUITYCHG_HOLDER）
    去重计算非自由流通港股比例，并按恒生指数公司官方进位规则计算个股 FAF（0.01~1.00）：
    - >= 10%：按 5% 向上取整（如 36% -> 40%）
    - < 10%：按 1% 向上取整
    去重防重复计算逻辑：
    1) 仅取最新报告期 + 对应港股股份类别（有 H 股优先取 H 股，否则取普通股）；
    2) 优先累加所有有 DIRECT_SHARES > 0 的直接实益拥有人持股；
    3) 对于仅有“受控制企业权益”（无直接持股行）的 >= 5% 股东链，按相同 TOTAL_SHARES_RATIO 去重后仅计入一次，
       同时跳过已包含于直接持股合计中的重复比例。
    """
    out = {"faf_ok": False, "estimated_faf": 1.0, "non_freefloat_pct": np.nan, "faf_report_date": ""}
    if np.isnan(issued_shares_hk) or issued_shares_hk <= 0:
        return out

    url = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
    params = {
        "reportName": "RPT_HKF10_EQUITYCHG_HOLDER",
        "columns": "REPORT_DATE,HOLDER_NAME,TOTAL_SHARES,TOTAL_SHARES_RATIO,DIRECT_SHARES,SHARES_TYPE,HOLD_IDENTITY",
        "filter": f'(SECUCODE="{symbol}.HK")',
        "pageSize": 60,
    }
    try:
        resp = _retry_call(requests.get, url, params=params, headers=HTTP_HEADERS, timeout=12)
        js = resp.json()
        data = (js.get("result") or {}).get("data") or []
        if not data:
            return out

        df_h = pd.DataFrame(data)
        latest_dt = df_h["REPORT_DATE"].dropna().max()
        sub = df_h[df_h["REPORT_DATE"] == latest_dt].copy()

        # 若存在 H 股类别，优先用 H 股口径；否则用普通股
        if (sub["SHARES_TYPE"] == "H股").any():
            sub = sub[sub["SHARES_TYPE"] == "H股"].copy()
        else:
            sub = sub[sub["SHARES_TYPE"].astype(str).str.contains("普通股", na=False)].copy()
        if sub.empty:
            return out

        sub["DIRECT_SHARES"] = pd.to_numeric(sub["DIRECT_SHARES"], errors="coerce")
        sub["TOTAL_SHARES"] = pd.to_numeric(sub["TOTAL_SHARES"], errors="coerce")
        sub["TOTAL_SHARES_RATIO"] = pd.to_numeric(sub["TOTAL_SHARES_RATIO"], errors="coerce")

        # 1) 直接实益拥有人物理股数合计（按 HOLDER_NAME 去重，天然不含多层控股重复）
        direct_rows = sub[sub["DIRECT_SHARES"] > 0].drop_duplicates(subset=["HOLDER_NAME"])
        direct_ratio = float(direct_rows["DIRECT_SHARES"].sum()) / issued_shares_hk

        # 2) 单一最大间接控股母公司持股比例（防止母公司 50% 与旗下子公司直接持股 45% 被重复累加）
        indirect_rows = sub[sub["DIRECT_SHARES"].isna() | (sub["DIRECT_SHARES"] <= 0)]
        max_indirect_ratio = (
            float(indirect_rows["TOTAL_SHARES_RATIO"].max()) / 100.0
            if (not indirect_rows.empty and indirect_rows["TOTAL_SHARES_RATIO"].notna().any())
            else 0.0
        )

        # 取两者较大值，绝不把顶层母公司的“受控制企业权益”再叠加到子公司直接持股上
        non_ff_ratio = min(0.95, max(0.0, direct_ratio, max_indirect_ratio))
        raw_ff = max(0.01, 1.0 - non_ff_ratio)

        # 恒指官方进位规则 + 港交所主板最低公众持股下限保护（防 F10 一致行动人重复扣减导致 FAF 虚低至 5%）
        if raw_ff >= 0.10:
            faf = min(1.0, math.ceil(raw_ff * 20.0 - 1e-9) / 20.0)
        else:
            faf = min(0.10, math.ceil(raw_ff * 100.0 - 1e-9) / 100.0)
        faf = max(float(FAF_MIN_FLOOR), faf)

        out.update(
            {
                "faf_ok": True,
                "estimated_faf": round(faf, 2),
                "non_freefloat_pct": round(non_ff_ratio * 100.0, 1),
                "faf_report_date": str(latest_dt)[:10],
            }
        )
    except Exception:
        pass
    return out


def _retry_call(fn, *args, **kwargs):
    """通用指数退避重试封装。"""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            time.sleep(random.uniform(*REQUEST_SLEEP_RANGE))
            return fn(*args, **kwargs)
        except Exception as exc:
            last_err = exc
            time.sleep(min(2.0 * (2 ** (attempt - 1)), 12.0))
    raise last_err


def _safe_float(val):
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return np.nan
        return float(val)
    except Exception:
        return np.nan


def fetch_profile_and_snapshot_one(symbol: str) -> dict:
    """抓取单只股票的证券资料 + 财务快照（含港股市值、已发行H股股本、PE/PB/ROE）。"""
    row = {"symbol": symbol, "profile_ok": False, "fin_snap_ok": False}

    # 1. 证券资料（上市日期、证券类型、年结日、是否沪/深港通）
    try:
        prof = _retry_call(ak.stock_hk_security_profile_em, symbol=symbol)
        if prof is not None and not prof.empty:
            r = prof.iloc[0]
            row.update(
                {
                    "name_cn": str(r.get("证券简称", "")).strip(),
                    "list_date": str(r.get("上市日期", ""))[:10],
                    "sec_type": str(r.get("证券类型", "")).strip(),  # H股 / 非H股
                    "board": str(r.get("板块", "")).strip(),
                    "fiscal_year_end": str(r.get("年结日", "")).strip(),
                    "is_sh_ggt_em": str(r.get("是否沪港通标的", "")).strip() == "是",
                    "is_sz_ggt_em": str(r.get("是否深港通标的", "")).strip() == "是",
                    "profile_ok": True,
                }
            )
    except Exception as exc:
        row["profile_err"] = str(exc)[:120]

    # 2. 财务与股本快照（已发行股本-H股、港股市值、营收、净利、ROE、PE、PB、股息率）
    try:
        fin = _retry_call(ak.stock_hk_financial_indicator_em, symbol=symbol)
        if fin is not None and not fin.empty:
            f = fin.iloc[0]
            issued_total = _safe_float(f.get("已发行股本(股)"))
            issued_hk = _safe_float(f.get("已发行股本-H股(股)"))
            # 港股通市值口径仅计入在港上市流通部分；若 H 股股本缺失则回退至已发行股本
            hk_shares = issued_hk if (not np.isnan(issued_hk) and issued_hk > 0) else issued_total
            # 记录港股占总股本比例，识别含未上市内资股/潜在H股全流通变动的高风险标的（防止静态股本静默高估）
            hk_share_ratio = (
                round(hk_shares / issued_total, 4)
                if (not np.isnan(hk_shares) and not np.isnan(issued_total) and issued_total > 0)
                else np.nan
            )
            has_unlisted_domestic = bool(
                not np.isnan(hk_share_ratio) and hk_share_ratio < 0.98
            )
            row.update(
                {
                    "snapshot_date": time.strftime("%Y-%m-%d"),
                    "issued_shares_total": issued_total,
                    "issued_shares_hk": hk_shares,
                    "hk_share_ratio": hk_share_ratio,
                    "has_unlisted_domestic_shares": has_unlisted_domestic,
                    "spot_total_mktcap_hkd": _safe_float(f.get("总市值(港元)")),
                    "spot_hk_mktcap_hkd": _safe_float(f.get("港股市值(港元)")),
                    "revenue_ttm": _safe_float(f.get("营业总收入")),
                    "net_profit_ttm": _safe_float(f.get("净利润")),
                    "net_margin_pct": _safe_float(f.get("销售净利率(%)")),
                    "roe_pct": _safe_float(f.get("股东权益回报率(%)")),
                    "roa_pct": _safe_float(f.get("总资产回报率(%)")),
                    "pe_ttm": _safe_float(f.get("市盈率")),
                    "pb": _safe_float(f.get("市净率")),
                    "div_yield_ttm_pct": _safe_float(f.get("股息率TTM(%)")),
                    "ocf_per_share": _safe_float(f.get("每股经营现金流(元)")),
                    "fin_snap_ok": True,
                }
            )
            # 3. 同步抓取主要股东明细计算真实自由流通系数 FAF（供换手率分母使用）
            faf_info = fetch_faf_one(symbol, hk_shares)
            row.update(faf_info)
    except Exception as exc:
        row["fin_snap_err"] = str(exc)[:120]

    return row


def _is_fresh_today(path: Path) -> bool:
    """判断本地缓存文件是否为今天生成（避免跨日复用陈旧行情/快照）。"""
    if not path.exists() or path.stat().st_size == 0:
        return False
    mtime = time.localtime(path.stat().st_mtime)
    now = time.localtime()
    return (mtime.tm_year, mtime.tm_mon, mtime.tm_mday) == (now.tm_year, now.tm_mon, now.tm_mday)


def fetch_hist_and_growth_one(
    symbol: str,
    hk_shares: float,
    start_date: str,
    end_date: str,
    review_label: str,
    estimated_faf: float = 1.0,
    force_refresh: bool = False,
) -> dict:
    """抓取单只股票在考察期内的日线行情（计算日均港股市值、月换手率达标月数、停牌统计）及最新财报同比增速。"""
    row = {"symbol": symbol, "hist_ok": False, "growth_ok": False}

    # 1. 日线行情（默认仅复用当日缓存；force_refresh=True 或非当日缓存则自动重拉最新日线）
    cache_path = HIST_DIR / f"{review_label}_{symbol}.csv"
    df_hist = None
    if (not force_refresh) and _is_fresh_today(cache_path):
        try:
            df_hist = pd.read_csv(cache_path)
        except Exception:
            df_hist = None

    if df_hist is None:
        # 优先使用新浪港股日线（无东方财富 push2 限流问题），失败再回退东方财富日线
        try:
            raw_sina = _retry_call(fetch_hk_hist_sina_safe, symbol=symbol)
            if raw_sina is not None and not raw_sina.empty:
                raw_sina = raw_sina.rename(
                    columns={
                        "date": "日期",
                        "open": "开盘",
                        "high": "最高",
                        "low": "最低",
                        "close": "收盘",
                        "volume": "成交量",
                        "amount": "成交额",
                    }
                )
                raw_sina["日期"] = pd.to_datetime(raw_sina["日期"])
                sd = pd.to_datetime(start_date)
                ed = pd.to_datetime(end_date)
                df_hist = raw_sina[(raw_sina["日期"] >= sd) & (raw_sina["日期"] <= ed)].copy()
                if not df_hist.empty:
                    if not np.isnan(hk_shares) and hk_shares > 0:
                        df_hist["换手率"] = pd.to_numeric(df_hist["成交量"], errors="coerce") / hk_shares * 100.0
                    else:
                        df_hist["换手率"] = np.nan
                    _atomic_to_csv(df_hist, cache_path)
        except Exception as exc_sina:
            try:
                df_hist = _retry_call(
                    ak.stock_hk_hist_em,
                    symbol=symbol,
                    period="daily",
                    start_date=start_date,
                    end_date=end_date,
                    adjust="",
                )
                if df_hist is not None and not df_hist.empty:
                    _atomic_to_csv(df_hist, cache_path)
            except Exception as exc_em:
                row["hist_err"] = f"sina:{str(exc_sina)[:60]} | em:{str(exc_em)[:60]}"

    if df_hist is not None and not df_hist.empty:
        df_hist["日期"] = pd.to_datetime(df_hist["日期"])
        df_hist["收盘"] = pd.to_numeric(df_hist["收盘"], errors="coerce")
        df_hist["成交量"] = pd.to_numeric(df_hist["成交量"], errors="coerce")
        df_hist["成交额"] = pd.to_numeric(df_hist["成交额"], errors="coerce")
        df_hist["换手率"] = pd.to_numeric(df_hist["换手率"], errors="coerce")

        # 有效交易日（有收盘价且成交量 >= 0，过滤停牌零成交日用于活跃度统计）
        valid = df_hist.dropna(subset=["收盘"]).copy()
        active = valid[valid["成交量"] > 0]
        trading_days = len(valid)
        active_days = len(active)

        if trading_days > 0 and not np.isnan(hk_shares) and hk_shares > 0:
            valid["hk_mktcap"] = valid["收盘"] * hk_shares
            # 恒指官方口径：过去 12 个月每个“非停牌交易日”的港股市值简单平均
            # （成交量>0 才计入；若整段全部零成交则回退到有收盘价的交易日，避免 NaN）
            active_mkt = valid[valid["成交量"] > 0]
            avg_daily_hk_mktcap = (
                float(active_mkt["hk_mktcap"].mean())
                if not active_mkt.empty
                else float(valid["hk_mktcap"].mean())
            )
            latest_close = valid.iloc[-1]["收盘"]
            latest_hk_mktcap = latest_close * hk_shares
            # 12 个月月末平均市值（交易所小型股 50 亿/40 亿硬门槛口径）：
            # 每月取最后一个有收盘价交易日市值，再对观测月份取平均；当月未结束时取最新交易日作为近似
            valid["ym"] = valid["日期"].dt.to_period("M")
            month_end_mktcap = valid.groupby("ym")["hk_mktcap"].last().mean()
        else:
            avg_daily_hk_mktcap = np.nan
            latest_close = np.nan
            latest_hk_mktcap = np.nan
            month_end_mktcap = np.nan
            valid["ym"] = valid["日期"].dt.to_period("M")

        # 月度换手率测试：按恒指官方方法使用自由流通调整后股本（港股股本 * FAF）计算每日换手率中位数
        faf_eff = estimated_faf if (not np.isnan(estimated_faf) and 0.01 <= estimated_faf <= 1.0) else 1.0
        valid["faf_turnover_pct"] = valid["换手率"] / faf_eff
        monthly = valid.groupby("ym").agg(
            med_turnover_pct=("faf_turnover_pct", "median"),
            mean_turnover_pct=("faf_turnover_pct", "mean"),
            days=("收盘", "count"),
        ).sort_index()

        total_months = len(monthly)
        pass_months_all = int((monthly["med_turnover_pct"] >= 0.05).sum())
        recent_6m = monthly.tail(6)
        total_months_6m = len(recent_6m)
        pass_months_6m = int((recent_6m["med_turnover_pct"] >= 0.05).sum())

        row.update(
            {
                "last_trade_date": str(valid["日期"].max().date()) if trading_days else "",
                "trading_days": trading_days,
                "active_days": active_days,
                "zero_vol_days": trading_days - active_days,
                "total_turnover_hkd": float(valid["成交额"].sum()),
                "avg_daily_turnover_hkd": float(valid["成交额"].mean()) if trading_days else np.nan,
                "latest_close_hkd": latest_close,
                "latest_hk_mktcap_hkd": latest_hk_mktcap,
                "avg_daily_hk_mktcap_hkd": avg_daily_hk_mktcap,
                "avg_month_end_hk_mktcap_hkd": month_end_mktcap,
                "months_observed": total_months,
                "velocity_pass_months_12m": pass_months_all,
                "months_observed_6m": total_months_6m,
                "velocity_pass_months_6m": pass_months_6m,
                "median_monthly_velocity_pct": float(monthly["med_turnover_pct"].median())
                if total_months
                else np.nan,
                "hist_ok": True,
            }
        )

    # 2. 多期财报核心增速指标（最新报告期的营收同比、归母净利同比、资产负债率等）
    try:
        fa = _retry_call(
            ak.stock_financial_hk_analysis_indicator_em, symbol=symbol, indicator="报告期"
        )
        if fa is not None and not fa.empty:
            fa = fa.sort_values("REPORT_DATE", ascending=False)
            latest_fa = fa.iloc[0]
            row.update(
                {
                    "latest_report_date": str(latest_fa.get("REPORT_DATE", ""))[:10],
                    "revenue_yoy_pct": _safe_float(latest_fa.get("OPERATE_INCOME_YOY")),
                    "gross_profit_yoy_pct": _safe_float(latest_fa.get("GROSS_PROFIT_YOY")),
                    "holder_profit_yoy_pct": _safe_float(latest_fa.get("HOLDER_PROFIT_YOY")),
                    "debt_asset_ratio_pct": _safe_float(latest_fa.get("DEBT_ASSET_RATIO")),
                    "growth_ok": True,
                }
            )
    except Exception as exc:
        row["growth_err"] = str(exc)[:120]

    return row


def run_fetch(
    review_key: str = DEFAULT_REVIEW,
    limit: int | None = None,
    full_hist: bool = False,
    workers: int = MAX_WORKERS,
    symbols: list[str] | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """执行两阶段断点续传抓取并合并输出 stock_metrics_<review>.csv。"""
    cfg = REVIEW_PRESETS[review_key]
    uni_path = RAW_DIR / "universe.csv"
    if not uni_path.exists():
        raise FileNotFoundError("未找到 universe.csv，请先运行 fetch_universe.py")

    uni = pd.read_csv(uni_path, dtype={"symbol": str})
    if symbols:
        target_set = {s.zfill(5) for s in symbols}
        uni = uni[uni["symbol"].isin(target_set)].copy()
    elif limit:
        # 试跑模式：优先抽取一半现行港股通 + 一半非港股通，便于测试纳入与调出双向逻辑
        half = max(1, limit // 2)
        s1 = uni[uni["in_current_ggt"]].head(half)
        s2 = uni[~uni["in_current_ggt"]].head(limit - len(s1))
        uni = pd.concat([s1, s2], ignore_index=True)

    target_symbols = uni["symbol"].tolist()
    print(f"=== 阶段 2A：抓取证券资料与港股股本快照（目标 {len(target_symbols)} 只）===")

    snap_cache_path = RAW_DIR / f"snapshot_{cfg['label']}.csv"
    if snap_cache_path.exists():
        snap_df = pd.read_csv(snap_cache_path, dtype={"symbol": str})
        snap_df["symbol"] = snap_df["symbol"].str.zfill(5)
        done_snap = set() if refresh else set(snap_df.loc[snap_df["fin_snap_ok"] == True, "symbol"])
    else:
        snap_df = pd.DataFrame()
        done_snap = set()

    todo_snap = [s for s in target_symbols if s not in done_snap]
    if todo_snap:
        new_rows = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(fetch_profile_and_snapshot_one, s): s for s in todo_snap}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="证券与财务快照"):
                try:
                    new_rows.append(fut.result())
                except Exception as exc:
                    sym = futs[fut]
                    print(f"[WARN] {sym} 证券资料抓取线程异常：{type(exc).__name__}: {str(exc)[:100]}", flush=True)
                    new_rows.append({"symbol": sym, "fin_snap_ok": False})
                # 每 50 只落盘一次，防止中断丢失
                if len(new_rows) % 50 == 0:
                    tmp = pd.concat([snap_df, pd.DataFrame(new_rows)], ignore_index=True)
                    tmp = tmp.drop_duplicates(subset=["symbol"], keep="last")
                    _atomic_to_csv(tmp, snap_cache_path)
        snap_df = pd.concat([snap_df, pd.DataFrame(new_rows)], ignore_index=True)
        snap_df = snap_df.drop_duplicates(subset=["symbol"], keep="last")
        _atomic_to_csv(snap_df, snap_cache_path)
    else:
        print("    -> 快照缓存已覆盖全部目标股票，直接复用。")

    merged = uni.merge(snap_df, on="symbol", how="left")
    if not limit and not symbols and "fin_snap_ok" in merged.columns:
        snap_ok = merged["fin_snap_ok"].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).sum()
        snap_cov = float(snap_ok) / max(1, len(merged))
        print(f"[CHECK] 阶段 2A 证券资料覆盖率：{int(snap_ok)}/{len(merged)} = {snap_cov:.1%}", flush=True)
        if snap_cov < 0.90:
            raise RuntimeError(
                f"[FATAL] 阶段 2A 证券资料覆盖率 {snap_cov:.1%} < 90%，拒绝写入残缺指标表"
            )

    # 决定哪些股票需要拉取 12 个月日线 + 多期财报增速
    if full_hist or symbols or limit:
        hist_targets = merged.copy()
    else:
        # 全市场加速模式：全部现行港股通 + 当前港股市值 >= MICRO_CAP_SKIP_HKD（或缺失市值）的非港股通股
        mask_need = (
            merged["in_current_ggt"]
            | (merged["spot_hk_mktcap_hkd"].fillna(0) >= MICRO_CAP_SKIP_HKD)
            | merged["spot_hk_mktcap_hkd"].isna()
        )
        hist_targets = merged[mask_need].copy()
        print(
            f"=== 阶段 2B：加速预筛生效，共 {len(hist_targets)}/{len(merged)} 只进入"
            f"12个月日线与财报增速抓取（已保留其余微盘股当前市值参与全市场分母计算）==="
        )

    metrics_cache_path = RAW_DIR / f"hist_metrics_{cfg['label']}.csv"
    if metrics_cache_path.exists():
        m_df = pd.read_csv(metrics_cache_path, dtype={"symbol": str})
        m_df["symbol"] = m_df["symbol"].str.zfill(5)
        done_hist = set() if refresh else set(m_df.loc[m_df["hist_ok"] == True, "symbol"])
    else:
        m_df = pd.DataFrame()
        done_hist = set()

    todo_hist = hist_targets[~hist_targets["symbol"].isin(done_hist)]
    if not todo_hist.empty:
        new_m = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    fetch_hist_and_growth_one,
                    row["symbol"],
                    _safe_float(row.get("issued_shares_hk")),
                    cfg["start_date"],
                    cfg["end_date"],
                    cfg["label"],
                    _safe_float(row.get("estimated_faf")) if pd.notna(row.get("estimated_faf")) else 1.0,
                    refresh,
                ): row["symbol"]
                for _, row in todo_hist.iterrows()
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc="日线行情与财报增速"):
                try:
                    new_m.append(fut.result())
                except Exception as exc:
                    sym = futs[fut]
                    print(f"[WARN] {sym} 日线抓取线程异常：{type(exc).__name__}: {str(exc)[:100]}", flush=True)
                    new_m.append({"symbol": sym, "hist_ok": False, "growth_ok": False, "hist_err": f"{type(exc).__name__}: {str(exc)[:100]}"})
                if len(new_m) % 50 == 0:
                    tmp = pd.concat([m_df, pd.DataFrame(new_m)], ignore_index=True)
                    tmp = tmp.drop_duplicates(subset=["symbol"], keep="last")
                    _atomic_to_csv(tmp, metrics_cache_path)
        m_df = pd.concat([m_df, pd.DataFrame(new_m)], ignore_index=True)
        m_df = m_df.drop_duplicates(subset=["symbol"], keep="last")
        _atomic_to_csv(m_df, metrics_cache_path)
    else:
        print("    -> 日线与财报增速缓存已覆盖全部目标股票，直接复用。")

    final_df = merged.merge(m_df, on="symbol", how="left")
    # 阶段 2B 覆盖率门禁：目标股票中至少 90% 抓到日线，避免部分失败产出残缺概率
    if not limit and not symbols and not hist_targets.empty:
        if "hist_ok" in final_df.columns:
            got_hist = final_df.loc[
                final_df["symbol"].isin(set(hist_targets["symbol"])), "hist_ok"
            ].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).sum()
        else:
            got_hist = 0
        hist_cov = float(got_hist) / max(1, len(hist_targets))
        print(f"[CHECK] 阶段 2B 日线覆盖率：{int(got_hist)}/{len(hist_targets)} = {hist_cov:.1%}", flush=True)
        if hist_cov < 0.90:
            raise RuntimeError(
                f"[FATAL] 阶段 2B 日线覆盖率 {hist_cov:.1%} < 90%，拒绝写入残缺指标表"
            )
    # 对于未拉日线的微盘股，用当前港股市值回填日均港股市值用于全市场累计占比分母
    final_df["effective_hk_mktcap_hkd"] = final_df["avg_daily_hk_mktcap_hkd"].fillna(
        final_df["spot_hk_mktcap_hkd"]
    )
    out_path = RAW_DIR / f"stock_metrics_{cfg['label']}.csv"
    # 若仅为指定 symbols 刷新，将其增量合并回全市场大表，避免破坏全市场 94%/96% 动态门槛分母
    if symbols and out_path.exists():
        old_full = pd.read_csv(out_path, dtype={"symbol": str})
        old_full["symbol"] = old_full["symbol"].str.zfill(5)
        updated_syms = set(final_df["symbol"])
        combined = pd.concat([old_full[~old_full["symbol"].isin(updated_syms)], final_df], ignore_index=True)
        combined = combined.sort_values("symbol").reset_index(drop=True)
        _atomic_to_csv(combined, out_path)
        print(f"[完成] 已增量刷新 {len(updated_syms)} 只股票并合并回全市场指标表：{out_path}（总计 {len(combined)} 只）")
        return combined

    _atomic_to_csv(final_df, out_path)
    print(f"[完成] 合并指标表已保存至：{out_path}（共 {len(final_df)} 只）")
    return final_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="抓取港股通预测所需行情与财报数据")
    parser.add_argument("--review", default=DEFAULT_REVIEW, choices=list(REVIEW_PRESETS.keys()))
    parser.add_argument("--limit", type=int, default=None, help="仅试跑前 N 只股票")
    parser.add_argument("--full-hist", action="store_true", help="对全市场所有主板股拉取日线（不跳过微盘股）")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="并发线程数（建议 3~5）")
    parser.add_argument("--symbols", nargs="+", default=None, help="指定股票代码列表，如 00700 09988")
    parser.add_argument("--refresh", action="store_true", help="忽略本地缓存，强制抓取最新行情、股本、FAF与财报")
    args = parser.parse_args()

    run_fetch(
        review_key=args.review,
        limit=args.limit,
        full_hist=args.full_hist,
        workers=args.workers,
        symbols=args.symbols,
        refresh=args.refresh,
    )
