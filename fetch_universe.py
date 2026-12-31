"""
Step 1: 抓取基础选股池与合规排雷名单（全部来自官方公开源文件，无限流风险）
1. 港交所官方 ListOfSecurities.xlsx -> 港股主板 HKD 计价普通股全量名单
2. 深交所官方港股通标的清单 -> 现行港股通标的名单（深港通覆盖全量港股通股票）
3. 香港证监会（SFC）股权高度集中公告 -> 合规排雷清单
"""

import io
import os
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
import requests
from bs4 import BeautifulSoup

from config import (
    HKEX_SECURITIES_XLSX_URL,
    HTTP_HEADERS,
    RAW_DIR,
    SFC_HIGH_CONC_URL,
    SZSE_GGT_XLSX_URL,
)

warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")


def _atomic_to_csv(df: pd.DataFrame, path) -> None:
    """CSV 原子落盘，防止中途失败留下半截基础名单。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def _get_with_retry(url: str, timeout: int = 30, attempts: int = 4):
    """HTTP GET 带指数退避重试：防止交易所/监管站点偶发 Connection reset 让整日刷新失败。"""
    last_exc = None
    for i in range(attempts):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if i < attempts - 1:
                wait = 2 ** i
                print(
                    f"    -> [重试] {url.split('/')[2]} 请求失败({type(exc).__name__})，"
                    f"{wait}s 后第 {i + 2}/{attempts} 次尝试",
                    flush=True,
                )
                time.sleep(wait)
    raise last_exc


def _norm_hk_code(val) -> str:
    """将港股代码规范为 5 位字符串，例如 700 -> '00700'。"""
    s = re.sub(r"\D", "", str(val).strip())
    return s.zfill(5) if s else ""


def fetch_hkex_main_board() -> pd.DataFrame:
    """下载港交所官方证券清单，筛选主板港币计价股票（Equity Securities (Main Board)）。"""
    print("[1/3] 正在下载港交所官方 ListOfSecurities.xlsx ...")
    resp = _get_with_retry(HKEX_SECURITIES_XLSX_URL)

    df = pd.read_excel(io.BytesIO(resp.content), header=2)
    df.columns = [str(c).strip() for c in df.columns]

    # 仅保留主板普通股 + 港币计价（剔除 GEM、权证、牛熊证、ETF、REITs、人民币柜台）
    mask_equity = df["Category"].astype(str).str.strip() == "Equity"
    mask_main = df["Sub-Category"].astype(str).str.contains("Main Board", case=False, na=False)
    mask_hkd = df["Trading Currency"].astype(str).str.strip().str.upper() == "HKD"

    sub = df.loc[mask_equity & mask_main & mask_hkd].copy()
    sub["symbol"] = sub["Stock Code"].apply(_norm_hk_code)
    sub = sub[sub["symbol"].str.len() == 5].drop_duplicates(subset=["symbol"])

    # 剔除港交所并行买卖临时柜台（02900-02999）及供股权（RTS）
    name_col = sub["Name of Securities"].astype(str).str.strip()
    mask_temp = sub["symbol"].str.startswith("029") | name_col.str.contains(
        r"\bRTS\b", regex=True, case=False, na=False
    )
    n_temp = int(mask_temp.sum())
    if n_temp > 0:
        sub = sub.loc[~mask_temp].copy()
        name_col = sub["Name of Securities"].astype(str).str.strip()
        print(f"    -> 已剔除并行买卖临时柜台（029xx）及供股权（RTS）：{n_temp} 只")

    # 根据港股英文名称后缀打标特殊证券类别（-W 同股不同权 / -B 18A生物科技 / -S 二次上市 / -P 18C特专科技 / -SS 合订证券 / -PF 2026持续公众持股不足）
    sub["name_en"] = name_col
    sub["is_wvr"] = name_col.str.contains(r"-W\b|-SW\b", regex=True, case=False)
    sub["is_18a_biotech"] = name_col.str.contains(r"-B\b", regex=True, case=False)
    sub["is_18c_tech"] = name_col.str.contains(r"-P\b", regex=True, case=False)
    sub["is_secondary_listing"] = name_col.str.contains(r"-S\b|-SW\b", regex=True, case=False)
    sub["is_stapled"] = name_col.str.contains(r"-SS\b", regex=True, case=False)
    sub["is_public_float_issue"] = name_col.str.contains(r"-PF\b", regex=True, case=False)

    out = sub[
        [
            "symbol",
            "name_en",
            "Sub-Category",
            "Board Lot",
            "ISIN",
            "Trading Currency",
            "Shortsell Eligible",
            "is_wvr",
            "is_18a_biotech",
            "is_18c_tech",
            "is_secondary_listing",
            "is_stapled",
            "is_public_float_issue",
        ]
    ].rename(
        columns={
            "Sub-Category": "sub_category",
            "Board Lot": "board_lot",
            "ISIN": "isin",
            "Trading Currency": "currency",
            "Shortsell Eligible": "shortsell_eligible",
        }
    )

    out.to_csv(RAW_DIR / "hkex_main_board.csv", index=False, encoding="utf-8-sig")
    print(f"    -> 港股主板 HKD 股票池获取完成：{len(out)} 只")
    return out


def fetch_szse_ggt_list() -> pd.DataFrame:
    """下载深交所官方港股通标的清单（覆盖现行全量港股通合资格股票）。"""
    print("[2/3] 正在下载深交所官方现行港股通标的名单 ...")
    resp = _get_with_retry(SZSE_GGT_XLSX_URL)

    df = pd.read_excel(io.BytesIO(resp.content))
    df.columns = [str(c).strip() for c in df.columns]
    df["symbol"] = df["证券代码"].apply(_norm_hk_code)
    df = df[df["symbol"].str.len() == 5].drop_duplicates(subset=["symbol"])

    out = df[["symbol", "中文简称", "英文简称"]].rename(
        columns={"中文简称": "name_cn_ggt", "英文简称": "name_en_ggt"}
    )
    out["in_current_ggt"] = True
    out.to_csv(RAW_DIR / "current_ggt_list.csv", index=False, encoding="utf-8-sig")
    print(f"    -> 现行港股通名单获取完成：{len(out)} 只")
    return out


def fetch_sfc_high_concentration() -> pd.DataFrame:
    """抓取香港证监会（SFC）股权高度集中公告名单。"""
    print("[3/3] 正在抓取香港证监会（SFC）股权高度集中公告名单 ...")
    resp = _get_with_retry(SFC_HIGH_CONC_URL)

    soup = BeautifulSoup(resp.text, "lxml")
    records = []
    for tr in soup.select("table tr")[1:]:
        tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if len(tds) >= 4:
            ann_date_str, info_date_str, code_raw, company = tds[:4]
            # 一条公告有时包含多个代码或括号，逐一提取 4-5 位数字
            codes = re.findall(r"\b\d{4,5}\b", code_raw)
            for c in codes:
                records.append(
                    {
                        "symbol": _norm_hk_code(c),
                        "sfc_ann_date": ann_date_str,
                        "sfc_info_date": info_date_str,
                        "sfc_company": company,
                    }
                )

    df = pd.DataFrame(records)
    if not df.empty:
        df["sfc_ann_dt"] = pd.to_datetime(df["sfc_ann_date"], errors="coerce")
        df = (
            df.sort_values("sfc_ann_dt", ascending=False)
            .drop_duplicates(subset=["symbol"], keep="first")
            .drop(columns=["sfc_ann_dt"])
        )
    df["sfc_high_conc_flag"] = True
    df.to_csv(RAW_DIR / "sfc_high_concentration.csv", index=False, encoding="utf-8-sig")
    print(f"    -> SFC 股权高度集中公告去重后：{len(df)} 只")
    return df


def _fetch_a_share_st_names(timeout_sec: int = 15) -> tuple[set[str], set[str]]:
    """
    获取当前 A 股被实施 ST/*ST/退市整理 的股票简称基础词集合，以及正常非 ST A 股简称集合。
    使用交易所官方 A 股代码表（ak.stock_info_a_code_name，守护线程硬超时防挂起与进程退出阻塞）；
    若超时或异常则安全返回空集合并由上层复用本地历史 is_ah_st，绝不阻塞主流程。
    """
    import threading

    st_bases: set[str] = set()
    normal_names: set[str] = set()
    box: dict = {"df": None, "err": None}

    def _worker():
        try:
            box["df"] = ak.stock_info_a_code_name()
        except Exception as exc:
            box["err"] = exc

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)
    if t.is_alive():
        print(f"    -> [提示] A 股代码表超过 {timeout_sec}s 未响应，自动跳过在线 ST 扫描并复用本地缓存。")
        return st_bases, normal_names
    if box["err"] is not None:
        print(f"    -> [提示] A 股代码表获取异常（{str(box['err'])[:60]}），复用本地缓存。")
        return st_bases, normal_names

    a_all = box["df"]
    if a_all is not None and not a_all.empty and "name" in a_all.columns:
        for raw_name in a_all["name"].dropna().astype(str):
            nm = raw_name.strip().replace(" ", "")
            if re.search(r"ST|退市|退$", nm, re.IGNORECASE):
                base = re.sub(r"^\*?ST", "", nm, flags=re.IGNORECASE)
                base = re.sub(r"(?:退市|退)$", "", base).strip()
                if len(base) >= 2:
                    st_bases.add(base)
            else:
                if len(nm) >= 2:
                    normal_names.add(nm)
    return st_bases, normal_names


def _match_ah_is_st(hk_name: str, st_bases: set[str], normal_a_names: set[str]) -> bool:
    """判断 A+H 股对应的 A 股是否处于 ST/*ST/退市风险警示状态。"""
    nm = str(hk_name or "").strip().replace(" ", "")
    if not nm:
        return False
    if re.search(r"ST", nm, re.IGNORECASE):
        return True
    if not st_bases:
        return False

    # 若存在同名或完全前缀一致的正常非 ST A 股，避免短前缀误匹配
    nm_core = re.sub(r"(?:股份|集团|控股|有限公司|公司|Ｈ股|H股)$", "", nm)
    if nm in normal_a_names or (len(nm_core) >= 2 and nm_core in normal_a_names):
        return False

    for base in st_bases:
        if nm.startswith(base) or (len(base) >= 3 and base in nm):
            return True
    return False


def _read_cached_ah_list() -> pd.DataFrame | None:
    """读取本地缓存的 A+H 名单，供接口异常/返回不完整时兜底。"""
    p = RAW_DIR / "ah_list.csv"
    if not p.exists():
        return None
    try:
        d = pd.read_csv(p)
        if d.empty or "symbol" not in d.columns or "name_cn_ah" not in d.columns:
            return None
        d = d.copy()
        d["symbol"] = d["symbol"].astype(str).str.zfill(5)
        d = d[d["symbol"].str.len() == 5].drop_duplicates(subset=["symbol"])
        if d.empty:
            return None
        d["is_ah"] = True
        if "is_ah_st" not in d.columns:
            d["is_ah_st"] = False
        else:
            d["is_ah_st"] = d["is_ah_st"].map(
                lambda v: str(v).strip().lower() in ("true", "1", "yes")
            )
        return d[["symbol", "name_cn_ah", "is_ah", "is_ah_st"]].reset_index(drop=True)
    except Exception:
        return None


def fetch_ah_list() -> pd.DataFrame:
    """抓取全量 A+H 股名单（腾讯财经接口），带完整性校验、重试与缓存兜底。"""
    print("[4/4] 正在抓取全量 A+H 股清单及 A 股 ST/*ST 风险校验 ...")
    cached = _read_cached_ah_list()
    cached_n = len(cached) if cached is not None else 0
    out = None
    last_err = ""
    for attempt in range(3):
        try:
            df = ak.stock_zh_ah_name_tx()
            if df is None or df.empty or "代码" not in df.columns or "名称" not in df.columns:
                raise ValueError("A+H 接口返回为空或缺少必要字段")
            df = df.copy()
            df["symbol"] = df["代码"].apply(_norm_hk_code)
            df = df[df["symbol"].str.len() == 5].drop_duplicates(subset=["symbol"])
            cand = df[["symbol", "名称"]].rename(columns={"名称": "name_cn_ah"}).copy()
            cand["is_ah"] = True
            # 腾讯接口偶发只返回几十只（曾出现 26 只 vs 正常 211 只），
            # 这会丢失 A+H 豁免并生成失真预测/超大 JSON，必须先拦截。
            min_expected = max(100, int(cached_n * 0.8)) if cached_n else 100
            if len(cand) < min_expected:
                raise ValueError(
                    f"A+H 接口返回仅 {len(cand)} 只，低于完整性阈值 {min_expected}（缓存 {cached_n} 只）"
                )
            out = cand
            break
        except Exception as exc:
            last_err = str(exc)
            print(f"    -> [WARN] A+H 股名单抓取异常（第 {attempt + 1}/3 次）：{last_err}")
            if attempt < 2:
                time.sleep(2 + attempt * 2)

    if out is None:
        if cached is not None and len(cached) >= 100:
            print(f"    -> [WARN] A+H 接口连续异常（{last_err}），复用本地缓存 {len(cached)} 只")
            out = cached.copy()
        else:
            raise RuntimeError(f"A+H 股名单抓取失败且无可用本地缓存（{last_err}），终止以避免生成失真预测")

    st_bases, normal_a_names = _fetch_a_share_st_names()
    if st_bases:
        out["is_ah_st"] = out["name_cn_ah"].apply(
            lambda x: _match_ah_is_st(x, st_bases, normal_a_names)
        )
    else:
        # 超时兜底：复用本地 ah_list.csv 中已有的 is_ah_st 标记
        old_st_syms: set[str] = set()
        if cached is not None:
            old_st_syms = set(cached.loc[cached["is_ah_st"] == True, "symbol"])
        out["is_ah_st"] = out["symbol"].isin(old_st_syms)

    _atomic_to_csv(out, RAW_DIR / "ah_list.csv")
    st_hits = out[out["is_ah_st"]]
    print(f"    -> A+H 股名单获取完成：{len(out)} 只，其中对应 A 股 ST/*ST 风险：{len(st_hits)} 只")
    if not st_hits.empty:
        print(
            "    -> A+H ST/*ST 命中明细："
            + ", ".join(f"{r.symbol}({r.name_cn_ah})" for r in st_hits.itertuples())
        )
    return out


def build_universe() -> pd.DataFrame:
    """合并四张基础表，输出 universe.csv。"""
    main_df = fetch_hkex_main_board()
    ggt_df = fetch_szse_ggt_list()
    sfc_df = fetch_sfc_high_concentration()
    ah_df = fetch_ah_list()

    uni = main_df.merge(
        ggt_df[["symbol", "name_cn_ggt", "in_current_ggt"]], on="symbol", how="left"
    )
    uni["in_current_ggt"] = uni["in_current_ggt"].fillna(False).astype(bool)

    uni = uni.merge(
        sfc_df[["symbol", "sfc_ann_date", "sfc_high_conc_flag"]], on="symbol", how="left"
    )
    uni["sfc_high_conc_flag"] = uni["sfc_high_conc_flag"].fillna(False).astype(bool)

    uni = uni.merge(ah_df[["symbol", "is_ah", "is_ah_st"]], on="symbol", how="left")
    uni["is_ah"] = uni["is_ah"].fillna(False).astype(bool)
    uni["is_ah_st"] = uni["is_ah_st"].fillna(False).astype(bool)
    uni = uni.drop_duplicates(subset=["symbol"]).reset_index(drop=True)

    uni["fetched_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # 基础池完整性门禁：接口返回异常小子集时拒绝覆盖旧 universe.csv，
    # 防止“看似抓取成功、实则大量股票失去豁免/漏算”的失真继续传播。
    n_main = len(uni)
    n_ggt = int(uni["in_current_ggt"].sum())
    n_ah = int(uni["is_ah"].sum())
    if n_main < 1500 or n_ggt < 400 or n_ah < 100:
        raise RuntimeError(
            f"[FATAL] 基础选股池完整性校验失败：主板 {n_main} 只 / 现行港股通 {n_ggt} 只 / "
            f"A+H {n_ah} 只（正常量级约 2446 / 667 / 210），拒绝覆盖旧 universe.csv"
        )
    _atomic_to_csv(uni, RAW_DIR / "universe.csv")
    print(
        f"[完成] 基础选股池 universe.csv 已保存：主板 {len(uni)} 只，"
        f"其中现行港股通 {int(uni['in_current_ggt'].sum())} 只，"
        f"A+H 股 {int(uni['is_ah'].sum())} 只（ST/*ST 风险 {int(uni['is_ah_st'].sum())} 只），"
        f"SFC 股权高度集中 {int(uni['sfc_high_conc_flag'].sum())} 只，"
        f"-PF 公众持股不足 {int(uni['is_public_float_issue'].sum())} 只。"
    )
    return uni


if __name__ == "__main__":
    build_universe()
