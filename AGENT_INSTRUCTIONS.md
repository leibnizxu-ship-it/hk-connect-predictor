# AI Agent / Harness Execution Guide（港股通全年四季 331/630/930/1231 预测模型）

When a user hands you this repository or ZIP archive and asks to update forecasts, evaluate specific HK stocks, run 630/1231 or 331/930 predictions, check backtest accuracy, or regenerate PDF reports, follow these exact steps automatically without asking the user to run manual terminal commands.

> **DEFAULT LIVE-DATA POLICY（询问即自动抓取最新数据）**：
> Whenever the user asks for a stock's probability, latest candidate list, or refreshed report, **ALWAYS run `query_latest.py`** (or `run_pipeline.py`) so the system automatically fetches today's latest HKEX/SZSE/SFC/A+H lists, Sina daily OHLCV up to today, and Eastmoney F10 real FAF & financials — **unless** the user explicitly asks for offline/cached mode (`--use-cache`).

## 1. Environment Setup
- Requires Python 3.10+.
- Create or activate a virtual environment inside `hk_connect_predictor/`, then install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- PDF generators (`generate_simple_pdf.py`, `generate_inclusion_detail_pdf.py`, `generate_quarterly_brief_pdf.py`) use headless Microsoft Edge (`msedge.exe`) on Windows (on macOS/Linux, point `render_pdf()` to `google-chrome` or `chromium`).

## 2. Dual-Engine Architecture & Verified Thresholds (in `config.py`)
1. **Semi-Annual Full Review Engine (`630 / 1231`, `MODEL_CONFIG`)**:
   - Covers all ~2,442 Main Board HKD stocks (existing + IPOs; both inclusion & exclusion).
   - Dynamic 94% HSCI SmallCap inclusion line (~97B HKD) & 96% retention line (~65B HKD, 40B floor).
   - Real Eastmoney F10 FAF (`FAF_MIN_FLOOR = 0.25`), silent-suspension guard (`days_since_last_trade >= 10`), 2026 `-PF` public-float gate, A+H `ST/*ST` check, 3-tier SFC recency.
   - **Verified decision thresholds**: Inclusion `decision_in_prob = 0.45`, Exclusion `decision_out_prob = 0.50`, Borderline tier `45%–75%`. (2-year real-FAF OOS accuracy: **97.56%** inclusion / **97.03%** combined).
2. **Quarterly Fast-Entry Engine (`331 / 930`, `QUARTERLY_FAST_ENTRY_CONFIG`)**:
   - Covers **Q1 (for 331 / Jun)** & **Q3 (for 930 / Dec)** Main Board IPOs only (inclusion-only; no regular exclusions).
   - Targets HSCI Large+MidCap cutoff (~190B HKD).
   - Hard Layer-1 gates: A+H (stabilization fast-track), WVR `-W` (requires 6m+20d for Stock Connect), and **HSCI Top-10% First-Day Mega Fast-Entry** (`mega_fast_entry_first_day_yi = 2000.0` → 10th trading day fast entry, separate from 331/930).
   - **Verified decision threshold**: `decision_in_prob = 0.55`. (5-year 10-period accuracy: **96.12%**, Recall **95.0%**; recent 5 periods **100% / 123 of 123**).

## 3. Standard Commands (Run inside `hk_connect_predictor/`)
- **RECOMMENDED — Live Query on Specific HK Stocks (auto-fetches today's latest data, seconds)**:
  - `python query_latest.py --review 2026_1231 --symbols 03752 01913 06810`
- **630 / 1231 Full-Market Live Scan (auto-fetches if local cache is not from today; checkpoint resume every 50 stocks)**:
  - `python query_latest.py --review 2026_1231` (or `python run_pipeline.py --review 2026_1231`)
  - `python query_latest.py --review 2027_0630`
- **Offline Re-scoring After Editing `config.py` (2–3 seconds, explicit cached mode)**:
  - `python predict_connect.py --review 2026_1231`
  - `python predict_connect.py --review 2027_0630`
- **331 / 930 Quarterly Fast-Entry Model & 10-Period Backtest**:
  - `python query_latest.py --mode quarterly` (or `python predict_quarterly_fast_entry.py`)
- **630 / 1231 Backtests**:
  - 2-year real-FAF & anti-suspension backtest: `python backtest_2y_real_faf.py`
  - 5-year 10-period backtest: `python backtest_5y.py`
- **Regenerate PDF Reports (written to parent folder of `hk_connect_predictor/`)**:
  - 5-page 630/1231 visual briefing: `python generate_simple_pdf.py`
  - 14-page >45% inclusion deep-dive dossier: `python generate_inclusion_detail_pdf.py`
  - 4-page 331/930 executive briefing: `python generate_quarterly_brief_pdf.py`

## 4. Data Source Rules (Important)
- Do **NOT** scrape `push2.eastmoney.com` (aggressively rate-limited).
- Use the built-in free sources: HKEX `ListOfSecurities.xlsx`, SZSE `SGT_GGTBDQD` / `SGT_GGTBDTZ`, SFC HTML table, Sina `stock_hk_hist_sina`, Tencent `stock_zh_ah_name_tx`, and Eastmoney Datacenter (`datacenter.eastmoney.com` F10 shareholders & financials).

## 5. Adding Future Review Periods
- Add a new preset to `REVIEW_PRESETS` in `config.py` (e.g., `"2027_1231"`, `"2028_0630"`).
- Keep all Excel lock fallbacks intact (`predict_connect.py` auto-appends timestamp on `PermissionError`).
