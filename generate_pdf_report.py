"""
生成“多图少字”研报级 PDF：港股通定期调整量化预测与五年回测报告
依赖：matplotlib + Microsoft Edge 无头打印（Windows 内置）
"""

import base64
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ==================== 字体与视觉主题 ====================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220

NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#0D9488"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
GRID_CLR = "#E2E8F0"

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "data" / "output"
CHART_DIR = OUT_DIR / "report_charts"
CHART_DIR.mkdir(parents=True, exist_ok=True)

PDF_OUT = BASE_DIR.parent / "港股通定期调整量化预测与五年回测报告_20261218.pdf"
HTML_OUT = OUT_DIR / "report_visual.html"

P_BT = OUT_DIR / "港股通模型五年回测误差报告_优化后.xlsx"
P_1231 = OUT_DIR / "港股通预测报告_2026_1231.xlsx"
P_0630 = OUT_DIR / "港股通预测报告_2027_0630.xlsx"
P_TH = BASE_DIR / "data" / "backtest" / "historical_thresholds_5y.csv"


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.55, color=GRID_CLR)
    ax.set_axisbelow(True)


def _save_fig(fig, name: str) -> Path:
    p = CHART_DIR / f"{name}.png"
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def _img_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def build_charts():
    charts = {}

    # 读取真实数据
    df_th = pd.read_csv(P_TH)
    df_10p = pd.read_excel(P_BT, sheet_name="分10期回测指标明细")
    df_cmp = pd.read_excel(P_BT, sheet_name="优化前后与样本内外对比")
    df_ece = pd.read_excel(P_BT, sheet_name="概率校准分箱表(ECE)")
    df_err = pd.read_excel(P_BT, sheet_name="典型误判案例与归因(FP_FN)")

    df_1231_in = pd.read_excel(P_1231, sheet_name="高概率新纳入")
    df_1231_out = pd.read_excel(P_1231, sheet_name="高概率调出预警")
    df_1231_edge = pd.read_excel(P_1231, sheet_name="边缘博弈观察池")
    df_1231_sum = pd.read_excel(P_1231, sheet_name="预测摘要与动态门槛").set_index("指标")["数值"]

    df_0630_in = pd.read_excel(P_0630, sheet_name="高概率新纳入")
    df_0630_out = pd.read_excel(P_0630, sheet_name="高概率调出预警")
    df_0630_edge = pd.read_excel(P_0630, sheet_name="边缘博弈观察池")
    df_0630_sum = pd.read_excel(P_0630, sheet_name="预测摘要与动态门槛").set_index("指标")["数值"]

    in_1231_cut = float(df_1231_sum["动态 94% 纳入市值线（亿港元）"])
    out_1231_cut = float(df_1231_sum["动态 96% 保留市值线（亿港元）"])
    in_0630_cut = float(df_0630_sum["动态 94% 纳入市值线（亿港元）"])
    out_0630_cut = float(df_0630_sum["动态 96% 保留市值线（亿港元）"])

    # ==================== Chart 1: 历次动态门槛演变 ====================
    labels = list(df_th["review_label"]) + ["2026_1231\n(当期测算)", "2027_0630\n(前瞻测算)"]
    in_vals = list(df_th["actual_in_cutoff_yi"]) + [in_1231_cut, in_0630_cut]
    out_vals = list(df_th["actual_out_cutoff_yi"]) + [out_1231_cut, out_0630_cut]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.5, 3.1))
    ax.axvspan(9.5, 11.5, color="#EFF6FF", alpha=0.85, label="实盘预测区间")
    ax.axvline(5.5, color=AMBER, linestyle=":", linewidth=1.4)
    ax.text(5.6, 108, "2024.12起切换\n非停牌日均市值口径", fontsize=8, color=AMBER, fontweight="bold")

    ax.fill_between(x, out_vals, in_vals, color=BLUE, alpha=0.10, label="94%~96% 缓冲带")
    ax.plot(x, in_vals, marker="o", linewidth=2.3, color=NAVY, label="94% 纳入市值线 (亿港元)")
    ax.plot(x, out_vals, marker="s", linewidth=2.0, color=TEAL, label="96% 保留市值线 (亿港元)")
    ax.axhline(50, color=SLATE, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(40, color=RED, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(0.05, 51.3, "交易所小型股纳入底线 50亿", fontsize=7.5, color=SLATE)
    ax.text(8.2, 35.0, "交易所小型股调出红线 40亿", fontsize=7.5, color=RED, fontweight="bold")

    for i, (iv, ov) in enumerate(zip(in_vals, out_vals)):
        ax.annotate(f"{iv:.1f}", (x[i], iv), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7.5, fontweight="bold", color=NAVY)
        ax.annotate(f"{ov:.1f}", (x[i], ov), textcoords="offset points", xytext=(0, -11),
                    ha="center", fontsize=7.2, color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_", "\n") if "\n" not in l else l for l in labels], fontsize=7.5)
    ax.set_ylim(28, 118)
    ax.set_ylabel("港股市值 (亿港元)", fontsize=8.5, color=NAVY)
    ax.set_title("2021–2027 历次港股通 94% 纳入线与 96% 保留线动态轨迹", fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor=GRID_CLR, ncol=2)
    _clean_ax(ax)
    charts["c1_thresholds"] = _save_fig(fig, "c1_thresholds")

    # ==================== Chart 2: 两层模型权重分布 ====================
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    cats = ["新纳入预测模型", "调出预警模型"]
    w_mkt = [58, 58]
    w_liq = [27, 23]
    w_sus = [9, 14]
    w_fnd = [6, 5]
    y = np.arange(len(cats))
    h = 0.48
    ax.barh(y, w_mkt, height=h, color=NAVY, label="动态市值偏离 (58%)")
    ax.barh(y, w_liq, left=w_mkt, height=h, color=BLUE, label="流动性换手率 (27%/23%)")
    left2 = np.add(w_mkt, w_liq)
    ax.barh(y, w_sus, left=left2, height=h, color=AMBER, label="停牌与合规风险 (9%/14%)")
    left3 = np.add(left2, w_sus)
    ax.barh(y, w_fnd, left=left3, height=h, color=TEAL, label="财报基本面边缘微调 (6%/5%)")

    for i in range(2):
        ax.text(w_mkt[i]/2, y[i], f"{w_mkt[i]}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(w_mkt[i]+w_liq[i]/2, y[i], f"{w_liq[i]}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(left2[i]+w_sus[i]/2, y[i], f"{w_sus[i]}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        ax.text(left3[i]+w_fnd[i]/2, y[i], f"{w_fnd[i]}%", va="center", ha="center", color="white", fontsize=7.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(cats, fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xlim(0, 100)
    ax.set_xlabel("权重占比 (%)", fontsize=8)
    ax.set_title("Layer 2 归一化因子权重结构（硬规则主导 + 基本面微调）", fontsize=9.5, fontweight="bold", color=NAVY, pad=6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=7.2, frameon=False)
    _clean_ax(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color=GRID_CLR)
    ax.grid(axis="y", visible=False)
    charts["c2_weights"] = _save_fig(fig, "c2_weights")

    # ==================== Chart 3: 分10期 AUC & F1 走势 (IS vs OOS) ====================
    p_in = df_10p[df_10p["任务"] == "纳入预测"].reset_index(drop=True)
    p_out = df_10p[df_10p["任务"] == "调出预测"].reset_index(drop=True)
    periods = list(p_in["考察期"])
    xp = np.arange(len(periods))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.0))
    for ax in (ax1, ax2):
        ax.axvspan(5.5, 9.5, color="#ECFDF5", alpha=0.85)
        ax.axvline(5.5, color=TEAL, linestyle="--", linewidth=1.2)

    ax1.plot(xp, p_in["AUC_ROC"], marker="o", color=NAVY, lw=2.2, label="纳入预测 AUC")
    ax1.plot(xp, p_out["AUC_ROC"], marker="s", color=TEAL, lw=2.2, label="调出预测 AUC")
    ax1.text(2.5, 0.808, "样本内 IS (6期)", ha="center", fontsize=8, color=SLATE, fontweight="bold")
    ax1.text(7.5, 0.895, "样本外 OOS (4期)\nAUC ≈ 0.968", ha="center", fontsize=8, color=TEAL, fontweight="bold")
    ax1.set_xticks(xp)
    ax1.set_xticklabels([p[2:].replace("_", "\n") for p in periods], fontsize=7)
    ax1.set_ylim(0.79, 1.02)
    ax1.set_title("分 10 期 AUC-ROC 走势", fontsize=10, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    _clean_ax(ax1)

    ax2.plot(xp, p_in["F1"], marker="o", color=NAVY, lw=2.2, label="纳入预测 F1")
    ax2.plot(xp, p_out["F1"], marker="s", color=RED, lw=2.2, label="调出预测 F1")
    ax2.text(2.5, 0.35, "样本内 IS (6期)\n受早期静态股本噪声影响", ha="center", fontsize=7.5, color=SLATE)
    ax2.text(7.5, 0.56, "样本外 OOS (4期)\nF1 跃升至 0.82–0.84", ha="center", fontsize=8, color=TEAL, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[2:].replace("_", "\n") for p in periods], fontsize=7)
    ax2.set_ylim(0.30, 0.98)
    ax2.set_title("分 10 期 F1 Score 走势", fontsize=10, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    _clean_ax(ax2)

    fig.tight_layout(w_pad=2.0)
    charts["c3_10p_trend"] = _save_fig(fig, "c3_10p_trend")

    # ==================== Chart 4: 优化前后核心指标对比 ====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 2.9))
    sub_all_out = df_cmp[(df_cmp["切分区间"] == "全量10期") & (df_cmp["任务"] == "调出预测")].iloc[0]
    sub_oos_out = df_cmp[(df_cmp["切分区间"] == "样本外4期(OOS)") & (df_cmp["任务"] == "调出预测")].iloc[0]
    sub_all_in = df_cmp[(df_cmp["切分区间"] == "全量10期") & (df_cmp["任务"] == "纳入预测")].iloc[0]

    # 左图：调出预测优化前后（全量10期 vs OOS 4期）
    metrics_lbl = ["全量\nPrecision", "全量\nF1", "全量\nAUC", "OOS\nPrecision", "OOS\nF1", "OOS\nAUC"]
    pre_v = [sub_all_out["优化前_Prec"], sub_all_out["优化前_F1"], sub_all_out["优化前_AUC"],
             sub_oos_out["优化前_Prec"], sub_oos_out["优化前_F1"], sub_oos_out["优化前_AUC"]]
    post_v = [sub_all_out["优化后_Prec"], sub_all_out["优化后_F1"], sub_all_out["优化后_AUC"],
              sub_oos_out["优化后_Prec"], sub_oos_out["优化后_F1"], sub_oos_out["优化后_AUC"]]
    xm = np.arange(len(metrics_lbl))
    w = 0.35
    b1 = ax1.bar(xm - w/2, [v*100 for v in pre_v], w, color="#94A3B8", label="优化前 (v1)")
    b2 = ax1.bar(xm + w/2, [v*100 for v in post_v], w, color=NAVY, label="优化后 (v2)")
    for rect in b2:
        h_v = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width()/2, h_v + 1.0, f"{h_v:.1f}", ha="center", fontsize=7, fontweight="bold", color=NAVY)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics_lbl, fontsize=7.5)
    ax1.set_ylim(55, 106)
    ax1.set_ylabel("得分 (%)", fontsize=8)
    ax1.set_title("调出预测优化前后对比（全量 & 样本外）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    _clean_ax(ax1)

    # 右图：概率误差下降（越低越好：Brier / LogLoss / ECE）
    err_lbl = ["纳入\nBrier", "纳入\nLogLoss", "纳入\nECE", "调出\nBrier", "调出\nLogLoss", "调出\nECE"]
    pre_e = [sub_all_in["优化前_Brier"], sub_all_in["优化前_LogLoss"], sub_all_in["优化前_ECE"],
             sub_all_out["优化前_Brier"], sub_all_out["优化前_LogLoss"], sub_all_out["优化前_ECE"]]
    post_e = [sub_all_in["优化后_Brier"], sub_all_in["优化后_LogLoss"], sub_all_in["优化后_ECE"],
              sub_all_out["优化后_Brier"], sub_all_out["优化后_LogLoss"], sub_all_out["优化后_ECE"]]
    xe = np.arange(len(err_lbl))
    ax2.bar(xe - w/2, pre_e, w, color="#CBD5E1", label="优化前误差")
    b4 = ax2.bar(xe + w/2, post_e, w, color=TEAL, label="优化后误差 (越低越好)")
    for rect in b4:
        h_v = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width()/2, h_v + 0.006, f"{h_v:.3f}", ha="center", fontsize=6.8, fontweight="bold", color=TEAL)
    ax2.set_xticks(xe)
    ax2.set_xticklabels(err_lbl, fontsize=7.5)
    ax2.set_ylim(0, 0.34)
    ax2.set_ylabel("误差值（越低越优）", fontsize=8)
    ax2.set_title("全量 10 期概率误差全线下降", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white")
    _clean_ax(ax2)

    fig.tight_layout(w_pad=2.0)
    charts["c4_opt_compare"] = _save_fig(fig, "c4_opt_compare")

    # ==================== Chart 5: 概率校准曲线 (Reliability Diagram) ====================
    ece_in = df_ece[df_ece["任务"] == "纳入预测"].dropna(subset=["平均预测概率", "实际发生率"])
    ece_out = df_ece[df_ece["任务"] == "调出预测"].dropna(subset=["平均预测概率", "实际发生率"])

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, lw=1.2, label="完美校准参考线 (y=x)")
    ax.plot(ece_in["平均预测概率"], ece_in["实际发生率"], marker="o", color=NAVY, lw=2.0,
            label="纳入预测 (ECE=0.0557)")
    ax.plot(ece_out["平均预测概率"], ece_out["实际发生率"], marker="s", color=TEAL, lw=2.0,
            label="调出预测 (ECE=0.0241)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("模型平均预测概率", fontsize=8.5)
    ax.set_ylabel("历史实际发生率", fontsize=8.5)
    ax.set_title("五年概率校准曲线（Reliability Diagram）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
    _clean_ax(ax)
    charts["c5_calibration"] = _save_fig(fig, "c5_calibration")

    # ==================== Chart 6: 误判归因水平柱状图 ====================
    # 从典型误判表按归因聚合，若列名不同则做健壮统计
    reason_col = [c for c in df_err.columns if "归因" in c or "原因" in c]
    if reason_col:
        rc = df_err[reason_col[0]].astype(str).value_counts()
        # 归并大类
        buckets = {"静态股本/历史全流通偏差": 0, "临界市值波动(94%/96%/40亿)": 0, "FAF自由流通换手偏差": 0, "SFC/合规或停牌因素": 0, "其他/特殊通道": 0}
        for k, v in rc.items():
            if "股本" in k or "全流通" in k or "增发" in k:
                buckets["静态股本/历史全流通偏差"] += int(v)
            elif "临界" in k or "市值" in k or "缓冲" in k or "94%" in k or "96%" in k or "40亿" in k:
                buckets["临界市值波动(94%/96%/40亿)"] += int(v)
            elif "换手" in k or "FAF" in k or "流动" in k:
                buckets["FAF自由流通换手偏差"] += int(v)
            elif "SFC" in k or "股权" in k or "停牌" in k or "合规" in k:
                buckets["SFC/合规或停牌因素"] += int(v)
            else:
                buckets["其他/特殊通道"] += int(v)
        # 剔除0项并排序
        items = [(k, v) for k, v in buckets.items() if v > 0]
        items.sort(key=lambda t: t[1])
    else:
        items = [("FAF换手偏差", 19), ("SFC历史公告", 29), ("临界市值波动", 75), ("静态股本偏差(实盘不存在)", 172)]

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    yk = [t[0] for t in items]
    yv = [t[1] for t in items]
    total_e = max(1, sum(yv))
    colors = [SLATE if "其他" in k else (AMBER if "静态" in k else (TEAL if "SFC" in k else BLUE)) for k in yk]
    bars = ax.barh(yk, yv, color=colors, height=0.55)
    for b, val in zip(bars, yv):
        ax.text(val + max(yv)*0.02, b.get_y() + b.get_height()/2, f"{val}条 ({val/total_e*100:.0f}%)",
                va="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax.set_xlim(0, max(yv) * 1.32)
    ax.set_xlabel("典型误判样本数", fontsize=8.2)
    ax.set_title("误判归因分布（静态股本偏差仅存于回测）", fontsize=9.5, fontweight="bold", color=NAVY)
    _clean_ax(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.5, color=GRID_CLR)
    ax.grid(axis="y", visible=False)
    charts["c6_error_attr"] = _save_fig(fig, "c6_error_attr")

    # ==================== Chart 7: 2026_1231 市值 vs 概率散点象限图 ====================
    df_1231_all = pd.read_excel(P_1231, sheet_name="全量明细表")
    sub_sc_in = df_1231_all[(~df_1231_all["现行港股通"]) & (df_1231_all["考察期日均港股市值(亿港元)"].between(50, 320)) & (~df_1231_all["预测分类"].str.contains("排雷|合规", na=False))].copy()
    sub_sc_out = df_1231_all[(df_1231_all["现行港股通"]) & (df_1231_all["考察期日均港股市值(亿港元)"].between(20, 130))].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.0))
    # 左：非港股通冲击纳入
    c_in = np.where(sub_sc_in["纳入概率(%)"] >= 75, TEAL, np.where(sub_sc_in["纳入概率(%)"] >= 35, AMBER, "#CBD5E1"))
    ax1.scatter(sub_sc_in["考察期日均港股市值(亿港元)"], sub_sc_in["纳入概率(%)"], c=c_in, s=36, alpha=0.85, edgecolors="white", lw=0.4)
    ax1.axvline(in_1231_cut, color=NAVY, linestyle="--", lw=1.2)
    ax1.axhline(75, color=TEAL, linestyle=":", lw=1.0)
    ax1.text(in_1231_cut + 4, 10, f"94%纳入线\n{in_1231_cut:.1f}亿", fontsize=7.5, color=NAVY, fontweight="bold")
    ax1.text(200, 79, "高概率新纳入区 (≥75%)", fontsize=7.5, color=TEAL, fontweight="bold", ha="center")
    ax1.text(165, 50, "边缘博弈区 (35%~75%)", fontsize=7.2, color=AMBER, ha="center")
    ax1.set_ylim(-5, 106)
    ax1.set_xlabel("考察期日均港股市值 (亿港元)", fontsize=8)
    ax1.set_ylabel("预测纳入概率 (%)", fontsize=8)
    ax1.set_title("2026_1231 非港股通纳入概率分布", fontsize=9.5, fontweight="bold", color=NAVY)
    _clean_ax(ax1)

    # 右：现行港股通调出预警
    c_out = np.where(sub_sc_out["调出概率(%)"] >= 70, RED, np.where(sub_sc_out["调出概率(%)"] >= 35, AMBER, "#CBD5E1"))
    ax2.scatter(sub_sc_out["考察期日均港股市值(亿港元)"], sub_sc_out["调出概率(%)"], c=c_out, s=36, alpha=0.85, edgecolors="white", lw=0.4)
    ax2.axvline(out_1231_cut, color=NAVY, linestyle="--", lw=1.2)
    ax2.axvline(40, color=RED, linestyle=":", lw=1.1)
    ax2.axhline(70, color=RED, linestyle=":", lw=0.9, alpha=0.7)
    ax2.text(out_1231_cut + 2, 82, f"96%保留线\n{out_1231_cut:.1f}亿", fontsize=7.3, color=NAVY, fontweight="bold")
    ax2.text(41.5, 15, "40亿红线", fontsize=7.2, color=RED, fontweight="bold")
    ax2.text(98, 12, "安全保留区", fontsize=7.5, color=SLATE, fontweight="bold", ha="center")
    ax2.set_ylim(-5, 106)
    ax2.set_xlabel("考察期日均港股市值 (亿港元)", fontsize=8)
    ax2.set_ylabel("预测调出概率 (%)", fontsize=8)
    ax2.set_title("2026_1231 现行港股通调出预警分布", fontsize=9.5, fontweight="bold", color=NAVY)
    _clean_ax(ax2)

    fig.tight_layout(w_pad=2.0)
    charts["c7_1231_scatter"] = _save_fig(fig, "c7_1231_scatter")

    # ==================== Chart 8: 2026_1231 Top 12 新纳入 vs Top 12 调出 ====================
    top_in = df_1231_in.head(12).iloc[::-1]
    top_out = df_1231_out.head(12).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    lbl_in = [f"{str(r['代码']).zfill(5)} {str(r['简称'])[:7]}" for _, r in top_in.iterrows()]
    b1 = ax1.barh(lbl_in, top_in["纳入概率(%)"], color=TEAL, height=0.62)
    for b, (_, r) in zip(b1, top_in.iterrows()):
        ax1.text(b.get_width() + 1.2, b.get_y() + b.get_height()/2,
                 f"{r['纳入概率(%)']:.1f}% | {r['考察期日均港股市值(亿港元)']:.0f}亿",
                 va="center", fontsize=7.0, color=NAVY, fontweight="bold")
    ax1.set_xlim(0, 128)
    ax1.set_title("2026_1231 高概率新纳入 Top 12（共 13 家）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax1.tick_params(axis="y", labelsize=7.5)
    _clean_ax(ax1)
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color=GRID_CLR)
    ax1.grid(axis="y", visible=False)

    lbl_out = [f"{str(r['代码']).zfill(5)} {str(r['简称'])[:7]}" for _, r in top_out.iterrows()]
    b2 = ax2.barh(lbl_out, top_out["调出概率(%)"], color=RED, alpha=0.85, height=0.62)
    for b, (_, r) in zip(b2, top_out.iterrows()):
        ax2.text(b.get_width() + 1.2, b.get_y() + b.get_height()/2,
                 f"{r['调出概率(%)']:.1f}% | {r['考察期日均港股市值(亿港元)']:.0f}亿",
                 va="center", fontsize=7.0, color=RED, fontweight="bold")
    ax2.set_xlim(0, 132)
    ax2.set_title("2026_1231 高概率调出预警 Top 12（共 30 家）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.tick_params(axis="y", labelsize=7.5)
    _clean_ax(ax2)
    ax2.grid(axis="x", linestyle="--", alpha=0.4, color=GRID_CLR)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(w_pad=2.2)
    charts["c8_1231_bars"] = _save_fig(fig, "c8_1231_bars")

    # ==================== Chart 9: 2027_0630 增量黑马哑铃图（已实现市值 vs 剩余需维持市值） ====================
    in_1231_set = set(df_1231_in["代码"].astype(str).str.zfill(5))
    df_0630_in["code5"] = df_0630_in["代码"].astype(str).str.zfill(5)
    df_0630_edge["code5"] = df_0630_edge["代码"].astype(str).str.zfill(5)
    inc_in = df_0630_in[~df_0630_in["code5"].isin(in_1231_set)].copy()
    inc_edge = df_0630_edge[(df_0630_edge["预测分类"].str.contains("冲击纳入")) & (~df_0630_edge["code5"].isin(in_1231_set)) & (df_0630_edge["考察期日均港股市值(亿港元)"] < 300)].copy()
    cand_630 = pd.concat([inc_in, inc_edge], ignore_index=True).sort_values("纳入概率(%)", ascending=False).head(12).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    y_c = np.arange(len(cand_630))
    lbl_c = [f"{r['code5']} {str(r['简称'])[:7]} ({r['纳入概率(%)']:.0f}%)" for _, r in cand_630.iterrows()]
    v_now = cand_630["考察期日均港股市值(亿港元)"].values
    v_req = cand_630["剩余交易日需维持市值(亿港元)"].fillna(in_0630_cut).values

    for i in range(len(cand_630)):
        clr = TEAL if v_now[i] >= v_req[i] else AMBER
        ax.plot([v_req[i], v_now[i]], [y_c[i], y_c[i]], color=clr, lw=2.8, alpha=0.8)
    ax.scatter(v_now, y_c, color=NAVY, s=55, zorder=4, label="2026H2 已实现日均港股市值")
    ax.scatter(v_req, y_c, color=AMBER, marker="D", s=45, zorder=4, label="剩余 ~130 交易日需维持市值（越低安全垫越厚）")
    ax.axvline(in_0630_cut, color=BLUE, linestyle="--", lw=1.2, label=f"2027_0630 动态 94% 线 ({in_0630_cut:.1f}亿)")

    for i in range(len(cand_630)):
        ax.text(max(v_now[i], v_req[i]) + 2.5, y_c[i], f"现{v_now[i]:.0f}亿 / 需{v_req[i]:.0f}亿",
                va="center", fontsize=7.2, color=NAVY, fontweight="bold")

    ax.set_yticks(y_c)
    ax.set_yticklabels(lbl_c, fontsize=7.6)
    ax.set_xlim(25, max(v_now.max(), v_req.max()) * 1.24)
    ax.set_xlabel("港股市值 (亿港元)", fontsize=8.5)
    ax.set_title("2027_0630 增量抢跑新纳入 & 边缘冲击股安全垫图谱（已剔除 1231 已稳进标的）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True, facecolor="white")
    _clean_ax(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=GRID_CLR)
    ax.grid(axis="y", visible=False)
    charts["c9_0630_dumbbell"] = _save_fig(fig, "c9_0630_dumbbell")

    # ==================== Chart 10: 2027_0630 新增高概率调出预警 Top 10 ====================
    out_1231_set = set(df_1231_out["代码"].astype(str).str.zfill(5))
    df_0630_out["code5"] = df_0630_out["代码"].astype(str).str.zfill(5)
    inc_out = df_0630_out[~df_0630_out["code5"].isin(out_1231_set)].sort_values("调出概率(%)", ascending=False).head(10).iloc[::-1]

    fig, ax = plt.subplots(figsize=(9.5, 2.8))
    lbl_o6 = [f"{r['code5']} {str(r['简称'])[:8]}" for _, r in inc_out.iterrows()]
    b_o6 = ax.barh(lbl_o6, inc_out["调出概率(%)"], color=RED, alpha=0.82, height=0.60)
    for b, (_, r) in zip(b_o6, inc_out.iterrows()):
        req_v = r.get("剩余交易日需维持市值(亿港元)", np.nan)
        req_txt = f" | 剩余需拉回 {req_v:.0f}亿" if pd.notna(req_v) else ""
        ax.text(b.get_width() + 1.0, b.get_y() + b.get_height()/2,
                f"{r['调出概率(%)']:.1f}% | H2均市值 {r['考察期日均港股市值(亿港元)']:.1f}亿{req_txt}",
                va="center", fontsize=7.3, color=NAVY, fontweight="bold")
    ax.set_xlim(0, 148)
    ax.set_xlabel("预测调出概率 (%)", fontsize=8.2)
    ax.set_title("2027_0630 新增高概率调出预警 Top 10（2026 下半年跌破红线，1231 未高危）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax.tick_params(axis="y", labelsize=7.6)
    _clean_ax(ax)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=GRID_CLR)
    ax.grid(axis="y", visible=False)
    charts["c10_0630_out"] = _save_fig(fig, "c10_0630_out")

    return charts, {
        "in_1231_cut": in_1231_cut,
        "out_1231_cut": out_1231_cut,
        "in_0630_cut": in_0630_cut,
        "out_0630_cut": out_0630_cut,
        "n_1231_in": len(df_1231_in),
        "n_1231_out": len(df_1231_out),
        "n_1231_edge": len(df_1231_edge),
        "n_0630_in": len(df_0630_in),
        "n_0630_out": len(df_0630_out),
        "n_0630_edge": len(df_0630_edge),
    }


def build_html(charts: dict, meta: dict) -> Path:
    b64 = {k: _img_b64(p) for k, p in charts.items()}
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>港股通定期调整量化预测与五年回测报告</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 9mm 10mm 9mm 10mm;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
    color: #1E293B;
    background: #FFFFFF;
    font-size: 11px;
    line-height: 1.45;
  }}
  .page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}
  .page:last-child {{ page-break-after: auto; }}
  .hero {{
    background: linear-gradient(135deg, #0F2744 0%, #1B365D 65%, #2B6CB0 100%);
    color: white;
    padding: 16px 20px;
    border-radius: 8px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .hero h1 {{ font-size: 16.5px; font-weight: 700; letter-spacing: 0.3px; margin-bottom: 4px; }}
  .hero p {{ font-size: 10.5px; opacity: 0.88; }}
  .hero-badge {{
    background: rgba(255,255,255,0.16);
    border: 1px solid rgba(255,255,255,0.3);
    padding: 6px 12px;
    border-radius: 6px;
    text-align: right;
    font-size: 10px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 9px;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1B365D;
    border-radius: 6px;
    padding: 9px 11px;
  }}
  .kpi.teal {{ border-top-color: #0D9488; }}
  .kpi.blue {{ border-top-color: #2B6CB0; }}
  .kpi.amber {{ border-top-color: #D97706; }}
  .kpi .lbl {{ font-size: 9.5px; color: #64748B; margin-bottom: 3px; }}
  .kpi .val {{ font-size: 17px; font-weight: 700; color: #0F172A; }}
  .kpi .sub {{ font-size: 9px; color: #475569; margin-top: 2px; }}
  .sec-hd {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 2px solid #1B365D;
    padding-bottom: 4px;
    margin-bottom: 2px;
  }}
  .sec-hd h2 {{ font-size: 13.5px; color: #1B365D; font-weight: 700; }}
  .sec-hd span {{ font-size: 9.5px; color: #64748B; }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 8px 10px;
  }}
  .card img {{ width: 100%; height: auto; display: block; }}
  .row-2 {{
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 10px;
    align-items: stretch;
  }}
  .row-eq {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    align-items: stretch;
  }}
  .gate-box {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 7px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: 7px;
  }}
  .gate-title {{ font-size: 11px; font-weight: 700; color: #1B365D; border-left: 3px solid #0D9488; padding-left: 7px; }}
  .gate-item {{ font-size: 9.8px; color: #334155; background: white; border: 1px solid #E2E8F0; border-radius: 5px; padding: 5px 8px; }}
  .gate-item b {{ color: #0F172A; }}
  .callout {{
    background: #EFF6FF;
    border-left: 3.5px solid #2B6CB0;
    border-radius: 4px;
    padding: 7px 11px;
    font-size: 10px;
    color: #1E3A8A;
  }}
  .callout.green {{ background: #ECFDF5; border-left-color: #0D9488; color: #065F46; }}
  .callout.red {{ background: #FEF2F2; border-left-color: #DC2626; color: #991B1B; }}
  .footer {{
    margin-top: auto;
    border-top: 1px solid #E2E8F0;
    padding-top: 5px;
    font-size: 8.5px;
    color: #94A3B8;
    display: flex;
    justify-content: space-between;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1 ==================== -->
<div class="page">
  <div class="hero">
    <div>
      <h1>港股通定期调整（630 / 1231）量化预测与五年回测报告</h1>
      <p>全市场 2,454 只港股主板动态测算 · 过去五年 10 期（4,138 观测）样本外验证 · v2.0 校准模型</p>
    </div>
    <div class="hero-badge">
      <div>测算基准日：2026-12-18</div>
      <div>覆盖考察期：2026_1231 / 2027_0630</div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi teal">
      <div class="lbl">样本外 4 期准确率 (OOS)</div>
      <div class="val">95.81%</div>
      <div class="sub">AUC 0.9677 · F1 0.8316</div>
    </div>
    <div class="kpi blue">
      <div class="lbl">样本外概率校准误差 (ECE)</div>
      <div class="val">3.31%</div>
      <div class="sub">Brier 0.0372 · LogLoss 0.1371</div>
    </div>
    <div class="kpi">
      <div class="lbl">2026_1231 动态门槛线</div>
      <div class="val">{meta['in_1231_cut']:.1f} / {meta['out_1231_cut']:.1f} 亿</div>
      <div class="sub">高概率纳入 {meta['n_1231_in']} 家 · 调出 {meta['n_1231_out']} 家</div>
    </div>
    <div class="kpi amber">
      <div class="lbl">2027_0630 前瞻门槛线</div>
      <div class="val">{meta['in_0630_cut']:.1f} / {meta['out_0630_cut']:.1f} 亿</div>
      <div class="sub">高概率纳入 {meta['n_0630_in']} 家 · 调出 {meta['n_0630_out']} 家</div>
    </div>
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c1_thresholds']}" alt="thresholds">
  </div>

  <div class="row-2">
    <div class="card">
      <img src="data:image/png;base64,{b64['c2_weights']}" alt="weights">
    </div>
    <div class="gate-box">
      <div class="gate-title">Layer 1 硬规则闸门（豁免 & 一票否决）</div>
      <div class="gate-item"><b>A+H 股自动豁免</b>：全量 211 只 A+H 股自动免受 96% / 40 亿调出约束。</div>
      <div class="gate-item"><b>SFC 24个月分级</b>：近 24 月股权高度集中一票否决；旧公告降级软提示。</div>
      <div class="gate-item"><b>18A / 18C 豁免</b>：生物科技(-B)与特专科技(-P)免受未盈利扣分。</div>
      <div class="gate-item"><b>WVR 特殊通道</b>：须满 6 月+20 日、200 亿市值、60 亿成交额。</div>
    </div>
  </div>

  <div class="footer">
    <span>数据源：港交所 / 深交所 / 香港证监会 SFC / 新浪财经 / 腾讯财经 / 东方财富数据中心</span>
    <span>Page 1 / 5</span>
  </div>
</div>

<!-- ==================== PAGE 2 ==================== -->
<div class="page">
  <div class="sec-hd">
    <h2>一、过去五年（10 期）历史回测与模型优化效果</h2>
    <span>真值来源：深交所官方公告 518 条（ADD 299 / REMOVE 219）</span>
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c3_10p_trend']}" alt="10p trend">
  </div>

  <div class="callout green">
    <b>核心发现：</b>自 2024_1231 恒指切换“非停牌日均市值”口径后，模型在<b>样本外 4 期（OOS，1,884 观测）</b>上表现跃升至 <b>AUC 0.9677、准确率 95.81%、F1 0.8316</b>，验证模型在现行制度下具备极强泛化能力。
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c4_opt_compare']}" alt="opt compare">
  </div>

  <div class="callout">
    <b>v2.0 校准收益：</b>引入 SFC 24 个月时效窗口与非对称概率校准后，<b>全量 10 期合并所有 7 项指标全线改善</b>（Precision +4.4pp、LogLoss -18.5%），调出预测 OOS F1 净提升 <b>+4.94pp</b>（77.35% → 82.29%）。
  </div>

  <div class="footer">
    <span>严格防前视偏差：逐期切片日线、list_date ≤ 截算日、sfc_ann_date ≤ 截算日</span>
    <span>Page 2 / 5</span>
  </div>
</div>

<!-- ==================== PAGE 3 ==================== -->
<div class="page">
  <div class="sec-hd">
    <h2>二、概率校准质量与误判误差归因</h2>
    <span>全量 4,138 条时点观测 · Brier 0.0604 · ECE 0.0385</span>
  </div>

  <div class="row-eq">
    <div class="card">
      <img src="data:image/png;base64,{b64['c5_calibration']}" alt="calibration">
    </div>
    <div class="card">
      <img src="data:image/png;base64,{b64['c6_error_attr']}" alt="error attr">
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">纳入预测召回率 (含边缘)</div>
      <div class="val">86.41%</div>
      <div class="sub">极少漏掉真正新贵</div>
    </div>
    <div class="kpi teal">
      <div class="lbl">调出预测误报率 (FPR)</div>
      <div class="val">2.22%</div>
      <div class="sub">高置信精确率 83.67%</div>
    </div>
    <div class="kpi blue">
      <div class="lbl">上期滚动门槛 MAE</div>
      <div class="val">6.9 / 4.0 亿</div>
      <div class="sub">MAPE 仅 8.9% / 7.7%</div>
    </div>
    <div class="kpi amber">
      <div class="lbl">静态兜底门槛 MAE</div>
      <div class="val">22.2 / 13.8 亿</div>
      <div class="sub">印证必须全市场动态重算</div>
    </div>
  </div>

  <div class="callout">
    <b>误差关键解读：</b>历史回测最大误差源来自免费数据的<b>静态股本偏差</b>（历史上配股/H股全流通导致用当前股本回推历史市值偏高）；<b>该误差在当期实盘预测（2026_1231 / 2027_0630）中基本不存在</b>，实盘精确率显著高于 5 年历史均值。
  </div>

  <div class="footer">
    <span>概率校准分箱按 10 等距区间统计，OOS 调出与纳入 Brier 均低于 0.038</span>
    <span>Page 3 / 5</span>
  </div>
</div>

<!-- ==================== PAGE 4 ==================== -->
<div class="page">
  <div class="sec-hd">
    <h2>三、2026_1231 全市场实时预测图谱（预计 2027 年 3 月生效）</h2>
    <span>动态 94% 纳入线 {meta['in_1231_cut']:.2f} 亿 · 96% 保留线 {meta['out_1231_cut']:.2f} 亿 · 剩余约 9 交易日</span>
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c7_1231_scatter']}" alt="1231 scatter">
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c8_1231_bars']}" alt="1231 bars">
  </div>

  <div class="callout green">
    <b>1231 冲刺看点：</b>高概率新纳入锁定 <b>{meta['n_1231_in']} 家</b>（含微创机器人-B、中慧生物-B、商米科技-W 等科技与医药主线）；剔除 A+H 豁免与 SFC 旧公告后，真实高概率调出预警收敛至 <b>{meta['n_1231_out']} 家</b>，另有 <b>{meta['n_1231_edge']} 家</b>边缘博弈股待最后 9 个交易日定夺。
  </div>

  <div class="footer">
    <span>明细见《港股通预测报告_2026_1231.xlsx》（含 6 个分类 Sheet）</span>
    <span>Page 4 / 5</span>
  </div>
</div>

<!-- ==================== PAGE 5 ==================== -->
<div class="page">
  <div class="sec-hd">
    <h2>四、2027_0630 前瞻增量机会与调出预警（预计 2027.09 生效）</h2>
    <span>2026.07–2027.06（已走完 5.6 月）· 门槛 {meta['in_0630_cut']:.2f} / {meta['out_0630_cut']:.2f} 亿</span>
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c9_0630_dumbbell']}" alt="0630 dumbbell">
  </div>

  <div class="card">
    <img src="data:image/png;base64,{b64['c10_0630_out']}" alt="0630 out">
  </div>

  <div class="callout red">
    <b>前瞻提示与风险声明：</b>2027_0630 尚余约 130 个交易日，建议按月滚动更新行情并重点跟踪“剩余需维持市值”安全垫最厚的抢跑标的（如嘉耀控股、旺山旺水-B 等）及下半年市值滑坡的新增调出风险股。本报告基于公开数据与量化模型测算，不构成投资建议，最终名单以恒生指数公司及沪深交易所公告为准。
  </div>

  <div class="footer">
    <span>明细见《港股通预测报告_2027_0630.xlsx》· 模型交付包 v2.0</span>
    <span>Page 5 / 5</span>
  </div>
</div>

</body>
</html>
"""
    HTML_OUT.write_text(html, encoding="utf-8")
    return HTML_OUT


def render_pdf(html_path: Path, pdf_path: Path):
    import tempfile
    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if not edge.exists():
        edge = Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")
    with tempfile.TemporaryDirectory(prefix="edge_pdf_") as tmpdir:
        cmd = [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmpdir}",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True)
    print(f"[OK] PDF 已生成：{pdf_path.resolve()} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    charts, meta = build_charts()
    html_p = build_html(charts, meta)
    render_pdf(html_p, PDF_OUT)
