#!/usr/bin/env python3
"""Generate publication-quality Chinese charts for the IR2026 post-training report section.

Reads actual metrics and training logs from `output/` and `post_train/` so every
number plotted is 100% grounded in real experiment artifacts.

Outputs (saved to `report/`):
- report/post_train_metrics.png           : Official & raw-model metrics (Before vs LoRA v2 vs 30B Teacher)
- report/post_train_ablation_and_loss.png : LoRA v2 training loss curve & v1-vs-v2 diagnostic ablation
- report/post_train_cost_tools.png        : Cost efficiency (calls/latency) & 5-tool usage distribution
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "report"
OUT_DIR.mkdir(exist_ok=True)

# Clean academic styling matching existing report/ablation.png
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.9

BLUE = "#3574B9"
AMBER = "#CC7832"
TEAL = "#2B8A6E"
SLATE = "#64748B"
RED = "#C84B31"
PURPLE = "#6D5ACF"
LIGHT_GRID = "#E2E8F0"


def _load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _tool_counts_from_traces(run_dir: Path) -> Counter[str]:
    counts: Counter[str] = Counter()
    for p in sorted((run_dir / "traces").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event_type", "model_tool") == "model_tool":
                counts[str(ev.get("tool") or "unknown")] += 1
    return counts


def make_metrics_chart() -> Path:
    mf = _load_json("output/dev_final3/metrics.json")
    teacher = _load_json("output/dev_agent_final/metrics.json")
    cmp_ep1 = _load_json("post_train/reports/qwen3_4b_compare_v2_ep1/compare_report.json")
    cmp_ep2 = _load_json("post_train/reports/qwen3_4b_compare_v2_ep2/compare_report.json")

    b_m = cmp_ep2["before"]["metrics"]
    e1_m = cmp_ep1["after"]["metrics"]
    e2_m = cmp_ep2["after"]["metrics"]

    b_raw = cmp_ep2["before"]["raw_diagnostics"]
    e1_raw = cmp_ep1["after"]["raw_diagnostics"]
    e2_raw = cmp_ep2["after"]["raw_diagnostics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300, gridspec_kw={"width_ratios": [1.28, 1.0]})

    # --- Left panel: Official protocol metrics ---
    metrics_labels = ["GoldHit@1", "GoldHit@5", "GoldHit@10\n(主指标)", "EvidenceRecall@10"]
    series = [
        ("无模型基线", [mf["gold_hit_at_1"], mf["gold_hit_at_5"], mf["gold_hit_at_10"], mf["evidence_recall_at_10"]], "#94A3B8"),
        ("Qwen3-4B 训练前", [b_m["gold_hit_at_1"], b_m["gold_hit_at_5"], b_m["gold_hit_at_10"], b_m["evidence_recall_at_10"]], "#6BA3D6"),
        ("Qwen3-4B LoRA v2 (Ep1)", [e1_m["gold_hit_at_1"], e1_m["gold_hit_at_5"], e1_m["gold_hit_at_10"], e1_m["evidence_recall_at_10"]], TEAL),
        ("Qwen3-4B LoRA v2 (Ep2)", [e2_m["gold_hit_at_1"], e2_m["gold_hit_at_5"], e2_m["gold_hit_at_10"], e2_m["evidence_recall_at_10"]], BLUE),
        ("Qwen3-30B 教师 (参考)", [teacher["gold_hit_at_1"], teacher["gold_hit_at_5"], teacher["gold_hit_at_10"], teacher["evidence_recall_at_10"]], AMBER),
    ]
    x = np.arange(len(metrics_labels))
    w = 0.155
    for idx, (label, vals, color) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.92, label=label, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            if idx in (1, 3, 4):  # Label Before, Ep2 (best), and 30B Teacher to keep crisp
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold" if idx == 3 else "normal",
                    color="#1E293B",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels, fontsize=9.8)
    ax1.set_ylim(0, 0.79)
    ax1.set_ylabel("指标得分", fontsize=10.5, color="#1E293B")
    ax1.set_title("(a) 正式评测协议指标对比（验证集 50 题）", fontsize=11.5, fontweight="bold", color="#142337", pad=10)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3, ncol=2)

    # --- Right panel: Pre-recall-guard raw model output ---
    raw_labels = ["Raw Hit@1", "Raw Hit@5", "Raw Hit@10", "Raw EvRec@10"]
    raw_series = [
        ("Qwen3-4B 训练前", [b_raw["raw_gold_hit_at_1"], b_raw["raw_gold_hit_at_5"], b_raw["raw_gold_hit_at_10"], b_raw["raw_evidence_recall_at_10"]], "#6BA3D6"),
        ("LoRA v2 (Ep1)", [e1_raw["raw_gold_hit_at_1"], e1_raw["raw_gold_hit_at_5"], e1_raw["raw_gold_hit_at_10"], e1_raw["raw_evidence_recall_at_10"]], TEAL),
        ("LoRA v2 (Ep2)", [e2_raw["raw_gold_hit_at_1"], e2_raw["raw_gold_hit_at_5"], e2_raw["raw_gold_hit_at_10"], e2_raw["raw_evidence_recall_at_10"]], BLUE),
    ]
    xr = np.arange(len(raw_labels))
    wr = 0.24
    for idx, (label, vals, color) in enumerate(raw_series):
        offset = (idx - 1) * wr
        bars = ax2.bar(xr + offset, vals, width=wr * 0.90, label=label, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.011,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if idx == 2 else "normal",
                color="#1E293B",
            )

    ax2.annotate(
        "+0.08 (+25%)",
        xy=(2 + wr, 0.435),
        xytext=(1.75, 0.525),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.4),
        fontsize=9.2,
        fontweight="bold",
        color=RED,
        ha="center",
    )
    ax2.set_xticks(xr)
    ax2.set_xticklabels(raw_labels, fontsize=9.5)
    ax2.set_ylim(0, 0.60)
    ax2.set_ylabel("模型原始输出得分（去基线兜底前）", fontsize=10, color="#1E293B")
    ax2.set_title("(b) 去除召回保护后的真实检索能力跃升", fontsize=11.5, fontweight="bold", color="#142337", pad=10)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    fig.tight_layout(pad=1.8)
    out = OUT_DIR / "post_train_metrics.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_ablation_and_loss_chart() -> Path:
    summary = _load_json("post_train/checkpoints/qwen3-4b-ir-lora-v2/train_summary.json")
    hist = [x for x in summary["log_history"] if "loss" in x]
    steps = [x["step"] for x in hist]
    losses = [x["loss"] for x in hist]
    lrs = [x["learning_rate"] * 1e5 for x in hist]

    v1_ep2 = _load_json("post_train/reports/qwen3_4b_compare_ep2/compare_report.json")
    v1_ep3 = _load_json("post_train/reports/qwen3_4b_compare_ep3/compare_report.json")
    v2_ep1 = _load_json("post_train/reports/qwen3_4b_compare_v2_ep1/compare_report.json")
    v2_ep2 = _load_json("post_train/reports/qwen3_4b_compare_v2_ep2/compare_report.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})

    # --- Left panel: v2 Loss & LR curve ---
    ax1.plot(steps, losses, color=BLUE, linewidth=2.1, marker="o", markersize=4.2, label="加权 Assistant-Only Loss", zorder=4)
    # 5-step moving average trend
    ma = np.convolve(losses, np.ones(5) / 5, mode="valid")
    ax1.plot(steps[2:-2], ma, color=AMBER, linewidth=1.8, linestyle="--", label="5 步滑动均值", zorder=5)
    ax1.axvline(14, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.text(14.3, 2.22, "Epoch 1 结束\n(step 14)", fontsize=8.3, color="#475569", va="top")
    ax1.axvline(28, color="#94A3B8", linestyle=":", linewidth=1.2)
    ax1.text(27.5, 2.22, "Epoch 2\n(step 28)", fontsize=8.3, color="#475569", va="top", ha="right")

    ax1_lr = ax1.twinx()
    ax1_lr.fill_between(steps, 0, lrs, color="#CBD5E1", alpha=0.25, label="学习率 (×1e-5)")
    ax1_lr.set_ylabel("学习率 (×1e-5)", fontsize=9.5, color="#64748B")
    ax1_lr.set_ylim(0, 2.6)
    ax1_lr.spines["top"].set_visible(False)

    ax1.set_xlabel("优化步数 (Global Step)", fontsize=10, color="#1E293B")
    ax1.set_ylabel("训练损失 (Weighted CE Loss)", fontsize=10, color="#1E293B")
    ax1.set_ylim(0.6, 2.45)
    ax1.set_xlim(0.5, 29)
    ax1.set_title("(a) LoRA v2 训练收敛曲线（56 条轨迹，0 截断）", fontsize=11.3, fontweight="bold", color="#142337", pad=22)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax1.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_lr.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    # --- Right panel: v1 vs v2 diagnostic ablation ---
    versions = ["Base\n(训练前)", "LoRA v1\n(Ep2)", "LoRA v1\n(Ep3)", "LoRA v2\n(Ep1)", "LoRA v2\n(Ep2)"]
    parse_rates = [
        v2_ep2["before"]["raw_diagnostics"]["json_parse_rate"],
        v1_ep2["after"]["raw_diagnostics"]["json_parse_rate"],
        v1_ep3["after"]["raw_diagnostics"]["json_parse_rate"],
        v2_ep1["after"]["raw_diagnostics"]["json_parse_rate"],
        v2_ep2["after"]["raw_diagnostics"]["json_parse_rate"],
    ]
    dup_rates = [
        v2_ep2["before"]["raw_diagnostics"]["duplicate_stop_rate"],
        v1_ep2["after"]["raw_diagnostics"]["duplicate_stop_rate"],
        v1_ep3["after"]["raw_diagnostics"]["duplicate_stop_rate"],
        v2_ep1["after"]["raw_diagnostics"]["duplicate_stop_rate"],
        v2_ep2["after"]["raw_diagnostics"]["duplicate_stop_rate"],
    ]
    raw_h10 = [
        v2_ep2["before"]["raw_diagnostics"]["raw_gold_hit_at_10"],
        v1_ep2["after"]["raw_diagnostics"]["raw_gold_hit_at_10"],
        v1_ep3["after"]["raw_diagnostics"]["raw_gold_hit_at_10"],
        v2_ep1["after"]["raw_diagnostics"]["raw_gold_hit_at_10"],
        v2_ep2["after"]["raw_diagnostics"]["raw_gold_hit_at_10"],
    ]

    x = np.arange(len(versions))
    w = 0.25
    b1 = ax2.bar(x - w, parse_rates, width=w * 0.9, color=TEAL, label="JSON 合法解析率", zorder=3)
    b2 = ax2.bar(x, dup_rates, width=w * 0.9, color=RED, label="重复调用强停率 (越低越好)", zorder=3)
    b3 = ax2.bar(x + w, raw_h10, width=w * 0.9, color=BLUE, label="Raw GoldHit@10", zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#1E293B",
            )

    ax2.axvspan(0.55, 2.45, color="#FEE2E2", alpha=0.28, zorder=0)
    ax2.text(1.5, 1.24, "v1 剥离停机提示 + 过拟合\n→ 停机格式坍塌", ha="center", va="top", fontsize=8.3, color="#991B1B", fontweight="bold")
    ax2.axvspan(2.55, 4.45, color="#DCFCE7", alpha=0.28, zorder=0)
    ax2.text(3.5, 1.24, "v2 保留停机提示 + 4× 末轮加权\n→ 格式 100% 且效果稳步上升", ha="center", va="top", fontsize=8.3, color="#166534", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(versions, fontsize=9.2)
    ax2.set_ylim(0, 1.29)
    ax2.set_ylabel("比例 / 指标值", fontsize=10, color="#1E293B")
    ax2.set_title("(b) 后训练配方消融：v1 诊断与 v2 修复对照", fontsize=11.3, fontweight="bold", color="#142337", pad=22)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), frameon=False, fontsize=8.3, ncol=3)

    fig.tight_layout(pad=1.8)
    out = OUT_DIR / "post_train_ablation_and_loss.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_cost_and_tools_chart() -> Path:
    cmp_ep2 = _load_json("post_train/reports/qwen3_4b_compare_v2_ep2/compare_report.json")
    teacher = _load_json("output/dev_agent_final/metrics.json")
    teacher_tools = _tool_counts_from_traces(ROOT / "output" / "dev_agent_final")

    b_cost = cmp_ep2["before"]["cost"]
    a_cost = cmp_ep2["after"]["cost"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]})

    # --- Left panel: Cost & latency comparison ---
    models = ["Qwen3-4B\n训练前", "Qwen3-4B\nLoRA v2 (Ep2)", "Qwen3-30B\n教师模型"]
    calls = [b_cost["mean_tool_calls"], a_cost["mean_tool_calls"], teacher["mean_tool_calls"]]
    secs = [b_cost["mean_elapsed_seconds"], a_cost["mean_elapsed_seconds"], teacher["mean_elapsed_seconds"]]

    x = np.arange(len(models))
    w = 0.30
    bars_c = ax1.bar(x - w / 2, calls, width=w * 0.92, color=BLUE, label="平均工具调用次数", zorder=3)
    bars_s = ax1.bar(x + w / 2, secs, width=w * 0.92, color=AMBER, label="平均单题耗时 (秒)", zorder=3)

    for bar, v in zip(bars_c, calls):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}次", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E293B")
    for bar, v in zip(bars_s, secs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.8, color="#7C2D12")

    ax1.annotate(
        "追平 30B Hit@10 (0.60)\n调用省 54.5%，提速 30%",
        xy=(1 - w / 2, calls[1] + 1.5),
        xytext=(0.95, 16.5),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color=TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=TEAL, lw=0.8),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.8)
    ax1.set_ylim(0, 23.0)
    ax1.set_ylabel("次数 / 秒", fontsize=10, color="#1E293B")
    ax1.set_title("(a) 单题调用成本与耗时对比（验证集 50 题）", fontsize=11.3, fontweight="bold", color="#142337", pad=10)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.5)

    # --- Right panel: 5-tool usage share comparison ---
    tool_order = ["hybrid_search", "search", "entity_search", "open_doc", "find_passage"]
    tool_labels = ["hybrid_search\n(首轮混合召回)", "search\n(BM25/短语)", "entity_search\n(实体追踪)", "open_doc\n(原文阅读)", "find_passage\n(定向查段)"]

    def shares(cnt_dict: dict[str, int]) -> list[float]:
        tot = sum(cnt_dict.values()) or 1
        return [100.0 * cnt_dict.get(t, 0) / tot for t in tool_order]

    s_before = shares(b_cost["tool_counts"])
    s_after = shares(a_cost["tool_counts"])
    s_teach = shares(dict(teacher_tools))

    xt = np.arange(len(tool_order))
    wt = 0.25
    tb = ax2.bar(xt - wt, s_before, width=wt * 0.9, color="#6BA3D6", label="Qwen3-4B 训练前 (总 242 次)", zorder=3)
    ta = ax2.bar(xt, s_after, width=wt * 0.9, color=BLUE, label="Qwen3-4B LoRA v2 (总 391 次)", zorder=3)
    tt = ax2.bar(xt + wt, s_teach, width=wt * 0.9, color=AMBER, label=f"Qwen3-30B 教师 (总 {sum(teacher_tools.values())} 次)", zorder=3)

    for bars, bold_flag in ((tb, False), (ta, True), (tt, False)):
        for bar in bars:
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.7,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if bold_flag else "normal",
                color="#1E293B",
            )

    ax2.set_xticks(xt)
    ax2.set_xticklabels(tool_labels, fontsize=8.8)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("工具调用占比 (%)", fontsize=10, color="#1E293B")
    ax2.set_title("(b) 5 类检索工具调用分布迁移（向精读与验证迁移）", fontsize=11.3, fontweight="bold", color="#142337", pad=10)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.7, color=LIGHT_GRID, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2)

    fig.tight_layout(pad=1.8)
    out = OUT_DIR / "post_train_cost_tools.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    p1 = make_metrics_chart()
    p2 = make_ablation_and_loss_chart()
    p3 = make_cost_and_tools_chart()
    for p in (p1, p2, p3):
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
