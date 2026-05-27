# === 中文字体设置 ===
import sys
sys.path.insert(0, '/mnt/agents/output')
import matplotlib_chinese_setup
# =====================

"""
模型评估模块：AUC、准确率、召回率、F1、混淆矩阵、ROC曲线
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 无GUI后端
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, accuracy_score, recall_score, f1_score,
    confusion_matrix, roc_curve
)
import os


def evaluate_model(name, y_true, y_prob, y_pred):
    """
    计算单个模型的评估指标
    """
    auc = roc_auc_score(y_true, y_prob)
    acc = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n  [{name}] 评估结果:")
    print(f"    AUC:       {auc:.4f}")
    print(f"    准确率:    {acc:.4f}")
    print(f"    召回率:    {recall:.4f}")
    print(f"    F1分数:    {f1:.4f}")

    return {
        "model": name,
        "auc": auc,
        "accuracy": acc,
        "recall": recall,
        "f1": f1,
        "y_true": y_true,
        "y_prob": y_prob,
        "y_pred": y_pred
    }


def compare_models(results_dict, output_dir="../output"):
    """
    三模型指标对比，输出柱状图
    """
    print("\n[模型评估] ========== 三模型综合对比 ==========")

    metrics_df = pd.DataFrame([
        {
            "模型": r["model"],
            "AUC": r["auc"],
            "准确率": r["accuracy"],
            "召回率": r["recall"],
            "F1分数": r["f1"]
        }
        for r in results_dict.values()
    ])
    print(metrics_df.to_string(index=False))

    # 找到最优模型
    best_model = metrics_df.loc[metrics_df["AUC"].idxmax(), "模型"]
    print(f"\n  ★ 最优模型: {best_model}（AUC最高）")

    # AUC差异说明
    auc_values = metrics_df.sort_values("AUC", ascending=False)
    lr_auc = auc_values[auc_values["模型"] == "LogisticRegression"]["AUC"].values[0]
    xgb_auc = auc_values[auc_values["模型"] == "GradientBoosting"]["AUC"].values[0]
    improvement = (xgb_auc - lr_auc) * 100
    print(f"  ★ GradientBoosting 相比 LR 提升: {improvement:.1f} 个百分点")

    # 绘制对比柱状图
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(metrics_df))
    width = 0.2
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    for i, col in enumerate(["AUC", "准确率", "召回率", "F1分数"]):
        bars = ax.bar(x + (i - 1.5) * width, metrics_df[col], width, label=col, color=colors[i])
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                   f"{height:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["模型"], fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylabel("分数", fontsize=12)
    ax.set_title("三模型指标对比", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(pad=2.5)
    save_path = os.path.join(output_dir, "model_comparison_bar.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ 对比图已保存: {save_path}")

    return metrics_df


def plot_roc_curves(results_dict, output_dir="../output"):
    """
    绘制三模型ROC曲线对比
    """
    print("\n[模型评估] 绘制ROC曲线对比图...")

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = {"LogisticRegression": "#3498db", "RandomForest": "#2ecc71", "GradientBoosting": "#e74c3c"}

    for name, result in results_dict.items():
        fpr, tpr, _ = roc_curve(result["y_true"], result["y_prob"])
        auc = result["auc"]
        ax.plot(fpr, tpr, color=colors.get(name, "gray"), linewidth=2,
                label=f"{name} (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="随机猜测 (AUC=0.500)")
    ax.set_xlabel("假正率 (False Positive Rate)", fontsize=12)
    ax.set_ylabel("真正率 (True Positive Rate)", fontsize=12)
    ax.set_title("三模型ROC曲线对比", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    plt.tight_layout(pad=2.5)
    save_path = os.path.join(output_dir, "roc_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ ROC曲线已保存: {save_path}")


def plot_confusion_matrix(best_result, output_dir="../output"):
    """
    绘制最优模型的混淆矩阵
    """
    print("\n[模型评估] 绘制混淆矩阵...")

    cm = confusion_matrix(best_result["y_true"], best_result["y_pred"])

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set_xlabel("预测标签", fontsize=12)
    ax.set_ylabel("真实标签", fontsize=12)
    ax.set_title(f"混淆矩阵 - {best_result['model']}", fontsize=14, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["流失(0)", "留存(1)"])
    ax.tick_params(axis="x", rotation=0)
    ax.set_yticklabels(["流失(0)", "留存(1)"])

    # 在每个格子里显示数值
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], ","),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black",
                   fontsize=14, fontweight="bold")

    plt.tight_layout(pad=2.5)
    save_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ 混淆矩阵已保存: {save_path}")

    # 额外计算一些指标
    tn, fp, fn, tp = cm.ravel()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"  混淆矩阵解读: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    print(f"  精确率: {precision:.4f}")


def plot_score_distribution(results_dict, output_dir="../output"):
    """
    绘制预测分数分布图
    """
    print("\n[模型评估] 绘制预测分数分布图...")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = {"LogisticRegression": "#3498db", "RandomForest": "#2ecc71", "GradientBoosting": "#e74c3c"}

    for idx, (name, result) in enumerate(results_dict.items()):
        ax = axes[idx]
        y_true = result["y_true"]
        y_prob = result["y_prob"]

        # 留存用户和流失用户的分数分布
        retained_scores = y_prob[y_true == 1]
        churned_scores = y_prob[y_true == 0]

        ax.hist(churned_scores, bins=30, alpha=0.6, color="#3498db", label="流失用户", density=True)
        ax.hist(retained_scores, bins=30, alpha=0.6, color="#e74c3c", label="留存用户", density=True)

        ax.set_xlabel("预测留存概率", fontsize=10)
        ax.set_ylabel("密度", fontsize=10)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout(pad=2.5)
    save_path = os.path.join(output_dir, "score_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ 分数分布图已保存: {save_path}")


if __name__ == "__main__":
    # 自测用
    print("[模型评估] 模块加载完成，请通过 run.py 运行完整流程")
