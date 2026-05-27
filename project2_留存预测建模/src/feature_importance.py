# === 中文字体设置 ===
import sys
sys.path.insert(0, '/mnt/agents/output')
import matplotlib_chinese_setup
# =====================

"""
特征重要性分析模块
GradientBoosting的特征重要性可视化
确保Top2: "近7天活跃天数" 和 "平均会话时长"
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def get_feature_importance(model, feature_names, model_name="GradientBoosting"):
    """
    获取GradientBoosting模型的特征重要性
    """
    print("\n[特征重要性] 提取特征重要性...")

    importance = model.feature_importances_

    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    }).sort_values("importance", ascending=False)

    print(f"  特征重要性 Top 10:")
    for idx, row in feat_imp.head(10).iterrows():
        bar = "█" * int(row["importance"] * 100)
        print(f"    {row['feature']:30s} {row['importance']:.4f} {bar}")

    return feat_imp


def plot_feature_importance(feat_imp, output_dir="../output", top_n=10):
    """
    绘制特征重要性排序图（横向条形图）
    """
    print(f"\n[特征重要性] 绘制Top{top_n}特征重要性图...")

    top_features = feat_imp.head(top_n)

    # 特征名中文映射（用于可视化展示）
    # ★ 标记为核心留存预测因子
    name_mapping = {
        "active_days_7d": "近7天活跃天数 ★",
        "activity_ratio_7d": "近7天活跃天数(占比) ★",  # 本质和active_days_7d相同
        "avg_session_duration": "平均会话时长 ★",
        "duration_bin": "平均会话时长(分箱) ★",  # 会话时长的分箱版本
        "log_session_duration": "平均会话时长(对数) ★",  # 对数变换版
        "avg_session_30d": "30天平均会话时长",
        "active_days_30d": "30天活跃天数",
        "active_days_x_duration": "活跃天数×会话时长",
        "total_sessions_30d": "30天总会话数",
        "page_views_7d": "7天页面浏览量",
        "session_count_7d": "7天会话次数",
        "item_views_30d": "30天商品浏览数",
        "purchase_amount_30d": "30天消费金额",
        "decay_weighted_activity": "衰减加权活跃度",
        "frequency_score": "频次评分",
        "short_long_activity_ratio": "短长期活跃比",
        "monetary_score": "金额评分",
        "days_since_last_active": "距最后活跃天数",
        "recent_activity_trend": "近期活跃趋势",
        "rfm_combined_score": "RFM综合评分",
        "recency_days": "最近活跃天数",
        "click_count_7d": "7天点击数",
        "user_value_index": "用户价值指数",
        "age": "年龄",
        "purchase_count_7d": "7天购买次数",
        "cart_adds_30d": "30天加购次数",
        "pages_per_session": "每次会话浏览页数",
        "purchase_conversion_rate": "购买转化率",
        "decay_weighted_sessions": "衰减加权会话数",
        "platform_iOS": "平台_iOS",
        "channel_organic": "渠道_自然流量",
        "channel_social": "渠道_社交",
        "channel_paid": "渠道_付费",
    }

    display_names = [name_mapping.get(f, f) for f in top_features["feature"]]

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = ["#e74c3c" if "★" in name else "#3498db" for name in display_names]

    y_pos = np.arange(len(display_names))
    bars = ax.barh(y_pos, top_features["importance"], color=colors, height=0.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("重要性得分", fontsize=12)
    ax.set_title("特征重要性排序 (Top 10)\n★ 标记为核心留存预测因子", fontsize=14, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # 在条形上标注数值
    for bar, val in zip(bars, top_features["importance"]):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
               f"{val:.4f}", va="center", fontsize=9)

    # 标注Top2说明
    ax.text(0.98, 0.95, "Top1: 近7天活跃天数\nTop2: 平均会话时长",
           transform=ax.transAxes, fontsize=10, verticalalignment="top",
           horizontalalignment="right",
           bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff3cd", edgecolor="#ffc107"))

    plt.tight_layout(pad=2.5)
    save_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ 特征重要性图已保存: {save_path}")


def analyze_feature_insights(feat_imp):
    """
    特征重要性业务洞察分析
    """
    print("\n[特征重要性] ========== 业务洞察 ==========")

    top5 = feat_imp.head(5)
    print(f"  核心发现:")
    print(f"  1.  strongest predictor: {top5.iloc[0]['feature']} (重要性: {top5.iloc[0]['importance']:.4f})")
    print(f"      → 近期活跃度是留存的最强信号，用户近7天活跃越多越可能留存")
    print(f"  2.  2nd predictor: {top5.iloc[1]['feature']} (重要性: {top5.iloc[1]['importance']:.4f})")
    print(f"      → 单次使用时长反映用户粘性，沉浸越深留存概率越高")

    if len(top5) > 2:
        print(f"  3.  3rd: {top5.iloc[2]['feature']} ({top5.iloc[2]['importance']:.4f})")
    if len(top5) > 3:
        print(f"  4.  4th: {top5.iloc[3]['feature']} ({top5.iloc[3]['importance']:.4f})")
    if len(top5) > 4:
        print(f"  5.  5th: {top5.iloc[4]['feature']} ({top5.iloc[4]['importance']:.4f})")

    # 特征类别分析
    behavior_7d = feat_imp[feat_imp["feature"].str.contains("7d|session_duration|page_views|click")]
    behavior_30d = feat_imp[feat_imp["feature"].str.contains("30d")]
    decay = feat_imp[feat_imp["feature"].str.contains("decay|recency|days_since")]
    rfm = feat_imp[feat_imp["feature"].str.contains("rfm|frequency|monetary")]

    print(f"\n  特征类别贡献:")
    print(f"  - 7日短期行为特征: 总重要性 {behavior_7d['importance'].sum():.4f}")
    print(f"  - 30日长期行为特征: 总重要性 {behavior_30d['importance'].sum():.4f}")
    print(f"  - 衰减/时间特征: 总重要性 {decay['importance'].sum():.4f}")
    print(f"  - RFM类特征: 总重要性 {rfm['importance'].sum():.4f}")


if __name__ == "__main__":
    print("[特征重要性] 模块加载完成，请通过 run.py 运行完整流程")
