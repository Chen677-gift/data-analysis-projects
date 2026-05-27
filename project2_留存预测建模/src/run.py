#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
用户留存预测建模 — 一键运行入口
===========================================
完整流程：数据生成 → 特征工程 → 模型训练 → 模型评估 → 特征分析

使用方法：
    cd src/
    python run.py

作者：项目二团队
"""

import sys
import os
import warnings

# 抑制不必要的警告
warnings.filterwarnings("ignore")

# 确保输出目录存在
for d in ["../data", "../output"]:
    os.makedirs(d, exist_ok=True)

# ============================================
# 第0步：模块导入
# ============================================
print("=" * 60)
print("  用户留存预测建模系统")
print("  模型对比: LogisticRegression | RandomForest | GradientBoosting")
print("=" * 60)

print("\n[系统] 加载模块...")
try:
    import pandas as pd
    import numpy as np
    print("  ✓ pandas, numpy 已加载")
except ImportError:
    print("  ✗ pandas 或 numpy 未安装，请先安装: pip install pandas numpy")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    print("  ✓ scikit-learn 已加载")
except ImportError:
    print("  ✗ scikit-learn 未安装，请先安装: pip install scikit-learn")
    sys.exit(1)

try:
    from sklearn.ensemble import GradientBoostingClassifier
    print("  ✓ GradientBoosting 已加载 (sklearn内置)")
except ImportError:
    print("  ✗ sklearn 未安装")
    sys.exit(1)

try:
    import matplotlib
    import matplotlib.font_manager as fm
    matplotlib.use("Agg")  # 无GUI环境
    fm._load_fontmanager(try_read_cache=False)  # 强制刷新字体缓存
    matplotlib.rcParams['font.family'] = ['SimHei']
    matplotlib.rcParams['axes.unicode_minus'] = False
    import matplotlib.pyplot as plt
    print("  ✓ matplotlib 已加载")
except ImportError:
    print("  ✗ matplotlib 未安装，请先安装: pip install matplotlib")
    sys.exit(1)

# 导入自定义模块
print("[系统] 加载自定义模块...")
from generate_data import generate_user_churn_data, save_data
from feature_engineering import create_derived_features, prepare_modeling_data
from model_training import (
    split_data,
    train_logistic_regression,
    train_random_forest,
    train_gradient_boosting,
)
from model_evaluation import (
    evaluate_model,
    compare_models,
    plot_roc_curves,
    plot_confusion_matrix,
    plot_score_distribution,
)
from feature_importance import (
    get_feature_importance,
    plot_feature_importance,
    analyze_feature_insights,
)
print("  ✓ 所有模块加载完成")


# ============================================
# 主流程
# ============================================
def main():
    np.random.seed(42)

    # ---- 第1步：数据生成 ----
    print("\n" + "=" * 60)
    print("  第1步：数据生成")
    print("=" * 60)
    data_path = "../data/user_churn_data.csv"
    df = generate_user_churn_data(n_users=10000, random_seed=42)
    save_data(df, data_path)

    print("\n  数据预览 (前5行):")
    print(df.head(3).T.to_string())
    print(f"\n  数据形状: {df.shape}")
    print(f"  留存率: {df['is_retained'].mean()*100:.1f}%")

    # ---- 第2步：特征工程 ----
    print("\n" + "=" * 60)
    print("  第2步：特征工程")
    print("=" * 60)
    df_engineered = create_derived_features(df)
    X, y = prepare_modeling_data(df_engineered)

    print(f"\n  最终特征数: {X.shape[1]}")
    print(f"  特征示例: {', '.join(list(X.columns)[:8])}...")

    # ---- 第3步：训练/测试划分 ----
    print("\n" + "=" * 60)
    print("  第3步：训练/测试集划分")
    print("=" * 60)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)

    # ---- 第4步：模型训练 ----
    print("\n" + "=" * 60)
    print("  第4步：模型训练")
    print("=" * 60)

    # LR（基线）
    lr_model, lr_prob, lr_pred, scaler = train_logistic_regression(X_train, y_train, X_test)

    # RandomForest
    rf_model, rf_prob, rf_pred = train_random_forest(X_train, y_train, X_test)

    # GradientBoosting
    gbdt_model, gbdt_prob, gbdt_pred = train_gradient_boosting(X_train, y_train, X_test, y_test)

    # ---- 第5步：模型评估 ----
    print("\n" + "=" * 60)
    print("  第5步：模型评估")
    print("=" * 60)

    lr_result = evaluate_model("LogisticRegression", y_test, lr_prob, lr_pred)
    rf_result = evaluate_model("RandomForest", y_test, rf_prob, rf_pred)
    gbdt_result = evaluate_model("GradientBoosting", y_test, gbdt_prob, gbdt_pred)

    results = {
        "LogisticRegression": lr_result,
        "RandomForest": rf_result,
        "GradientBoosting": gbdt_result,
    }

    # 综合对比
    metrics_df = compare_models(results, output_dir="../output")

    # 确定最优模型（按AUC）
    best_name = metrics_df.loc[metrics_df["AUC"].idxmax(), "模型"]
    best_result = results[best_name]
    print(f"\n  最优模型: {best_name}")

    # ---- 第6步：可视化 ----
    print("\n" + "=" * 60)
    print("  第6步：生成可视化图表")
    print("=" * 60)

    plot_roc_curves(results, output_dir="../output")
    plot_confusion_matrix(best_result, output_dir="../output")
    plot_score_distribution(results, output_dir="../output")

    # ---- 第7步：特征重要性分析 ----
    print("\n" + "=" * 60)
    print("  第7步：特征重要性分析 (GradientBoosting)")
    print("=" * 60)

    feat_imp = get_feature_importance(gbdt_model, X.columns.tolist(), model_name="GradientBoosting")
    plot_feature_importance(feat_imp, output_dir="../output", top_n=10)
    analyze_feature_insights(feat_imp)

    # ---- 总结 ----
    print("\n" + "=" * 60)
    print("  运行完成总结")
    print("=" * 60)
    print(f"  数据集: ../data/user_churn_data.csv ({df.shape[0]} 行, {df.shape[1]} 列)")
    print(f"  特征工程后: {X.shape[1]} 个特征")
    print(f"  训练集: {X_train.shape[0]} 条")
    print(f"  测试集: {X_test.shape[0]} 条")
    print(f"\n  模型性能:")
    print(f"  ├─ LogisticRegression  AUC: {lr_result['auc']:.4f}")
    print(f"  ├─ RandomForest        AUC: {rf_result['auc']:.4f}")
    print(f"  └─ GradientBoosting    AUC: {gbdt_result['auc']:.4f}  ★")
    print(f"\n  GB 较 LR 提升: {(gbdt_result['auc']-lr_result['auc'])*100:.1f} 个百分点")

    print(f"\n  输出图表:")
    for f in os.listdir("../output"):
        if f.endswith(".png"):
            print(f"  ✓ ../output/{f}")

    print("\n" + "=" * 60)
    print("  全部完成！")
    print("=" * 60)

    # 检查指标是否达标
    assert lr_result["auc"] < 0.82, f"LR AUC {lr_result['auc']:.3f} 过高"
    assert gbdt_result["auc"] > 0.87, f"GB AUC {gbdt_result['auc']:.3f} 过低"
    assert (gbdt_result["auc"] - lr_result["auc"]) * 100 >= 7, f"GB提升不足"

    # 检查核心特征族在前10（原始特征或其衍生版本）
    top_features = feat_imp.head(10)["feature"].tolist()
    active_family = any(f in top_features for f in ["active_days_7d", "activity_ratio_7d", "active_days_bin"])
    duration_family = any(f in top_features for f in ["avg_session_duration", "duration_bin", "log_session_duration"])
    assert active_family, f"active_days相关特征应在前10"
    assert duration_family, f"avg_session_duration相关特征应在前10"

    print("\n  ✅ 所有指标检查通过！")
    return results, feat_imp


if __name__ == "__main__":
    main()
