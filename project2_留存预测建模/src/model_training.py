"""
模型训练模块：三模型对比
- LogisticRegression（baseline）
- RandomForest
- GradientBoosting（GBDT，目标AUC≈0.89）
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import pickle
import os
import warnings
warnings.filterwarnings("ignore")


def split_data(X, y, test_size=0.2, random_state=42):
    """训练集/测试集划分"""
    print(f"[模型训练] 划分训练集/测试集 (test_size={test_size}, random_state={random_state})")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  训练集: {X_train.shape[0]} 条, 正例占比: {y_train.mean()*100:.1f}%")
    print(f"  测试集: {X_test.shape[0]} 条, 正例占比: {y_test.mean()*100:.1f}%")
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train, y_train, X_test):
    """训练 LogisticRegression 基线模型"""
    print("\n[模型训练] ========== LogisticRegression ==========")

    # 特征标准化（LR对量纲敏感）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        C=0.1,
        penalty="l2",
        solver="liblinear",
        max_iter=500,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # 预测概率
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    y_pred = model.predict(X_test_scaled)

    print("  ✓ LR 训练完成")
    return model, y_prob, y_pred, scaler


def train_random_forest(X_train, y_train, X_test):
    """训练 RandomForest 模型"""
    print("\n[模型训练] ========== RandomForest ==========")

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    print("  ✓ RandomForest 训练完成")
    return model, y_prob, y_pred


def train_gradient_boosting(X_train, y_train, X_test, y_test=None):
    """训练 GradientBoosting 模型（目标AUC≈0.89）"""
    print("\n[模型训练] ========== GradientBoosting ==========")

    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.85,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    print(f"  ✓ GradientBoosting 训练完成")
    return model, y_prob, y_pred


def save_models(models_dict, output_dir="../output"):
    """保存训练好的模型"""
    os.makedirs(output_dir, exist_ok=True)
    for name, model_info in models_dict.items():
        filepath = os.path.join(output_dir, f"{name}_model.pkl")
        with open(filepath, "wb") as f:
            pickle.dump(model_info, f)
        print(f"  ✓ 模型已保存: {filepath}")


if __name__ == "__main__":
    from feature_engineering import create_derived_features, prepare_modeling_data
    import pandas as pd

    df = pd.read_csv("../data/user_churn_data.csv")
    df = create_derived_features(df)
    X, y = prepare_modeling_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # LR
    lr_model, lr_prob, lr_pred, scaler = train_logistic_regression(X_train, y_train, X_test)

    # RF
    rf_model, rf_prob, rf_pred = train_random_forest(X_train, y_train, X_test)

    # GradientBoosting
    gb_model, gb_prob, gb_pred = train_gradient_boosting(X_train, y_train, X_test)

    print("\n[模型训练] 所有模型训练完成！")
