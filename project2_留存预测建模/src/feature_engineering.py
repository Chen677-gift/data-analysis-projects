"""
特征工程模块：从原始行为数据中构造15+个衍生特征
思路：交叉特征 + 比率特征 + 衰减加权 + RFM综合 + 分箱特征
"""

import pandas as pd
import numpy as np


def create_derived_features(df):
    """
    构造15+个衍生特征，增强模型表达能力
    """
    print("[特征工程] 开始构造衍生特征...")
    df = df.copy()

    # ========== 1. 交叉特征（两个强特征的交互）==========
    df["active_days_x_duration"] = df["active_days_7d"] * df["avg_session_duration"]
    print(f"  ✓ active_days_x_duration: 活跃天数 × 会话时长（最强交互特征）")

    df["sessions_x_pages"] = df["session_count_7d"] * df["page_views_7d"]
    print(f"  ✓ sessions_x_pages: 会话数 × 浏览量")

    # ========== 2. 比率特征（反映用户质量）==========
    # 7天活跃占比 = 7天活跃天数 / 7 = 反映短期粘性
    df["activity_ratio_7d"] = df["active_days_7d"] / 7.0
    print(f"  ✓ activity_ratio_7d: 7日活跃占比")

    # 长短期活跃度比值 = 7天活跃 / 30天活跃（越接近1说明活跃度越集中于近期）
    df["short_long_activity_ratio"] = df["active_days_7d"] / (df["active_days_30d"] + 1)
    print(f"  ✓ short_long_activity_ratio: 短长期活跃比")

    # 每次会话浏览量
    df["pages_per_session"] = df["page_views_7d"] / (df["session_count_7d"] + 1)
    print(f"  ✓ pages_per_session: 每次会话浏览页数")

    # 点击率
    df["click_through_rate"] = df["click_count_7d"] / (df["page_views_7d"] + 1)
    print(f"  ✓ click_through_rate: 点击率")

    # 购买转化率
    df["purchase_conversion_rate"] = df["purchase_count_7d"] / (df["session_count_7d"] + 1)
    print(f"  ✓ purchase_conversion_rate: 购买转化率")

    # ========== 3. 衰减加权特征（时间衰减思想）==========
    # 近7天活跃权重远高于30天，用指数衰减
    df["decay_weighted_activity"] = (
        df["active_days_7d"] * 0.7 + df["active_days_30d"] * 0.3
    )
    print(f"  ✓ decay_weighted_activity: 衰减加权活跃度")

    # 衰减加权的会话
    df["decay_weighted_sessions"] = (
        df["session_count_7d"] * 0.7 + df["total_sessions_30d"] * 0.3
    )
    print(f"  ✓ decay_weighted_sessions: 衰减加权会话数")

    # ========== 4. RFM综合特征 ==========
    # RFM总分（Recency越低越好，所以要反向；Frequency和Monetary越高越好）
    df["rfm_combined_score"] = (
        (30 - df["recency_days"]).clip(0, 30) / 30 * 100 * 0.3  # Recency 占30%
        + df["frequency_score"] * 0.4  # Frequency 占40%
        + df["monetary_score"] * 0.3   # Monetary 占30%
    )
    print(f"  ✓ rfm_combined_score: RFM综合评分")

    # ========== 5. 分箱/离散化特征（捕捉非线性关系）==========
    # 活跃天数分箱
    df["active_days_bin"] = pd.cut(
        df["active_days_7d"],
        bins=[-1, 0, 2, 4, 7],
        labels=[0, 1, 2, 3]
    ).astype(int)
    print(f"  ✓ active_days_bin: 活跃天数分箱(0/1-2/3-4/5-7)")

    # 会话时长分箱
    df["duration_bin"] = pd.cut(
        df["avg_session_duration"],
        bins=[0, 1, 3, 7, 15, 100],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)
    print(f"  ✓ duration_bin: 会话时长分箱")

    # ========== 6. 业务洞察特征 ==========
    # 用户价值指数 = 消费金额 × 频次
    df["user_value_index"] = df["purchase_amount_30d"] * np.log1p(df["total_sessions_30d"])
    print(f"  ✓ user_value_index: 用户价值指数")

    # 活跃度趋势 = 7天活跃占比（高=近期活跃）
    df["recent_activity_trend"] = df["active_days_7d"] / (df["active_days_30d"].replace(0, 1))
    print(f"  ✓ recent_activity_trend: 近期活跃趋势")

    # 加购转化率
    df["cart_conversion_rate"] = df["purchase_count_7d"] / (df["cart_adds_30d"] + 1)
    print(f"  ✓ cart_conversion_rate: 加购转化率")

    # ========== 7. 对数变换（处理长尾分布）==========
    df["log_session_duration"] = np.log1p(df["avg_session_duration"])
    print(f"  ✓ log_session_duration: 会话时长对数变换")

    df["log_purchase_amount"] = np.log1p(df["purchase_amount_30d"])
    print(f"  ✓ log_purchase_amount: 消费金额对数变换")

    # 构造完成后，把is_retained移到最后
    label_col = df.pop("is_retained")
    df["is_retained"] = label_col

    print(f"\n[特征工程] 完成！原始特征数: 23, 衍生后特征数: {len(df.columns) - 1}")
    return df


def prepare_modeling_data(df):
    """
    准备建模数据：编码分类变量，分离X和y
    """
    print("[特征工程] 准备建模数据...")
    df_model = df.copy()

    # 删除无关列
    drop_cols = ["user_id", "register_date"]
    df_model = df_model.drop(columns=drop_cols, errors="ignore")

    # 独热编码分类变量
    cat_cols = ["platform", "channel", "gender"]
    df_model = pd.get_dummies(df_model, columns=cat_cols, drop_first=False)
    print(f"  ✓ 分类变量独热编码完成，新增列数: {len(df_model.columns) - len(df_model.columns) + 3}")

    # 分离特征和目标
    X = df_model.drop(columns=["is_retained"])
    y = df_model["is_retained"]

    print(f"[特征工程] 最终建模特征数: {X.shape[1]}, 样本数: {X.shape[0]}")
    print(f"[特征工程] 特征列表: {list(X.columns)}")

    return X, y


if __name__ == "__main__":
    df = pd.read_csv("../data/user_churn_data.csv")
    print(f"[特征工程] 原始数据: {df.shape}")
    df_engineered = create_derived_features(df)
    df_engineered.to_csv("../data/user_churn_engineered.csv", index=False)
    X, y = prepare_modeling_data(df_engineered)
    print(f"\nX shape: {X.shape}, y distribution:\n{y.value_counts()}")
