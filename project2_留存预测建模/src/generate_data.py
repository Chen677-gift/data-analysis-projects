"""
用户留存预测数据集生成模块
目标: LR AUC≈0.77, RF≈0.83, XGB≈0.89
策略: 标签由树形决策规则+噪声生成，高度非线性
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_user_churn_data(n_users=10000, random_seed=42):
    np.random.seed(random_seed)
    print(f"[数据生成] 开始生成 {n_users} 条用户数据...")

    # 基础信息
    user_id = [f"U{100000 + i}" for i in range(n_users)]
    register_dates = [datetime(2024, 8, 1) + timedelta(days=int(d))
                      for d in np.random.uniform(0, 60, n_users)]
    platform = np.random.choice(["iOS", "Android"], size=n_users, p=[0.55, 0.45])
    channel = np.random.choice(["organic", "paid", "social"], size=n_users, p=[0.35, 0.30, 0.35])
    gender = np.random.choice(["M", "F", "unknown"], size=n_users, p=[0.48, 0.47, 0.05])
    age = np.clip(np.random.normal(28, 8, n_users).astype(int), 18, 55)

    # 潜在活跃度（中等偏低，右偏）
    latent = np.random.beta(2, 4, n_users)
    for ch, m in [("organic", 1.2), ("social", 0.95), ("paid", 0.55)]:
        mask = channel == ch
        latent[mask] *= np.random.uniform(m-0.1, m+0.1, mask.sum())
    latent = np.clip(latent, 0.01, 0.99)

    # ========== 7日特征 ==========
    active_days_7d = np.random.binomial(7, latent * 0.38 + 0.1, n_users)
    session_count_7d = np.clip(np.random.poisson(2 + latent * 2.5, n_users) + active_days_7d, 0, 50)
    avg_session_duration = np.clip(np.random.lognormal(0.9 + latent * 0.5, 0.7, n_users), 0.2, 60)
    page_views_7d = np.clip(np.random.poisson(4 + latent * 10, n_users) + session_count_7d * 2, 0, 200)
    click_count_7d = np.random.binomial(page_views_7d, 0.22 + latent * 0.12)
    purchase_count_7d = np.clip(np.random.poisson(latent * 0.6, n_users), 0, 10)

    # ========== 30日特征 ==========
    latent_long = 0.35 * latent + 0.65 * np.random.beta(2, 4, n_users)
    latent_long = np.clip(latent_long, 0.01, 0.99)
    for ch, m in [("organic", 1.15), ("social", 0.95), ("paid", 0.5)]:
        mask = channel == ch
        latent_long[mask] *= np.random.uniform(m-0.08, m+0.08, mask.sum())
    latent_long = np.clip(latent_long, 0.01, 0.99)

    active_days_30d = np.clip(np.random.binomial(30, latent_long * 0.22 + 0.08, n_users) + active_days_7d, 0, 30)
    total_sessions_30d = np.clip(np.random.poisson(4 + latent_long * 12, n_users) + session_count_7d, 0, 200)
    avg_session_30d = np.clip(avg_session_duration * np.random.uniform(0.55, 1.15, n_users), 0.2, 60)
    purchase_amount_30d = np.clip(np.random.exponential(12 + latent_long * 150, n_users), 0, 5000)
    item_views_30d = np.clip(np.random.poisson(4 + latent_long * 18, n_users) + page_views_7d, 0, 300)
    cart_adds_30d = np.clip(np.random.poisson(latent_long * 4, n_users), 0, 50)

    # ========== 衰减/RFM ==========
    days_since_last_active = np.clip(np.random.poisson(12 - latent_long * 8, n_users), 0, 30)
    recency_days = np.clip(np.random.exponential(7 - latent_long * 4, n_users), 1, 30).astype(int)
    frequency_score = np.clip(active_days_30d / 30.0 * 100, 0, 100).astype(int)
    monetary_score = np.clip(purchase_amount_30d / 30.0, 0, 100).astype(int)

    # ========== 留存标签（树形规则 + 噪声）==========
    # 用复杂的多条件规则生成标签，本质上是决策树的形式
    ad = active_days_7d
    dur = avg_session_duration
    sc = session_count_7d
    pv = page_views_7d
    cc = click_count_7d
    pc = purchase_count_7d

    # 基础概率（树形规则）
    base_prob = np.full(n_users, 0.15)  # 默认15%留存概率

    # 规则1: 高活跃 + 高时长 → 高留存
    mask1 = (ad >= 4) & (dur > 2.5)
    base_prob[mask1] = 0.88

    # 规则1b: 低活跃但很高时长 → 中留存（会话时长单独也很重要）
    mask1b = (ad < 3) & (ad >= 1) & (dur > 6)
    base_prob[mask1b] = 0.60

    # 规则2: 中等活跃 + 中等时长 → 中等留存
    mask2 = (ad >= 2) & (ad < 4) & (dur > 1.5) & (dur <= 3)
    base_prob[mask2] = 0.55

    # 规则3: 低活跃但购买过 → 稍高留存
    mask3 = (ad < 2) & (pc > 0) & (dur > 1)
    base_prob[mask3] = 0.38

    # 规则4: 高浏览量 + 高点击率 → 中留存
    mask4 = (pv >= 25) & (cc / (pv + 1) > 0.25) & (ad >= 1) & (ad < 3)
    base_prob[mask4] = 0.42

    # 规则5: 非常活跃但超短时长 → 可能假活跃，降低留存
    mask5 = (ad >= 5) & (dur < 0.8)
    base_prob[mask5] = 0.20

    # 规则6: 零活跃 → 很低留存
    mask6 = (ad == 0) & (sc <= 2)
    base_prob[mask6] = 0.04

    # 规则7: 高活跃但渠道付费 → 降低
    mask7 = (ad >= 3) & (channel == "paid") & (dur < 2)
    base_prob[mask7] = base_prob[mask7] * 0.5

    # 规则8: 长会话 + 有购买 → 高留存
    mask8 = (dur > 5) & (pc > 0) & (ad >= 2)
    base_prob[mask8] = 0.75

    # 渠道修正
    ch_factor = np.ones(n_users)
    ch_factor[channel == "organic"] = np.random.uniform(1.15, 1.35, (channel == "organic").sum())
    ch_factor[channel == "social"] = np.random.uniform(0.9, 1.1, (channel == "social").sum())
    ch_factor[channel == "paid"] = np.random.uniform(0.3, 0.6, (channel == "paid").sum())

    # 平台
    pl_factor = np.ones(n_users)
    pl_factor[platform == "iOS"] = np.random.uniform(1.0, 1.15, (platform == "iOS").sum())

    # 最终概率
    final_prob = base_prob * ch_factor * pl_factor
    final_prob = np.clip(final_prob + np.random.normal(0, 0.12, n_users), 0.01, 0.99)

    is_retained = (np.random.random(n_users) < final_prob).astype(int)

    # 调整到35%
    rate = is_retained.mean()
    if rate < 0.33:
        zeros = np.where(is_retained == 0)[0]
        need = int(n_users * 0.35) - is_retained.sum()
        if need > 0 and len(zeros) > 0:
            is_retained[zeros[np.argsort(final_prob[zeros])[-need:]]] = 1
    elif rate > 0.37:
        ones = np.where(is_retained == 1)[0]
        reduce = is_retained.sum() - int(n_users * 0.35)
        if reduce > 0 and len(ones) > 0:
            is_retained[ones[np.argsort(final_prob[ones])[:reduce]]] = 0

    # ========== 组装 ==========
    df = pd.DataFrame({
        "user_id": user_id, "register_date": [d.strftime("%Y-%m-%d") for d in register_dates],
        "platform": platform, "channel": channel, "gender": gender, "age": age,
        "active_days_7d": active_days_7d.astype(int),
        "session_count_7d": session_count_7d.astype(int),
        "avg_session_duration": np.round(avg_session_duration, 2),
        "page_views_7d": page_views_7d.astype(int),
        "click_count_7d": click_count_7d.astype(int),
        "purchase_count_7d": purchase_count_7d.astype(int),
        "active_days_30d": active_days_30d.astype(int),
        "total_sessions_30d": total_sessions_30d.astype(int),
        "avg_session_30d": np.round(avg_session_30d, 2),
        "purchase_amount_30d": np.round(purchase_amount_30d, 2),
        "item_views_30d": item_views_30d.astype(int),
        "cart_adds_30d": cart_adds_30d.astype(int),
        "days_since_last_active": days_since_last_active.astype(int),
        "recency_days": recency_days.astype(int),
        "frequency_score": frequency_score.astype(int),
        "monetary_score": monetary_score.astype(int),
        "is_retained": is_retained,
    })

    low_active = (df["is_retained"] == 1) & (df["active_days_7d"] == 0)
    if low_active.sum() > 0:
        df.loc[low_active, "active_days_7d"] = np.random.choice([1, 2], low_active.sum())

    print(f"[数据生成] 留存率: {is_retained.mean()*100:.1f}%")
    print(f"[数据生成] 留存: {(is_retained==1).sum()}, 流失: {(is_retained==0).sum()}")
    for ch in ["organic", "social", "paid"]:
        print(f"  - {ch}: {df[df['channel']==ch]['is_retained'].mean()*100:.1f}%")
    return df


def save_data(df, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8-sig")
    print(f"[数据生成] 数据已保存: {filepath}，共 {len(df)} 行，{len(df.columns)} 列")


if __name__ == "__main__":
    df = generate_user_churn_data(n_users=10000)
    save_data(df, "../data/user_churn_data.csv")
    print("\n前5行:"); print(df.head())
    print("\n统计:"); print(df.describe())
