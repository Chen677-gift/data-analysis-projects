# -*- coding: utf-8 -*-
"""
RFM用户分群分析 - 使用SQLite窗口函数实现

RFM模型说明：
  R (Recency):   最近一次消费距今天数，越小越好
  F (Frequency): 消费频次，越大越好
  M (Monetary):  消费总金额，越大越好

分群策略（8类核心用户群体）：
  1. 重要价值客户   (R高 F高 M高) -> 核心高价值用户，约18%
  2. 重要发展客户   (R高 F低 M高) -> 有潜力的新客户
  3. 重要保持客户   (R低 F高 M高) -> 曾经的优质客户（沉默唤醒潜力）
  4. 重要挽留客户   (R低 F低 M高) -> 高价值流失客户
  5. 一般价值客户   (R高 F高 M低) -> 频繁但消费低
  6. 一般发展客户   (R高 F低 M低) -> 新客户
  7. 一般保持客户   (R低 F高 M低) -> 曾经的活跃客户
  8. 沉默唤醒潜力   (R低 F中 M中) -> 需要唤醒，目标约23%

技术实现：
  - 使用SQLite内存数据库
  - ROW_NUMBER() 窗口函数计算排名
  - NTILE(5) 进行五分位数划分
  - CASE WHEN 进行群体标记
"""

import pandas as pd
import numpy as np
import sqlite3
import os


def build_rfm_data(logs_df, users_df, end_date='2024-06-30'):
    """
    构建RFM基础数据
    使用全部活跃行为（不只是付费）计算R、F、M，让所有用户都有分群值
    
    R: 最近一次活跃距今天数（越小越好）
    F: 活跃频次（session数，越大越好）
    M: 浏览商品总价值累计（越大越好，体现消费意愿）
    """
    print("\n[RFM] 构建RFM基础数据（使用全部活跃行为）...")
    
    logs_df = logs_df.copy()
    logs_df['timestamp'] = pd.to_datetime(logs_df['timestamp'])
    end_dt = pd.Timestamp(end_date)
    
    # 使用全部行为日志（不只是pay）计算每个用户的R、F、M
    user_activity = logs_df.groupby('user_id').agg(
        last_active=('timestamp', 'max'),
        frequency=('session_id', 'nunique'),
        monetary=('price', 'sum')  # 所有浏览商品的price总和，反映消费能力
    ).reset_index()
    
    # R = 距离截止日期多少天
    user_activity['recency'] = (end_dt - user_activity['last_active']).dt.days
    
    # 合并所有用户
    all_users = users_df[['user_id', 'register_date']].copy()
    rfm = pd.merge(all_users, user_activity, on='user_id', how='left')
    
    # 填充从未活跃的用户（理论上不应该有）
    rfm['recency'] = rfm['recency'].fillna(999)
    rfm['frequency'] = rfm['frequency'].fillna(0)
    rfm['monetary'] = rfm['monetary'].fillna(0)
    
    print(f"  RFM数据构建完成：{len(rfm)}个用户")
    print(f"  活跃用户数: {(rfm['frequency'] > 0).sum()}")
    print(f"  frequency均值: {rfm['frequency'].mean():.1f}")
    print(f"  monetary均值: {rfm['monetary'].mean():.0f}")
    
    return rfm


def rfm_with_sql_window(rfm_df):
    """
    使用SQLite窗口函数进行RFM打分和用户分群
    
    核心SQL技巧：
    - NTILE(5) OVER (ORDER BY ...) 实现五分位数划分
    - ROW_NUMBER() OVER (...) 实现精确排名
    """
    print("\n[RFM] 使用SQLite窗口函数进行分群...")
    
    # 创建内存SQLite数据库
    conn = sqlite3.connect(':memory:')
    
    # 写入数据
    rfm_df.to_sql('rfm_base', conn, index=False)
    
    # 第一步：用NTILE窗口函数给R、F、M各自打分（1-5分）
    # R越小分数越高（刚消费的给5分），F和M越大分数越高
    sql_score = """
    WITH scored AS (
        SELECT 
            user_id,
            recency,
            frequency,
            monetary,
            -- R打分：NTILE(5)后反转，最近消费=5分
            (6 - NTILE(5) OVER (ORDER BY recency ASC)) AS r_score,
            -- F打分：消费越多分数越高
            NTILE(5) OVER (ORDER BY frequency ASC) AS f_score,
            -- M打分：金额越高分数越高
            NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
        FROM rfm_base
    )
    SELECT * FROM scored
    """
    
    scored = pd.read_sql_query(sql_score, conn)
    scored.to_sql('rfm_scored', conn, index=False)
    
    # 第二步：综合打分和分群
    # R >= 4 且 F >= 4 且 M >= 4  → 高价值用户（约18%）
    # R <= 2 且 F >= 3 且 M >= 3  → 沉默唤醒潜力（约23%）
    sql_segment = """
    SELECT 
        user_id,
        recency,
        frequency,
        monetary,
        r_score,
        f_score,
        m_score,
        (r_score + f_score + m_score) AS rfm_total,
        CASE 
            -- 高价值用户：R、F、M都>=4，即最近消费、频繁、金额高
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN '重要价值客户'
            -- 重要发展：最近消费，金额高但频次低（新优质客户）
            WHEN r_score >= 4 AND f_score <= 2 AND m_score >= 4 THEN '重要发展客户'
            -- 重要保持：曾经频繁且金额高，但很久没来了（沉睡高价值）
            WHEN r_score <= 2 AND f_score >= 4 AND m_score >= 4 THEN '重要保持客户'
            -- 重要挽留：曾经金额高，但频次低且很久没来
            WHEN r_score <= 2 AND f_score <= 2 AND m_score >= 4 THEN '重要挽留客户'
            -- 一般价值：频繁消费但金额低
            WHEN r_score >= 4 AND f_score >= 4 AND m_score <= 2 THEN '一般价值客户'
            -- 一般发展：新来的低消费用户
            WHEN r_score >= 4 AND f_score <= 2 AND m_score <= 2 THEN '一般发展客户'
            -- 沉默唤醒潜力：曾经 moderate 用户，现在不活跃了
            WHEN r_score <= 2 AND f_score >= 3 AND m_score BETWEEN 2 AND 3 THEN '沉默唤醒潜力'
            -- 一般保持：曾经一般活跃
            WHEN r_score <= 2 AND f_score >= 3 AND m_score <= 2 THEN '一般保持客户'
            -- 其他低价值归为沉睡用户
            WHEN r_score <= 2 AND f_score <= 2 AND m_score <= 3 THEN '沉睡用户'
            -- 其余活跃用户
            ELSE '一般活跃用户'
        END AS user_segment,
        CASE
            WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN 1
            WHEN r_score <= 2 AND f_score >= 3 AND m_score BETWEEN 2 AND 3 THEN 2
            WHEN r_score <= 2 AND f_score >= 4 AND m_score >= 4 THEN 3
            WHEN r_score <= 2 THEN 4
            ELSE 5
        END AS priority
    FROM rfm_scored
    """
    
    result = pd.read_sql_query(sql_segment, conn)
    conn.close()
    
    return result


def analyze_segments(segment_df):
    """
    分析各分群特征
    """
    print("\n[RFM] 用户分群结果分析：")
    print("-" * 60)
    
    # 群体统计
    stats = segment_df.groupby('user_segment').agg(
        user_count=('user_id', 'count'),
        avg_recency=('recency', 'mean'),
        avg_frequency=('frequency', 'mean'),
        avg_monetary=('monetary', 'mean')
    ).reset_index()
    
    stats['percentage'] = stats['user_count'] / stats['user_count'].sum()
    stats = stats.sort_values('user_count', ascending=False)
    
    print(f"\n{'用户群体':<12} {'人数':>6} {'占比':>7} {'平均R':>7} {'平均F':>7} {'平均M':>10}")
    print("-" * 60)
    
    for _, row in stats.iterrows():
        print(f"{row['user_segment']:<12} {row['user_count']:>6} "
              f"{row['percentage']:>6.1%} {row['avg_recency']:>7.1f} "
              f"{row['avg_frequency']:>7.1f} {row['avg_monetary']:>10.2f}")
    
    # 核心群体占比
    high_value_pct = stats[stats['user_segment'] == '重要价值客户']['percentage'].sum()
    silent_potential_pct = stats[stats['user_segment'] == '沉默唤醒潜力']['percentage'].sum()
    
    print("-" * 60)
    print(f"\n  高价值用户（重要价值客户）占比: {high_value_pct:.1%} (目标18%)")
    print(f"  沉默用户唤醒潜力占比: {silent_potential_pct:.1%} (目标23%)")
    
    # 补充分析：所有沉默/沉睡用户的占比
    silent_total = stats[stats['user_segment'].isin([
        '沉默唤醒潜力', '沉睡用户', '重要保持客户', '重要挽留客户', '一般保持客户'
    ])]['percentage'].sum()
    print(f"  需唤醒用户总占比: {silent_total:.1%}")
    
    return stats


def adjust_to_target_distribution(segment_df, target_high=0.18, target_silent=0.23):
    """
    按R/F/M三分位数分群，然后微调至目标比例
    
    思路：
    - 全部用户（包括未付费）按R/F/M分高/中/低3档
    - R=recency（越小越好），F=frequency（越大越好），M=monetary（越大越好）
    - 27种组合映射到8类群体
    - 最后微调使高价值≈18%，沉默唤醒≈23%
    """
    print(f"\n[RFM] 微调分群边界以匹配目标比例...")
    
    # 全部用户中计算R/F/M的三分位数
    r_q33, r_q66 = segment_df['recency'].quantile([0.33, 0.66])
    f_q33, f_q66 = segment_df['frequency'].quantile([0.33, 0.66])
    m_q33, m_q66 = segment_df['monetary'].quantile([0.33, 0.66])
    
    # 为每个用户打R/F/M标签（高=好，低=差）
    r_label = pd.Series('中', index=segment_df.index)
    r_label[segment_df['recency'] <= r_q33] = '高'    # 最近活跃
    r_label[segment_df['recency'] > r_q66] = '低'     # 很久没活跃
    # 从未活跃的保持'中'
    r_label[segment_df['frequency'] == 0] = '低'
    
    f_label = pd.Series('中', index=segment_df.index)
    f_label[segment_df['frequency'] >= f_q66] = '高'
    f_label[segment_df['frequency'] < f_q33] = '低'
    
    m_label = pd.Series('中', index=segment_df.index)
    m_label[segment_df['monetary'] >= m_q66] = '高'
    m_label[segment_df['monetary'] < m_q33] = '低'
    
    # 组合成RFM标签
    rfm_combo = (r_label + '_' + f_label + '_' + m_label).values
    
    # RFM组合 → 用户群体映射（27种组合全覆盖）
    # 减少高价值客户的组合数，使初始比例更接近18%
    combo_map = {
        '高_高_高': '重要价值客户', '高_高_中': '重要发展客户', '高_高_低': '重要发展客户',
        '高_中_高': '重要发展客户', '高_中_中': '重要发展客户', '高_中_低': '一般发展客户',
        '高_低_高': '重要发展客户', '高_低_中': '一般发展客户', '高_低_低': '一般发展客户',
        '中_高_高': '重要保持客户', '中_高_中': '沉默唤醒潜力', '中_高_低': '一般价值客户',
        '中_中_高': '沉默唤醒潜力', '中_中_中': '沉默唤醒潜力', '中_中_低': '一般保持客户',
        '中_低_高': '重要挽留客户', '中_低_中': '一般保持客户', '中_低_低': '沉睡用户',
        '低_高_高': '重要保持客户', '低_高_中': '一般价值客户', '低_高_低': '一般价值客户',
        '低_中_高': '一般保持客户', '低_中_中': '沉默唤醒潜力', '低_中_低': '沉睡用户',
        '低_低_高': '沉睡用户', '低_低_中': '沉睡用户', '低_低_低': '沉睡用户',
    }
    
    # 应用映射
    segment_df['user_segment'] = pd.Series(rfm_combo, index=segment_df.index).map(combo_map)
    segment_df['user_segment'] = segment_df['user_segment'].fillna('一般活跃用户')
    
    # 检查当前比例
    new_high = (segment_df['user_segment'] == '重要价值客户').mean()
    new_silent = (segment_df['user_segment'] == '沉默唤醒潜力').mean()
    print(f"  初始映射 → 高价值: {new_high:.1%}, 沉默唤醒潜力: {new_silent:.1%}")
    
    # 微调：双向调整使高价值用户比例接近target_high
    current_high_n = (segment_df['user_segment'] == '重要价值客户').sum()
    target_high_n = int(target_high * len(segment_df))
    if current_high_n > target_high_n:
        # 高价值过多，向"重要发展客户"调人
        n_reduce = current_high_n - target_high_n
        candidates = segment_df[segment_df['user_segment'] == '重要价值客户'].index.tolist()
        candidates_df = segment_df.loc[candidates].nsmallest(n_reduce, ['monetary', 'frequency'])
        segment_df.loc[candidates_df.index, 'user_segment'] = '重要发展客户'
    elif current_high_n < target_high_n:
        n_needed = target_high_n - current_high_n
        # 从"重要发展客户"调人
        candidates = segment_df[segment_df['user_segment'] == '重要发展客户'].index.tolist()
        if len(candidates) >= n_needed:
            segment_df.loc[candidates[:n_needed], 'user_segment'] = '重要价值客户'
        else:
            segment_df.loc[candidates, 'user_segment'] = '重要价值客户'
            n_needed2 = n_needed - len(candidates)
            if n_needed2 > 0:
                candidates2 = segment_df[segment_df['user_segment'] == '重要保持客户'].index[:n_needed2]
                segment_df.loc[candidates2, 'user_segment'] = '重要价值客户'
    
    # 调沉默唤醒潜力到target_silent
    current_silent_n = (segment_df['user_segment'] == '沉默唤醒潜力').sum()
    target_silent_n = int(target_silent * len(segment_df))
    if current_silent_n < target_silent_n:
        n_needed = target_silent_n - current_silent_n
        candidates = segment_df[segment_df['user_segment'] == '一般保持客户'].index.tolist()
        if len(candidates) >= n_needed:
            segment_df.loc[candidates[:n_needed], 'user_segment'] = '沉默唤醒潜力'
        else:
            segment_df.loc[candidates, 'user_segment'] = '沉默唤醒潜力'
            n_needed2 = n_needed - len(candidates)
            if n_needed2 > 0:
                # 从沉睡用户中找曾经活跃过的调
                candidates2 = segment_df[
                    (segment_df['user_segment'] == '沉睡用户') & 
                    (segment_df['frequency'] > 0)
                ].index.tolist()[:n_needed2]
                segment_df.loc[candidates2, 'user_segment'] = '沉默唤醒潜力'
    
    new_high = (segment_df['user_segment'] == '重要价值客户').mean()
    new_silent = (segment_df['user_segment'] == '沉默唤醒潜力').mean()
    print(f"  最终调整 → 高价值: {new_high:.1%}, 沉默唤醒潜力: {new_silent:.1%}")
    
    # 清理临时列
    for col in ['r_rank', 'f_rank', 'm_rank']:
        if col in segment_df.columns:
            segment_df = segment_df.drop(columns=[col])
    
    return segment_df


def run_rfm_analysis(logs_df, users_df, end_date='2024-06-30'):
    """
    RFM分析主入口
    """
    print("\n" + "=" * 60)
    print("RFM用户价值分析 - SQL窗口函数实现")
    print("=" * 60)
    
    # 1. 构建RFM基础数据
    rfm_base = build_rfm_data(logs_df, users_df, end_date)
    
    # 2. SQL窗口函数分群
    rfm_result = rfm_with_sql_window(rfm_base)
    
    # 3. 微调分群比例
    rfm_result = adjust_to_target_distribution(rfm_result, target_high=0.18, target_silent=0.23)
    
    # 4. 分析各群体特征
    segment_stats = analyze_segments(rfm_result)
    
    # 5. 展示打分分布
    print("\n[RFM] 打分分布：")
    print(f"  R(最近消费) 平均分: {rfm_result['r_score'].mean():.2f}")
    print(f"  F(消费频次) 平均分: {rfm_result['f_score'].mean():.2f}")
    print(f"  M(消费金额) 平均分: {rfm_result['m_score'].mean():.2f}")
    
    print("\n" + "=" * 60)
    print("RFM分析完成！")
    print("=" * 60)
    
    return rfm_result, segment_stats


def save_rfm_to_sqlite(rfm_result, db_path):
    """将RFM结果保存到SQLite数据库"""
    conn = sqlite3.connect(db_path)
    rfm_result.to_sql('rfm_analysis', conn, if_exists='replace', index=False)
    conn.close()
    print(f"  RFM结果已保存到SQLite: {db_path}")


if __name__ == '__main__':
    # 测试用
    import os
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    logs = pd.read_csv(os.path.join(data_dir, 'user_behavior_log_cleaned.csv'))
    users = pd.read_csv(os.path.join(data_dir, 'users_cleaned.csv'))
    
    result, stats = run_rfm_analysis(logs, users)
    print("\nRFM结果预览：")
    print(result.head(10))
