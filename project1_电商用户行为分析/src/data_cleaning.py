# -*- coding: utf-8 -*-
"""
数据清洗脚本 - 使用Pandas对用户行为数据进行清洗
包括：缺失值处理、重复值删除、异常值过滤、格式标准化
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def load_raw_data():
    """加载原始CSV数据"""
    print("\n[数据清洗] 正在加载原始数据...")
    users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    items = pd.read_csv(os.path.join(DATA_DIR, 'items.csv'))
    logs = pd.read_csv(os.path.join(DATA_DIR, 'user_behavior_log.csv'))
    
    print(f"  加载完成：")
    print(f"    users: {len(users)} 条")
    print(f"    items: {len(items)} 条")
    print(f"    logs:  {len(logs)} 条")
    return users, items, logs


def clean_users(users_df):
    """
    清洗用户表
    - 缺失年龄：用中位数填充
    - 异常年龄：过滤<12或>70的数据
    """
    print("\n[清洗] 处理用户表...")
    before_len = len(users_df)
    
    # 1. 缺失值统计
    missing = users_df.isnull().sum()
    if missing.sum() > 0:
        print(f"  缺失值统计：\n{missing[missing > 0]}")
    
    # 2. 年龄缺失用中位数填充
    if users_df['age'].isnull().sum() > 0:
        median_age = users_df['age'].median()
        users_df['age'] = users_df['age'].fillna(median_age)
        print(f"  年龄缺失值已用中位数 {int(median_age)} 填充")
    
    # 3. 过滤异常年龄
    users_df = users_df[(users_df['age'] >= 12) & (users_df['age'] <= 70)].copy()
    
    # 4. 转换日期类型
    users_df['register_date'] = pd.to_datetime(users_df['register_date'])
    
    print(f"  用户表清洗完成：{before_len} -> {len(users_df)} 条（删除异常 {before_len - len(users_df)} 条）")
    return users_df


def clean_items(items_df):
    """
    清洗商品表
    - 缺失品类：填充为'其他'
    - 异常价格：过滤<=0的数据
    """
    print("\n[清洗] 处理商品表...")
    before_len = len(items_df)
    
    # 缺失值处理
    if items_df['category_name'].isnull().sum() > 0:
        items_df['category_name'] = items_df['category_name'].fillna('其他')
        print(f"  品类缺失值已填充为'其他'")
    
    # 过滤异常价格
    items_df = items_df[items_df['price'] > 0].copy()
    
    # 转换日期类型
    items_df['launch_date'] = pd.to_datetime(items_df['launch_date'])
    
    print(f"  商品表清洗完成：{before_len} -> {len(items_df)} 条")
    return items_df


def clean_logs(logs_df):
    """
    清洗行为日志表（核心）
    - 缺失值处理
    - 重复值删除
    - 异常时间过滤
    - 价格缺失用对应商品价格填充
    """
    print("\n[清洗] 处理行为日志表...")
    before_len = len(logs_df)
    
    # 1. 缺失值统计
    missing = logs_df.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print(f"  缺失值统计：\n{missing_cols}")
    
    # 2. 删除完全重复的行
    dup_count = logs_df.duplicated().sum()
    if dup_count > 0:
        logs_df = logs_df.drop_duplicates()
        print(f"  删除重复记录：{dup_count} 条")
    
    # 3. 缺失价格用对应商品价格的中位数填充
    if logs_df['price'].isnull().sum() > 0:
        median_price = logs_df['price'].median()
        logs_df['price'] = logs_df['price'].fillna(median_price)
        print(f"  价格缺失值已用全局中位数 {median_price:.2f} 填充")
    
    # 4. 缺失品类用'其他'填充
    if logs_df['category_id'].isnull().sum() > 0:
        logs_df['category_id'] = logs_df['category_id'].fillna('其他')
        print(f"  品类缺失值已填充为'其他'")
    
    # 5. 转换时间戳
    logs_df['timestamp'] = pd.to_datetime(logs_df['timestamp'])
    
    # 6. 过滤异常时间（超出数据日期范围的事件）
    valid_start = pd.Timestamp('2024-01-01')
    valid_end = pd.Timestamp('2024-07-01')
    invalid_time = logs_df[(logs_df['timestamp'] < valid_start) | (logs_df['timestamp'] > valid_end)]
    if len(invalid_time) > 0:
        logs_df = logs_df[(logs_df['timestamp'] >= valid_start) & (logs_df['timestamp'] <= valid_end)]
        print(f"  过滤异常时间记录：{len(invalid_time)} 条")
    
    # 7. 过滤异常价格
    invalid_price = logs_df[logs_df['price'] <= 0].shape[0]
    if invalid_price > 0:
        logs_df = logs_df[logs_df['price'] > 0]
        print(f"  过滤异常价格记录：{invalid_price} 条")
    
    # 8. 标准化event_type
    logs_df['event_type'] = logs_df['event_type'].str.lower().str.strip()
    
    # 9. 确保event_type只有4种合法值
    valid_events = ['view', 'click', 'cart', 'pay']
    invalid_event = logs_df[~logs_df['event_type'].isin(valid_events)]
    if len(invalid_event) > 0:
        # 把其他类型映射到view
        logs_df.loc[~logs_df['event_type'].isin(valid_events), 'event_type'] = 'view'
        print(f"  标准化异常事件类型：{len(invalid_event)} 条 -> view")
    
    print(f"  日志表清洗完成：{before_len} -> {len(logs_df)} 条（减少 {before_len - len(logs_df)} 条）")
    
    # 清洗后统计
    print(f"\n  --- 清洗后数据分布 ---")
    print(f"  event_type 分布：\n{logs_df['event_type'].value_counts()}")
    
    return logs_df


def save_cleaned_data(users_df, items_df, logs_df):
    """保存清洗后的数据"""
    print("\n[保存] 正在保存清洗后的数据...")
    users_df.to_csv(os.path.join(DATA_DIR, 'users_cleaned.csv'), index=False, encoding='utf-8-sig')
    items_df.to_csv(os.path.join(DATA_DIR, 'items_cleaned.csv'), index=False, encoding='utf-8-sig')
    logs_df.to_csv(os.path.join(DATA_DIR, 'user_behavior_log_cleaned.csv'), index=False, encoding='utf-8-sig')
    print("  清洗数据已保存到 data/*_cleaned.csv")


def main():
    """数据清洗主流程"""
    print("=" * 50)
    print("数据清洗流程")
    print("=" * 50)
    
    # 1. 加载原始数据
    users, items, logs = load_raw_data()
    
    # 2. 分别清洗
    users_clean = clean_users(users)
    items_clean = clean_items(items)
    logs_clean = clean_logs(logs)
    
    # 3. 保存
    save_cleaned_data(users_clean, items_clean, logs_clean)
    
    # 4. 展示清洗后统计
    print("\n" + "=" * 50)
    print("清洗后数据概览")
    print("=" * 50)
    
    print("\n--- 用户表统计 ---")
    print(users_clean.describe())
    
    print("\n--- 商品表统计 ---")
    print(items_clean[['price']].describe())
    
    print("\n--- 行为日志统计 ---")
    print(logs_clean.describe())
    print(f"\nevent_type分布：\n{logs_clean['event_type'].value_counts()}")
    
    print("\n" + "=" * 50)
    print("数据清洗全部完成！")
    print("=" * 50)
    
    return users_clean, items_clean, logs_clean


if __name__ == '__main__':
    main()
