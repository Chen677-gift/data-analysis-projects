# -*- coding: utf-8 -*-
"""
数据生成脚本 - 模拟电商平台用户行为数据
生成3张核心表：用户表、商品表、用户行为日志表
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子，保证每次运行结果一致
np.random.seed(42)

# ========== 配置参数 ==========
N_USERS = 5000           # 用户总数
N_ITEMS = 2000           # 商品总数
N_DAYS = 180             # 近6个月（约180天）
AVG_DAILY_EVENTS = 1500  # 日均行为事件数
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')


def generate_users():
    """
    生成用户注册信息表
    字段：user_id, register_date, gender, age, city_tier
    """
    print("  [1/3] 正在生成用户表...")
    
    # 用户ID：从10001开始
    user_ids = np.arange(10001, 10001 + N_USERS)
    
    # 注册日期：近6个月均匀分布，但越早用户越多（平台增长假设）
    end_date = datetime(2024, 6, 30)
    start_date = end_date - timedelta(days=N_DAYS)
    register_dates = []
    for _ in range(N_USERS):
        # 使用指数分布让早期用户略多
        offset = int(np.random.exponential(scale=N_DAYS * 0.4))
        offset = min(offset, N_DAYS - 1)
        reg_date = start_date + timedelta(days=offset)
        register_dates.append(reg_date.strftime('%Y-%m-%d'))
    register_dates = pd.to_datetime(register_dates)
    
    # 性别：女55%，男42%，未知3%
    gender = np.random.choice(['F', 'M', 'U'], size=N_USERS, p=[0.55, 0.42, 0.03])
    
    # 年龄：18-45为主，正态分布
    age = np.clip(np.random.normal(loc=28, scale=7, size=N_USERS), 18, 55).astype(int)
    
    # 城市等级：一线25%，二线35%，三线25%，四线15%
    city_tier = np.random.choice([1, 2, 3, 4], size=N_USERS, p=[0.25, 0.35, 0.25, 0.15])
    
    users_df = pd.DataFrame({
        'user_id': user_ids,
        'register_date': register_dates,
        'gender': gender,
        'age': age,
        'city_tier': city_tier
    })
    
    print(f"        用户表生成完成：{len(users_df)}条记录")
    return users_df


def generate_items():
    """
    生成商品信息表
    字段：item_id, category_name, price, launch_date
    """
    print("  [2/3] 正在生成商品表...")
    
    # 商品ID
    item_ids = np.arange(20001, 20001 + N_ITEMS)
    
    # 品类：10个主流电商品类
    categories = {
        '手机数码': 0.20,
        '服饰鞋包': 0.22,
        '家居日用': 0.15,
        '美妆护肤': 0.12,
        '食品饮料': 0.10,
        '母婴用品': 0.08,
        '运动户外': 0.06,
        '图书文具': 0.04,
        '汽车用品': 0.02,
        '宠物生活': 0.01
    }
    category_names = np.random.choice(
        list(categories.keys()),
        size=N_ITEMS,
        p=list(categories.values())
    )
    
    # 价格：按品类区分价格区间
    def gen_price(cat):
        ranges = {
            '手机数码': (500, 8000),
            '服饰鞋包': (50, 800),
            '家居日用': (20, 500),
            '美妆护肤': (30, 600),
            '食品饮料': (10, 200),
            '母婴用品': (30, 500),
            '运动户外': (50, 2000),
            '图书文具': (15, 150),
            '汽车用品': (50, 3000),
            '宠物生活': (20, 800)
        }
        low, high = ranges.get(cat, (10, 1000))
        return round(np.random.uniform(low, high), 2)
    
    prices = [gen_price(cat) for cat in category_names]
    
    # 上架日期：近1年内
    end_date = datetime(2024, 6, 30)
    start_date = end_date - timedelta(days=365)
    launch_dates = []
    for _ in range(N_ITEMS):
        offset = np.random.randint(0, 365)
        launch_dates.append(start_date + timedelta(days=offset))
    
    items_df = pd.DataFrame({
        'item_id': item_ids,
        'category_name': category_names,
        'price': prices,
        'launch_date': launch_dates
    })
    
    print(f"        商品表生成完成：{len(items_df)}条记录")
    return items_df


def generate_behavior_log(users_df, items_df):
    """
    生成用户行为日志（核心表）- 向量化优化版本
    字段：user_id, event_type, timestamp, item_id, category_id, price, session_id
    
    数据特征：
    - 近6个月，日均约1500条，共约27万条
    - 用户有活跃度差异（高/中/低）
    - 行为时间符合真实规律（晚间高峰、周末差异）
    - 漏斗转化：view → click → cart → pay
    """
    print("  [3/3] 正在生成用户行为日志表（向量化优化版）...")
    
    end_date = datetime(2024, 6, 30)
    start_date = end_date - timedelta(days=N_DAYS)
    
    # 给用户分活跃度等级
    user_ids = users_df['user_id'].values
    n_users = len(user_ids)
    
    # 活跃度权重和事件数量映射
    activity_level = np.random.choice([0, 1, 2], size=n_users, p=[0.20, 0.60, 0.20])
    activity_weights = np.array([3.5, 1.0, 0.2])[activity_level]  # high, medium, low
    
    # 漏斗比例：view > click > cart > pay，符合真实漏斗
    EVT_TYPES = np.array(['view', 'click', 'cart', 'pay'])
    EVT_WEIGHTS = np.array([0.50, 0.28, 0.14, 0.08])
    
    all_user_ids = []
    all_event_types = []
    all_timestamps = []
    all_item_ids = []
    all_category_ids = []
    all_prices = []
    all_session_ids = []
    
    session_counter = 100000
    
    # 预计算商品索引（加速采样）
    item_id_values = items_df['item_id'].values
    item_cat_values = items_df['category_name'].values
    item_price_values = items_df['price'].values
    n_items = len(items_df)
    
    for day_offset in range(N_DAYS):
        current_date = start_date + timedelta(days=day_offset)
        weekday = current_date.weekday()
        is_weekend = weekday >= 5
        
        # 当天活跃用户（向量化：每个用户根据活跃概率决定是否活跃）
        base_rate = 0.25 if not is_weekend else 0.35
        active_probs = base_rate * activity_weights
        active_probs = np.clip(active_probs, 0, 0.95)
        active_mask = np.random.random(n_users) < active_probs
        daily_active = user_ids[active_mask]
        daily_act_idx = np.where(active_mask)[0]
        
        if len(daily_active) == 0:
            continue
        
        # 当天事件总数
        target_events = int(AVG_DAILY_EVENTS * np.random.uniform(0.7, 1.3))
        if is_weekend:
            target_events = int(target_events * 1.25)
        
        # 每个活跃用户的事件数
        events_per_user = max(1, target_events // len(daily_active))
        
        for ui, uid in zip(daily_act_idx, daily_active):
            act_lvl = activity_level[ui]
            # 事件数根据活跃度调整
            base_n = max(1, int(events_per_user * np.random.uniform(0.5, 1.5)))
            if act_lvl == 0:    # high
                n_events = max(3, base_n)
            elif act_lvl == 2:  # low
                n_events = min(base_n, 5)
            else:
                n_events = base_n
            
            n_events = min(n_events, 20)  # 上限防止过多
            
            # session划分
            n_sessions = max(1, min(n_events // 3 + 1, 5))
            sess_splits = np.sort(np.random.choice(range(1, n_events), size=min(n_sessions-1, n_events-1), replace=False))
            sess_sizes = np.diff([0] + list(sess_splits) + [n_events])
            
            for sess_size in sess_sizes:
                if sess_size == 0:
                    continue
                sess_size = int(sess_size)
                sid = session_counter
                session_counter += 1
                
                # Session开始时间 - 模拟真实高峰
                r = np.random.random()
                if r < 0.45:
                    hour = np.random.choice([19, 20, 21, 22], p=[0.15, 0.40, 0.30, 0.15])
                elif r < 0.80:
                    hour = np.random.choice([14, 15, 16], p=[0.30, 0.45, 0.25])
                else:
                    hour = np.random.randint(7, 24)
                
                minute = np.random.randint(0, 60)
                second = np.random.randint(0, 60)
                sess_start = current_date.replace(hour=hour, minute=minute, second=second)
                
                # Session内时间偏移（累积）
                time_offsets = np.cumsum(np.random.exponential(scale=120, size=sess_size))
                
                # 事件类型
                if sess_size == 1:
                    evts = np.random.choice(EVT_TYPES, size=1, p=[0.7, 0.3, 0.0, 0.0])
                else:
                    evts = np.random.choice(EVT_TYPES, size=sess_size, p=EVT_WEIGHTS)
                
                # 商品采样
                item_idx = np.random.randint(0, n_items, size=sess_size)
                
                for ei in range(sess_size):
                    ts = sess_start + timedelta(seconds=float(time_offsets[ei]))
                    all_user_ids.append(uid)
                    all_event_types.append(evts[ei])
                    all_timestamps.append(ts.strftime('%Y-%m-%d %H:%M:%S'))
                    all_item_ids.append(int(item_id_values[item_idx[ei]]))
                    all_category_ids.append(str(item_cat_values[item_idx[ei]]))
                    all_prices.append(float(item_price_values[item_idx[ei]]))
                    all_session_ids.append(sid)
    
    log_df = pd.DataFrame({
        'user_id': all_user_ids,
        'event_type': all_event_types,
        'timestamp': all_timestamps,
        'item_id': all_item_ids,
        'category_id': all_category_ids,
        'price': all_prices,
        'session_id': all_session_ids
    })
    
    print(f"        行为日志生成完成：{len(log_df)}条记录")
    return log_df


def add_data_anomalies(log_df, users_df, items_df):
    """
    故意加入一些数据异常，模拟真实数据的不完美
    方便后续数据清洗环节展示
    """
    print("  [*] 添加模拟数据异常（供清洗环节使用）...")
    
    # 1. 行为日志中加一些缺失值（约0.3%）
    missing_indices = np.random.choice(
        log_df.index,
        size=int(len(log_df) * 0.003),
        replace=False
    )
    log_df.loc[missing_indices[:len(missing_indices)//3], 'price'] = np.nan
    log_df.loc[missing_indices[len(missing_indices)//3:2*len(missing_indices)//3], 'category_id'] = np.nan
    
    # 2. 加一些重复数据（约0.2%）
    dup_indices = np.random.choice(
        log_df.index,
        size=int(len(log_df) * 0.002),
        replace=False
    )
    duplicates = log_df.loc[dup_indices].copy()
    log_df = pd.concat([log_df, duplicates], ignore_index=True)
    
    # 3. 用户表中加一些缺失的年龄
    missing_age_idx = np.random.choice(
        users_df.index,
        size=int(len(users_df) * 0.005),
        replace=False
    )
    users_df.loc[missing_age_idx, 'age'] = np.nan
    
    print(f"        添加了 {len(missing_indices)} 个缺失值和 {len(dup_indices)} 条重复数据")
    return log_df, users_df, items_df


def main():
    """主入口：生成所有数据并保存为CSV"""
    print("=" * 50)
    print("电商用户行为数据 - 模拟数据生成")
    print("=" * 50)
    
    # 确保data目录存在
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 1. 生成用户表
    users_df = generate_users()
    
    # 2. 生成商品表
    items_df = generate_items()
    
    # 3. 生成行为日志
    log_df = generate_behavior_log(users_df, items_df)
    
    # 4. 添加模拟异常
    log_df, users_df, items_df = add_data_anomalies(log_df, users_df, items_df)
    
    # 5. 保存到CSV
    users_path = os.path.join(DATA_DIR, 'users.csv')
    items_path = os.path.join(DATA_DIR, 'items.csv')
    log_path = os.path.join(DATA_DIR, 'user_behavior_log.csv')
    
    users_df.to_csv(users_path, index=False, encoding='utf-8-sig')
    items_df.to_csv(items_path, index=False, encoding='utf-8-sig')
    log_df.to_csv(log_path, index=False, encoding='utf-8-sig')
    
    print("\n" + "=" * 50)
    print("数据生成完毕！文件保存在 data/ 目录：")
    print(f"  - users.csv: {len(users_df)} 条用户记录")
    print(f"  - items.csv: {len(items_df)} 条商品记录")
    print(f"  - user_behavior_log.csv: {len(log_df)} 条行为日志")
    print("=" * 50)
    
    # 展示数据预览
    print("\n--- users.csv 预览 ---")
    print(users_df.head())
    print("\n--- items.csv 预览 ---")
    print(items_df.head())
    print("\n--- user_behavior_log.csv 预览 ---")
    print(log_df.head())
    
    return users_df, items_df, log_df


if __name__ == '__main__':
    main()
