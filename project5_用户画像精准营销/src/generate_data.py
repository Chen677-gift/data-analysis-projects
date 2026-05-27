"""
数据生成模块 - 模拟近1年电商数据
我设计这个数据生成器的时候，核心思路是让数据能体现出4类用户的差异
高价值用户：高频、高金额、近期有购买
潜力用户：中频、近期活跃、金额还行
沉睡用户：以前买过但很久没来了
流失风险用户：低频、低金额、只买了几次
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# 随机种子固定，保证可复现
np.random.seed(42)

# ============ 配置参数 ============
N_USERS = 5000          # 用户总数
N_ORDERS = 30000        # 订单总数
N_BEHAVIORS = 100000    # 行为日志总数

START_DATE = datetime(2023, 6, 1)
END_DATE = datetime(2024, 5, 31)

# 四类用户比例（这个比例会影响最终K-Means的聚类效果）
SEGMENT_RATIOS = {
    'VIP': 0.15,        # 高价值用户 15%
    'Growth': 0.30,     # 潜力用户 30%
    'Dormant': 0.25,    # 沉睡用户 25%
    'Risk': 0.30        # 流失风险用户 30%
}

# 商品品类
CATEGORIES = ['数码电子', '服装配饰', '食品饮料', '家居日用', '美妆护肤', '运动户外', '图书文具']

# 支付方式
PAYMENT_METHODS = ['支付宝', '微信支付', '信用卡', '花呗分期', '银联卡']

# 营销渠道
CHANNELS = ['自然搜索', '社交媒体', '广告投放', '朋友推荐', 'APP推送', '短信营销']

# 设备偏好
DEVICES = ['iPhone', 'Android', 'PC端', 'iPad', '小程序']

# 城市等级
CITY_TIERS = ['一线城市', '二线城市', '三线城市', '四线及以下']

# 行为类型
EVENT_TYPES = ['browse', 'search', 'cart', 'wishlist', 'share']


def random_date(start, end, n):
    """生成n个在[start, end]之间的随机日期"""
    delta = (end - start).days
    days = np.random.randint(0, delta + 1, size=n)
    return [start + timedelta(days=int(d)) for d in days]


def generate_users():
    """
    生成5000个用户的基础信息
    每个用户会有一个隐含的用户类型标签，后续数据生成依赖这个标签
    """
    print("[数据生成] 开始生成用户基础信息...")
    
    n = N_USERS
    # 确定每个用户的类型
    segment_types = []
    for seg, ratio in SEGMENT_RATIOS.items():
        segment_types.extend([seg] * int(n * ratio))
    # 补齐
    while len(segment_types) < n:
        segment_types.append('Risk')
    segment_types = segment_types[:n]
    np.random.shuffle(segment_types)
    
    users = pd.DataFrame({
        'user_id': range(10001, 10001 + n),
        'register_date': random_date(START_DATE - timedelta(days=365), END_DATE, n),
        'gender': np.random.choice(['男', '女'], n, p=[0.45, 0.55]),
        'age': np.clip(np.random.normal(30, 10, n).astype(int), 18, 60),
        'city_tier': np.random.choice(CITY_TIERS, n, p=[0.25, 0.30, 0.30, 0.15]),
        'channel': np.random.choice(CHANNELS, n),
        'device_pref': np.random.choice(DEVICES, n, p=[0.35, 0.30, 0.20, 0.10, 0.05]),
        '_segment': segment_types  # 隐含标签，不出现在最终CSV中
    })
    
    print(f"[数据生成] 用户数据: {len(users)} 行, 字段: {list(users.columns[:-1])}")
    return users


def generate_orders(users_df):
    """
    生成3万条订单数据
    核心设计：不同用户类型的购买行为完全不同
    """
    print("[数据生成] 开始生成订单数据...")
    
    orders = []
    segment_params = {
        'VIP': {
            'order_lambda': 10,       # 一年平均10单
            'amount_mean': 320,       # 高客单价
            'amount_std': 200,        # 大方差增加与Growth重叠
            'quantity_lambda': 2.5,
            'recency_bias': 0.75,
            'return_rate': 0.06
        },
        'Growth': {
            'order_lambda': 6,
            'amount_mean': 180,
            'amount_std': 120,        # 大方差增加与VIP重叠
            'quantity_lambda': 1.8,
            'recency_bias': 0.65,
            'return_rate': 0.09
        },
        'Dormant': {
            'order_lambda': 3,
            'amount_mean': 120,
            'amount_std': 80,
            'quantity_lambda': 1.5,
            'recency_bias': 0.2,       # 订单集中在早期（沉睡特征）
            'return_rate': 0.12
        },
        'Risk': {
            'order_lambda': 1.5,
            'amount_mean': 85,
            'amount_std': 50,
            'quantity_lambda': 1.2,
            'recency_bias': 0.3,
            'return_rate': 0.17
        }
    }
    
    order_id = 100001
    
    for _, user in users_df.iterrows():
        uid = user['user_id']
        seg = user['_segment']
        params = segment_params[seg]
        
        # 决定这个用户一年买几次（泊松分布）
        n_orders = np.random.poisson(params['order_lambda'])
        n_orders = max(1, min(n_orders, 50))  # 至少1单，最多50单
        
        # 生成订单日期 - 根据用户类型调整时间分布
        if seg == 'VIP':
            # VIP的订单集中在最近
            weights = np.linspace(0.3, 1.0, 365)
        elif seg == 'Growth':
            weights = np.linspace(0.4, 1.0, 365)
        elif seg == 'Dormant':
            # 沉睡用户的订单集中在注册后的前3个月
            weights = np.concatenate([np.ones(90) * 0.8, np.ones(90) * 0.4, np.linspace(0.3, 0.1, 185)])
        else:
            # 流失风险用户稀疏分布
            weights = np.ones(365) * 0.5
        
        weights = weights / weights.sum()
        days_offsets = np.random.choice(range(365), size=n_orders, p=weights)
        order_dates = sorted([START_DATE + timedelta(days=int(d)) for d in days_offsets])
        
        for od in order_dates:
            # 生成订单金额（对数正态分布更接近真实）
            amount = max(15, np.random.lognormal(np.log(params['amount_mean']), 0.4))
            quantity = max(1, np.random.poisson(params['quantity_lambda']))
            
            # 品类偏好（不同人群偏好不同品类）
            if seg == 'VIP':
                cat_probs = [0.25, 0.15, 0.10, 0.15, 0.20, 0.10, 0.05]
            elif seg == 'Growth':
                cat_probs = [0.15, 0.20, 0.15, 0.15, 0.15, 0.10, 0.10]
            else:
                cat_probs = [0.10, 0.20, 0.25, 0.20, 0.10, 0.05, 0.10]
            
            category = np.random.choice(CATEGORIES, p=cat_probs)
            
            # 支付方式
            if seg == 'VIP':
                pay_probs = [0.30, 0.25, 0.25, 0.15, 0.05]
            else:
                pay_probs = [0.35, 0.35, 0.10, 0.15, 0.05]
            
            payment = np.random.choice(PAYMENT_METHODS, p=pay_probs)
            
            # 是否使用折扣
            discount_used = np.random.choice([0, 1], p=[0.4, 0.6]) if seg != 'VIP' else np.random.choice([0, 1], p=[0.6, 0.4])
            
            # 是否退货
            is_returned = 1 if np.random.random() < params['return_rate'] else 0
            
            orders.append({
                'order_id': order_id,
                'user_id': uid,
                'order_date': od.strftime('%Y-%m-%d'),
                'amount': round(amount, 2),
                'quantity': quantity,
                'category': category,
                'payment_method': payment,
                'discount_used': discount_used,
                'is_returned': is_returned
            })
            order_id += 1
    
    orders_df = pd.DataFrame(orders)
    print(f"[数据生成] 订单数据: {len(orders_df)} 行")
    print(f"[数据生成] 平均每用户订单数: {len(orders_df) / N_USERS:.1f}")
    return orders_df


def generate_user_behavior(users_df):
    """
    生成10万条用户行为日志
    核心设计：VIP用户行为活跃，流失风险用户几乎不活跃
    """
    print("[数据生成] 开始生成用户行为数据...")
    
    behaviors = []
    segment_behavior_params = {
        'VIP': {
            'n_events_lambda': 35,    # 事件数量多
            'duration_mean': 180,      # 停留时间长
            'browse_ratio': 0.40,     # 浏览
            'search_ratio': 0.20,     # 搜索
            'cart_ratio': 0.20,       # 加购
            'wishlist_ratio': 0.10,   # 收藏
            'share_ratio': 0.10       # 分享
        },
        'Growth': {
            'n_events_lambda': 20,
            'duration_mean': 120,
            'browse_ratio': 0.45,
            'search_ratio': 0.25,
            'cart_ratio': 0.15,
            'wishlist_ratio': 0.10,
            'share_ratio': 0.05
        },
        'Dormant': {
            'n_events_lambda': 8,
            'duration_mean': 60,
            'browse_ratio': 0.55,
            'search_ratio': 0.20,
            'cart_ratio': 0.10,
            'wishlist_ratio': 0.10,
            'share_ratio': 0.05
        },
        'Risk': {
            'n_events_lambda': 4,
            'duration_mean': 40,
            'browse_ratio': 0.60,
            'search_ratio': 0.20,
            'cart_ratio': 0.10,
            'wishlist_ratio': 0.05,
            'share_ratio': 0.05
        }
    }
    
    for _, user in users_df.iterrows():
        uid = user['user_id']
        seg = user['_segment']
        params = segment_behavior_params[seg]
        
        n_events = np.random.poisson(params['n_events_lambda'])
        n_events = max(1, min(n_events, 80))
        
        # 行为日期分布
        if seg in ['VIP', 'Growth']:
            weights = np.linspace(0.2, 1.0, 365)
        else:
            weights = np.ones(365)
        weights = weights / weights.sum()
        
        days_offsets = np.random.choice(range(365), size=n_events, p=weights)
        event_dates = [START_DATE + timedelta(days=int(d)) for d in days_offsets]
        
        for ed in event_dates:
            # 事件类型
            event_type = np.random.choice(
                EVENT_TYPES,
                p=[params['browse_ratio'], params['search_ratio'],
                   params['cart_ratio'], params['wishlist_ratio'], params['share_ratio']]
            )
            
            # 停留时间
            duration = max(5, int(np.random.exponential(params['duration_mean'])))
            
            # 品类
            category = np.random.choice(CATEGORIES)
            
            behaviors.append({
                'user_id': uid,
                'event_date': ed.strftime('%Y-%m-%d'),
                'event_type': event_type,
                'category': category,
                'duration_sec': duration
            })
    
    behavior_df = pd.DataFrame(behaviors)
    print(f"[数据生成] 行为数据: {len(behavior_df)} 行")
    return behavior_df


def save_data(users_df, orders_df, behavior_df, output_dir):
    """保存数据到CSV文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存用户数据（去掉隐含标签列）
    users_public = users_df.drop(columns=['_segment'])
    users_public.to_csv(os.path.join(output_dir, 'users.csv'), index=False, encoding='utf-8-sig')
    
    orders_df.to_csv(os.path.join(output_dir, 'orders.csv'), index=False, encoding='utf-8-sig')
    behavior_df.to_csv(os.path.join(output_dir, 'user_behavior.csv'), index=False, encoding='utf-8-sig')
    
    # 打印数据概览
    print("\n" + "="*50)
    print("数据集概览")
    print("="*50)
    
    print("\n--- users.csv (用户基础信息) ---")
    print(users_public.head(3).to_string(index=False))
    print(f"\n形状: {users_public.shape}")
    print(users_public.describe().to_string())
    
    print("\n--- orders.csv (订单数据) ---")
    print(orders_df.head(3).to_string(index=False))
    print(f"\n形状: {orders_df.shape}")
    print(orders_df[['amount', 'quantity']].describe().to_string())
    
    print("\n--- user_behavior.csv (行为数据) ---")
    print(behavior_df.head(3).to_string(index=False))
    print(f"\n形状: {behavior_df.shape}")
    print(behavior_df[['duration_sec']].describe().to_string())


def generate_all_data(output_dir):
    """一键生成所有数据"""
    print("="*50)
    print("项目5: 用户画像与精准营销 - 数据生成")
    print("="*50)
    
    users_df = generate_users()
    orders_df = generate_orders(users_df)
    behavior_df = generate_user_behavior(users_df)
    
    save_data(users_df, orders_df, behavior_df, output_dir)
    
    # 返回带隐含标签的用户数据，供后续模块使用
    return users_df, orders_df, behavior_df


if __name__ == '__main__':
    generate_all_data('../data')
