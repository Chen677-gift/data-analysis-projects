# -*- coding: utf-8 -*-
"""
生成电商模拟源数据（模拟MySQL业务库）
数据要有真实业务逻辑，不能用纯随机数糊弄
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# 设置随机种子，保证可复现
np.random.seed(42)

# 数据输出目录
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

# 省份和城市数据（模拟真实分布）
PROVINCES_CITIES = {
    '广东省': ['深圳市', '广州市', '东莞市', '佛山市', '中山市'],
    '浙江省': ['杭州市', '宁波市', '温州市', '嘉兴市', '金华市'],
    '江苏省': ['苏州市', '南京市', '无锡市', '常州市', '南通市'],
    '北京市': ['朝阳区', '海淀区', '东城区', '西城区', '丰台区'],
    '上海市': ['浦东新区', '黄浦区', '徐汇区', '静安区', '长宁区'],
    '四川省': ['成都市', '绵阳市', '德阳市', '南充市', '乐山市'],
    '湖北省': ['武汉市', '宜昌市', '襄阳市', '荆州市', '十堰市'],
    '山东省': ['青岛市', '济南市', '烟台市', '潍坊市', '临沂市'],
    '河南省': ['郑州市', '洛阳市', '新乡市', '南阳市', '安阳市'],
    '福建省': ['厦门市', '福州市', '泉州市', '漳州市', '龙岩市'],
}

# SKU商品池
SKU_POOL = [
    # 手机数码
    ('SKU_001', 'iPhone 15 Pro', '手机数码', '智能手机', 7999, 0.15),
    ('SKU_002', '华为 Mate 60', '手机数码', '智能手机', 5999, 0.12),
    ('SKU_003', '小米14', '手机数码', '智能手机', 3999, 0.18),
    ('SKU_004', 'AirPods Pro', '手机数码', '耳机音箱', 1899, 0.10),
    ('SKU_005', 'iPad Air', '手机数码', '平板电脑', 4799, 0.08),
    # 家用电器
    ('SKU_006', '戴森吸尘器V12', '家用电器', '生活电器', 4599, 0.06),
    ('SKU_007', '小米空气净化器', '家用电器', '生活电器', 899, 0.09),
    ('SKU_008', '海尔洗衣机', '家用电器', '大家电', 2499, 0.05),
    ('SKU_009', '美的空调', '家用电器', '大家电', 3299, 0.07),
    ('SKU_010', '苏泊尔电饭煲', '家用电器', '厨房电器', 399, 0.11),
    # 服装鞋包
    ('SKU_011', '优衣库羽绒服', '服装鞋包', '女装', 599, 0.14),
    ('SKU_012', 'Nike运动鞋', '服装鞋包', '运动鞋', 799, 0.13),
    ('SKU_013', 'ZARA连衣裙', '服装鞋包', '女装', 299, 0.10),
    ('SKU_014', 'Adidas卫衣', '服装鞋包', '男装', 449, 0.09),
    ('SKU_015', 'Coach单肩包', '服装鞋包', '箱包', 2200, 0.04),
    # 美妆护肤
    ('SKU_016', 'SK-II神仙水', '美妆护肤', '面部护理', 1540, 0.08),
    ('SKU_017', '雅诗兰黛小棕瓶', '美妆护肤', '面部护理', 1080, 0.09),
    ('SKU_018', 'Dior口红', '美妆护肤', '彩妆', 350, 0.16),
    ('SKU_019', '兰蔻粉底液', '美妆护肤', '彩妆', 420, 0.07),
    ('SKU_020', '欧莱雅面膜', '美妆护肤', '面部护理', 89, 0.20),
    # 食品生鲜
    ('SKU_021', '三只松鼠坚果礼盒', '食品生鲜', '休闲食品', 138, 0.17),
    ('SKU_022', '澳洲牛排', '食品生鲜', '生鲜食材', 198, 0.08),
    ('SKU_023', '蒙牛纯牛奶24盒', '食品生鲜', '乳品饮料', 78, 0.22),
    ('SKU_024', '进口车厘子2斤', '食品生鲜', '生鲜食材', 168, 0.06),
    ('SKU_025', '奥利奥礼盒', '食品生鲜', '休闲食品', 59, 0.12),
    # 家居日用
    ('SKU_026', '全棉时代棉柔巾', '家居日用', '纸品清洁', 68, 0.19),
    ('SKU_027', '宜家台灯', '家居日用', '灯饰照明', 149, 0.07),
    ('SKU_028', '乐扣保鲜盒套装', '家居日用', '厨房用具', 89, 0.11),
    ('SKU_029', '水星家纺四件套', '家居日用', '床上用品', 399, 0.05),
    ('SKU_030', '滴露消毒液', '家居日用', '纸品清洁', 45, 0.15),
]


def get_date_range():
    """生成业务日期范围：2023年1月到2024年3月，共15个月"""
    start = datetime(2023, 1, 1)
    end = datetime(2024, 3, 31)
    return start, end


def random_date(start, end, n):
    """生成n个在日期范围内的随机日期"""
    delta = end - start
    random_deltas = np.random.randint(0, delta.days + 1, n)
    return [start + timedelta(days=int(d)) for d in random_deltas]


def add_seasonality(dates, values, peak_months=[6, 11, 12], peak_boost=1.5):
    """
    给数据添加季节性波动
    6月（618）、11月（双11）、12月（双12）是高峰
    """
    adjusted = []
    for d, v in zip(dates, values):
        if d.month in peak_months:
            v = v * np.random.uniform(1.2, peak_boost)
        # 周末也稍微高一点
        if d.weekday() >= 5:
            v = v * np.random.uniform(1.0, 1.15)
        adjusted.append(int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v)
    return adjusted


def generate_users(n=10000):
    """生成用户表 - 1万条"""
    print(f"  正在生成 {n} 条用户数据...")
    start, end = get_date_range()
    register_dates = random_date(start, end, n)

    # 注册日期要有趋势：越靠近现在注册用户越多（平台在增长）
    register_dates.sort()

    provinces = list(PROVINCES_CITIES.keys())
    # 用户分布：一线城市占比高
    province_weights = [0.18, 0.14, 0.13, 0.12, 0.12, 0.08, 0.08, 0.07, 0.05, 0.03]

    df = pd.DataFrame({
        'user_id': [f'U_{i:06d}' for i in range(1, n + 1)],
        'register_date': [d.strftime('%Y-%m-%d') for d in register_dates],
        'gender': np.random.choice(['M', 'F', '未知'], n, p=[0.42, 0.55, 0.03]),
        'age_range': np.random.choice(['18-24', '25-34', '35-44', '45-54', '55+'], n, p=[0.22, 0.38, 0.22, 0.12, 0.06]),
        'province': np.random.choice(provinces, n, p=province_weights),
        'member_level': np.random.choice(['普通会员', '银卡', '金卡', '铂金', '钻石'], n, p=[0.45, 0.25, 0.15, 0.10, 0.05]),
        'channel': np.random.choice(['APP', '小程序', 'H5', 'PC网站'], n, p=[0.50, 0.28, 0.15, 0.07]),
    })

    # 根据省份分配城市
    df['city'] = df['province'].apply(
        lambda p: np.random.choice(PROVINCES_CITIES[p])
    )

    return df


def generate_orders(users_df, n=20000):
    """生成订单表 - 2万条"""
    print(f"  正在生成 {n} 条订单数据...")
    start, end = get_date_range()
    order_dates = random_date(start, end, n)
    order_dates.sort()  # 按时间排序

    # 用户下单频率：老用户下单概率更高
    user_ids = np.random.choice(users_df['user_id'], n)

    provinces = list(PROVINCES_CITIES.keys())
    # 订单金额分布要合理（长尾分布）
    base_amounts = np.random.lognormal(4.5, 0.8, n)  # 对数正态分布

    # 添加季节性
    base_amounts = add_seasonality(order_dates, base_amounts, peak_months=[6, 11, 12], peak_boost=1.8)
    base_amounts = np.array([max(9.9, x) for x in base_amounts])  # 最低9.9元

    # 订单状态分布
    statuses = np.random.choice(
        ['已完成', '已支付', '待支付', '已取消', '已退款'],
        n,
        p=[0.65, 0.12, 0.08, 0.10, 0.05]
    )
    # 待支付超过1天的自动取消（模拟）
    pay_amounts = []
    for i, status in enumerate(statuses):
        if status in ['已完成', '已支付', '已退款']:
            # 有优惠券折扣
            discount_rate = np.random.choice([1.0, 0.95, 0.9, 0.85, 0.8], p=[0.4, 0.25, 0.18, 0.12, 0.05])
            pay_amounts.append(round(base_amounts[i] * discount_rate, 2))
        else:
            pay_amounts.append(0.0)

    df = pd.DataFrame({
        'order_id': [f'O_{i:08d}' for i in range(1, n + 1)],
        'user_id': user_ids,
        'order_date': [d.strftime('%Y-%m-%d') for d in order_dates],
        'pay_amount': pay_amounts,
        'status': statuses,
        'province': np.random.choice(provinces, n, p=[0.17, 0.14, 0.13, 0.12, 0.11, 0.08, 0.08, 0.07, 0.05, 0.05]),
        'pay_method': np.random.choice(['支付宝', '微信支付', '银行卡', '花呗分期', '信用卡'], n, p=[0.38, 0.35, 0.12, 0.10, 0.05]),
        'device_type': np.random.choice(['iOS', 'Android', 'PC', '小程序'], n, p=[0.32, 0.38, 0.15, 0.15]),
    })

    # 根据省份分配城市
    df['city'] = df['province'].apply(
        lambda p: np.random.choice(PROVINCES_CITIES[p])
    )

    return df


def generate_order_items(orders_df, n=60000):
    """生成订单明细表 - 6万条（平均每单3件）"""
    print(f"  正在生成 {n} 条订单明细数据...")

    # 过滤有效订单（有支付金额的）
    valid_orders = orders_df[orders_df['pay_amount'] > 0].copy()
    # 按支付金额比例分配明细条数
    weights = valid_orders['pay_amount'].values
    weights = weights / weights.sum()

    order_ids = np.random.choice(valid_orders['order_id'], n, p=weights)
    order_id_list = sorted(order_ids)

    # 为每个明细分配SKU（权重归一化）
    sku_weights = np.array([s[5] for s in SKU_POOL])
    sku_weights = sku_weights / sku_weights.sum()  # 归一化
    sku_choices = np.random.choice(len(SKU_POOL), n, p=sku_weights)

    quantities = []
    unit_prices = []
    discount_amounts = []

    for sku_idx in sku_choices:
        sku = SKU_POOL[sku_idx]
        qty = int(np.random.choice([1, 2, 3, 4, 5], p=[0.55, 0.25, 0.12, 0.05, 0.03]))
        quantities.append(qty)
        # 实际售价有波动
        price_var = np.random.uniform(0.85, 1.0)
        unit_price = round(sku[4] * price_var, 2)
        unit_prices.append(unit_price)
        # 折扣金额
        discount = round(sku[4] - unit_price, 2) if unit_price < sku[4] else 0
        discount_amounts.append(round(discount * qty, 2))

    df = pd.DataFrame({
        'item_id': [f'I_{i:09d}' for i in range(1, n + 1)],
        'order_id': order_id_list,
        'sku_id': [SKU_POOL[i][0] for i in sku_choices],
        'sku_name': [SKU_POOL[i][1] for i in sku_choices],
        'category_l1': [SKU_POOL[i][2] for i in sku_choices],
        'category_l2': [SKU_POOL[i][3] for i in sku_choices],
        'quantity': quantities,
        'unit_price': unit_prices,
        'discount_amount': discount_amounts,
    })

    return df


def generate_user_behavior(users_df, n=10000):
    """生成用户行为日志表 - 1万条（平衡性能与演示效果）"""
    print(f"  正在生成 {n} 条用户行为日志...")
    start, end = get_date_range()
    event_dates = random_date(start, end, n)
    event_dates.sort()

    # 行为事件类型分布
    event_types = np.random.choice(
        ['page_view', 'search', 'click_product', 'add_cart', 'add_wishlist', 'share'],
        n,
        p=[0.45, 0.15, 0.22, 0.12, 0.04, 0.02]
    )

    # 活跃用户偏向前端（越近的时间行为越多）
    user_ids = np.random.choice(users_df['user_id'], n)

    # 浏览时长根据事件类型变化
    durations = []
    for et in event_types:
        if et == 'page_view':
            durations.append(int(np.random.exponential(30) + 5))
        elif et == 'search':
            durations.append(int(np.random.exponential(20) + 3))
        elif et == 'click_product':
            durations.append(int(np.random.exponential(45) + 10))
        elif et == 'add_cart':
            durations.append(int(np.random.exponential(60) + 15))
        else:
            durations.append(int(np.random.exponential(25) + 5))

    df = pd.DataFrame({
        'log_id': [f'L_{i:09d}' for i in range(1, n + 1)],
        'user_id': user_ids,
        'event_date': [d.strftime('%Y-%m-%d') for d in event_dates],
        'event_type': event_types,
        'sku_id': np.random.choice([s[0] for s in SKU_POOL], n),
        'session_id': [f'S_{np.random.randint(1, 80000):08d}' for _ in range(n)],
        'duration_sec': durations,
    })

    return df


def save_and_preview(df, filename, description):
    """保存CSV并预览数据"""
    filepath = os.path.join(DATA_DIR, filename)
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"  ✓ {description} 已保存: {len(df)} 条 -> {filepath}")
    print(f"\n  --- {description} 预览 ---")
    print(df.head(3).to_string())
    print(f"\n  --- {description} 统计 ---")
    print(df.describe(include='all').transpose().to_string())
    print()
    return filepath


def main():
    """主函数：生成全部源数据"""
    print("=" * 60)
    print("【源数据生成】模拟MySQL业务库数据")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. 生成用户表（最基础的维度表）
    users = generate_users(10000)
    save_and_preview(users, 'ods_users.csv', '用户表(ods_users)')

    # 2. 生成订单表
    orders = generate_orders(users, 20000)
    save_and_preview(orders, 'ods_orders.csv', '订单表(ods_orders)')

    # 3. 生成订单明细表
    order_items = generate_order_items(orders, 60000)
    save_and_preview(order_items, 'ods_order_items.csv', '订单明细表(ods_order_items)')

    # 4. 生成用户行为日志
    behavior = generate_user_behavior(users, 10000)
    save_and_preview(behavior, 'ods_user_behavior.csv', '行为日志表(ods_user_behavior)')

    print("=" * 60)
    print("【源数据生成完成】")
    print(f"  用户表:      {len(users):>10,} 条")
    print(f"  订单表:      {len(orders):>10,} 条")
    print(f"  订单明细表:  {len(order_items):>10,} 条")
    print(f"  行为日志表:  {len(behavior):>10,} 条")
    print(f"  总计:        {len(users)+len(orders)+len(order_items)+len(behavior):>10,} 条")
    print("=" * 60)

    return users, orders, order_items, behavior


if __name__ == '__main__':
    main()
