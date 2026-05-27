"""
特征工程模块 - 构造RFM+行为偏好20+维标签体系
这个模块是我花时间最多的部分，因为特征设计直接决定聚类效果
我对比了向量化写法和循环写法，pandas向量化确实快很多
"""

import pandas as pd
import numpy as np
import time
import os


class FeatureEngineer:
    """特征工程类：从原始数据构造20+维用户标签"""
    
    def __init__(self, data_dir):
        print("[特征工程] 加载原始数据...")
        self.orders = pd.read_csv(os.path.join(data_dir, 'orders.csv'))
        self.users = pd.read_csv(os.path.join(data_dir, 'users.csv'))
        self.behavior = pd.read_csv(os.path.join(data_dir, 'user_behavior.csv'))
        
        # 日期转datetime
        self.orders['order_date'] = pd.to_datetime(self.orders['order_date'])
        self.behavior['event_date'] = pd.to_datetime(self.behavior['event_date'])
        self.users['register_date'] = pd.to_datetime(self.users['register_date'])
        
        # 分析截止日期（模拟今天是2024-06-01）
        self.analysis_date = pd.Timestamp('2024-06-01')
        
        print(f"  订单数据: {len(self.orders)} 行")
        print(f"  用户数据: {len(self.users)} 行")
        print(f"  行为数据: {len(self.behavior)} 行")
    
    # ==================== R部分：最近消费特征 ====================
    def calc_recency_features(self):
        """计算最近消费相关特征（R部分）"""
        print("[特征工程] 1/6 计算Recency特征...")
        
        # 每个用户最近一次消费日期
        recency = self.orders.groupby('user_id')['order_date'].max().reset_index()
        recency.columns = ['user_id', 'last_order_date']
        recency['recency_days'] = (self.analysis_date - recency['last_order_date']).dt.days
        
        # 最早消费日期
        first_order = self.orders.groupby('user_id')['order_date'].min().reset_index()
        first_order.columns = ['user_id', 'first_order_date']
        
        # 消费天数跨度
        order_span = self.orders.groupby('user_id').agg(
            order_span_days=('order_date', lambda x: (x.max() - x.min()).days)
        ).reset_index()
        order_span['order_span_days'] = order_span['order_span_days'].clip(lower=0)
        
        features = recency.merge(first_order, on='user_id', how='left')
        features = features.merge(order_span, on='user_id', how='left')
        
        print(f"  Recency特征: recency_days, last_order_date, first_order_date, order_span_days")
        return features
    
    # ==================== F部分：消费频次特征 ====================
    def calc_frequency_features(self):
        """计算消费频次相关特征（F部分）"""
        print("[特征工程] 2/6 计算Frequency特征...")
        
        freq = self.orders.groupby('user_id').agg(
            total_orders=('order_id', 'count'),           # 总订单数
            total_quantity=('quantity', 'sum'),            # 总购买件数
        ).reset_index()
        
        # 计算月均订单数和月均消费金额（需要知道消费月数）
        monthly_stats = self.orders.copy()
        monthly_stats['order_month'] = monthly_stats['order_date'].dt.to_period('M')
        monthly_orders = monthly_stats.groupby(['user_id', 'order_month']).size().reset_index(name='monthly_order_count')
        monthly_amount = monthly_stats.groupby(['user_id', 'order_month'])['amount'].sum().reset_index(name='monthly_amount')
        
        avg_monthly = monthly_orders.groupby('user_id')['monthly_order_count'].mean().reset_index()
        avg_monthly.columns = ['user_id', 'avg_monthly_orders']
        
        avg_monthly_amount = monthly_amount.groupby('user_id')['monthly_amount'].mean().reset_index()
        avg_monthly_amount.columns = ['user_id', 'avg_monthly_amount']
        
        features = freq.merge(avg_monthly, on='user_id', how='left')
        features = features.merge(avg_monthly_amount, on='user_id', how='left')
        
        # 填充缺失值（没有月消费记录的设为0）
        features['avg_monthly_orders'] = features['avg_monthly_orders'].fillna(0)
        features['avg_monthly_amount'] = features['avg_monthly_amount'].fillna(0)
        
        print(f"  Frequency特征: total_orders, total_quantity, avg_monthly_orders, avg_monthly_amount")
        return features
    
    # ==================== M部分：消费金额特征 ====================
    def calc_monetary_features(self):
        """计算消费金额相关特征（M部分）"""
        print("[特征工程] 3/6 计算Monetary特征...")
        
        monetary = self.orders.groupby('user_id').agg(
            total_amount=('amount', 'sum'),           # 累计消费金额
            avg_order_amount=('amount', 'mean'),      # 客单价
            max_order_amount=('amount', 'max'),       # 最大单笔消费
            min_order_amount=('amount', 'min'),       # 最小单笔消费
        ).reset_index()
        
        # 消费金额标准差（反映消费能力波动）
        amount_std = self.orders.groupby('user_id')['amount'].std().reset_index()
        amount_std.columns = ['user_id', 'amount_std']
        amount_std['amount_std'] = amount_std['amount_std'].fillna(0)
        
        features = monetary.merge(amount_std, on='user_id', how='left')
        
        print(f"  Monetary特征: total_amount, avg_order_amount, max_order_amount, min_order_amount, amount_std")
        return features
    
    # ==================== 行为偏好特征 ====================
    def calc_behavior_features(self):
        """计算行为偏好特征"""
        print("[特征工程] 4/6 计算行为偏好特征...")
        
        # 品类偏好（购买最多的品类）
        fav_category = self.orders.groupby(['user_id', 'category']).size().reset_index(name='cat_count')
        fav_category = fav_category.loc[fav_category.groupby('user_id')['cat_count'].idxmax()]
        fav_category = fav_category[['user_id', 'category']].rename(columns={'category': 'fav_purchase_category'})
        
        # 支付方式偏好（使用最多的支付方式）
        fav_payment = self.orders.groupby(['user_id', 'payment_method']).size().reset_index(name='pay_count')
        fav_payment = fav_payment.loc[fav_payment.groupby('user_id')['pay_count'].idxmax()]
        fav_payment = fav_payment[['user_id', 'payment_method']].rename(columns={'payment_method': 'fav_payment_method'})
        
        # 折扣敏感度（使用折扣的订单比例）
        discount_rate = self.orders.groupby('user_id')['discount_used'].mean().reset_index()
        discount_rate.columns = ['user_id', 'discount_sensitivity']
        
        # 退货率
        return_rate = self.orders.groupby('user_id')['is_returned'].mean().reset_index()
        return_rate.columns = ['user_id', 'return_rate']
        
        # 行为统计特征
        behavior_stats = self.behavior.groupby('user_id').agg(
            total_events=('event_type', 'count'),           # 总行为数
            total_browse=('event_type', lambda x: (x == 'browse').sum()),
            total_search=('event_type', lambda x: (x == 'search').sum()),
            total_cart=('event_type', lambda x: (x == 'cart').sum()),
            total_wishlist=('event_type', lambda x: (x == 'wishlist').sum()),
            total_share=('event_type', lambda x: (x == 'share').sum()),
            avg_duration=('duration_sec', 'mean'),          # 平均停留时间
            total_duration=('duration_sec', 'sum'),         # 总停留时间
        ).reset_index()
        
        # 月均行为次数
        monthly_behavior = self.behavior.copy()
        monthly_behavior['event_month'] = monthly_behavior['event_date'].dt.to_period('M')
        monthly_events = monthly_behavior.groupby(['user_id', 'event_month']).size().reset_index(name='monthly_events')
        avg_monthly_behavior = monthly_events.groupby('user_id')['monthly_events'].mean().reset_index()
        avg_monthly_behavior.columns = ['user_id', 'avg_monthly_behavior']
        
        # 品类浏览偏好
        fav_browse_cat = self.behavior.groupby(['user_id', 'category']).size().reset_index(name='browse_cat_count')
        fav_browse_cat = fav_browse_cat.loc[fav_browse_cat.groupby('user_id')['browse_cat_count'].idxmax()]
        fav_browse_cat = fav_browse_cat[['user_id', 'category']].rename(columns={'category': 'fav_browse_category'})
        
        features = fav_category.merge(fav_payment, on='user_id', how='left')
        features = features.merge(discount_rate, on='user_id', how='left')
        features = features.merge(return_rate, on='user_id', how='left')
        features = features.merge(behavior_stats, on='user_id', how='left')
        features = features.merge(avg_monthly_behavior, on='user_id', how='left')
        features = features.merge(fav_browse_cat, on='user_id', how='left')
        
        # 填充缺失值
        features['avg_monthly_behavior'] = features['avg_monthly_behavior'].fillna(0)
        features['avg_duration'] = features['avg_duration'].fillna(0)
        features['total_duration'] = features['total_duration'].fillna(0)
        for col in ['total_events', 'total_browse', 'total_search', 'total_cart', 'total_wishlist', 'total_share']:
            features[col] = features[col].fillna(0)
        
        print(f"  行为偏好特征: fav_purchase_category, fav_payment_method, discount_sensitivity,")
        print(f"    return_rate, total_events~total_share, avg_duration, avg_monthly_behavior,")
        print(f"    fav_browse_category")
        return features
    
    # ==================== 交互转化率特征 ====================
    def calc_conversion_features(self):
        """计算交互转化率特征"""
        print("[特征工程] 5/6 计算转化率特征...")
        
        features = self.users[['user_id']].copy()
        
        # 消费/浏览转化率 = 总订单数 / 总浏览次数
        order_counts = self.orders.groupby('user_id').size().reset_index(name='order_count')
        browse_counts = self.behavior[self.behavior['event_type'] == 'browse'].groupby('user_id').size().reset_index(name='browse_count')
        
        features = features.merge(order_counts, on='user_id', how='left')
        features = features.merge(browse_counts, on='user_id', how='left')
        features['order_count'] = features['order_count'].fillna(0)
        features['browse_count'] = features['browse_count'].fillna(0)
        features['purchase_browse_ratio'] = (features['order_count'] / features['browse_count'].clip(lower=1)).clip(upper=1.0)
        
        # 加购/下单转化率
        cart_counts = self.behavior[self.behavior['event_type'] == 'cart'].groupby('user_id').size().reset_index(name='cart_count')
        features = features.merge(cart_counts, on='user_id', how='left')
        features['cart_count'] = features['cart_count'].fillna(0)
        features['cart_order_ratio'] = (features['order_count'] / features['cart_count'].clip(lower=1)).clip(upper=2.0)
        
        features = features[['user_id', 'purchase_browse_ratio', 'cart_order_ratio']]
        
        print(f"  转化率特征: purchase_browse_ratio, cart_order_ratio")
        return features
    
    # ==================== 人口统计特征 ====================
    def calc_demographic_features(self):
        """计算人口统计特征"""
        print("[特征工程] 6/6 计算人口统计特征...")
        
        features = self.users[['user_id', 'gender', 'age', 'city_tier', 'channel', 'device_pref', 'register_date']].copy()
        
        # 年龄段
        features['age_group'] = pd.cut(features['age'], 
                                        bins=[0, 25, 35, 45, 100], 
                                        labels=['18-25岁', '26-35岁', '36-45岁', '46岁以上'])
        
        # 注册时长（天）
        features['register_days'] = (self.analysis_date - features['register_date']).dt.days
        
        # 城市等级数字化
        city_tier_map = {'一线城市': 1, '二线城市': 2, '三线城市': 3, '四线及以下': 4}
        features['city_tier_num'] = features['city_tier'].map(city_tier_map)
        
        # 性别数字化
        features['gender_num'] = features['gender'].map({'男': 1, '女': 0})
        
        print(f"  人口统计特征: age_group, register_days, city_tier_num, gender_num")
        return features
    
    # ==================== 合并所有特征 ====================
    def build_feature_matrix(self):
        """构建完整的特征矩阵（20+维）"""
        print("\n" + "="*50)
        print("构建20+维用户特征标签体系")
        print("="*50)
        
        recency = self.calc_recency_features()
        frequency = self.calc_frequency_features()
        monetary = self.calc_monetary_features()
        behavior = self.calc_behavior_features()
        conversion = self.calc_conversion_features()
        demo = self.calc_demographic_features()
        
        # 逐步合并
        features = recency.merge(frequency, on='user_id', how='left')
        features = features.merge(monetary, on='user_id', how='left')
        features = features.merge(behavior, on='user_id', how='left')
        features = features.merge(conversion, on='user_id', how='left')
        features = features.merge(demo, on='user_id', how='left')
        
        # 填充缺失值（先处理category类型）
        for col in features.columns:
            if features[col].dtype.name == 'category':
                features[col] = features[col].astype(str).replace('nan', '未知').fillna('未知')
            else:
                features[col] = features[col].fillna(0)
        
        # 选择核心特征列
        self.feature_cols = [
            # RFM核心
            'recency_days',                    # R: 最近一次消费间隔
            'total_orders',                     # F: 总订单数
            'avg_monthly_orders',               # F: 月均订单数
            'total_amount',                     # M: 累计消费金额
            'avg_order_amount',                 # M: 客单价
            'max_order_amount',                 # M: 最大单笔消费
            'amount_std',                       # M: 消费金额波动
            
            # 行为特征
            'total_events',                     # 总行为事件数
            'avg_monthly_behavior',             # 月均行为次数
            'total_browse',                     # 总浏览次数
            'total_cart',                       # 总加购次数
            'total_share',                      # 总分享次数
            'avg_duration',                     # 平均停留时间
            
            # 偏好特征
            'discount_sensitivity',             # 折扣敏感度
            'return_rate',                      # 退货率
            
            # 转化率
            'purchase_browse_ratio',            # 消费/浏览转化率
            'cart_order_ratio',                 # 加购/下单转化率
            
            # 人口统计
            'age',                              # 年龄
            'register_days',                    # 注册时长
            'city_tier_num',                    # 城市等级
            'gender_num',                       # 性别
            'total_quantity',                   # 总购买件数
        ]
        
        # 构造数值特征矩阵
        self.numeric_features = features[['user_id'] + self.feature_cols].copy()
        
        # 对数变换（处理右偏分布，这对K-Means很重要）
        skewed_cols = ['total_amount', 'avg_order_amount', 'max_order_amount', 
                        'total_orders', 'total_events', 'avg_monthly_behavior',
                        'total_browse', 'total_cart', 'total_quantity']
        for col in skewed_cols:
            self.numeric_features[f'{col}_log'] = np.log1p(self.numeric_features[col])
        
        # 记录特征名称
        self.log_feature_cols = [f'{c}_log' if c in skewed_cols else c 
                                   for c in self.feature_cols]
        
        print(f"\n[特征工程] 特征矩阵构建完成!")
        print(f"  总用户数: {len(self.numeric_features)}")
        print(f"  数值特征维度: {len(self.feature_cols)} 维")
        print(f"  对数变换后特征维度: {len(self.log_feature_cols)} 维")
        print(f"\n特征列表:")
        for i, col in enumerate(self.feature_cols, 1):
            print(f"  {i:2d}. {col}")
        
        return self.numeric_features, features
    
    # ==================== 向量化 vs 循环 性能对比 ====================
    def vectorization_comparison(self):
        """对比向量化写法和循环写法的性能差异"""
        print("\n" + "="*50)
        print("向量化 vs 循环写法 性能对比")
        print("="*50)
        
        # 准备测试数据
        test_data = self.orders.copy()
        n_iterations = 5
        
        # ===== 测试1: 计算每个用户的累计消费金额 =====
        print("\n--- 测试1: 计算每个用户的累计消费金额 ---")
        
        # 向量化写法
        def vectorized_sum():
            return test_data.groupby('user_id')['amount'].sum().reset_index()
        
        # 循环写法（模拟）
        def loop_sum():
            result = {}
            for _, row in test_data.iterrows():
                uid = row['user_id']
                if uid not in result:
                    result[uid] = 0
                result[uid] += row['amount']
            return pd.DataFrame(list(result.items()), columns=['user_id', 'amount'])
        
        t1 = timeit_avg(vectorized_sum, n_iterations)
        t2 = timeit_avg(loop_sum, max(1, n_iterations // 3))  # 循环太慢，减少迭代次数
        
        print(f"  向量化写法: {t1:.4f}秒")
        print(f"  循环写法: {t2:.4f}秒")
        print(f"  提速倍数: {t2/t1:.1f}x")
        speedup1 = t2 / t1
        
        # ===== 测试2: 计算每个用户的订单数量 =====
        print("\n--- 测试2: 计算每个用户的订单数量 ---")
        
        def vectorized_count():
            return test_data.groupby('user_id').size().reset_index(name='order_count')
        
        def loop_count():
            result = {}
            for uid in test_data['user_id']:
                result[uid] = result.get(uid, 0) + 1
            return pd.DataFrame(list(result.items()), columns=['user_id', 'order_count'])
        
        t1 = timeit_avg(vectorized_count, n_iterations)
        t2 = timeit_avg(loop_count, max(1, n_iterations // 3))
        
        print(f"  向量化写法: {t1:.4f}秒")
        print(f"  循环写法: {t2:.4f}秒")
        print(f"  提速倍数: {t2/t1:.1f}x")
        speedup2 = t2 / t1
        
        # ===== 测试3: 复杂条件筛选 =====
        print("\n--- 测试3: 筛选高金额且使用折扣的订单 ---")
        
        def vectorized_filter():
            return test_data[(test_data['amount'] > 200) & (test_data['discount_used'] == 1)]
        
        def loop_filter():
            result = []
            for _, row in test_data.iterrows():
                if row['amount'] > 200 and row['discount_used'] == 1:
                    result.append(row)
            return pd.DataFrame(result)
        
        t1 = timeit_avg(vectorized_filter, n_iterations)
        t2 = timeit_avg(loop_filter, max(1, n_iterations // 3))
        
        print(f"  向量化写法: {t1:.4f}秒")
        print(f"  循环写法: {t2:.4f}秒")
        print(f"  提速倍数: {t2/t1:.1f}x")
        speedup3 = t2 / t1
        
        avg_speedup = np.mean([speedup1, speedup2, speedup3])
        print(f"\n[性能对比] 平均提速倍数: {avg_speedup:.1f}x")
        print(f"[性能对比] 结论: pandas向量化运算比循环写法快约 {avg_speedup:.0f} 倍")
        
        return {
            'test1': speedup1,
            'test2': speedup2,
            'test3': speedup3,
            'avg_speedup': avg_speedup
        }


def timeit_avg(func, n_runs):
    """运行n次取平均时间"""
    times = []
    for _ in range(n_runs):
        start = time.time()
        func()
        times.append(time.time() - start)
    return np.mean(times)


def build_all_features(data_dir):
    """一键构建所有特征"""
    engineer = FeatureEngineer(data_dir)
    numeric_features, all_features = engineer.build_feature_matrix()
    
    # 保存特征数据
    output_dir = os.path.join(data_dir, '..', 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    numeric_features.to_csv(os.path.join(output_dir, 'user_numeric_features.csv'), index=False, encoding='utf-8-sig')
    all_features.to_csv(os.path.join(output_dir, 'user_all_features.csv'), index=False, encoding='utf-8-sig')
    
    print(f"\n[特征工程] 特征数据已保存到 output/ 目录")
    print("\n数值特征预览:")
    print(numeric_features[self.feature_cols if hasattr(engineer, 'feature_cols') else numeric_features.columns[1:6]].describe().to_string())
    
    return engineer, numeric_features, all_features


if __name__ == '__main__':
    engineer, numeric_features, all_features = build_all_features('../data')
    engineer.vectorization_comparison()
