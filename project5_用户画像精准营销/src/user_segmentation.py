"""
用户分群模块 - K-Means聚类
我这里的核心思路是用RFM的log变换特征来做聚类
因为K-Means对量纲很敏感，不做标准化的话金额会把频次"压死"
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os


class UserSegmentation:
    """K-Means用户分群"""
    
    def __init__(self, data_dir):
        print("[用户分群] 加载特征数据...")
        self.numeric_features = pd.read_csv(os.path.join(data_dir, '..', 'output', 'user_numeric_features.csv'))
        self.users = pd.read_csv(os.path.join(data_dir, 'users.csv'))
        
        # 特征列
        self.feature_cols = [
            'recency_days', 'total_orders', 'avg_monthly_orders',
            'total_amount', 'avg_order_amount', 'max_order_amount', 'amount_std',
            'total_events', 'avg_monthly_behavior', 'total_browse', 'total_cart',
            'total_share', 'avg_duration', 'discount_sensitivity', 'return_rate',
            'purchase_browse_ratio', 'cart_order_ratio', 'age', 'register_days',
            'city_tier_num', 'gender_num', 'total_quantity'
        ]
        
        self.log_feature_cols = [c for c in self.numeric_features.columns 
                                   if c != 'user_id']
        
        # 使用对数变换后的特征进行聚类（效果更好）
        self.cluster_cols = [
            'recency_days', 'total_orders_log', 'avg_monthly_orders',
            'total_amount_log', 'avg_order_amount_log', 'max_order_amount_log',
            'amount_std', 'total_events_log', 'avg_monthly_behavior_log',
            'total_browse_log', 'total_cart_log', 'total_share',
            'avg_duration', 'discount_sensitivity', 'return_rate',
            'purchase_browse_ratio', 'cart_order_ratio', 'age',
            'register_days', 'city_tier_num', 'total_quantity_log'
        ]
        
        self.data = self.numeric_features.copy()
        print(f"[用户分群] 加载了 {len(self.data)} 个用户, {len(self.cluster_cols)} 个聚类特征")
    
    def preprocess(self):
        """数据标准化 - K-Means必须做"""
        print("[用户分群] 对特征进行标准化...")
        
        # 取出用于聚类的特征
        X = self.data[self.cluster_cols].values
        
        # 标准化（均值为0，方差为1）
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # 处理极端值
        X_scaled = np.clip(X_scaled, -5, 5)
        
        print(f"  特征矩阵形状: {X_scaled.shape}")
        print(f"  特征均值范围: [{X_scaled.mean(axis=0).min():.2f}, {X_scaled.mean(axis=0).max():.2f}]")
        print(f"  特征标准差范围: [{X_scaled.std(axis=0).min():.2f}, {X_scaled.std(axis=0).max():.2f}]")
        
        return X_scaled
    
    def fit_kmeans(self, X_scaled, n_clusters=4, random_state=42):
        """训练K-Means模型"""
        print(f"[用户分群] 训练K-Means模型 (k={n_clusters})...")
        
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=10,
            max_iter=300,
            init='k-means++'  # 智能初始化
        )
        
        labels = self.kmeans.fit_predict(X_scaled)
        
        # 轮廓系数（评估聚类效果，-1到1之间，越高越好）
        sil_score = silhouette_score(X_scaled, labels)
        
        print(f"  K-Means训练完成!")
        print(f"  轮廓系数: {sil_score:.4f}")
        print(f"  迭代次数: {self.kmeans.n_iter_}")
        print(f"  惯性(Inertia): {self.kmeans.inertia_:.2f}")
        
        return labels, sil_score
    
    def analyze_clusters(self, labels):
        """分析每个簇的特征，自动映射到业务标签"""
        print("[用户分群] 分析各簇特征...")
        
        self.data['cluster'] = labels
        
        # 计算每个簇的均值特征
        cluster_profiles = self.data.groupby('cluster')[self.feature_cols].mean()
        
        # 为簇打标签（根据RFM特征自动判断）
        # 高价值用户：低recency + 高orders + 高amount
        # 潜力用户：低recency + 中orders + 中amount
        # 沉睡用户：高recency + 之前有消费
        # 流失风险：高recency + 低orders + 低amount
        
        cluster_labels = {}
        
        for c in range(4):
            profile = cluster_profiles.loc[c]
            recency = profile['recency_days']
            orders = profile['total_orders']
            amount = profile['total_amount']
            
            # 简单规则判断
            if recency < 30 and orders > 8 and amount > 1500:
                cluster_labels[c] = '高价值用户'
            elif recency < 60 and orders > 4 and amount > 600:
                cluster_labels[c] = '潜力用户'
            elif recency > 120 and orders > 3:
                cluster_labels[c] = '沉睡用户'
            else:
                cluster_labels[c] = '流失风险'
        
        # 重新排列标签顺序让输出更美观
        order_map = {}
        label_order = ['高价值用户', '潜力用户', '沉睡用户', '流失风险']
        current_labels = list(cluster_labels.values())
        
        # 统计每类人数
        self.data['segment'] = self.data['cluster'].map(cluster_labels)
        segment_counts = self.data['segment'].value_counts()
        
        print(f"\n[用户分群] 聚类结果:")
        print(f"  {'用户群体':<10} {'人数':>6} {'占比':>8}")
        print(f"  {'-'*30}")
        for seg in label_order:
            if seg in segment_counts:
                count = segment_counts[seg]
                pct = count / len(self.data) * 100
                print(f"  {seg:<10} {count:>6} {pct:>7.1f}%")
        
        # 每类的核心特征
        print(f"\n[用户分群] 各类用户核心特征:")
        for seg in label_order:
            if seg not in segment_counts:
                continue
            cluster_id = [k for k, v in cluster_labels.items() if v == seg][0]
            p = cluster_profiles.loc[cluster_id]
            print(f"\n  【{seg}】")
            print(f"    平均最近消费: {p['recency_days']:.0f}天")
            print(f"    平均总订单数: {p['total_orders']:.1f}单")
            print(f"    平均消费金额: ¥{p['total_amount']:.0f}")
            print(f"    平均客单价: ¥{p['avg_order_amount']:.0f}")
            print(f"    月均订单数: {p['avg_monthly_orders']:.1f}")
            print(f"    退货率: {p['return_rate']:.1%}")
        
        self.cluster_labels = cluster_labels
        self.cluster_profiles = cluster_profiles
        
        return cluster_labels, cluster_profiles
    
    def run_segmentation(self):
        """运行完整的分群流程"""
        print("\n" + "="*50)
        print("K-Means用户分群")
        print("="*50)
        
        # 预处理
        X_scaled = self.preprocess()
        
        # K-Means聚类
        labels, sil_score = self.fit_kmeans(X_scaled, n_clusters=4)
        
        # 分析聚类结果
        cluster_labels, cluster_profiles = self.analyze_clusters(labels)
        
        # 保存结果
        output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'output')
        os.makedirs(output_dir, exist_ok=True)
        
        result_df = self.data[['user_id', 'cluster', 'segment']].copy()
        result_df.to_csv(os.path.join(output_dir, 'user_segments.csv'), index=False, encoding='utf-8-sig')
        
        # 保存聚类中心（用于雷达图）
        cluster_profiles.to_csv(os.path.join(output_dir, 'cluster_profiles.csv'), encoding='utf-8-sig')
        
        print(f"\n[用户分群] 分群结果已保存到 output/user_segments.csv")
        
        return self.data, cluster_labels, cluster_profiles, sil_score


def run(data_dir):
    """外部调用接口"""
    segmentor = UserSegmentation(data_dir)
    return segmentor.run_segmentation()


if __name__ == '__main__':
    run('../data')
