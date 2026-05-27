"""
标签体系构建模块 - 把20+维标签写入SQLite
我建这个标签库的目的是让运营同学可以直接SQL查用户
比如"给我所有高价值用户里对折扣敏感的"
"""

import pandas as pd
import numpy as np
import sqlite3
import os


class LabelSystem:
    """用户标签体系：构建并存储到SQLite"""
    
    def __init__(self, data_dir):
        print("[标签体系] 初始化标签系统...")
        self.data_dir = data_dir
        
        # 加载所有需要的数据
        self.users = pd.read_csv(os.path.join(data_dir, 'users.csv'))
        self.numeric_features = pd.read_csv(os.path.join(data_dir, '..', 'output', 'user_numeric_features.csv'))
        
        # 尝试加载分群结果
        segments_path = os.path.join(data_dir, '..', 'output', 'user_segments.csv')
        if os.path.exists(segments_path):
            self.segments = pd.read_csv(segments_path)
        else:
            self.segments = None
            
        # 标签列表
        self.label_cols = [
            # 核心RFM标签
            'r_level',           # R等级（近度等级）
            'f_level',           # F等级（频次等级）
            'm_level',           # M等级（金额等级）
            'rfm_combined',      # RFM组合标签
            
            # 价值标签
            'ltv_level',         # 用户生命周期价值等级
            'price_sensitivity', # 价格敏感度
            'loyalty_level',     # 忠诚度等级
            
            # 行为标签
            'activity_level',    # 活跃度等级
            'engagement_level',  # 参与度等级
            'category_pref',     # 品类偏好
            
            # 风险标签
            'churn_risk',        # 流失风险
            'return_risk',       # 退货风险
            
            # 人口标签
            'age_group',         # 年龄段
            'customer_lifetime', # 客户生命周期阶段
            
            # 转化标签
            'conversion_efficiency',  # 转化效率
        ]
    
    def build_labels(self):
        """为每个用户构建20+个标签"""
        print("[标签体系] 开始构建用户标签...")
        
        df = self.numeric_features.copy()
        
        # 合并用户基础信息（只取numeric_features中没有的列，避免列名冲突）
        users_cols = ['user_id']
        for c in ['gender', 'age', 'city_tier', 'channel', 'device_pref']:
            if c in self.users.columns and c not in df.columns:
                users_cols.append(c)
        # 如果age已在df中，跳过
        if len(users_cols) > 1:
            df = df.merge(self.users[users_cols], on='user_id', how='left')
        
        # 确保有age列（如果numeric_features中已有就不管）
        if 'age' not in df.columns:
            df = df.merge(self.users[['user_id', 'age']], on='user_id', how='left')
        
        if self.segments is not None:
            df = df.merge(self.segments[['user_id', 'segment']], on='user_id', how='left')
        else:
            df['segment'] = '未分群'
        
        # ========== 1. R等级（最近一次消费间隔）==========
        # recency越小越好，分5档
        df['r_level'] = pd.qcut(df['recency_days'], q=5, labels=['R5-极近', 'R4-较近', 'R3-中等', 'R2-较久', 'R1-很久'], duplicates='drop')
        # 处理缺失值
        df['r_level'] = df['r_level'].fillna('R3-中等')
        df['r_level'] = df['r_level'].astype(str)
        
        # ========== 2. F等级（消费频次）==========
        # 按total_orders分5档
        df['f_level'] = pd.qcut(df['total_orders'].rank(method='first'), q=5, 
                                  labels=['F1-低频', 'F2-较低', 'F3-中等', 'F4-较高', 'F5-高频'])
        df['f_level'] = df['f_level'].fillna('F1-低频')
        df['f_level'] = df['f_level'].astype(str)
        
        # ========== 3. M等级（消费金额）==========
        df['m_level'] = pd.qcut(df['total_amount'].rank(method='first'), q=5,
                                  labels=['M1-低额', 'M2-较低', 'M3-中等', 'M4-较高', 'M5-高额'])
        df['m_level'] = df['m_level'].fillna('M1-低额')
        df['m_level'] = df['m_level'].astype(str)
        
        # ========== 4. RFM组合标签 ==========
        # 取RFM等级的数字部分组合
        def extract_level(label):
            if pd.isna(label):
                return '3'
            return str(label)[1]  # 'R5-极近' -> '5'
        
        df['rfm_combined'] = (df['r_level'].apply(extract_level) + 
                               df['f_level'].apply(extract_level) + 
                               df['m_level'].apply(extract_level))
        df['rfm_combined'] = 'RFM-' + df['rfm_combined']
        
        # ========== 5. LTV等级 ==========
        # 基于累计消费和频次综合
        ltv_score = df['total_amount'] * 0.6 + df['total_orders'] * 50
        df['ltv_level'] = pd.qcut(ltv_score.rank(method='first'), q=5,
                                     labels=['低价值', '较低价值', '中等价值', '较高价值', '高价值'])
        df['ltv_level'] = df['ltv_level'].fillna('低价值')
        df['ltv_level'] = df['ltv_level'].astype(str)
        
        # ========== 6. 价格敏感度 ==========
        # 折扣使用率高 -> 敏感
        conditions = [
            df['discount_sensitivity'] >= 0.7,
            df['discount_sensitivity'] >= 0.4,
            df['discount_sensitivity'] >= 0.1
        ]
        choices = ['高度敏感', '中度敏感', '轻度敏感']
        df['price_sensitivity'] = np.select(conditions, choices, default='不敏感')
        
        # ========== 7. 忠诚度等级 ==========
        # 综合注册时长、订单数、退货率
        loyalty_score = (df['register_days'] / 365 * 20 + 
                         df['total_orders'] * 8 + 
                         (1 - df['return_rate']) * 20)
        df['loyalty_level'] = pd.qcut(loyalty_score.rank(method='first'), q=4,
                                        labels=['新客', '普通', '老客', '忠实'])
        df['loyalty_level'] = df['loyalty_level'].fillna('新客')
        df['loyalty_level'] = df['loyalty_level'].astype(str)
        
        # ========== 8. 活跃度等级 ==========
        # 基于月均行为次数（根据实际分布调整阈值）
        conditions = [
            df['avg_monthly_behavior'] >= 5,
            df['avg_monthly_behavior'] >= 2,
            df['avg_monthly_behavior'] >= 0.5
        ]
        choices = ['高活跃', '中活跃', '低活跃']
        df['activity_level'] = np.select(conditions, choices, default='沉默')
        
        # ========== 9. 参与度等级 ==========
        # 基于加购、收藏、分享
        engage_score = df['total_cart'] + df['total_share'] * 2
        conditions = [
            engage_score >= 20,
            engage_score >= 10,
            engage_score >= 3
        ]
        choices = ['高参与', '中参与', '低参与']
        df['engagement_level'] = np.select(conditions, choices, default='观望')
        
        # ========== 10. 品类偏好 ==========
        # 从数值特征中取品类偏好（如果有的话），这里用消费金额推断
        # 简单用客单价判断
        conditions = [
            df['avg_order_amount'] >= 300,
            df['avg_order_amount'] >= 150,
            df['avg_order_amount'] >= 80
        ]
        choices = ['品质型(高客单)', '平衡型(中客单)', '实惠型(低客单)']
        df['category_pref'] = np.select(conditions, choices, default='试探型(极小单)')
        
        # ========== 11. 流失风险 ==========
        conditions = [
            (df['recency_days'] > 180) & (df['total_orders'] <= 2),
            (df['recency_days'] > 120) & (df['total_orders'] <= 3),
            (df['recency_days'] > 60)
        ]
        choices = ['极高风险', '高风险', '中风险']
        df['churn_risk'] = np.select(conditions, choices, default='低风险')
        
        # ========== 12. 退货风险 ==========
        conditions = [
            df['return_rate'] >= 0.15,
            df['return_rate'] >= 0.08,
            df['return_rate'] >= 0.03
        ]
        choices = ['高退货率', '中退货率', '低退货率']
        df['return_risk'] = np.select(conditions, choices, default='极低退货率')
        
        # ========== 13. 年龄段 ==========
        df['age_group'] = pd.cut(df['age'], 
                                   bins=[0, 25, 35, 45, 100], 
                                   labels=['18-25岁', '26-35岁', '36-45岁', '46岁以上'])
        df['age_group'] = df['age_group'].fillna('26-35岁')
        df['age_group'] = df['age_group'].astype(str)
        
        # ========== 14. 客户生命周期阶段 ==========
        conditions = [
            (df['register_days'] <= 30) & (df['total_orders'] >= 2),
            (df['register_days'] <= 90) & (df['total_orders'] >= 3),
            (df['total_orders'] >= 8) & (df['recency_days'] <= 30),
            df['recency_days'] > 120
        ]
        choices = ['新手期', '成长期', '成熟期', '衰退期']
        df['customer_lifetime'] = np.select(conditions, choices, default='稳定期')
        
        # ========== 15. 转化效率 ==========
        conditions = [
            df['purchase_browse_ratio'] >= 0.3,
            df['purchase_browse_ratio'] >= 0.15,
            df['purchase_browse_ratio'] >= 0.05
        ]
        choices = ['高转化', '中转化', '低转化']
        df['conversion_efficiency'] = np.select(conditions, choices, default='极难转化')
        
        # ========== 组合标签 ==========
        df['marketing_tag'] = df['segment'] + '|' + df['price_sensitivity'] + '|' + df['activity_level']
        
        print(f"[标签体系] 标签构建完成! 共 {len(self.label_cols) + 1} 个标签维度")
        print(f"  标签列表: {', '.join(self.label_cols + ['marketing_tag'])}")
        
        self.labels_df = df
        return df
    
    def save_to_sqlite(self):
        """将标签数据保存到SQLite数据库"""
        print("[标签体系] 保存到SQLite数据库...")
        
        db_path = os.path.join(self.data_dir, 'user_labels.db')
        
        # 如果存在先删除
        if os.path.exists(db_path):
            os.remove(db_path)
        
        conn = sqlite3.connect(db_path)
        
        # 选择要存储的列
        save_cols = ['user_id', 'segment', 'recency_days', 'total_orders', 'total_amount',
                     'avg_order_amount', 'r_level', 'f_level', 'm_level', 'rfm_combined',
                     'ltv_level', 'price_sensitivity', 'loyalty_level', 'activity_level',
                     'engagement_level', 'category_pref', 'churn_risk', 'return_risk',
                     'age_group', 'customer_lifetime', 'conversion_efficiency',
                     'gender', 'age', 'city_tier', 'channel', 'device_pref',
                     'avg_monthly_orders', 'discount_sensitivity', 'purchase_browse_ratio',
                     'total_browse', 'total_cart', 'total_share', 'marketing_tag']
        
        save_cols = [c for c in save_cols if c in self.labels_df.columns]
        
        # 创建表
        self.labels_df[save_cols].to_sql('user_labels', conn, index=False, if_exists='replace')
        
        # 创建索引
        conn.execute('CREATE INDEX IF NOT EXISTS idx_segment ON user_labels(segment)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_churn_risk ON user_labels(churn_risk)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_price ON user_labels(price_sensitivity)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_user_id ON user_labels(user_id)')
        
        conn.commit()
        
        # 验证
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM user_labels')
        count = cursor.fetchone()[0]
        cursor.execute('PRAGMA table_info(user_labels)')
        columns = [c[1] for c in cursor.fetchall()]
        
        conn.close()
        
        print(f"[标签体系] SQLite数据库创建成功!")
        print(f"  数据库路径: {db_path}")
        print(f"  用户数量: {count}")
        print(f"  字段数量: {len(columns)}")
        print(f"\n  数据库字段:")
        for i, col in enumerate(columns, 1):
            print(f"    {i:2d}. {col}")
        
        # 标签分布示例
        print(f"\n[标签体系] 各标签分布示例:")
        for col in ['segment', 'price_sensitivity', 'activity_level', 'churn_risk', 'loyalty_level']:
            if col in self.labels_df.columns:
                print(f"\n  {col}:")
                vc = self.labels_df[col].value_counts()
                for idx, (val, cnt) in enumerate(vc.head(5).items(), 1):
                    print(f"    {val}: {cnt} ({cnt/len(self.labels_df)*100:.1f}%)")
        
        return db_path
    
    def demo_query(self):
        """演示SQL查询"""
        db_path = os.path.join(self.data_dir, 'user_labels.db')
        conn = sqlite3.connect(db_path)
        
        print(f"\n[标签体系] SQL查询演示:")
        print(f"  查询: SELECT * FROM user_labels WHERE segment='高价值用户' LIMIT 5")
        
        df = pd.read_sql("SELECT user_id, segment, r_level, f_level, m_level, rfm_combined, "
                          "ltv_level, price_sensitivity, loyalty_level, activity_level, "
                          "churn_risk, customer_lifetime "
                          "FROM user_labels WHERE segment='高价值用户' LIMIT 5", conn)
        print(df.to_string(index=False))
        
        conn.close()
    
    def run(self):
        """运行完整流程"""
        print("\n" + "="*50)
        print("用户标签体系构建")
        print("="*50)
        
        self.build_labels()
        self.save_to_sqlite()
        self.demo_query()
        
        return self.labels_df


def run(data_dir):
    """外部调用接口"""
    label_sys = LabelSystem(data_dir)
    return label_sys.run()


if __name__ == '__main__':
    run('../data')
