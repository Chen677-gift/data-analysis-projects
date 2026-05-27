"""
精准营销策略模块
基于分群结果给每类用户推荐不同的营销策略
这个模块偏业务分析，我做的时候参考了行业里常见的用户运营打法
"""

import pandas as pd
import numpy as np
import os


class MarketingStrategy:
    """基于用户画像生成精准营销策略"""
    
    def __init__(self, data_dir):
        print("[营销策略] 加载分群结果...")
        self.data_dir = data_dir
        
        self.numeric_features = pd.read_csv(os.path.join(data_dir, '..', 'output', 'user_numeric_features.csv'))
        self.segments = pd.read_csv(os.path.join(data_dir, '..', 'output', 'user_segments.csv'))
        self.users = pd.read_csv(os.path.join(data_dir, 'users.csv'))
        
        self.data = self.numeric_features.merge(self.segments, on='user_id', how='left')
        self.data = self.data.merge(self.users[['user_id', 'gender', 'age', 'city_tier', 'channel', 'device_pref']],
                                     on='user_id', how='left')
    
    def generate_strategies(self):
        """为四类用户生成营销策略"""
        print("[营销策略] 生成精准营销策略...")
        
        strategies = {
            '高价值用户': {
                'description': 'RFM表现优秀：消费频次高、金额大、最近有购买',
                'strategy': 'VIP专属服务 + 会员权益升级',
                'tactics': [
                    '1. 推出"黑金会员"计划，享受全场95折+专属客服',
                    '2. 新品优先体验权，限量款提前24小时购',
                    '3. 生日月双倍积分+定制礼品',
                    '4. 邀请加入品牌社群，做KOC转化',
                    '5. 线下活动优先邀请，增强品牌黏性'
                ],
                'channel': 'APP推送、专属客服、微信社群',
                'offer': '会员专属折扣 + 积分加速',
                'expected_response_rate': 0.35,
                'expected_arpu_lift': 80,  # 客单价提升
                'cost_per_user': 50,
                'expected_roi': 3.5
            },
            '潜力用户': {
                'description': '近期活跃但消费频次/金额还有提升空间',
                'strategy': '激励升级 + 品类拓展',
                'tactics': [
                    '1. 满减券阶梯设计（满199-20、满399-50、满699-100）',
                    '2. "猜你喜欢"个性化推荐，提升关联购买',
                    '3. 加购提醒+限时降价通知',
                    '4. 分享裂变活动（邀请好友双方得券）',
                    '5. 品类交叉推荐（买过数码的推荐配件）'
                ],
                'channel': 'APP推送、短信营销、站内信',
                'offer': '阶梯满减 + 品类券包',
                'expected_response_rate': 0.22,
                'expected_arpu_lift': 45,
                'cost_per_user': 20,
                'expected_roi': 2.8
            },
            '沉睡用户': {
                'description': '历史有消费但近期无活跃，需唤醒',
                'strategy': '召回激活 + 情感连接',
                'tactics': [
                    '1. "好久不见"专属回归礼包（大额无门槛券）',
                    '2. 短信/电话触达，告知近期新品和优惠',
                    '3. 限时闪购活动（制造紧迫感）',
                    '4. 问卷调查送积分，了解流失原因',
                    '5. 老客专享价，对比新客更有优势'
                ],
                'channel': '短信、电话、邮件',
                'offer': '大额回归券 + 限时闪购',
                'expected_response_rate': 0.10,
                'expected_arpu_lift': 60,
                'cost_per_user': 15,
                'expected_roi': 2.2
            },
            '流失风险': {
                'description': '消费少、金额低、近期无活跃',
                'strategy': '低成本触达 + 极简转化',
                'tactics': [
                    '1. 超低门槛首单优惠（9.9元包邮专区）',
                    '2. 小程序游戏化玩法（签到领红包）',
                    '3. 朋友圈广告投放（精准重定向）',
                    '4. 拼团/砍价活动，利用社交裂变',
                    '5. 推送热门爆款，降低决策成本'
                ],
                'channel': '朋友圈广告、小程序、短信',
                'offer': '超低价引流 + 拼团活动',
                'expected_response_rate': 0.05,
                'expected_arpu_lift': 25,
                'cost_per_user': 8,
                'expected_roi': 1.6
            }
        }
        
        # 计算各类用户的实际价值数据
        segment_stats = {}
        for seg in ['高价值用户', '潜力用户', '沉睡用户', '流失风险']:
            seg_data = self.data[self.data['segment'] == seg]
            if len(seg_data) == 0:
                continue
            
            stats = {
                '用户数': len(seg_data),
                '平均消费金额': seg_data['total_amount'].mean(),
                '平均订单数': seg_data['total_orders'].mean(),
                '平均客单价': seg_data['avg_order_amount'].mean(),
                '平均最近消费间隔': seg_data['recency_days'].mean(),
                '折扣敏感度': seg_data['discount_sensitivity'].mean(),
                '总消费金额': seg_data['total_amount'].sum(),
                '月均消费': seg_data['avg_monthly_orders'].mean() * seg_data['avg_order_amount'].mean(),
                '预估营销成本': len(seg_data) * strategies[seg]['cost_per_user'],
                '预估收入提升': len(seg_data) * strategies[seg]['expected_response_rate'] * strategies[seg]['expected_arpu_lift'],
                '预估ROI': strategies[seg]['expected_roi']
            }
            segment_stats[seg] = stats
        
        self.strategies = strategies
        self.segment_stats = segment_stats
        
        return strategies, segment_stats
    
    def print_strategies(self):
        """打印营销策略"""
        print("\n" + "="*60)
        print("精准营销策略方案")
        print("="*60)
        
        order = ['高价值用户', '潜力用户', '沉睡用户', '流失风险']
        
        for seg in order:
            if seg not in self.strategies:
                continue
            
            s = self.strategies[seg]
            stat = self.segment_stats[seg]
            
            print(f"\n{'='*60}")
            print(f"【{seg}】 {stat['用户数']}人 | 总消费¥{stat['总消费金额']:,.0f}")
            print(f"{'='*60}")
            print(f"  用户画像: {s['description']}")
            print(f"  核心策略: {s['strategy']}")
            print(f"  营销渠道: {s['channel']}")
            print(f"  优惠方案: {s['offer']}")
            print(f"\n  具体打法:")
            for tactic in s['tactics']:
                print(f"    {tactic}")
            print(f"\n  效果预估:")
            print(f"    预期响应率: {s['expected_response_rate']:.1%}")
            print(f"    客单价提升: ¥{s['expected_arpu_lift']}")
            print(f"    人均成本: ¥{s['cost_per_user']}")
            print(f"    预期ROI: {s['expected_roi']:.1f}")
    
    def calculate_overall_roi(self):
        """计算整体ROI"""
        print("\n" + "="*60)
        print("整体营销效果预估")
        print("="*60)
        
        total_cost = 0
        total_revenue = 0
        
        for seg, stat in self.segment_stats.items():
            total_cost += stat['预估营销成本']
            total_revenue += stat['预估收入提升']
        
        overall_roi = total_revenue / total_cost if total_cost > 0 else 0
        
        print(f"  总营销投入: ¥{total_cost:,.0f}")
        print(f"  预估收入提升: ¥{total_revenue:,.0f}")
        print(f"  整体ROI: {overall_roi:.2f}")
        print(f"  投入产出比: 1:{overall_roi:.1f}")
        
        # 策略矩阵
        print(f"\n  用户价值-活跃度矩阵:")
        print(f"  ┌─────────────┬─────────────┬─────────────┐")
        print(f"  │   高价值    │   潜力用户  │   沉睡用户  │")
        print(f"  │   (VIP)     │  (Growth)   │  (Dormant)  │")
        print(f"  │  ¥{self.segment_stats.get('高价值用户', {}).get('平均消费金额', 0):>8.0f}   │  ¥{self.segment_stats.get('潜力用户', {}).get('平均消费金额', 0):>8.0f}   │  ¥{self.segment_stats.get('沉睡用户', {}).get('平均消费金额', 0):>8.0f}   │")
        print(f"  │  {self.segment_stats.get('高价值用户', {}).get('用户数', 0):>5}人    │  {self.segment_stats.get('潜力用户', {}).get('用户数', 0):>5}人    │  {self.segment_stats.get('沉睡用户', {}).get('用户数', 0):>5}人    │")
        print(f"  │  维护关系   │  激励升级   │  召回唤醒   │")
        print(f"  ├─────────────┼─────────────┼─────────────┤")
        print(f"  │   流失风险  │             │             │")
        print(f"  │   (Risk)    │             │             │")
        print(f"  │  ¥{self.segment_stats.get('流失风险', {}).get('平均消费金额', 0):>8.0f}   │             │             │")
        print(f"  │  {self.segment_stats.get('流失风险', {}).get('用户数', 0):>5}人    │             │             │")
        print(f"  │  低成本触达 │             │             │")
        print(f"  └─────────────┴─────────────┴─────────────┘")
        
        return overall_roi
    
    def save_strategies(self):
        """保存策略数据"""
        output_dir = os.path.join(self.data_dir, '..', 'output')
        
        # 保存策略矩阵
        strategy_rows = []
        for seg_name, s in self.strategies.items():
            stat = self.segment_stats[seg_name]
            strategy_rows.append({
                'segment': seg_name,
                'user_count': stat['用户数'],
                'avg_amount': round(stat['平均消费金额'], 2),
                'strategy': s['strategy'],
                'channel': s['channel'],
                'offer': s['offer'],
                'response_rate': s['expected_response_rate'],
                'arpu_lift': s['expected_arpu_lift'],
                'cost_per_user': s['cost_per_user'],
                'expected_roi': s['expected_roi']
            })
        
        strategy_df = pd.DataFrame(strategy_rows)
        strategy_df.to_csv(os.path.join(output_dir, 'marketing_strategies.csv'), 
                            index=False, encoding='utf-8-sig')
        
        print(f"\n[营销策略] 策略数据已保存到 output/marketing_strategies.csv")
        
        return strategy_df
    
    def run(self):
        """运行完整流程"""
        print("\n" + "="*60)
        print("精准营销策略生成")
        print("="*60)
        
        self.generate_strategies()
        self.print_strategies()
        self.calculate_overall_roi()
        self.save_strategies()


def run(data_dir):
    """外部调用接口"""
    strategy = MarketingStrategy(data_dir)
    strategy.run()


if __name__ == '__main__':
    run('../data')
