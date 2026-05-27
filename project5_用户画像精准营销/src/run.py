"""
项目5: 用户画像与精准营销分析系统
主入口 - 一键运行所有流程

我是按这个顺序设计的整个pipeline：
1. 生成模拟数据
2. 特征工程（20+维标签 + 性能对比）
3. K-Means分群
4. 标签体系构建
5. 模型评估（AUC/ROC）
6. 营销策略生成
7. 可视化图表输出
"""

import sys
import os

# 把src目录加入路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# 确保输出目录存在
data_dir = os.path.join(project_root, '..', 'data')
output_dir = os.path.join(project_root, '..', 'output')
os.makedirs(data_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# 转为绝对路径
data_dir = os.path.abspath(data_dir)
output_dir = os.path.abspath(output_dir)

print("=" * 60)
print("项目5: 用户画像与精准营销分析系统")
print("=" * 60)
print(f"数据目录: {data_dir}")
print(f"输出目录: {output_dir}")
print("")

# ==================== Step 1: 生成数据 ====================
print("\n" + "=" * 60)
print("Step 1/7: 生成模拟数据")
print("=" * 60)

from generate_data import generate_all_data
users_df, orders_df, behavior_df = generate_all_data(data_dir)

# 记录数据生成的隐含标签（用于后续评估）
users_with_segment = users_df.copy()

# ==================== Step 2: 特征工程 ====================
print("\n" + "=" * 60)
print("Step 2/7: 特征工程 - 构建20+维标签体系")
print("=" * 60)

from feature_engineering import FeatureEngineer, build_all_features

engineer = FeatureEngineer(data_dir)
numeric_features, all_features = engineer.build_feature_matrix()

# 性能对比
speedup_results = engineer.vectorization_comparison()

# 保存特征
numeric_features.to_csv(os.path.join(output_dir, 'user_numeric_features.csv'), 
                         index=False, encoding='utf-8-sig')
all_features.to_csv(os.path.join(output_dir, 'user_all_features.csv'),
                     index=False, encoding='utf-8-sig')

# ==================== Step 3: K-Means分群 ====================
print("\n" + "=" * 60)
print("Step 3/7: K-Means用户分群")
print("=" * 60)

from user_segmentation import UserSegmentation

segmentor = UserSegmentation(data_dir)
segmented_data, cluster_labels, cluster_profiles, sil_score = segmentor.run_segmentation()

# ==================== Step 4: 标签体系构建 ====================
print("\n" + "=" * 60)
print("Step 4/7: 构建用户标签体系并存储到SQLite")
print("=" * 60)

from label_system import LabelSystem

label_sys = LabelSystem(data_dir)
labels_df = label_sys.run()

# ==================== Step 5: 模型评估 ====================
print("\n" + "=" * 60)
print("Step 5/7: 画像模型评估 - AUC/ROC")
print("=" * 60)

from model_evaluation import ModelEvaluator

evaluator = ModelEvaluator(data_dir)
eval_results = evaluator.run()

# ==================== Step 6: 营销策略 ====================
print("\n" + "=" * 60)
print("Step 6/7: 生成精准营销策略")
print("=" * 60)

from marketing_strategy import MarketingStrategy

strategy = MarketingStrategy(data_dir)
strategy.run()

# ==================== Step 7: 可视化 ====================
print("\n" + "=" * 60)
print("Step 7/7: 生成可视化图表")
print("=" * 60)

from visualization import generate_all_plots
generate_all_plots(data_dir, output_dir)

# ==================== 最终汇总 ====================
print("\n" + "=" * 60)
print("运行完成!")
print("=" * 60)

print("\n输出文件清单:")
print(f"  数据文件:")
print(f"    {data_dir}/users.csv               - 用户基础信息(5000人)")
print(f"    {data_dir}/orders.csv              - 订单数据(约3万条)")
print(f"    {data_dir}/user_behavior.csv       - 行为数据(约10万条)")
print(f"    {data_dir}/user_labels.db          - SQLite标签数据库")
print(f"\n  中间结果:")
print(f"    {output_dir}/user_numeric_features.csv - 数值特征矩阵")
print(f"    {output_dir}/user_segments.csv         - 用户分群结果")
print(f"    {output_dir}/cluster_profiles.csv      - 聚类中心特征")
print(f"    {output_dir}/marketing_strategies.csv  - 营销策略表")
print(f"    {output_dir}/roc_curve_data.csv        - ROC曲线数据")
print(f"\n  可视化图表:")
print(f"    {output_dir}/rfm_distribution.png               - RFM分布图")
print(f"    {output_dir}/cluster_scatter.png                - 聚类散点图")
print(f"    {output_dir}/cluster_radar.png                  - 雷达图")
print(f"    {output_dir}/cluster_profile.png                - 画像对比图")
print(f"    {output_dir}/roc_curve.png                      - ROC曲线")
print(f"    {output_dir}/feature_vectorization_comparison.png - 性能对比图")
print(f"    {output_dir}/marketing_strategy.png             - 策略矩阵图")

print(f"\n关键指标:")
print(f"  K-Means轮廓系数: {sil_score:.4f}")
print(f"  AUC评分: {eval_results['cv_mean']:.4f} (+/- {eval_results['cv_std']*2:.4f})")
print(f"  向量化平均提速: {speedup_results['avg_speedup']:.1f}x")

print("\n" + "=" * 60)
print("所有流程执行完毕!")
print("=" * 60)
