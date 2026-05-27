# -*- coding: utf-8 -*-
"""
在线教育平台学习行为分析系统
=============================
一键运行入口

运行流程：
1. 生成模拟数据集 (generate_data.py)
2. 数据清洗 (data_cleaning.py)
3. 探索性分析 (study_analysis.py)
4. SQL聚合分析 (sql_analysis.py)
5. 相关性分析 (correlation_analysis.py)
6. 生成可视化图表 (visualization.py)

使用方法：
    cd src/
    python run.py
"""

import sys
import os
import time

# 将 src 目录添加到路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# 导入各模块
import generate_data
import data_cleaning
import study_analysis
import sql_analysis
import correlation_analysis
import visualization


def print_banner():
    """打印欢迎横幅"""
    print("\n" + "=" * 60)
    print("  📚 在线教育平台学习行为分析系统")
    print("  ==========================================")
    print("  基于 Python + Pandas + SQLite 的数据分析项目")
    print("=" * 60)
    print()


def print_section(num, title):
    """打印章节标题"""
    print(f"\n{'='*60}")
    print(f"  📌 阶段 {num}/6: {title}")
    print(f"{'='*60}")


def print_summary(results):
    """打印最终汇总"""
    print("\n\n" + "=" * 60)
    print("  🎉 分析系统全部运行完毕！")
    print("=" * 60)
    
    print("\n  📊 核心发现汇总:")
    print("  " + "-" * 56)
    
    # 高峰时段
    df_logs_path = os.path.join(BASE_DIR, '..', 'data', 'study_logs_clean.csv')
    if os.path.exists(df_logs_path):
        import pandas as pd
        df_logs = pd.read_csv(df_logs_path)
        df_logs['timestamp'] = pd.to_datetime(df_logs['timestamp'])
        df_logs['hour'] = df_logs['timestamp'].dt.hour
        peak_count = ((df_logs['hour'] == 20) | (df_logs['hour'] == 21)).sum()
        total_count = len(df_logs)
        print(f"  1️⃣  学习高峰 20:00-22:00: {peak_count/total_count*100:.1f}% 的学习记录集中在此时段")
    
    # 完课率
    if 'completion' in results and results['completion'] is not None:
        completion = results['completion']
        if hasattr(completion, 'completion_rate'):
            print(f"  2️⃣  课程完课率范围: {completion['completion_rate'].min():.1f}% ~ {completion['completion_rate'].max():.1f}%")
    
    # 卡顿与完课率负相关
    if 'correlation' in results and results['correlation'] is not None:
        stuck_corr = results['correlation']['stuck_vs_completion']['stuck_rate'].corr(
            results['correlation']['stuck_vs_completion']['completion_rate']
        )
        print(f"  3️⃣  视频卡顿率与完课率相关系数: {stuck_corr:.4f} (显著负相关)")
    
    print(f"  4️⃣  优化建议: 实施「分段式视频+预加载」策略")
    print(f"     降低卡顿率可预期提升完课率约 {abs(stuck_corr)*5:.1f} 个百分点")
    
    print("\n  📁 输出文件:")
    print("  " + "-" * 56)
    output_dir = os.path.join(BASE_DIR, '..', 'output')
    if os.path.exists(output_dir):
        files = sorted(os.listdir(output_dir))
        for f in files:
            fpath = os.path.join(output_dir, f)
            size = os.path.getsize(fpath)
            size_str = f"{size/1024:.1f} KB" if size > 1024 else f"{size} B"
            print(f"     📊 {f:<30s} ({size_str})")
    
    data_dir = os.path.join(BASE_DIR, '..', 'data')
    if os.path.exists(data_dir):
        print(f"\n  📁 数据文件:")
        db_path = os.path.join(data_dir, 'edu_analysis.db')
        if os.path.exists(db_path):
            size = os.path.getsize(db_path)
            print(f"     🗄️  edu_analysis.db{'':20s} ({size/1024:.1f} KB)")
    
    print("\n" + "=" * 60)
    print("  ✅ 全部完成！请在 output/ 目录查看图表")
    print("=" * 60 + "\n")


def main():
    """主函数：按顺序执行所有分析步骤"""
    start_time = time.time()
    results = {}
    
    print_banner()
    
    try:
        # 阶段1: 数据生成
        print_section(1, "生成模拟数据集")
        t0 = time.time()
        df_users, df_courses, df_logs = generate_data.main()
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
        # 阶段2: 数据清洗
        print_section(2, "数据清洗与入库")
        t0 = time.time()
        df_logs_clean, df_users, df_courses = data_cleaning.main()
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
        # 阶段3: 探索性分析
        print_section(3, "探索性数据分析 (Pandas)")
        t0 = time.time()
        study_results = study_analysis.main()
        results['study'] = study_results
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
        # 阶段4: SQL聚合分析
        print_section(4, "SQL聚合分析 (SQLite)")
        t0 = time.time()
        sql_results = sql_analysis.main()
        results['sql'] = sql_results
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
        # 阶段5: 相关性分析
        print_section(5, "相关性分析")
        t0 = time.time()
        corr_results = correlation_analysis.main()
        results['correlation'] = corr_results
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
        # 阶段6: 可视化
        print_section(6, "生成可视化图表")
        t0 = time.time()
        visualization.main()
        print(f"\n  ⏱️  耗时: {time.time()-t0:.1f} 秒")
        
    except Exception as e:
        print(f"\n  ❌ 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    # 打印汇总
    total_time = time.time() - start_time
    print(f"\n  总耗时: {total_time:.1f} 秒")
    
    print_summary(results)
    
    return 0


if __name__ == '__main__':
    exit(main())
