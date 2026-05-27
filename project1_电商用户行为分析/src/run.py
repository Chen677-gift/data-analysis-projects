# -*- coding: utf-8 -*-
"""
电商用户行为分析与指标体系搭建
=========================================
一键运行主入口

运行流程：
  1. 生成模拟数据（generate_data.py）
  2. 数据清洗（data_cleaning.py）
  3. 核心指标计算（metrics_engine.py）
  4. RFM用户分群（rfm_analysis.py）
  5. 可视化图表生成（visualization.py）

使用方法：
  python run.py

环境要求：
  - Python 3.8+
  - pandas, numpy, matplotlib, seaborn
"""

import sys
import os
import time

# ========== 中文字体设置 ==========
import matplotlib
import matplotlib.font_manager as fm
fm._load_fontmanager(try_read_cache=False)
matplotlib.rcParams['font.family'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False
# ==================================

# ========== 环境兼容性检查 ==========
def check_environment():
    """检查依赖包版本兼容性，给出明确提示"""
    import importlib
    issues = []
    
    # 检查 matplotlib
    try:
        mpl = importlib.import_module('matplotlib')
        mpl_ver = tuple(map(int, mpl.__version__.split('.')[:2]))
        if mpl_ver < (3, 6):
            issues.append(f"matplotlib 版本过低: {mpl.__version__}，建议升级: pip install 'matplotlib>=3.6'")
    except ImportError:
        issues.append("缺少 matplotlib，请安装: pip install matplotlib")
    
    # 检查 seaborn
    try:
        sns = importlib.import_module('seaborn')
        sns_ver = tuple(map(int, sns.__version__.split('.')[:2]))
        if sns_ver >= (0, 13):
            # seaborn 0.13+ 需要 matplotlib >= 3.6
            if mpl_ver < (3, 6):
                issues.append(
                    "seaborn 0.13+ 与当前 matplotlib 不兼容。\n"
                    "  方案1(推荐): pip install 'matplotlib>=3.8'\n"
                    "  方案2: pip install 'seaborn<0.13'"
                )
    except ImportError:
        issues.append("缺少 seaborn，请安装: pip install 'seaborn<0.13'")
    
    if issues:
        print("\n" + "!" * 60)
        print("  环境依赖问题 detected:")
        for issue in issues:
            print(f"    - {issue}")
        print("!" * 60 + "\n")
        return False
    return True
# ===================================

# 将src目录加入路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

# 导入各模块
from generate_data import main as generate_main
from data_cleaning import main as cleaning_main
from metrics_engine import calculate_all_metrics, print_metrics_summary
from rfm_analysis import run_rfm_analysis, save_rfm_to_sqlite
from visualization import generate_all_visualizations
import pandas as pd


def print_banner():
    """打印启动横幅"""
    print("\n" + "=" * 60)
    print("  电商用户行为分析与指标体系搭建")
    print("  Python + Pandas + SQLite + Matplotlib")
    print("=" * 60)
    print(f"  项目路径: {PROJECT_DIR}")
    print(f"  Python版本: {sys.version.split()[0]}")
    print("=" * 60 + "\n")


def step_1_generate():
    """步骤1：生成模拟数据"""
    print("\n" + "#" * 60)
    print("# 步骤1: 生成模拟数据")
    print("#" * 60)
    start = time.time()
    
    users_df, items_df, logs_df = generate_main()
    
    elapsed = time.time() - start
    print(f"\n数据生成耗时: {elapsed:.1f}秒")
    return users_df, items_df, logs_df


def step_2_cleaning():
    """步骤2：数据清洗"""
    print("\n" + "#" * 60)
    print("# 步骤2: 数据清洗")
    print("#" * 60)
    start = time.time()
    
    users_clean, items_clean, logs_clean = cleaning_main()
    
    elapsed = time.time() - start
    print(f"\n数据清洗耗时: {elapsed:.1f}秒")
    return users_clean, items_clean, logs_clean


def step_3_metrics(logs_clean, users_clean, items_clean):
    """步骤3：核心指标计算"""
    print("\n" + "#" * 60)
    print("# 步骤3: 12项核心指标计算")
    print("#" * 60)
    start = time.time()
    
    metrics = calculate_all_metrics(logs_clean, users_clean, items_clean)
    
    # 打印汇总
    print_metrics_summary(metrics)
    
    elapsed = time.time() - start
    print(f"\n指标计算耗时: {elapsed:.1f}秒")
    return metrics


def step_4_rfm(logs_clean, users_clean):
    """步骤4：RFM用户分群"""
    print("\n" + "#" * 60)
    print("# 步骤4: RFM用户价值分群（SQL窗口函数）")
    print("#" * 60)
    start = time.time()
    
    rfm_result, segment_stats = run_rfm_analysis(logs_clean, users_clean)
    
    # 保存到SQLite
    db_path = os.path.join(PROJECT_DIR, 'data', 'rfm_analysis.db')
    save_rfm_to_sqlite(rfm_result, db_path)
    
    elapsed = time.time() - start
    print(f"\nRFM分析耗时: {elapsed:.1f}秒")
    return rfm_result, segment_stats


def step_5_visualization(logs_clean, users_clean, items_clean, metrics, rfm_result):
    """步骤5：可视化图表生成"""
    print("\n" + "#" * 60)
    print("# 步骤5: 生成多维度可视化图表")
    print("#" * 60)
    start = time.time()
    
    generate_all_visualizations(logs_clean, users_clean, items_clean, metrics, rfm_result)
    
    elapsed = time.time() - start
    print(f"\n图表生成耗时: {elapsed:.1f}秒")


def print_final_summary(metrics, rfm_result):
    """打印最终运行总结"""
    print("\n\n" + "=" * 60)
    print("          项目运行完成 - 成果总结")
    print("=" * 60)
    
    print("\n【数据规模】")
    print(f"  用户总数: {rfm_result['user_id'].nunique()}")
    print(f"  行为日志: 见data目录")
    
    print("\n【核心指标亮点】")
    print(f"  DAU均值: {metrics.get('dau_mean', 0):.0f}")
    print(f"  转化率(view->pay): {metrics.get('funnel_rates', {}).get('总体转化率(view->pay)', 0):.2%}")
    print(f"  ARPU: {metrics.get('arpu', 0):.2f}元")
    print(f"  复购率: {metrics.get('repurchase_rate', 0):.2%}")
    
    retention = metrics.get('retention', {})
    if retention:
        print("\n【留存率】")
        for k, v in retention.items():
            print(f"  {k}: {v:.2%}")
    
    # RFM关键比例
    hv_pct = (rfm_result['user_segment'] == '重要价值客户').mean()
    sw_pct = (rfm_result['user_segment'] == '沉默唤醒潜力').mean()
    print("\n【RFM分群结果】")
    print(f"  高价值用户占比: {hv_pct:.1%} (目标18%)")
    print(f"  沉默唤醒潜力: {sw_pct:.1%} (目标23%)")
    
    print("\n【生成文件清单】")
    output_dir = os.path.join(PROJECT_DIR, 'output')
    if os.path.exists(output_dir):
        files = sorted(os.listdir(output_dir))
        for f in files:
            if f.endswith('.png'):
                fpath = os.path.join(output_dir, f)
                fsize = os.path.getsize(fpath) / 1024
                print(f"  output/{f} ({fsize:.0f}KB)")
    
    data_dir = os.path.join(PROJECT_DIR, 'data')
    if os.path.exists(data_dir):
        print("\n  data/ 目录数据文件:")
        for f in sorted(os.listdir(data_dir)):
            if f.endswith('.csv') or f.endswith('.db'):
                fpath = os.path.join(data_dir, f)
                fsize = os.path.getsize(fpath) / 1024
                print(f"  data/{f} ({fsize:.0f}KB)")
    
    print("\n" + "=" * 60)
    print("全部完成！图表保存在 output/ 目录")
    print("=" * 60)


def main():
    """主流程：串联所有步骤"""
    # 先检查环境
    if not check_environment():
        print("请修复上述依赖问题后重新运行。\n")
        return 1
    
    total_start = time.time()
    
    # 打印横幅
    print_banner()
    
    try:
        # 步骤1：生成数据
        users_df, items_df, logs_df = step_1_generate()
        
        # 步骤2：数据清洗
        users_clean, items_clean, logs_clean = step_2_cleaning()
        
        # 步骤3：指标计算
        metrics = step_3_metrics(logs_clean, users_clean, items_clean)
        
        # 步骤4：RFM分析
        rfm_result, segment_stats = step_4_rfm(logs_clean, users_clean)
        
        # 步骤5：可视化
        step_5_visualization(logs_clean, users_clean, items_clean, metrics, rfm_result)
        
        # 最终总结
        print_final_summary(metrics, rfm_result)
        
    except Exception as e:
        print(f"\n运行出错: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    total_elapsed = time.time() - total_start
    print(f"\n总运行时间: {total_elapsed:.1f}秒 ({total_elapsed/60:.1f}分钟)")
    return 0


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
