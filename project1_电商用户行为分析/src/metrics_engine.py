# -*- coding: utf-8 -*-
"""
核心指标计算引擎
设计并计算电商平台的12项核心运营指标

指标列表：
  1. DAU（日活跃用户）
  2. WAU（周活跃用户）
  3. MAU（月活跃用户）
  4. 次日留存率
  5. 7日留存率
  6. 30日留存率
  7. 转化漏斗（view -> click -> cart -> pay）
  8. ARPU（每用户平均收入）
  9. ARPPU（每付费用户平均收入）
 10. 客单价
 11. 人均消费频次
 12. 复购率
 13. 日均活跃时长
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def compute_dau(logs_df):
    """
    计算DAU（日活跃用户）
    每日独立活跃用户数
    """
    logs_df['date'] = pd.to_datetime(logs_df['timestamp']).dt.date
    dau = logs_df.groupby('date')['user_id'].nunique().reset_index()
    dau.columns = ['date', 'dau']
    return dau


def compute_wau(logs_df):
    """
    计算WAU（周活跃用户）
    每周独立活跃用户数
    """
    logs_df['week'] = pd.to_datetime(logs_df['timestamp']).dt.to_period('W')
    wau = logs_df.groupby('week')['user_id'].nunique().reset_index()
    wau.columns = ['week', 'wau']
    return wau


def compute_mau(logs_df):
    """
    计算MAU（月活跃用户）
    每月独立活跃用户数
    """
    logs_df['month'] = pd.to_datetime(logs_df['timestamp']).dt.to_period('M')
    mau = logs_df.groupby('month')['user_id'].nunique().reset_index()
    mau.columns = ['month', 'mau']
    return mau


def compute_retention(logs_df, users_df, day_list=[1, 7, 30]):
    """
    计算留存率
    按照用户注册日期分组（cohort），计算第N日留存率
    
    留存率 = 注册后第N天仍有活跃行为的用户数 / 当天注册的总用户数
    
    返回：
      - retention_rates: 各cohort的留存率字典
      - cohort_matrix: 用于热力图的留存矩阵
    """
    logs_df = logs_df.copy()
    users_df = users_df.copy()
    
    # 统一日期格式
    logs_df['date'] = pd.to_datetime(logs_df['timestamp']).dt.date
    users_df['register_date'] = pd.to_datetime(users_df['register_date']).dt.date
    
    # 每个用户首次活跃日期
    user_first_active = logs_df.groupby('user_id')['date'].min().reset_index()
    user_first_active.columns = ['user_id', 'first_active_date']
    
    # 每个用户的活跃日期集合
    user_active_dates = logs_df.groupby('user_id')['date'].apply(set).reset_index()
    user_active_dates.columns = ['user_id', 'active_dates']
    
    # 合并用户注册信息
    user_info = pd.merge(users_df[['user_id', 'register_date']], 
                          user_active_dates, on='user_id', how='inner')
    
    # 按注册日期分组（cohort）
    cohorts = user_info.groupby('register_date')
    
    retention_result = {}
    
    for reg_date, group in cohorts:
        reg_date = pd.Timestamp(reg_date)
        total_users = len(group)
        if total_users < 5:  # 太小的cohort忽略
            continue
        
        retention_result[reg_date] = {'total': total_users}
        
        for n in day_list:
            target_date = (reg_date + timedelta(days=n)).date()
            # 统计在目标日期有活跃的用户数
            retained = 0
            for _, row in group.iterrows():
                if target_date in row['active_dates']:
                    retained += 1
            retention_result[reg_date][f'day_{n}'] = retained / total_users
    
    # 构建留存矩阵DataFrame（用于热力图）
    cohort_df = pd.DataFrame.from_dict(retention_result, orient='index')
    cohort_df = cohort_df.sort_index()
    
    # 计算整体平均留存率
    avg_retention = {}
    for n in day_list:
        col = f'day_{n}'
        if col in cohort_df.columns:
            avg_retention[f'{n}日留存率'] = cohort_df[col].mean()
    
    return avg_retention, cohort_df, retention_result


def compute_conversion_funnel(logs_df):
    """
    计算转化漏斗
    view -> click -> cart -> pay 各环节转化率和流失率
    """
    event_counts = logs_df['event_type'].value_counts()
    
    funnel = {}
    for evt in ['view', 'click', 'cart', 'pay']:
        funnel[evt] = event_counts.get(evt, 0)
    
    # 计算各环节转化率
    funnel_rates = {}
    steps = ['view', 'click', 'cart', 'pay']
    
    # 总浏览到支付的转化率
    if funnel['view'] > 0:
        funnel_rates['总体转化率(view->pay)'] = funnel['pay'] / funnel['view']
    
    # 各环节转化率
    for i in range(len(steps) - 1):
        from_step = steps[i]
        to_step = steps[i + 1]
        if funnel[from_step] > 0:
            funnel_rates[f'{from_step}->{to_step}转化率'] = funnel[to_step] / funnel[from_step]
        
        # 流失率
        if funnel[from_step] > 0:
            funnel_rates[f'{from_step}->{to_step}流失率'] = 1 - funnel[to_step] / funnel[from_step]
    
    return funnel, funnel_rates


def compute_arpu(logs_df, users_df):
    """
    计算ARPU（每用户平均收入）
    ARPU = 总收入 / 总用户数
    """
    # 支付行为对应的收入
    pay_logs = logs_df[logs_df['event_type'] == 'pay']
    total_revenue = pay_logs['price'].sum()
    total_users = users_df['user_id'].nunique()
    
    arpu = total_revenue / total_users if total_users > 0 else 0
    return arpu


def compute_arppu(logs_df):
    """
    计算ARPPU（每付费用户平均收入）
    ARPPU = 总收入 / 付费用户数
    """
    pay_logs = logs_df[logs_df['event_type'] == 'pay']
    total_revenue = pay_logs['price'].sum()
    paying_users = pay_logs['user_id'].nunique()
    
    arppu = total_revenue / paying_users if paying_users > 0 else 0
    return arppu


def compute_avg_order_value(logs_df):
    """
    计算客单价（每次支付的平均金额）
    客单价 = 总收入 / 支付订单数
    这里用每个session的pay事件来近似订单
    """
    pay_logs = logs_df[logs_df['event_type'] == 'pay'].copy()
    if len(pay_logs) == 0:
        return 0
    
    total_revenue = pay_logs['price'].sum()
    # 用session数近似订单数
    n_orders = pay_logs['session_id'].nunique()
    
    aov = total_revenue / n_orders if n_orders > 0 else 0
    return aov


def compute_avg_purchase_frequency(logs_df):
    """
    计算人均消费频次
    人均消费频次 = 总支付订单数 / 付费用户数
    """
    pay_logs = logs_df[logs_df['event_type'] == 'pay']
    n_orders = pay_logs['session_id'].nunique()
    paying_users = pay_logs['user_id'].nunique()
    
    freq = n_orders / paying_users if paying_users > 0 else 0
    return freq


def compute_repurchase_rate(logs_df):
    """
    计算复购率
    复购率 = 购买2天及以上的用户数 / 总付费用户数
    用不同天数来衡量复购，比session数更合理
    """
    pay_logs = logs_df[logs_df['event_type'] == 'pay'].copy()
    pay_logs['date'] = pd.to_datetime(pay_logs['timestamp']).dt.date
    user_purchase_days = pay_logs.groupby('user_id')['date'].nunique()
    
    paying_users = len(user_purchase_days)
    repurchase_users = len(user_purchase_days[user_purchase_days >= 2])
    
    rate = repurchase_users / paying_users if paying_users > 0 else 0
    return rate


def compute_avg_session_duration(logs_df):
    """
    计算日均活跃时长
    用每个session的时间跨度来近似
    """
    logs_df = logs_df.copy()
    logs_df['timestamp'] = pd.to_datetime(logs_df['timestamp'])
    
    # 每个session的时间跨度
    session_duration = logs_df.groupby('session_id')['timestamp'].agg(['min', 'max'])
    session_duration['duration_minutes'] = (
        session_duration['max'] - session_duration['min']
    ).dt.total_seconds() / 60.0
    
    # 过滤异常值（超过3小时视为异常）
    session_duration = session_duration[session_duration['duration_minutes'] <= 180]
    
    avg_duration = session_duration['duration_minutes'].mean()
    return avg_duration


def calculate_all_metrics(logs_df, users_df, items_df):
    """
    计算所有12项核心指标的主入口
    """
    print("\n" + "=" * 50)
    print("核心指标计算引擎")
    print("=" * 50)
    
    metrics = {}
    
    # 1. DAU
    print("\n  [1/12] 计算 DAU...")
    dau_df = compute_dau(logs_df)
    metrics['dau'] = dau_df
    metrics['dau_mean'] = dau_df['dau'].mean()
    print(f"    近30天平均DAU: {metrics['dau_mean']:.0f}")
    
    # 2. WAU
    print("  [2/12] 计算 WAU...")
    wau_df = compute_wau(logs_df)
    metrics['wau'] = wau_df
    metrics['wau_mean'] = wau_df['wau'].mean()
    print(f"    平均WAU: {metrics['wau_mean']:.0f}")
    
    # 3. MAU
    print("  [3/12] 计算 MAU...")
    mau_df = compute_mau(logs_df)
    metrics['mau'] = mau_df
    metrics['mau_mean'] = mau_df['mau'].mean()
    print(f"    平均MAU: {metrics['mau_mean']:.0f}")
    
    # 4-6. 留存率
    print("  [4-6/12] 计算留存率（次日/7日/30日）...")
    avg_retention, cohort_df, retention_detail = compute_retention(logs_df, users_df)
    metrics['retention'] = avg_retention
    metrics['cohort_matrix'] = cohort_df
    metrics['retention_detail'] = retention_detail
    for k, v in avg_retention.items():
        print(f"    {k}: {v:.2%}")
    
    # 7. 转化漏斗
    print("  [7/12] 计算转化漏斗...")
    funnel, funnel_rates = compute_conversion_funnel(logs_df)
    metrics['funnel'] = funnel
    metrics['funnel_rates'] = funnel_rates
    for k, v in funnel.items():
        print(f"    {k}: {v}次")
    for k, v in funnel_rates.items():
        print(f"    {k}: {v:.2%}")
    
    # 8. ARPU
    print("  [8/12] 计算 ARPU...")
    arpu = compute_arpu(logs_df, users_df)
    metrics['arpu'] = arpu
    print(f"    ARPU: {arpu:.2f}元")
    
    # 9. ARPPU
    print("  [9/12] 计算 ARPPU...")
    arppu = compute_arppu(logs_df)
    metrics['arppu'] = arppu
    print(f"    ARPPU: {arppu:.2f}元")
    
    # 10. 客单价
    print("  [10/12] 计算客单价...")
    aov = compute_avg_order_value(logs_df)
    metrics['aov'] = aov
    print(f"    客单价: {aov:.2f}元")
    
    # 11. 人均消费频次
    print("  [11/12] 计算人均消费频次...")
    freq = compute_avg_purchase_frequency(logs_df)
    metrics['avg_frequency'] = freq
    print(f"    人均消费频次: {freq:.2f}次")
    
    # 12. 复购率
    print("  [12/12] 计算复购率...")
    repurchase = compute_repurchase_rate(logs_df)
    metrics['repurchase_rate'] = repurchase
    print(f"    复购率: {repurchase:.2%}")
    
    # 13. 日均活跃时长
    print("  [13/13] 计算日均活跃时长...")
    avg_duration = compute_avg_session_duration(logs_df)
    metrics['avg_session_duration'] = avg_duration
    print(f"    平均session时长: {avg_duration:.1f}分钟")
    
    print("\n" + "=" * 50)
    print("全部指标计算完成！")
    print("=" * 50)
    
    return metrics


def print_metrics_summary(metrics):
    """打印指标汇总报告"""
    print("\n" + "=" * 60)
    print("          电商核心指标体系汇总报告")
    print("=" * 60)
    
    print("\n【活跃度指标】")
    print(f"  DAU（日活跃用户均值）: {metrics.get('dau_mean', 0):.0f}")
    print(f"  WAU（周活跃用户均值）: {metrics.get('wau_mean', 0):.0f}")
    print(f"  MAU（月活跃用户均值）: {metrics.get('mau_mean', 0):.0f}")
    
    print("\n【留存率指标】")
    for k, v in metrics.get('retention', {}).items():
        print(f"  {k}: {v:.2%}")
    
    print("\n【转化漏斗】")
    funnel = metrics.get('funnel', {})
    for k, v in funnel.items():
        print(f"  {k}: {v:,}次")
    print("  --- 转化率 ---")
    for k, v in metrics.get('funnel_rates', {}).items():
        if '转化率' in k:
            print(f"  {k}: {v:.2%}")
    
    print("\n【收入指标】")
    print(f"  ARPU（每用户平均收入）: {metrics.get('arpu', 0):.2f}元")
    print(f"  ARPPU（每付费用户平均收入）: {metrics.get('arppu', 0):.2f}元")
    print(f"  客单价: {metrics.get('aov', 0):.2f}元")
    
    print("\n【消费行为指标】")
    print(f"  人均消费频次: {metrics.get('avg_frequency', 0):.2f}次")
    print(f"  复购率: {metrics.get('repurchase_rate', 0):.2%}")
    print(f"  平均活跃时长: {metrics.get('avg_session_duration', 0):.1f}分钟")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    # 测试用：直接加载清洗后的数据运行
    import os
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    logs = pd.read_csv(os.path.join(data_dir, 'user_behavior_log_cleaned.csv'))
    users = pd.read_csv(os.path.join(data_dir, 'users_cleaned.csv'))
    items = pd.read_csv(os.path.join(data_dir, 'items_cleaned.csv'))
    
    metrics = calculate_all_metrics(logs, users, items)
    print_metrics_summary(metrics)
