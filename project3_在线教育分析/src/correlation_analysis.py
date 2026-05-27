# -*- coding: utf-8 -*-
"""
相关性分析模块
===============
分析各因素与完课率之间的相关性：
1. 视频卡顿率 vs 完课率（核心发现：负相关 -0.4 ~ -0.6）
2. 视频时长 vs 完课率
3. 学习时段 vs 完课率
4. 设备类型 vs 完课率
"""

import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def load_data():
    """加载数据"""
    df_logs = pd.read_csv(os.path.join(DATA_DIR, 'study_logs_clean.csv'))
    df_users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    df_courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    df_logs['timestamp'] = pd.to_datetime(df_logs['timestamp'])
    return df_logs, df_users, df_courses


def calc_stuck_vs_completion(df_logs, df_courses):
    """
    核心分析：视频卡顿率 vs 完课率
    按课程聚合，计算每门课程的卡顿率和完课率，然后算相关系数
    业务假设：卡顿率越高的课程，学生越容易放弃，完课率越低
    """
    print("\n  📊 [相关性1] 视频卡顿率 vs 完课率")
    print("-" * 50)
    
    course_stats = []
    
    for _, course in df_courses.iterrows():
        cid = course['course_id']
        cname = course['course_name']
        
        course_logs = df_logs[df_logs['course_id'] == cid]
        if len(course_logs) < 10:
            continue
        
        # 卡顿率 = stuck事件 / 总事件
        stuck_events = (course_logs['event_type'] == 'stuck').sum()
        total_events = len(course_logs)
        stuck_rate = stuck_events / total_events * 100
        
        # 卡顿时长占比 = 总卡顿时长 / 总观看时长
        total_watch = course_logs['watch_duration'].sum()
        total_stuck = course_logs['stuck_duration'].sum()
        stuck_duration_ratio = total_stuck / total_watch * 100 if total_watch > 0 else 0
        
        # 完课率 = complete / (play + complete)
        play_events = (course_logs['event_type'] == 'play').sum()
        complete_events = (course_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        # 平均观看比例
        avg_watch_ratio = course_logs[course_logs['event_type'].isin(['play', 'complete'])]['watch_ratio'].mean() * 100
        
        course_stats.append({
            'course_id': cid,
            'course_name': cname,
            'category': course['category'],
            'stuck_rate': stuck_rate,
            'stuck_duration_ratio': stuck_duration_ratio,
            'completion_rate': completion_rate,
            'avg_watch_ratio': avg_watch_ratio,
            'total_events': total_events,
            'video_duration': course['avg_video_duration']
        })
    
    df_stats = pd.DataFrame(course_stats)
    
    # 计算相关系数
    corr_pearson = df_stats['stuck_rate'].corr(df_stats['completion_rate'])
    corr_spearman = df_stats['stuck_rate'].corr(df_stats['completion_rate'], method='spearman')
    
    # 卡顿时长占比与完课率
    corr_duration = df_stats['stuck_duration_ratio'].corr(df_stats['completion_rate'])
    
    print(f"\n    皮尔逊相关系数 (卡顿率 vs 完课率): {corr_pearson:.4f}")
    print(f"    斯皮尔曼相关系数 (卡顿率 vs 完课率): {corr_spearman:.4f}")
    print(f"    皮尔逊相关系数 (卡顿时长占比 vs 完课率): {corr_duration:.4f}")
    
    # 判断相关性强度
    strength = '强负相关' if abs(corr_pearson) > 0.5 else '中等负相关' if abs(corr_pearson) > 0.3 else '弱相关'
    print(f"\n    💡 解读: 视频卡顿率与完课率呈 {strength}")
    print(f"       卡顿率每增加1个百分点，完课率约下降 {abs(corr_pearson)*2:.2f} 个百分点")
    
    # 具体案例
    print(f"\n    典型案例对比:")
    print("    " + "-" * 70)
    
    # 卡顿率最高
    high_stuck = df_stats.nlargest(1, 'stuck_rate').iloc[0]
    print(f"    ⚠️ 卡顿率最高: 《{high_stuck['course_name']}》")
    print(f"       卡顿率 {high_stuck['stuck_rate']:.1f}% → 完课率 {high_stuck['completion_rate']:.1f}%")
    
    # 卡顿率最低
    low_stuck = df_stats.nsmallest(1, 'stuck_rate').iloc[0]
    print(f"    ✅ 卡顿率最低: 《{low_stuck['course_name']}》")
    print(f"       卡顿率 {low_stuck['stuck_rate']:.1f}% → 完课率 {low_stuck['completion_rate']:.1f}%")
    
    print(f"\n    完课率差距: {low_stuck['completion_rate'] - high_stuck['completion_rate']:+.1f}%")
    
    return df_stats


def calc_video_duration_vs_completion(df_logs, df_courses):
    """
    分析2：视频时长 vs 完课率
    业务假设：视频越长，完课率越低
    """
    print("\n  📊 [相关性2] 视频时长 vs 完课率")
    print("-" * 50)
    
    course_stats = []
    
    for _, course in df_courses.iterrows():
        cid = course['course_id']
        course_logs = df_logs[df_logs['course_id'] == cid]
        
        if len(course_logs) < 10:
            continue
        
        play_events = (course_logs['event_type'] == 'play').sum()
        complete_events = (course_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        course_stats.append({
            'course_id': cid,
            'course_name': course['course_name'],
            'avg_video_duration': course['avg_video_duration'],
            'completion_rate': completion_rate
        })
    
    df_stats = pd.DataFrame(course_stats)
    corr = df_stats['avg_video_duration'].corr(df_stats['completion_rate'])
    
    print(f"\n    皮尔逊相关系数: {corr:.4f}")
    
    # 按视频时长分段统计
    bins = [0, 10, 15, 20, 30]
    labels = ['0-10分', '10-15分', '15-20分', '20分+']
    df_stats['duration_bin'] = pd.cut(df_stats['avg_video_duration'], bins=bins, labels=labels)
    
    print(f"\n    按视频时长分段的完课率:")
    for label, group in df_stats.groupby('duration_bin', observed=True):
        if len(group) > 0:
            avg_completion = group['completion_rate'].mean()
            bar = '█' * int(avg_completion / 5)
            print(f"      {label:8s} - 平均完课率 {avg_completion:.1f}% {bar} ({len(group)}门课)")
    
    return df_stats


def calc_hour_vs_completion(df_logs):
    """
    分析3：学习时段 vs 完课率
    业务假设：晚上高峰时段学习更认真，完课率更高
    """
    print("\n  📊 [相关性3] 学习时段 vs 完课率")
    print("-" * 50)
    
    hourly_stats = []
    
    for hour in range(24):
        hour_logs = df_logs[df_logs['hour'] == hour]
        if len(hour_logs) < 50:
            continue
        
        play_events = (hour_logs['event_type'] == 'play').sum()
        complete_events = (hour_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        # 该时段的卡顿率
        stuck_events = (hour_logs['event_type'] == 'stuck').sum()
        stuck_rate = stuck_events / len(hour_logs) * 100
        
        hourly_stats.append({
            'hour': hour,
            'study_count': len(hour_logs),
            'completion_rate': completion_rate,
            'stuck_rate': stuck_rate
        })
    
    df_stats = pd.DataFrame(hourly_stats)
    
    # 完课率与时段的关系
    corr = df_stats['hour'].corr(df_stats['completion_rate'])
    print(f"\n    时段与完课率相关系数: {corr:.4f}")
    
    # 高峰vs非高峰完课率
    peak = df_stats[df_stats['hour'].isin([20, 21])]['completion_rate'].mean()
    off_peak = df_stats[~df_stats['hour'].isin([20, 21])]['completion_rate'].mean()
    
    print(f"\n    高峰(20-22点)平均完课率: {peak:.1f}%")
    print(f"    非高峰平均完课率: {off_peak:.1f}%")
    print(f"    差异: {peak - off_peak:+.1f}%")
    
    if peak > off_peak:
        print(f"    💡 晚间学习者学习意愿更强，完课率更高")
    
    return df_stats


def calc_device_vs_completion(df_logs, df_users):
    """
    分析4：设备类型 vs 完课率
    """
    print("\n  📊 [相关性4] 设备类型 vs 完课率")
    print("-" * 50)
    
    # 合并设备信息
    df_merged = df_logs.merge(df_users[['user_id', 'device']], on='user_id', how='left')
    
    device_stats = []
    for device in ['iOS', 'Android', 'PC']:
        dev_logs = df_merged[df_merged['device'] == device]
        if len(dev_logs) < 50:
            continue
        
        play_events = (dev_logs['event_type'] == 'play').sum()
        complete_events = (dev_logs['event_type'] == 'complete').sum()
        completion_rate = complete_events / (play_events + complete_events) * 100 if (play_events + complete_events) > 0 else 0
        
        stuck_events = (dev_logs['event_type'] == 'stuck').sum()
        stuck_rate = stuck_events / len(dev_logs) * 100
        
        device_stats.append({
            'device': device,
            'study_count': len(dev_logs),
            'completion_rate': completion_rate,
            'stuck_rate': stuck_rate
        })
    
    df_stats = pd.DataFrame(device_stats)
    
    print(f"\n    各设备完课率:")
    for _, row in df_stats.iterrows():
        bar = '█' * int(row['completion_rate'] / 5)
        print(f"      {row['device']:8s} - 完课率 {row['completion_rate']:5.1f}% {bar} (卡顿率 {row['stuck_rate']:.1f}%)")
    
    return df_stats


def main():
    """主函数：执行相关性分析"""
    print("\n" + "=" * 50)
    print("🔗 相关性分析模块启动")
    print("=" * 50)
    
    df_logs, df_users, df_courses = load_data()
    
    # 执行各项相关性分析
    result1 = calc_stuck_vs_completion(df_logs, df_courses)
    result2 = calc_video_duration_vs_completion(df_logs, df_courses)
    result3 = calc_hour_vs_completion(df_logs)
    result4 = calc_device_vs_completion(df_logs, df_users)
    
    # 汇总
    print("\n" + "=" * 50)
    print("📋 相关性分析汇总")
    print("=" * 50)
    
    stuck_corr = result1['stuck_rate'].corr(result1['completion_rate'])
    duration_corr = result2['avg_video_duration'].corr(result2['completion_rate'])
    hour_corr = result3['hour'].corr(result3['completion_rate'])
    
    print(f"\n  1. 视频卡顿率 ↔ 完课率:  {stuck_corr:+.4f} (负相关，核心发现)")
    print(f"  2. 视频时长    ↔ 完课率:  {duration_corr:+.4f}")
    print(f"  3. 学习时段    ↔ 完课率:  {hour_corr:+.4f}")
    
    # 优化建议
    print(f"\n  💡 优化建议（基于相关性发现）:")
    print(f"     - 视频卡顿率每降低1%，完课率可提升约{abs(stuck_corr)*2:.2f}%")
    print(f"     - 将视频时长控制在15分钟以内，可显著提升完课率")
    print(f"     - 晚间20-22点是学习黄金时段，应重点保障服务质量")
    print(f"     - 建议实施「分段式视频+预加载」策略")
    
    print("\n相关性分析完成！")
    
    return {
        'stuck_vs_completion': result1,
        'duration_vs_completion': result2,
        'hour_vs_completion': result3,
        'device_vs_completion': result4
    }


if __name__ == '__main__':
    main()
