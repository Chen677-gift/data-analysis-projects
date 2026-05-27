# -*- coding: utf-8 -*-
"""
探索性分析模块
===============
使用 Pandas + NumPy 进行探索性数据分析：
1. 学习时段分布（24小时分布 + 周几分布）
2. 课程完课率计算与排名
3. 学习时长分布统计
4. 设备偏好与完课率关系
5. 事件类型分布
"""

import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')


def load_clean_data():
    """加载清洗后的数据"""
    df_logs = pd.read_csv(os.path.join(DATA_DIR, 'study_logs_clean.csv'))
    df_logs['timestamp'] = pd.to_datetime(df_logs['timestamp'])
    df_users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    df_courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    return df_logs, df_users, df_courses


def analyze_hourly_distribution(df_logs):
    """
    分析24小时学习分布
    重点关注 20:00-22:00 高峰
    """
    print("\n  📊 [分析1] 24小时学习时段分布")
    print("-" * 50)
    
    hourly = df_logs['hour'].value_counts().sort_index()
    
    # 各时段占比
    total = len(df_logs)
    peak_count = hourly.loc[20:21].sum() if 20 in hourly.index and 21 in hourly.index else 0
    peak_pct = peak_count / total * 100
    
    print(f"\n    学习高峰 20:00-22:00: {peak_count} 条记录 ({peak_pct:.1f}%)")
    
    # Top5 高峰时段
    print(f"\n    各时段学习量 Top5:")
    top5 = hourly.sort_values(ascending=False).head(5)
    for h, c in top5.items():
        bar = '█' * int(c / top5.max() * 30)
        print(f"      {h:02d}:00 - {c:5d} 条 {bar}")
    
    # 低谷时段
    print(f"\n    各时段学习量 Bottom3:")
    bot3 = hourly.sort_values(ascending=True).head(3)
    for h, c in bot3.items():
        print(f"      {h:02d}:00 - {c:5d} 条")
    
    return hourly


def analyze_completion_rate(df_logs, df_courses):
    """
    计算各课程完课率
    完课率 = complete事件数 / 总play事件数（按课程聚合）
    """
    print("\n  📊 [分析2] 各课程完课率排名")
    print("-" * 50)
    
    # 按课程统计
    completion_stats = []
    
    for _, course in df_courses.iterrows():
        cid = course['course_id']
        cname = course['course_name']
        cat = course['category']
        
        course_logs = df_logs[df_logs['course_id'] == cid]
        
        # 用不同口径计算完课率
        # 口径1: complete事件 / 所有事件
        complete_events = (course_logs['event_type'] == 'complete').sum()
        total_events = len(course_logs)
        rate_by_complete = complete_events / total_events * 100 if total_events > 0 else 0
        
        # 口径2: 观看比例>90%的play事件 / 总play事件（更严格）
        play_logs = course_logs[course_logs['event_type'] == 'play']
        if len(play_logs) > 0:
            high_watch = (play_logs['watch_ratio'] >= 0.9).sum()
            rate_by_watch = high_watch / len(play_logs) * 100
        else:
            rate_by_watch = 0
        
        # 综合完课率（加权平均）
        completion_rate = rate_by_complete * 0.4 + rate_by_watch * 0.6
        
        completion_stats.append({
            'course_id': cid,
            'course_name': cname,
            'category': cat,
            'total_events': total_events,
            'complete_events': complete_events,
            'completion_rate': completion_rate,
            'rate_by_complete': rate_by_complete,
            'rate_by_watch': rate_by_watch
        })
    
    df_completion = pd.DataFrame(completion_stats)
    df_completion = df_completion.sort_values('completion_rate', ascending=False)
    
    # Top5
    print(f"\n    🏆 完课率 Top5:")
    for _, row in df_completion.head(5).iterrows():
        bar = '█' * int(row['completion_rate'] / 5)
        print(f"      {row['course_name'][:15]:15s} ({row['category']:4s}) - {row['completion_rate']:5.1f}% {bar}")
    
    # Bottom5
    print(f"\n    ⚠️ 完课率 Bottom5:")
    for _, row in df_completion.tail(5).iterrows():
        bar = '░' * int(row['completion_rate'] / 5)
        print(f"      {row['course_name'][:15]:15s} ({row['category']:4s}) - {row['completion_rate']:5.1f}% {bar}")
    
    # 按类别统计
    print(f"\n    📚 按类别平均完课率:")
    cat_avg = df_completion.groupby('category')['completion_rate'].mean().sort_values(ascending=False)
    for cat, rate in cat_avg.items():
        print(f"      {cat:6s} - {rate:.1f}%")
    
    return df_completion


def analyze_study_duration(df_logs):
    """
    分析单次学习时长分布
    """
    print("\n  📊 [分析3] 单次学习时长分布")
    print("-" * 50)
    
    durations = df_logs['watch_duration']
    
    print(f"\n    基本统计:")
    print(f"      均值: {durations.mean():.1f} 分钟")
    print(f"      中位数: {durations.median():.1f} 分钟")
    print(f"      标准差: {durations.std():.1f} 分钟")
    print(f"      最大值: {durations.max()} 分钟")
    
    # 分位数
    q25, q75 = durations.quantile([0.25, 0.75])
    print(f"      25%分位: {q25:.1f} 分钟")
    print(f"      75%分位: {q75:.1f} 分钟")
    
    # 时长分段
    bins = [0, 3, 5, 10, 15, 20, 30, 60, 999]
    labels = ['0-3分', '3-5分', '5-10分', '10-15分', '15-20分', '20-30分', '30-60分', '60分+']
    df_logs['duration_segment'] = pd.cut(durations, bins=bins, labels=labels, right=True)
    segment_counts = df_logs['duration_segment'].value_counts().sort_index()
    
    print(f"\n    时长分段分布:")
    for seg, cnt in segment_counts.items():
        bar = '█' * int(cnt / segment_counts.max() * 25)
        print(f"      {seg:8s} - {cnt:5d} 条 {bar}")
    
    return durations.describe()


def analyze_device_preference(df_logs, df_users):
    """
    分析设备偏好及其与完课率的关系
    """
    print("\n  📊 [分析4] 设备偏好分析")
    print("-" * 50)
    
    # 合并用户设备信息
    df_merged = df_logs.merge(df_users[['user_id', 'device']], on='user_id', how='left')
    
    # 设备使用分布
    print(f"\n    设备使用分布:")
    device_dist = df_merged['device'].value_counts()
    for dev, cnt in device_dist.items():
        pct = cnt / len(df_merged) * 100
        bar = '█' * int(cnt / device_dist.max() * 25)
        print(f"      {dev:8s} - {cnt:5d} 条 ({pct:.1f}%) {bar}")
    
    # 各设备完课率
    print(f"\n    各设备完课率:")
    for device in df_merged['device'].unique():
        dev_logs = df_merged[df_merged['device'] == device]
        complete_rate = (dev_logs['event_type'] == 'complete').mean() * 100
        avg_duration = dev_logs['watch_duration'].mean()
        print(f"      {device:8s} - 完课率 {complete_rate:.1f}%, 平均观看 {avg_duration:.1f} 分钟")
    
    return df_merged


def analyze_event_distribution(df_logs):
    """
    分析事件类型分布
    """
    print("\n  📊 [分析5] 事件类型分布")
    print("-" * 50)
    
    event_dist = df_logs['event_type'].value_counts()
    total = len(df_logs)
    
    print(f"\n    事件统计:")
    for event, cnt in event_dist.items():
        pct = cnt / total * 100
        emoji = {'play': '▶️', 'pause': '⏸️', 'complete': '✅', 
                 'buffer': '⏳', 'stuck': '⚠️', 'quit': '🚪'}.get(event, '📝')
        bar = '█' * int(cnt / event_dist.max() * 25)
        print(f"      {emoji} {event:8s} - {cnt:5d} 条 ({pct:.1f}%) {bar}")
    
    return event_dist


def analyze_weekly_pattern(df_logs):
    """
    分析周学习模式（工作日 vs 周末）
    """
    print("\n  📊 [分析6] 周学习模式分析")
    print("-" * 50)
    
    # 重新计算weekday（0=周一, 6=周日）
    df_logs['weekday_name'] = df_logs['timestamp'].dt.day_name()
    weekday_cn = {0: '周一', 1: '周二', 2: '周三', 3: '周四', 4: '周五', 5: '周六', 6: '周日'}
    df_logs['weekday_cn'] = df_logs['timestamp'].dt.weekday.map(weekday_cn)
    
    daily_counts = df_logs['weekday_cn'].value_counts()
    # 按正确顺序排列
    ordered = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    daily_counts = daily_counts.reindex(ordered)
    
    print(f"\n    每日学习量:")
    for day, cnt in daily_counts.items():
        bar = '█' * int(cnt / daily_counts.max() * 25)
        print(f"      {day} - {cnt:5d} 条 {bar}")
    
    # 工作日vs周末
    weekday_avg = daily_counts[:5].mean()
    weekend_avg = daily_counts[5:].mean()
    print(f"\n    工作日平均: {weekday_avg:.0f} 条/天")
    print(f"    周末平均: {weekend_avg:.0f} 条/天")
    print(f"    周末效应: {'+' if weekend_avg > weekday_avg else ''}{weekend_avg/weekday_avg*100-100:.1f}%")
    
    return daily_counts


def main():
    """主函数：执行探索性分析"""
    print("\n" + "=" * 50)
    print("📈 探索性分析模块启动")
    print("=" * 50)
    
    df_logs, df_users, df_courses = load_clean_data()
    
    # 执行各项分析
    hourly_dist = analyze_hourly_distribution(df_logs)
    completion = analyze_completion_rate(df_logs, df_courses)
    duration_stats = analyze_study_duration(df_logs)
    device_analysis = analyze_device_preference(df_logs, df_users)
    event_dist = analyze_event_distribution(df_logs)
    weekly_pattern = analyze_weekly_pattern(df_logs)
    
    # 汇总关键发现
    print("\n" + "=" * 50)
    print("📋 探索性分析关键发现")
    print("=" * 50)
    
    peak_count = hourly_dist.loc[20:21].sum()
    print(f"\n  1. 学习高峰: 20:00-22:00 占总学习量的 {peak_count/len(df_logs)*100:.1f}%")
    print(f"  2. 完课率范围: {completion['completion_rate'].min():.1f}% ~ {completion['completion_rate'].max():.1f}%")
    print(f"  3. 平均单次观看时长: {df_logs['watch_duration'].mean():.1f} 分钟")
    
    # 完课率最高的课程
    top_course = completion.iloc[0]
    print(f"  4. 完课率最高课程: 《{top_course['course_name']}》({top_course['completion_rate']:.1f}%)")
    
    # 卡顿事件
    stuck_pct = (df_logs['event_type'] == 'stuck').mean() * 100
    print(f"  5. 卡顿事件占比: {stuck_pct:.1f}%")
    
    print("\n探索性分析完成！")
    
    return {
        'hourly_dist': hourly_dist,
        'completion': completion,
        'duration_stats': duration_stats,
        'device_analysis': device_analysis,
        'event_dist': event_dist,
        'weekly_pattern': weekly_pattern
    }


if __name__ == '__main__':
    main()
