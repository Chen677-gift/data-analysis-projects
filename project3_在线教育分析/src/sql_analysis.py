# -*- coding: utf-8 -*-
"""
SQL聚合分析模块
================
使用 SQLite 进行聚合计算：
1. 各课程完课率排名
2. 知识点（视频）停留时长分析
3. 周学习趋势
4. 学习活跃度分层（RFM思路）
5. 时段-完课率关联
"""

import sqlite3
import pandas as pd
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(DATA_DIR, 'edu_analysis.db')


def get_connection():
    """获取数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def analyze_course_completion():
    """
    SQL分析1：各课程完课率排名
    完课率 = complete事件数 / play事件总数
    """
    print("\n  📊 [SQL分析1] 各课程完课率排名")
    print("-" * 50)
    
    conn = get_connection()
    
    query = """
    SELECT 
        c.course_id,
        c.course_name,
        c.category,
        COUNT(CASE WHEN l.event_type = 'complete' THEN 1 END) as complete_count,
        COUNT(CASE WHEN l.event_type = 'play' THEN 1 END) as play_count,
        COUNT(l.log_id) as total_events,
        ROUND(
            COUNT(CASE WHEN l.event_type = 'complete' THEN 1 END) * 100.0 / 
            NULLIF(COUNT(CASE WHEN l.event_type = 'play' THEN 1 END), 0), 
        2) as completion_rate,
        ROUND(AVG(l.watch_duration), 1) as avg_watch_duration,
        ROUND(AVG(l.video_duration), 1) as avg_video_duration
    FROM courses c
    LEFT JOIN study_logs l ON c.course_id = l.course_id
    GROUP BY c.course_id, c.course_name, c.category
    ORDER BY completion_rate DESC
    """
    
    df = pd.read_sql_query(query, conn)
    
    print(f"\n    各课程完课率排名 (Top10):")
    print("    " + "-" * 70)
    print(f"    {'排名':<4s} {'课程名':<18s} {'类别':<6s} {'完课率':>6s} {'播放数':>7s} {'完课数':>7s}")
    print("    " + "-" * 70)
    for i, row in df.head(10).iterrows():
        print(f"    {i+1:<4d} {row['course_name'][:16]:<18s} {row['category']:<6s} {row['completion_rate']:>5.1f}% {row['play_count']:>7d} {row['complete_count']:>7d}")
    
    print(f"\n    各课程完课率排名 (Bottom5):")
    print("    " + "-" * 70)
    for i, row in df.tail(5).iterrows():
        print(f"    {i+1:<4d} {row['course_name'][:16]:<18s} {row['category']:<6s} {row['completion_rate']:>5.1f}% {row['play_count']:>7d} {row['complete_count']:>7d}")
    
    # 按类别聚合
    print(f"\n    按类别完课率:")
    cat_stats = df.groupby('category')['completion_rate'].agg(['mean', 'count'])
    cat_stats = cat_stats.sort_values('mean', ascending=False)
    for cat, row in cat_stats.iterrows():
        print(f"      {cat:<6s} - 平均完课率 {row['mean']:5.1f}% (共{int(row['count'])}门课)")
    
    conn.close()
    return df


def analyze_chapter_duration():
    """
    SQL分析2：知识点（视频）停留时长分析
    找出学生花最多时间/最少时间的视频
    """
    print("\n  📊 [SQL分析2] 知识点停留时长分析")
    print("-" * 50)
    
    conn = get_connection()
    
    query = """
    SELECT 
        c.course_name,
        l.video_id,
        l.chapter_id,
        c.category,
        COUNT(*) as view_count,
        ROUND(AVG(l.watch_duration), 1) as avg_stay_duration,
        ROUND(AVG(l.video_duration), 1) as video_duration,
        ROUND(AVG(l.watch_duration) * 100.0 / NULLIF(AVG(l.video_duration), 0), 1) as engagement_ratio
    FROM study_logs l
    JOIN courses c ON l.course_id = c.course_id
    WHERE l.event_type IN ('play', 'complete', 'pause')
    GROUP BY l.video_id, l.chapter_id, c.course_name, c.category
    HAVING view_count >= 5
    ORDER BY avg_stay_duration DESC
    LIMIT 15
    """
    
    df_top = pd.read_sql_query(query, conn)
    
    print(f"\n    停留时长最长 Top10 视频:")
    print("    " + "-" * 80)
    print(f"    {'课程名':<16s} {'章节':>4s} {'观看次数':>6s} {'平均停留':>8s} {'视频时长':>8s} {'参与度':>6s}")
    print("    " + "-" * 80)
    for _, row in df_top.head(10).iterrows():
        print(f"    {row['course_name'][:14]:<16s} {row['chapter_id']:>4d} {row['view_count']:>6d} {row['avg_stay_duration']:>7.1f}分 {row['video_duration']:>7.1f}分 {row['engagement_ratio']:>5.1f}%")
    
    # 参与度最高的视频（停留/视频时长比例）
    query2 = """
    SELECT 
        c.course_name,
        l.video_id,
        l.chapter_id,
        COUNT(*) as view_count,
        ROUND(AVG(l.watch_duration), 1) as avg_stay_duration,
        ROUND(AVG(l.video_duration), 1) as video_duration,
        ROUND(AVG(l.watch_duration) * 100.0 / NULLIF(AVG(l.video_duration), 0), 1) as engagement_ratio
    FROM study_logs l
    JOIN courses c ON l.course_id = c.course_id
    WHERE l.event_type IN ('play', 'complete')
    GROUP BY l.video_id, l.chapter_id, c.course_name
    HAVING view_count >= 10
    ORDER BY engagement_ratio DESC
    LIMIT 10
    """
    
    df_eng = pd.read_sql_query(query2, conn)
    
    print(f"\n    学生参与度最高 Top5 视频:")
    for _, row in df_eng.head(5).iterrows():
        print(f"      《{row['course_name']}》第{row['chapter_id']}章 - 参与度 {row['engagement_ratio']:.0f}% ({row['view_count']}次观看)")
    
    conn.close()
    return df_top


def analyze_weekly_trend():
    """
    SQL分析3：周学习趋势
    按周统计学习量变化
    """
    print("\n  📊 [SQL分析3] 周学习趋势")
    print("-" * 50)
    
    conn = get_connection()
    
    query = """
    SELECT 
        strftime('%Y-%W', timestamp) as year_week,
        COUNT(*) as study_count,
        COUNT(DISTINCT user_id) as active_users,
        COUNT(DISTINCT course_id) as active_courses,
        ROUND(AVG(watch_duration), 1) as avg_duration,
        ROUND(SUM(watch_duration) * 1.0 / 60, 1) as total_hours
    FROM study_logs
    GROUP BY year_week
    ORDER BY year_week
    """
    
    df = pd.read_sql_query(query, conn)
    
    print(f"\n    周学习趋势 (最近10周):")
    print("    " + "-" * 80)
    print(f"    {'周次':<10s} {'学习记录':>8s} {'活跃学员':>8s} {'活跃课程':>8s} {'平均时长':>8s} {'总时长(小时)':>10s}")
    print("    " + "-" * 80)
    for _, row in df.tail(10).iterrows():
        print(f"    {row['year_week']:<10s} {row['study_count']:>8d} {row['active_users']:>8d} {row['active_courses']:>8d} {row['avg_duration']:>7.1f}分 {row['total_hours']:>10.1f}")
    
    # 趋势判断
    if len(df) >= 4:
        recent = df.tail(4)['study_count'].mean()
        older = df.head(4)['study_count'].mean()
        change = (recent - older) / older * 100
        trend = "📈 上升" if change > 5 else "📉 下降" if change < -5 else "➡️ 平稳"
        print(f"\n    趋势判断: {trend} (近期均值 vs 早期均值: {change:+.1f}%)")
    
    conn.close()
    return df


def analyze_user_activity_level():
    """
    SQL分析4：学习活跃度分层
    按照学习频率和时长将用户分层
    """
    print("\n  📊 [SQL分析4] 学习活跃度分层")
    print("-" * 50)
    
    conn = get_connection()
    
    # 先创建用户聚合表
    query = """
    WITH user_stats AS (
        SELECT 
            user_id,
            COUNT(*) as total_events,
            COUNT(DISTINCT date(timestamp)) as study_days,
            COUNT(DISTINCT course_id) as course_count,
            ROUND(AVG(watch_duration), 1) as avg_session_duration,
            SUM(watch_duration) as total_duration,
            COUNT(CASE WHEN event_type = 'complete' THEN 1 END) as complete_count,
            ROUND(
                COUNT(CASE WHEN event_type = 'complete' THEN 1 END) * 100.0 / 
                NULLIF(COUNT(CASE WHEN event_type = 'play' THEN 1 END), 0),
            1) as completion_rate
        FROM study_logs
        GROUP BY user_id
    )
    SELECT 
        CASE 
            WHEN study_days >= 20 AND total_events >= 100 THEN '高活跃'
            WHEN study_days >= 10 AND total_events >= 50 THEN '中活跃'
            WHEN study_days >= 3 THEN '低活跃'
            ELSE '沉默用户'
        END as activity_level,
        COUNT(*) as user_count,
        ROUND(AVG(total_events), 1) as avg_events,
        ROUND(AVG(study_days), 1) as avg_study_days,
        ROUND(AVG(course_count), 1) as avg_courses,
        ROUND(AVG(avg_session_duration), 1) as avg_session,
        ROUND(AVG(total_duration), 1) as avg_total_duration,
        ROUND(AVG(completion_rate), 1) as avg_completion_rate
    FROM user_stats
    GROUP BY activity_level
    ORDER BY 
        CASE activity_level 
            WHEN '高活跃' THEN 1 
            WHEN '中活跃' THEN 2 
            WHEN '低活跃' THEN 3 
            ELSE 4 
        END
    """
    
    df = pd.read_sql_query(query, conn)
    
    print(f"\n    学员活跃度分层:")
    print("    " + "-" * 75)
    print(f"    {'层级':<10s} {'人数':>5s} {'占比':>6s} {'均事件':>7s} {'均天数':>7s} {'均课程':>7s} {'均时长':>7s} {'完课率':>6s}")
    print("    " + "-" * 75)
    
    total_users = df['user_count'].sum()
    for _, row in df.iterrows():
        pct = row['user_count'] / total_users * 100
        emoji = {'高活跃': '🏆', '中活跃': '📚', '低活跃': '💤', '沉默用户': '😴'}.get(row['activity_level'], '')
        print(f"    {emoji} {row['activity_level']:<8s} {row['user_count']:>4d} {pct:>5.1f}% {row['avg_events']:>7.1f} {row['avg_study_days']:>7.1f} {row['avg_courses']:>7.1f} {row['avg_session']:>6.1f}分 {row['avg_completion_rate']:>5.1f}%")
    
    # 活跃度分布柱状图数据
    print(f"\n    活跃度分布:")
    for _, row in df.iterrows():
        bar = '█' * int(row['user_count'] / df['user_count'].max() * 30)
        print(f"      {row['activity_level']:8s} {bar} {row['user_count']}")
    
    conn.close()
    return df


def analyze_hourly_completion():
    """
    SQL分析5：不同时段的完课率差异
    """
    print("\n  📊 [SQL分析5] 时段-完课率关联")
    print("-" * 50)
    
    conn = get_connection()
    
    query = """
    SELECT 
        hour,
        COUNT(*) as total_events,
        COUNT(CASE WHEN event_type = 'play' THEN 1 END) as play_count,
        COUNT(CASE WHEN event_type = 'complete' THEN 1 END) as complete_count,
        ROUND(
            COUNT(CASE WHEN event_type = 'complete' THEN 1 END) * 100.0 / 
            NULLIF(COUNT(CASE WHEN event_type = 'play' THEN 1 END), 0),
        1) as completion_rate,
        COUNT(CASE WHEN event_type = 'stuck' THEN 1 END) as stuck_count,
        ROUND(
            COUNT(CASE WHEN event_type = 'stuck' THEN 1 END) * 100.0 / 
            NULLIF(COUNT(*), 0),
        1) as stuck_rate
    FROM study_logs
    GROUP BY hour
    ORDER BY hour
    """
    
    df = pd.read_sql_query(query, conn)
    
    print(f"\n    高峰时段完课率对比:")
    peak_hours = [20, 21]
    offpeak_hours = [9, 10, 14, 15]
    
    peak_data = df[df['hour'].isin(peak_hours)]
    offpeak_data = df[df['hour'].isin(offpeak_hours)]
    
    peak_rate = peak_data['complete_count'].sum() / peak_data['play_count'].sum() * 100
    offpeak_rate = offpeak_data['complete_count'].sum() / offpeak_data['play_count'].sum() * 100
    
    print(f"      高峰(20-22点)完课率: {peak_rate:.1f}%")
    print(f"      平峰(9-15点)完课率: {offpeak_rate:.1f}%")
    print(f"      差异: {peak_rate - offpeak_rate:+.1f}%")
    
    # 各时段完课率
    print(f"\n    各时段完课率:")
    for _, row in df.iterrows():
        if row['play_count'] > 0:
            bar = '█' * int(row['completion_rate'] / 5)
            marker = " 👈 高峰" if row['hour'] in [20, 21] else ""
            print(f"      {int(row['hour']):02d}:00 - 完课率 {row['completion_rate']:5.1f}% {bar}{marker}")
    
    conn.close()
    return df


def main():
    """主函数：执行SQL聚合分析"""
    print("\n" + "=" * 50)
    print("🗄️  SQL聚合分析模块启动")
    print("=" * 50)
    
    # 检查数据库存在
    if not os.path.exists(DB_PATH):
        print(f"\n  错误: 数据库文件不存在: {DB_PATH}")
        print("  请先运行数据清洗模块生成数据库！")
        return None
    
    # 执行各项分析
    results = {}
    results['course_completion'] = analyze_course_completion()
    results['chapter_duration'] = analyze_chapter_duration()
    results['weekly_trend'] = analyze_weekly_trend()
    results['user_activity'] = analyze_user_activity_level()
    results['hourly_completion'] = analyze_hourly_completion()
    
    print("\n" + "=" * 50)
    print("SQL聚合分析完成！")
    print("=" * 50)
    
    return results


if __name__ == '__main__':
    main()
