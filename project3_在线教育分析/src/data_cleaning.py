# -*- coding: utf-8 -*-
"""
数据清洗模块
===========
对学习日志进行清洗处理：
1. 缺失值检测与处理
2. 异常值处理（时长为负、观看时长超过视频时长等）
3. 重复记录检测
4. 数据类型转换
5. 保存清洗后的数据到SQLite数据库
"""

import pandas as pd
import numpy as np
import sqlite3
import os

# 路径配置
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(DATA_DIR, 'edu_analysis.db')


def load_data():
    """加载原始数据"""
    print("\n  📂 正在加载原始数据...")
    
    df_logs = pd.read_csv(os.path.join(DATA_DIR, 'study_logs.csv'))
    df_users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    df_courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    
    print(f"     study_logs: {len(df_logs)} 条")
    print(f"     users: {len(df_users)} 条")
    print(f"     courses: {len(df_courses)} 条")
    
    return df_logs, df_users, df_courses


def clean_logs(df_logs):
    """清洗学习日志数据"""
    print("\n  🔍 开始学习日志清洗...")
    original_count = len(df_logs)
    removed_count = 0
    
    # 1. 缺失值检测
    print("\n    [步骤1] 缺失值检测")
    missing = df_logs.isnull().sum()
    missing_cols = missing[missing > 0]
    if len(missing_cols) > 0:
        print(f"       发现缺失值列: \n{missing_cols}")
        # 对缺失值进行填充处理
        df_logs = df_logs.dropna(subset=['user_id', 'course_id', 'timestamp'])
        removed_step = original_count - len(df_logs)
        removed_count += removed_step
        print(f"       删除关键字段缺失的记录: {removed_step} 条")
    else:
        print("       未发现缺失值 ✓")
    
    # 2. 时长异常值处理
    print("\n    [步骤2] 时长异常值处理")
    # 观看时长不能为负
    neg_watch = df_logs['watch_duration'] < 0
    if neg_watch.sum() > 0:
        df_logs = df_logs[~neg_watch]
        removed_count += neg_watch.sum()
        print(f"       删除观看时长为负的记录: {neg_watch.sum()} 条")
    
    # 观看时长不能超过视频时长的1.5倍（允许少量快进/重看）
    watch_overflow = df_logs['watch_duration'] > df_logs['video_duration'] * 1.5
    if watch_overflow.sum() > 0:
        n_overflow = watch_overflow.sum()
        # 将超过的设为视频时长（合理化处理）
        df_logs.loc[watch_overflow, 'watch_duration'] = df_logs.loc[watch_overflow, 'video_duration']
        print(f"       修正观看时长超过视频时长的记录: {n_overflow} 条（设为视频时长）")
    
    # 3. 卡顿时长检查
    print("\n    [步骤3] 卡顿时长检查")
    stuck_invalid = df_logs['stuck_duration'] > df_logs['watch_duration']
    if stuck_invalid.sum() > 0:
        n_stuck = stuck_invalid.sum()
        # 卡顿时长不能超过观看时长
        df_logs.loc[stuck_invalid, 'stuck_duration'] = df_logs.loc[stuck_invalid, 'watch_duration']
        print(f"       修正卡顿时长超过观看时长的记录: {n_stuck} 条")
    
    # 卡顿时长为负的
    neg_stuck = df_logs['stuck_duration'] < 0
    if neg_stuck.sum() > 0:
        df_logs.loc[neg_stuck, 'stuck_duration'] = 0
        print(f"       修正卡顿时长为负的记录: {neg_stuck.sum()} 条")
    
    # 4. 重复记录检测（同一用户同一视频同一时间）
    print("\n    [步骤4] 重复记录检测")
    dup_mask = df_logs.duplicated(subset=['user_id', 'video_id', 'timestamp'], keep='first')
    if dup_mask.sum() > 0:
        df_logs = df_logs[~dup_mask]
        removed_count += dup_mask.sum()
        print(f"       删除重复记录: {dup_mask.sum()} 条")
    else:
        print("       未发现重复记录 ✓")
    
    # 5. 数据类型转换
    print("\n    [步骤5] 数据类型转换")
    df_logs['timestamp'] = pd.to_datetime(df_logs['timestamp'])
    df_logs['chapter_id'] = df_logs['chapter_id'].astype(int)
    df_logs['watch_duration'] = df_logs['watch_duration'].astype(int)
    df_logs['video_duration'] = df_logs['video_duration'].astype(int)
    df_logs['stuck_duration'] = df_logs['stuck_duration'].astype(int)
    print("       时间戳转换为datetime ✓")
    print("       数值字段转换为整数 ✓")
    
    # 6. 添加派生字段（方便后续分析）
    print("\n    [步骤6] 生成派生字段")
    df_logs['date'] = df_logs['timestamp'].dt.date
    df_logs['hour'] = df_logs['timestamp'].dt.hour
    df_logs['weekday'] = df_logs['timestamp'].dt.weekday  # 0=周一
    df_logs['week'] = df_logs['timestamp'].dt.isocalendar().week
    df_logs['is_weekend'] = df_logs['weekday'].isin([5, 6]).astype(int)
    # 观看比例
    df_logs['watch_ratio'] = df_logs['watch_duration'] / df_logs['video_duration']
    df_logs['watch_ratio'] = df_logs['watch_ratio'].clip(0, 1)
    print("       日期/小时/周几/观看比例 字段已添加 ✓")
    
    # 7. 移除没有对应用户或课程的记录
    print("\n    [步骤7] 外键一致性检查")
    df_users = pd.read_csv(os.path.join(DATA_DIR, 'users.csv'))
    df_courses = pd.read_csv(os.path.join(DATA_DIR, 'courses.csv'))
    
    valid_users = set(df_users['user_id'])
    valid_courses = set(df_courses['course_id'])
    
    invalid_user = ~df_logs['user_id'].isin(valid_users)
    invalid_course = ~df_logs['course_id'].isin(valid_courses)
    invalid = invalid_user | invalid_course
    if invalid.sum() > 0:
        df_logs = df_logs[~invalid]
        removed_count += invalid.sum()
        print(f"       删除外键不一致的记录: {invalid.sum()} 条")
    else:
        print("       外键一致性检查通过 ✓")
    
    final_count = len(df_logs)
    print(f"\n    清洗完成: {original_count} → {final_count} 条 (移除 {removed_count} 条)")
    
    return df_logs


def save_to_database(df_logs, df_users, df_courses):
    """将清洗后的数据保存到SQLite数据库"""
    print("\n  💾 正在保存到SQLite数据库...")
    
    # 删除旧数据库
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print(f"     删除旧数据库: {DB_PATH}")
    
    conn = sqlite3.connect(DB_PATH)
    
    # 保存各表
    df_logs.to_sql('study_logs', conn, index=False, if_exists='replace')
    df_users.to_sql('users', conn, index=False, if_exists='replace')
    df_courses.to_sql('courses', conn, index=False, if_exists='replace')
    
    # 创建索引加速查询
    conn.execute("CREATE INDEX idx_logs_user ON study_logs(user_id)")
    conn.execute("CREATE INDEX idx_logs_course ON study_logs(course_id)")
    conn.execute("CREATE INDEX idx_logs_event ON study_logs(event_type)")
    conn.execute("CREATE INDEX idx_logs_timestamp ON study_logs(timestamp)")
    conn.execute("CREATE INDEX idx_logs_date ON study_logs(date)")
    conn.execute("CREATE INDEX idx_logs_hour ON study_logs(hour)")
    conn.commit()
    
    conn.close()
    print(f"     数据库保存完成: {DB_PATH}")
    print(f"     表: study_logs ({len(df_logs)}条), users ({len(df_users)}条), courses ({len(df_courses)}条)")
    print(f"     索引: 6个索引已创建 ✓")


def main():
    """主函数：执行数据清洗全流程"""
    print("\n" + "=" * 50)
    print("🔧 数据清洗模块启动")
    print("=" * 50)
    
    # 加载数据
    df_logs, df_users, df_courses = load_data()
    
    # 清洗
    df_logs_clean = clean_logs(df_logs)
    
    # 保存到数据库
    save_to_database(df_logs_clean, df_users, df_courses)
    
    # 保存清洗后的CSV
    clean_csv_path = os.path.join(DATA_DIR, 'study_logs_clean.csv')
    df_logs_clean.to_csv(clean_csv_path, index=False, encoding='utf-8-sig')
    print(f"\n  清洗后数据已保存: {clean_csv_path}")
    
    print("\n" + "=" * 50)
    print("数据清洗完成！")
    print("=" * 50)
    
    return df_logs_clean, df_users, df_courses


if __name__ == '__main__':
    main()
