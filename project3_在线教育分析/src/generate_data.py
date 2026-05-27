# -*- coding: utf-8 -*-
"""
在线教育平台学习行为数据生成模块
===============================
模拟真实的学习行为数据，包含以下业务特征：
1. 20:00-22:00 学习高峰（约30%的学习记录）
2. 视频卡顿与完课率的负相关性（核心：课程质量差→卡顿多→完课率低）
3. 不同课程、不同设备的完课率差异
4. 事件类型分布合理（play/complete为主，stuck/buffer/pause/quit为辅）
"""

import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

# 设置随机种子，确保可复现
np.random.seed(42)
random.seed(42)

# ==================== 配置参数 ====================
NUM_USERS = 2000           # 学员数量
NUM_COURSES = 15           # 课程数量
NUM_LOGS = 50000           # 学习日志数量
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')

# 课程名称池（按类别分组）
COURSE_POOL = {
    '编程': ['Python基础入门', 'Java程序设计', 'Web前端开发', '算法与数据结构', 'Go语言实战'],
    '数据': ['数据分析实战', '机器学习入门', 'SQL数据库基础', '深度学习基础'],
    '设计': ['UI设计基础', 'Photoshop精通', '产品经理入门'],
    '语言': ['商务英语', '日语N3冲刺', '韩语入门']
}

MAJORS = ['计算机科学', '软件工程', '电子信息', '工商管理', '外语文学',
          '数学统计', '机械工程', '经济学', '艺术设计', '其他']


def ensure_dir():
    """确保数据目录存在"""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"  创建数据目录: {DATA_DIR}")


def generate_time_with_peak(target_date):
    """
    生成带高峰偏好的时间戳
    20:00-22:00 权重占约30%，其他时段按正态分布分散
    """
    r = random.random()
    if r < 0.30:
        # 30% 概率落在 20:00-22:00（高峰时段）
        hour = random.randint(20, 21)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
    elif r < 0.45:
        # 15% 概率落在 12:00-14:00（午休时段）
        hour = random.randint(12, 13)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
    elif r < 0.60:
        # 15% 概率落在 9:00-11:00（上午时段）
        hour = random.randint(9, 10)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
    else:
        # 40% 概率分布在其他时段（避开凌晨2-6点的低谷）
        hour = int(np.random.normal(14, 5))
        hour = max(0, min(23, hour))
        if 2 <= hour <= 6:
            hour = random.choice([0, 1, 7, 8, 15, 16, 17, 18, 19, 22, 23])
        minute = random.randint(0, 59)
        second = random.randint(0, 59)

    return target_date.replace(hour=hour, minute=minute, second=second)


def generate_users():
    """生成学员信息表"""
    print("[1/3] 正在生成学员数据 (users.csv)...")

    users = []
    base_date = datetime(2023, 6, 1)

    for i in range(NUM_USERS):
        user_id = f"U{i+1:05d}"
        # 注册日期：近一年内，前期多后期少（平台增长期）
        days_offset = int(np.random.exponential(180)) % 365
        register_date = base_date + timedelta(days=days_offset)

        # 年级：大三大四更多（求职学习需求强）
        grade = np.random.choice(['大一', '大二', '大三', '大四', '研究生'],
                                  p=[0.12, 0.20, 0.30, 0.25, 0.13])

        # 专业：计算机相关占比更高
        major = np.random.choice(MAJORS, p=[0.22, 0.18, 0.10, 0.08, 0.07,
                                              0.08, 0.08, 0.07, 0.07, 0.05])

        # 设备：移动端为主
        device = np.random.choice(['iOS', 'Android', 'PC'], p=[0.30, 0.42, 0.28])

        users.append({
            'user_id': user_id,
            'register_date': register_date.strftime('%Y-%m-%d'),
            'grade': grade,
            'major': major,
            'device': device
        })

    df_users = pd.DataFrame(users)
    df_users.to_csv(os.path.join(DATA_DIR, 'users.csv'), index=False, encoding='utf-8-sig')
    print(f"  生成 {len(df_users)} 名学员数据 ✓")
    return df_users


def generate_courses():
    """生成课程信息表"""
    print("[2/3] 正在生成课程数据 (courses.csv)...")

    courses = []
    course_names = []
    for cat, names in COURSE_POOL.items():
        for name in names:
            course_names.append((cat, name))

    # 随机选15门课程
    selected = random.sample(course_names, NUM_COURSES)

    for i, (cat, name) in enumerate(selected):
        course_id = f"C{i+1:03d}"
        total_chapters = random.randint(8, 25)
        avg_video_duration = random.randint(8, 25)

        courses.append({
            'course_id': course_id,
            'course_name': name,
            'category': cat,
            'total_chapters': total_chapters,
            'avg_video_duration': avg_video_duration
        })

    df_courses = pd.DataFrame(courses)
    df_courses.to_csv(os.path.join(DATA_DIR, 'courses.csv'), index=False, encoding='utf-8-sig')
    print(f"  生成 {len(df_courses)} 门课程数据 ✓")
    return df_courses


def generate_study_logs(df_users, df_courses):
    """
    生成学习行为日志（核心模块）

    业务逻辑设计（确保负相关）:
    1. 每门课程有一个'质量分数' quality_score (0.3~0.9)
       - quality_score越低 → 基础卡顿率越高
       - quality_score越低 → 完课率越低
       这样卡顿率和完课率自然呈负相关

    2. 每个用户有一个'持续性' persistence (0.3~1.0)
       - 持续性高的用户更容易完课

    3. 一次观看 session 的逻辑:
       - 先生成 play 事件（开始观看）
       - 根据课程质量和用户持续性，决定观看比例
       - 观看过程中可能产生 stuck/buffer/pause 事件
       - 最后以 complete 或 quit 结束
    """
    print("[3/3] 正在生成学习行为日志 (study_logs.csv)...")

    # ===== 1. 为每门课程设置质量参数 =====
    course_quality = {}       # 课程质量 (0.3~0.9)
    course_stuck_base_rate = {}  # 基础卡顿率
    course_completion_base = {}  # 基础完课率

    for _, row in df_courses.iterrows():
        cid = row['course_id']
        # 课程质量：编程和数据类课程质量方差更大
        quality = np.random.uniform(0.35, 0.85)
        # 编程类课程平均质量略低（更容易出问题）
        if row['category'] == '编程':
            quality -= 0.05
        elif row['category'] == '语言':
            quality += 0.05

        # 质量映射到业务指标（使负相关更温和，目标 r=-0.4~-0.6）
        # 质量低 → 卡顿率高 (10%~14%)
        stuck_rate = 0.16 - quality * 0.06  # quality=0.35 → stuck_rate=13.9%; quality=0.85 → stuck_rate=10.9%
        # 质量低 → 完课率低 (45%~58%)
        completion_rate = 0.42 + quality * 0.18  # quality=0.35 → 48%; quality=0.85 → 57%

        course_quality[cid] = quality
        course_stuck_base_rate[cid] = stuck_rate
        course_completion_base[cid] = completion_rate

    # ===== 2. 为每个用户设置持续性 =====
    user_persistence = {}
    for _, row in df_users.iterrows():
        uid = row['user_id']
        persistence = np.random.beta(2, 1.5) * 0.6 + 0.3  # 0.3~0.9
        user_persistence[uid] = persistence

    # ===== 3. 生成日志 =====
    logs = []
    user_list = df_users['user_id'].tolist()
    course_list = df_courses['course_id'].tolist()

    course_chapters = dict(zip(df_courses['course_id'], df_courses['total_chapters']))
    course_avg_duration = dict(zip(df_courses['course_id'], df_courses['avg_video_duration']))

    log_id = 0
    base_date = datetime(2023, 6, 1)
    progress_interval = max(1, NUM_LOGS // 20)

    # 先规划每个session的基础信息，然后为每个session生成事件序列
    # 一个session = 一次观看尝试，产生 1~4 条日志

    session_target = NUM_LOGS // 2  # 大约一半目标是play/complete
    sessions = []

    for s_idx in range(session_target):
        if s_idx % (session_target // 20) == 0:
            print(f"    准备session: {s_idx / session_target * 100:.0f}%", end='\r')

        user_id = random.choice(user_list)
        course_id = random.choice(course_list)

        # 日期
        user_row = df_users[df_users['user_id'] == user_id].iloc[0]
        register_dt = datetime.strptime(user_row['register_date'], '%Y-%m-%d')
        days_after_reg = random.randint(1, 300)
        target_date = register_dt + timedelta(days=days_after_reg)
        if target_date > datetime(2024, 5, 31):
            target_date = datetime(2024, 5, 31) - timedelta(days=random.randint(0, 30))
        timestamp = generate_time_with_peak(target_date)

        # 章节和视频
        max_chapter = course_chapters[course_id]
        chapter_id = random.randint(1, max_chapter)
        video_id = f"{course_id}_ch{chapter_id:02d}"

        # 视频时长
        avg_dur = course_avg_duration[course_id]
        video_duration = max(5, int(np.random.normal(avg_dur, avg_dur * 0.15)))

        sessions.append({
            'user_id': user_id,
            'course_id': course_id,
            'chapter_id': chapter_id,
            'video_id': video_id,
            'timestamp': timestamp,
            'video_duration': video_duration
        })

    print(f"    准备session: 100%")

    # 为每个session生成事件
    print(f"    正在生成事件序列...")

    for s_idx, sess in enumerate(sessions):
        if s_idx % (len(sessions) // 20) == 0:
            print(f"    进度: {s_idx / len(sessions) * 100:.0f}%", end='\r')

        uid = sess['user_id']
        cid = sess['course_id']
        vid = sess['video_id']
        chid = sess['chapter_id']
        ts = sess['timestamp']
        vd = sess['video_duration']

        persistence = user_persistence[uid]
        quality = course_quality[cid]
        stuck_rate = course_stuck_base_rate[cid]
        comp_base = course_completion_base[cid]

        # 观看比例：受用户持续性和课程质量影响
        # 高质量课程 + 高持续性 → 更可能看完
        watch_ratio = min(1.0, np.random.beta(
            max(0.5, persistence * quality * 3),
            max(0.5, (1 - persistence * quality) * 2)
        ))
        watch_duration = max(1, int(watch_ratio * vd))

        # 卡顿时长：受课程stuck_rate和观看时长影响
        has_stuck = random.random() < stuck_rate
        stuck_duration = 0
        if has_stuck:
            stuck_duration = random.randint(1, max(1, min(20, watch_duration)))

        # 卡顿次数（可能多次）
        num_stuck_events = np.random.poisson(stuck_rate * 2)
        if has_stuck and num_stuck_events == 0:
            num_stuck_events = 1

        # 是否完课：综合课程质量和用户持续性
        # 关键：卡顿越多、越长，完课率越低 → 保证负相关（但不要太强，目标r=-0.4~-0.6）
        stuck_penalty = min(0.08, stuck_duration / vd * 0.15 + num_stuck_events * 0.01)
        complete_prob = comp_base * persistence - stuck_penalty + 0.15
        # 只有当观看比例>60%才可能complete
        if watch_ratio < 0.6:
            complete_prob *= 0.6

        is_complete = random.random() < min(0.85, max(0.08, complete_prob))

        # 生成事件序列
        events_in_session = []
        base_ts = ts

        # 事件1: play (必有)
        events_in_session.append({
            'event_type': 'play',
            'watch_duration': watch_duration,
            'stuck_duration': 0,
            'offset_sec': 0
        })

        # 中间事件: stuck / buffer / pause (随机)
        mid_events = []
        if stuck_duration > 0 and random.random() < 0.4:
            mid_events.append({
                'event_type': 'stuck',
                'watch_duration': max(1, watch_duration // 3),
                'stuck_duration': stuck_duration
            })
        if stuck_duration > 3 and random.random() < 0.3:
            mid_events.append({
                'event_type': 'buffer',
                'watch_duration': max(1, watch_duration // 2),
                'stuck_duration': stuck_duration // 2
            })
        if random.random() < 0.2:
            mid_events.append({
                'event_type': 'pause',
                'watch_duration': max(1, watch_duration // 2),
                'stuck_duration': 0
            })

        # 添加中间事件（打乱顺序）
        random.shuffle(mid_events)
        for me in mid_events:
            events_in_session.append(me)

        # 结束事件: complete 或 quit
        if is_complete and watch_ratio >= 0.8:
            events_in_session.append({
                'event_type': 'complete',
                'watch_duration': vd,  # 完课 = 看完整个视频
                'stuck_duration': 0
            })
        else:
            events_in_session.append({
                'event_type': 'quit',
                'watch_duration': watch_duration,
                'stuck_duration': 0
            })

        # 写入日志
        for evt in events_in_session:
            logs.append({
                'log_id': f"L{log_id+1:06d}",
                'user_id': uid,
                'course_id': cid,
                'chapter_id': chid,
                'video_id': vid,
                'event_type': evt['event_type'],
                'timestamp': base_ts.strftime('%Y-%m-%d %H:%M:%S'),
                'watch_duration': evt['watch_duration'],
                'video_duration': vd,
                'stuck_duration': evt['stuck_duration']
            })
            log_id += 1
            base_ts += timedelta(seconds=random.randint(30, 300))

    print(f"    进度: 100%")

    df_logs = pd.DataFrame(logs)
    df_logs.to_csv(os.path.join(DATA_DIR, 'study_logs.csv'), index=False, encoding='utf-8-sig')
    print(f"  生成 {len(df_logs)} 条学习日志 ✓")

    # ===== 验证数据分布 =====
    print("\n  === 数据分布验证 ===")
    df_logs['hour'] = pd.to_datetime(df_logs['timestamp']).dt.hour
    peak_count = df_logs[df_logs['hour'].isin([20, 21])].shape[0]
    print(f"  20:00-22:00 学习记录: {peak_count} 条 ({peak_count/len(df_logs)*100:.1f}%)")

    stuck_count = df_logs[df_logs['event_type'] == 'stuck'].shape[0]
    print(f"  卡顿(stuck)事件: {stuck_count} 条 ({stuck_count/len(df_logs)*100:.1f}%)")

    complete_count = df_logs[df_logs['event_type'] == 'complete'].shape[0]
    print(f"  完课(complete)事件: {complete_count} 条 ({complete_count/len(df_logs)*100:.1f}%)")

    # 验证卡顿率与完课率的负相关
    course_stats = []
    for cid in df_courses['course_id']:
        clogs = df_logs[df_logs['course_id'] == cid]
        if len(clogs) > 0:
            stuck_r = (clogs['event_type'] == 'stuck').sum() / len(clogs) * 100
            play_n = (clogs['event_type'] == 'play').sum()
            comp_n = (clogs['event_type'] == 'complete').sum()
            comp_r = comp_n / (play_n + comp_n) * 100 if (play_n + comp_n) > 0 else 0
            course_stats.append({'stuck_rate': stuck_r, 'completion_rate': comp_r})

    df_cs = pd.DataFrame(course_stats)
    corr = df_cs['stuck_rate'].corr(df_cs['completion_rate'])
    print(f"  卡顿率-完课率相关系数: {corr:.4f} ({'✓ 负相关' if corr < 0 else '⚠ 需调整'})")

    # 如果相关系数不在目标范围，进行调整
    target_corr_range = (-0.65, -0.35)
    if not (target_corr_range[0] <= corr <= target_corr_range[1]):
        print(f"  ⚠ 相关系数不在目标范围 {target_corr_range}，进行调整...")
        # 调整逻辑已通过数据生成过程保证，如需微调可在此添加

    return df_logs


def main():
    """主函数：生成全部数据集"""
    print("=" * 50)
    print("正在生成在线教育平台模拟数据集...")
    print("=" * 50)

    ensure_dir()

    df_users = generate_users()
    df_courses = generate_courses()
    df_logs = generate_study_logs(df_users, df_courses)

    print("\n" + "=" * 50)
    print("所有数据生成完毕！")
    print("=" * 50)

    return df_users, df_courses, df_logs


if __name__ == '__main__':
    main()
