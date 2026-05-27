# -*- coding: utf-8 -*-
"""
ODS贴源层（Operational Data Store）
模拟Sqoop从MySQL抽取到ODS层的过程
核心逻辑：1:1映射，不做任何清洗转换，只做数据类型标准化
增加ods_load_date字段记录抽取时间
"""

import sqlite3
import pandas as pd
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def csv_to_ods(csv_file, table_name):
    """
    模拟Sqoop抽取：CSV -> SQLite ODS层
    增加ods_load_date记录数据加载时间
    """
    filepath = os.path.join(DATA_DIR, csv_file)
    df = pd.read_csv(filepath)

    # 增加ODS层标准字段
    df['ods_load_date'] = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')

    # 写入SQLite - 每次操作后确保关闭连接
    conn = sqlite3.connect(DB_PATH)
    try:
        # 如果表存在则删除（全量刷新策略）
        conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        conn.commit()

        # 分批写入避免内存问题
        df.to_sql(table_name, conn, index=False, if_exists='append', chunksize=10000)
        conn.commit()

        # 创建索引加速查询
        if 'user_id' in df.columns:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_user ON {table_name}(user_id)")
        if 'order_id' in df.columns:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_order ON {table_name}(order_id)")
        if 'order_date' in df.columns:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_date ON {table_name}(order_date)")
        if 'event_date' in df.columns:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table_name}_edate ON {table_name}(event_date)")
        conn.commit()
    finally:
        conn.close()

    return len(df)


def run_ods_layer():
    """运行ODS层数据加载"""
    print("\n" + "=" * 60)
    print("【ODS贴源层】模拟Sqoop抽取MySQL->ODS")
    print("=" * 60)
    print("  ODS层原则：贴源存储，1:1映射，不做清洗转换")
    print("  增加ods_load_date字段记录抽取时间\n")

    os.makedirs(DATA_DIR, exist_ok=True)

    tables = [
        ('ods_users.csv', 'ods_users'),
        ('ods_orders.csv', 'ods_orders'),
        ('ods_order_items.csv', 'ods_order_items'),
        ('ods_user_behavior.csv', 'ods_user_behavior'),
    ]

    total_records = 0
    start_time = time.time()

    for csv_file, table_name in tables:
        t0 = time.time()
        n = csv_to_ods(csv_file, table_name)
        elapsed = time.time() - t0
        total_records += n
        print(f"  ✓ {table_name:<30} {n:>10,} 条  ({elapsed:.2f}s)")

    elapsed = time.time() - start_time
    print(f"\n  ODS层加载完成: {total_records:,} 条, 耗时 {elapsed:.2f}s")
    print("=" * 60)

    return total_records


if __name__ == '__main__':
    run_ods_layer()
