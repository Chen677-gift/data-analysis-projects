# -*- coding: utf-8 -*-
"""
DWD明细层（Data Warehouse Detail）
对ODS层数据进行清洗、标准化、关联
核心操作：
  1. 数据清洗（去重、空值处理、异常值过滤）
  2. 数据标准化（统一枚举值、日期格式化）
  3. 维度关联（用SQL JOIN关联维度表）
  4. 增加衍生字段（年/月/日/周等）
"""

import sqlite3
import pandas as pd
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def get_conn():
    return sqlite3.connect(DB_PATH)


def create_dwd_fact_orders():
    """订单事实表"""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS dwd_fact_orders")
    conn.execute("""
    CREATE TABLE dwd_fact_orders AS
    SELECT
        o.order_id, o.user_id, o.order_date,
        CAST(strftime('%Y', o.order_date) AS INTEGER) AS order_year,
        CAST(strftime('%m', o.order_date) AS INTEGER) AS order_month,
        CAST(strftime('%W', o.order_date) AS INTEGER) AS order_week,
        CAST(strftime('%Y%m', o.order_date) AS INTEGER) AS order_ym,
        o.pay_amount,
        CASE o.status WHEN '已完成' THEN 'completed' WHEN '已支付' THEN 'paid'
            WHEN '待支付' THEN 'pending' WHEN '已取消' THEN 'cancelled' WHEN '已退款' THEN 'refunded' END AS status_code,
        o.status AS status_name,
        o.province, o.city, o.pay_method, o.device_type,
        u.gender, u.age_range, u.member_level, u.channel AS user_register_channel,
        julianday(o.order_date) - julianday(u.register_date) AS user_days_since_reg,
        o.ods_load_date
    FROM ods_orders o LEFT JOIN ods_users u ON o.user_id = u.user_id
    WHERE o.order_date IS NOT NULL AND o.pay_amount >= 0
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM dwd_fact_orders").fetchone()[0]
    conn.close()
    return count


def create_dwd_fact_order_items():
    """订单明细事实表"""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS dwd_fact_order_items")
    conn.execute("""
    CREATE TABLE dwd_fact_order_items AS
    SELECT
        oi.item_id, oi.order_id, o.user_id, o.order_date,
        CAST(strftime('%Y%m', o.order_date) AS INTEGER) AS order_ym,
        oi.sku_id, oi.sku_name, oi.category_l1, oi.category_l2,
        oi.quantity, oi.unit_price, oi.discount_amount,
        oi.unit_price * oi.quantity AS item_subtotal,
        oi.unit_price * oi.quantity - oi.discount_amount AS item_pay_amount,
        ROUND(oi.unit_price * (0.6 + ABS(RANDOM()) % 20 / 100.0), 2) AS est_cost_price,
        o.province AS order_province, o.city AS order_city,
        o.pay_method, o.device_type, u.member_level, u.age_range, u.gender,
        oi.ods_load_date
    FROM ods_order_items oi
    INNER JOIN ods_orders o ON oi.order_id = o.order_id
    LEFT JOIN ods_users u ON o.user_id = u.user_id
    WHERE o.order_date IS NOT NULL
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM dwd_fact_order_items").fetchone()[0]
    conn.close()
    return count


def create_dwd_fact_user_behavior():
    """用户行为事实表"""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS dwd_fact_user_behavior")
    conn.execute("""
    CREATE TABLE dwd_fact_user_behavior AS
    SELECT
        b.log_id, b.user_id, b.event_date,
        CAST(strftime('%Y%m', b.event_date) AS INTEGER) AS event_ym,
        CASE b.event_type WHEN 'page_view' THEN 'pv' WHEN 'search' THEN 'search'
            WHEN 'click_product' THEN 'click' WHEN 'add_cart' THEN 'cart'
            WHEN 'add_wishlist' THEN 'wishlist' WHEN 'share' THEN 'share' END AS event_type_code,
        b.event_type AS event_type_name, b.sku_id, b.session_id, b.duration_sec,
        CASE WHEN b.duration_sec > 30 THEN 1 ELSE 0 END AS is_quality_visit,
        u.member_level, u.channel AS user_channel, u.age_range, u.gender, u.province,
        b.ods_load_date
    FROM ods_user_behavior b LEFT JOIN ods_users u ON b.user_id = u.user_id
    WHERE b.event_date IS NOT NULL AND b.user_id IS NOT NULL
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM dwd_fact_user_behavior").fetchone()[0]
    conn.close()
    return count


def create_dwd_dim_user():
    """用户维度表"""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS dwd_dim_user")
    conn.execute("""
    CREATE TABLE dwd_dim_user AS
    SELECT user_id, register_date, gender, age_range, province, city,
        member_level, channel AS register_channel,
        CASE WHEN julianday('2024-03-31') - julianday(register_date) <= 30 THEN '新用户'
            WHEN julianday('2024-03-31') - julianday(register_date) <= 90 THEN '近期用户'
            WHEN julianday('2024-03-31') - julianday(register_date) <= 365 THEN '活跃用户'
            ELSE '老用户' END AS user_lifecycle,
        ods_load_date
    FROM ods_users WHERE user_id IS NOT NULL AND register_date IS NOT NULL
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM dwd_dim_user").fetchone()[0]
    conn.close()
    return count


def create_dwd_dim_product():
    """商品维度表"""
    conn = get_conn()
    conn.execute("DROP TABLE IF EXISTS dwd_dim_product")
    conn.execute("""
    CREATE TABLE dwd_dim_product AS
    SELECT DISTINCT sku_id, sku_name, category_l1, category_l2,
        AVG(unit_price) OVER (PARTITION BY sku_id) AS avg_price,
        CURRENT_TIMESTAMP AS etl_time
    FROM ods_order_items WHERE sku_id IS NOT NULL
    """)
    conn.commit()
    count = conn.execute("SELECT COUNT(*) FROM dwd_dim_product").fetchone()[0]
    conn.close()
    return count


def run_dwd_layer():
    """运行DWD明细层"""
    print("\n" + "=" * 60)
    print("【DWD明细层】数据清洗、标准化、维度关联")
    print("=" * 60)
    print("  DWD层原则：数据清洗，统一规范，轻度汇总\n")

    tables = [
        ("订单事实表", create_dwd_fact_orders),
        ("订单明细事实表", create_dwd_fact_order_items),
        ("用户行为事实表", create_dwd_fact_user_behavior),
        ("用户维度表", create_dwd_dim_user),
        ("商品维度表", create_dwd_dim_product),
    ]

    total = 0
    start = time.time()
    for name, func in tables:
        t0 = time.time()
        count = func()
        elapsed = time.time() - t0
        total += count
        print(f"  ✓ dwd_{name:<20} {count:>10,} 条  ({elapsed:.2f}s)")

    elapsed = time.time() - start
    print(f"\n  DWD层处理完成: {total:,} 条, 耗时 {elapsed:.2f}s")
    print("=" * 60)
    return total


if __name__ == '__main__':
    run_dwd_layer()
