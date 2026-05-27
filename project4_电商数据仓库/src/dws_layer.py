# -*- coding: utf-8 -*-
"""
DWS汇总层（Data Warehouse Summary）
按业务主题进行汇总，构建24张核心宽表
"""

import sqlite3
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def get_conn():
    return sqlite3.connect(DB_PATH)


def run_sql(sql, table_name):
    """执行建表SQL"""
    conn = get_conn()
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(sql)
    conn.commit()
    count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    conn.close()
    return count


# ========== 1-24 张主题宽表 ==========

def dws_sale_daily():
    sql = """
    CREATE TABLE dws_sale_daily AS
    SELECT order_date AS dt, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS paid_user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        SUM(CASE WHEN status_code='completed' THEN pay_amount ELSE 0 END) AS completed_gmv,
        SUM(CASE WHEN status_code='refunded' THEN pay_amount ELSE 0 END) AS refund_amount,
        LAG(SUM(pay_amount)) OVER (ORDER BY order_date) AS gmv_last_day,
        AVG(SUM(pay_amount)) OVER (ORDER BY order_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS gmv_7d_ma
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date ORDER BY order_date
    """
    return run_sql(sql, "dws_sale_daily")


def dws_sale_weekly():
    sql = """
    CREATE TABLE dws_sale_weekly AS
    SELECT order_year AS yr, order_week AS wk,
        MIN(order_date) AS week_start, MAX(order_date) AS week_end,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS paid_user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount
    FROM dwd_fact_orders WHERE pay_amount > 0
    GROUP BY order_year, order_week ORDER BY order_year, order_week
    """
    return run_sql(sql, "dws_sale_weekly")


def dws_sale_monthly():
    sql = """
    CREATE TABLE dws_sale_monthly AS
    SELECT order_ym AS ym, order_year AS yr, order_month AS mth,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS paid_user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        LAG(SUM(pay_amount)) OVER (ORDER BY order_ym) AS gmv_last_month,
        LAG(SUM(pay_amount), 12) OVER (ORDER BY order_ym) AS gmv_yoy_month
    FROM dwd_fact_orders WHERE pay_amount > 0
    GROUP BY order_ym, order_year, order_month ORDER BY order_ym
    """
    return run_sql(sql, "dws_sale_monthly")


def dws_user_purchase():
    sql = """
    CREATE TABLE dws_user_purchase AS
    SELECT user_id, member_level, age_range, gender,
        COUNT(DISTINCT order_id) AS total_orders,
        SUM(pay_amount) AS total_gmv,
        MIN(order_date) AS first_order_date, MAX(order_date) AS last_order_date,
        COUNT(DISTINCT order_date) AS purchase_days,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        MAX(pay_amount) AS max_order_amount,
        julianday('2024-03-31') - julianday(MAX(order_date)) AS recency_days,
        COUNT(DISTINCT order_id) AS frequency,
        ROUND(SUM(pay_amount), 2) AS monetary
    FROM dwd_fact_orders WHERE pay_amount > 0
    GROUP BY user_id, member_level, age_range, gender
    """
    return run_sql(sql, "dws_user_purchase")


def dws_product_sale():
    sql = """
    CREATE TABLE dws_product_sale AS
    SELECT sku_id, sku_name, category_l1, category_l2,
        SUM(quantity) AS total_qty, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(SUM(item_pay_amount), 2) AS total_gmv,
        ROUND(AVG(unit_price), 2) AS avg_selling_price,
        ROUND(SUM(item_pay_amount)/SUM(quantity), 2) AS avg_price_per_unit,
        ROUND(SUM(discount_amount)/SUM(item_subtotal), 4) AS discount_rate,
        ROUND(COUNT(DISTINCT item_id)*1.0/COUNT(DISTINCT order_id), 2) AS cross_sell_rate
    FROM dwd_fact_order_items GROUP BY sku_id, sku_name, category_l1, category_l2
    ORDER BY total_gmv DESC
    """
    return run_sql(sql, "dws_product_sale")


def dws_province_sale():
    sql = """
    CREATE TABLE dws_province_sale AS
    SELECT province, SUM(pay_amount) AS gmv,
        COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        ROUND(SUM(pay_amount)*100.0/SUM(SUM(pay_amount)) OVER (), 2) AS gmv_pct
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY province ORDER BY gmv DESC
    """
    return run_sql(sql, "dws_province_sale")


def dws_category_sale():
    sql = """
    CREATE TABLE dws_category_sale AS
    SELECT category_l1, category_l2,
        SUM(item_pay_amount) AS gmv, SUM(quantity) AS total_qty,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(AVG(unit_price), 2) AS avg_price,
        ROUND(SUM(item_pay_amount)*100.0/SUM(SUM(item_pay_amount)) OVER (PARTITION BY category_l1), 2) AS l2_pct_in_l1,
        ROUND(SUM(item_pay_amount)*100.0/SUM(SUM(item_pay_amount)) OVER (), 2) AS gmv_pct_total
    FROM dwd_fact_order_items GROUP BY category_l1, category_l2 ORDER BY category_l1, gmv DESC
    """
    return run_sql(sql, "dws_category_sale")


def dws_newold_user():
    sql = """
    CREATE TABLE dws_newold_user AS
    WITH user_first_order AS (
        SELECT user_id, MIN(order_date) AS first_order_date
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id
    )
    SELECT o.order_date AS dt,
        CASE WHEN o.order_date = ufo.first_order_date THEN '新客' ELSE '老客' END AS user_type,
        COUNT(DISTINCT o.order_id) AS order_cnt,
        COUNT(DISTINCT o.user_id) AS user_cnt,
        SUM(o.pay_amount) AS gmv,
        ROUND(AVG(o.pay_amount), 2) AS avg_order_amount,
        ROUND(COUNT(DISTINCT o.user_id)*100.0/SUM(COUNT(DISTINCT o.user_id)) OVER (PARTITION BY o.order_date), 2) AS user_pct
    FROM dwd_fact_orders o
    LEFT JOIN user_first_order ufo ON o.user_id = ufo.user_id
    WHERE o.pay_amount > 0 GROUP BY o.order_date, user_type ORDER BY o.order_date, user_type
    """
    return run_sql(sql, "dws_newold_user")


def dws_repurchase():
    sql = """
    CREATE TABLE dws_repurchase AS
    WITH user_order_seq AS (
        SELECT user_id, order_date,
            ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date) AS order_seq,
            LAG(order_date) OVER (PARTITION BY user_id ORDER BY order_date) AS prev_order_date
        FROM (SELECT DISTINCT user_id, order_date FROM dwd_fact_orders WHERE pay_amount > 0)
    )
    SELECT user_id, COUNT(*) AS total_orders,
        ROUND(AVG(julianday(order_date) - julianday(prev_order_date)), 1) AS avg_repurchase_days,
        MAX(julianday(order_date) - julianday(prev_order_date)) AS max_gap_days,
        MIN(julianday(order_date) - julianday(prev_order_date)) AS min_gap_days,
        CASE WHEN COUNT(*) > 1 THEN 1 ELSE 0 END AS is_repurchase
    FROM user_order_seq GROUP BY user_id
    """
    return run_sql(sql, "dws_repurchase")


def dws_user_ltv():
    sql = """
    CREATE TABLE dws_user_ltv AS
    WITH user_monthly AS (
        SELECT user_id, order_ym, SUM(pay_amount) AS month_gmv, COUNT(DISTINCT order_id) AS month_orders
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id, order_ym
    ),
    user_stats AS (
        SELECT user_id, SUM(month_gmv) AS total_gmv, COUNT(DISTINCT order_ym) AS active_months,
            AVG(month_gmv) AS avg_month_gmv, SUM(month_orders) AS total_orders,
            MIN(order_ym) AS first_ym, MAX(order_ym) AS last_ym
        FROM user_monthly GROUP BY user_id
    )
    SELECT us.*,
        ROUND(us.avg_month_gmv * 24, 2) AS est_ltv_24m,
        ROUND(us.total_gmv * 1.0 / MAX(us.active_months, 1), 2) AS arpu_monthly,
        CASE WHEN us.total_gmv >= 5000 THEN '高价值' WHEN us.total_gmv >= 1000 THEN '中价值'
            WHEN us.total_gmv >= 100 THEN '低价值' ELSE '沉睡' END AS value_segment
    FROM user_stats us ORDER BY total_gmv DESC
    """
    return run_sql(sql, "dws_user_ltv")


def dws_retention():
    sql = """
    CREATE TABLE dws_retention AS
    WITH user_reg AS (SELECT user_id, register_date FROM dwd_dim_user),
    user_active AS (SELECT DISTINCT user_id, event_date AS active_date FROM dwd_fact_user_behavior),
    cohort AS (
        SELECT r.user_id, r.register_date, a.active_date,
            julianday(a.active_date) - julianday(r.register_date) AS day_diff
        FROM user_reg r LEFT JOIN user_active a ON r.user_id = a.user_id WHERE a.active_date IS NOT NULL
    )
    SELECT register_date AS cohort_date, COUNT(DISTINCT user_id) AS cohort_size,
        COUNT(DISTINCT CASE WHEN day_diff = 1 THEN user_id END) AS d1_retained,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 1 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d1_rate,
        COUNT(DISTINCT CASE WHEN day_diff = 3 THEN user_id END) AS d3_retained,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 3 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d3_rate,
        COUNT(DISTINCT CASE WHEN day_diff = 7 THEN user_id END) AS d7_retained,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 7 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d7_rate,
        COUNT(DISTINCT CASE WHEN day_diff = 14 THEN user_id END) AS d14_retained,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 14 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d14_rate,
        COUNT(DISTINCT CASE WHEN day_diff = 30 THEN user_id END) AS d30_retained,
        ROUND(COUNT(DISTINCT CASE WHEN day_diff = 30 THEN user_id END)*100.0/COUNT(DISTINCT user_id), 2) AS d30_rate
    FROM cohort GROUP BY register_date HAVING cohort_size >= 10 ORDER BY register_date
    """
    return run_sql(sql, "dws_retention")


def dws_gmv_decompose():
    sql = """
    CREATE TABLE dws_gmv_decompose AS
    WITH daily_uv AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS uv FROM dwd_fact_user_behavior GROUP BY event_date),
    daily_click AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS click_uv FROM dwd_fact_user_behavior WHERE event_type_code='click' GROUP BY event_date),
    daily_cart AS (SELECT event_date AS dt, COUNT(DISTINCT user_id) AS cart_uv FROM dwd_fact_user_behavior WHERE event_type_code='cart' GROUP BY event_date),
    daily_order AS (SELECT order_date AS dt, COUNT(DISTINCT user_id) AS order_uv, COUNT(DISTINCT order_id) AS order_cnt, SUM(pay_amount) AS gmv FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date)
    SELECT u.dt, u.uv, COALESCE(cl.click_uv, 0) AS click_uv, COALESCE(ct.cart_uv, 0) AS cart_uv,
        COALESCE(o.order_uv, 0) AS order_uv, COALESCE(o.order_cnt, 0) AS order_cnt, ROUND(COALESCE(o.gmv, 0), 2) AS gmv,
        ROUND(COALESCE(cl.click_uv, 0)*100.0/NULLIF(u.uv, 0), 2) AS uv_to_click_rate,
        ROUND(COALESCE(ct.cart_uv, 0)*100.0/NULLIF(cl.click_uv, 0), 2) AS click_to_cart_rate,
        ROUND(COALESCE(o.order_uv, 0)*100.0/NULLIF(ct.cart_uv, 0), 2) AS cart_to_order_rate,
        ROUND(COALESCE(o.order_uv, 0)*100.0/NULLIF(u.uv, 0), 2) AS uv_to_order_rate,
        ROUND(COALESCE(o.gmv, 0)/NULLIF(o.order_cnt, 0), 2) AS avg_order_value
    FROM daily_uv u
    LEFT JOIN daily_click cl ON u.dt = cl.dt
    LEFT JOIN daily_cart ct ON u.dt = ct.dt
    LEFT JOIN daily_order o ON u.dt = o.dt
    ORDER BY u.dt
    """
    return run_sql(sql, "dws_gmv_decompose")


def dws_payment_analysis():
    sql = """
    CREATE TABLE dws_payment_analysis AS
    SELECT pay_method, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT user_id) AS user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_amount,
        ROUND(SUM(pay_amount)*100.0/SUM(SUM(pay_amount)) OVER (PARTITION BY order_ym), 2) AS gmv_share
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY pay_method, order_ym ORDER BY ym, gmv DESC
    """
    return run_sql(sql, "dws_payment_analysis")


def dws_device_analysis():
    sql = """
    CREATE TABLE dws_device_analysis AS
    SELECT device_type, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT user_id) AS user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY device_type, order_ym ORDER BY ym, gmv DESC
    """
    return run_sql(sql, "dws_device_analysis")


def dws_member_analysis():
    sql = """
    CREATE TABLE dws_member_analysis AS
    SELECT member_level, order_ym AS ym, COUNT(DISTINCT order_id) AS order_cnt,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT user_id) AS user_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_amount,
        CASE WHEN AVG(pay_amount) >= 500 THEN '高客单' WHEN AVG(pay_amount) >= 200 THEN '中客单' ELSE '低客单' END AS price_segment
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY member_level, order_ym ORDER BY ym
    """
    return run_sql(sql, "dws_member_analysis")


def dws_city_top():
    sql = """
    CREATE TABLE dws_city_top AS
    SELECT province, city, SUM(pay_amount) AS gmv, COUNT(DISTINCT order_id) AS order_cnt,
        COUNT(DISTINCT user_id) AS buyer_cnt, ROUND(AVG(pay_amount), 2) AS avg_order_amount,
        ROW_NUMBER() OVER (PARTITION BY province ORDER BY SUM(pay_amount) DESC) AS city_rank_in_province,
        ROW_NUMBER() OVER (ORDER BY SUM(pay_amount) DESC) AS city_rank_total
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY province, city ORDER BY gmv DESC
    """
    return run_sql(sql, "dws_city_top")


def dws_behavior_funnel():
    sql = """
    CREATE TABLE dws_behavior_funnel AS
    SELECT event_date AS dt,
        COUNT(DISTINCT CASE WHEN event_type_code='pv' THEN user_id END) AS uv,
        COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END) AS search_uv,
        COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END) AS click_uv,
        COUNT(DISTINCT CASE WHEN event_type_code='cart' THEN user_id END) AS cart_uv,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='pv' THEN user_id END), 0), 2) AS pv_to_search,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='search' THEN user_id END), 0), 2) AS search_to_click,
        ROUND(COUNT(DISTINCT CASE WHEN event_type_code='cart' THEN user_id END)*100.0/
            NULLIF(COUNT(DISTINCT CASE WHEN event_type_code='click' THEN user_id END), 0), 2) AS click_to_cart
    FROM dwd_fact_user_behavior GROUP BY event_date ORDER BY event_date
    """
    return run_sql(sql, "dws_behavior_funnel")


def dws_hour_analysis():
    sql = """
    CREATE TABLE dws_hour_analysis AS
    SELECT order_date AS dt,
        CASE CAST(strftime('%w', order_date) AS INTEGER) WHEN 0 THEN '周日' WHEN 1 THEN '周一' WHEN 2 THEN '周二'
        WHEN 3 THEN '周三' WHEN 4 THEN '周四' WHEN 5 THEN '周五' WHEN 6 THEN '周六' END AS weekday,
        strftime('%w', order_date) AS weekday_num, COUNT(DISTINCT order_id) AS order_cnt,
        SUM(pay_amount) AS gmv, COUNT(DISTINCT user_id) AS buyer_cnt,
        ROUND(AVG(pay_amount), 2) AS avg_amount
    FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY order_date, weekday, weekday_num ORDER BY order_date
    """
    return run_sql(sql, "dws_hour_analysis")


def dws_rfm_segment():
    sql = """
    CREATE TABLE dws_rfm_segment AS
    WITH rfm_base AS (
        SELECT user_id, julianday('2024-03-31') - julianday(MAX(order_date)) AS recency,
            COUNT(DISTINCT order_id) AS frequency, ROUND(SUM(pay_amount), 2) AS monetary
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id
    ),
    rfm_score AS (
        SELECT user_id, recency, frequency, monetary,
            CASE WHEN recency <= 7 THEN 5 WHEN recency <= 30 THEN 4 WHEN recency <= 90 THEN 3 WHEN recency <= 180 THEN 2 ELSE 1 END AS r_score,
            CASE WHEN frequency >= 10 THEN 5 WHEN frequency >= 6 THEN 4 WHEN frequency >= 3 THEN 3 WHEN frequency >= 2 THEN 2 ELSE 1 END AS f_score,
            CASE WHEN monetary >= 3000 THEN 5 WHEN monetary >= 1500 THEN 4 WHEN monetary >= 500 THEN 3 WHEN monetary >= 100 THEN 2 ELSE 1 END AS m_score
        FROM rfm_base
    )
    SELECT user_id, recency, frequency, monetary, r_score, f_score, m_score,
        r_score + f_score + m_score AS rfm_total,
        CASE WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4 THEN '重要价值客户'
            WHEN r_score >= 4 AND f_score >= 4 AND m_score < 4 THEN '一般价值客户'
            WHEN r_score >= 4 AND f_score < 4 AND m_score >= 4 THEN '重要发展客户'
            WHEN r_score < 4 AND f_score >= 4 AND m_score >= 4 THEN '重要保持客户'
            WHEN r_score < 4 AND f_score < 4 AND m_score >= 4 THEN '重要挽留客户'
            WHEN r_score >= 4 AND f_score < 4 AND m_score < 4 THEN '新客户'
            WHEN r_score < 4 AND f_score >= 4 AND m_score < 4 THEN '一般保持客户'
            ELSE '流失客户' END AS rfm_segment
    FROM rfm_score ORDER BY monetary DESC
    """
    return run_sql(sql, "dws_rfm_segment")


def dws_user_active_segment():
    sql = """
    CREATE TABLE dws_user_active_segment AS
    WITH user_activity AS (
        SELECT user_id, COUNT(*) AS total_events, COUNT(DISTINCT event_date) AS active_days,
            COUNT(DISTINCT session_id) AS sessions, SUM(duration_sec) AS total_duration,
            MAX(event_date) AS last_active_date,
            julianday('2024-03-31') - julianday(MAX(event_date)) AS days_since_last_active
        FROM dwd_fact_user_behavior GROUP BY user_id
    )
    SELECT user_id, total_events, active_days, sessions, total_duration,
        last_active_date, days_since_last_active,
        CASE WHEN days_since_last_active <= 7 AND active_days >= 15 THEN '高活跃'
            WHEN days_since_last_active <= 14 AND active_days >= 7 THEN '中活跃'
            WHEN days_since_last_active <= 30 THEN '低活跃'
            WHEN days_since_last_active <= 60 THEN '沉睡' ELSE '流失' END AS active_level,
        ROUND(total_events*1.0/NULLIF(sessions, 0), 2) AS events_per_session,
        ROUND(total_duration*1.0/NULLIF(active_days, 0), 2) AS avg_daily_duration
    FROM user_activity ORDER BY total_events DESC
    """
    return run_sql(sql, "dws_user_active_segment")


def dws_channel_analysis():
    sql = """
    CREATE TABLE dws_channel_analysis AS
    SELECT register_channel, COUNT(*) AS reg_user_cnt,
        SUM(CASE WHEN first_ym IS NOT NULL THEN 1 ELSE 0 END) AS paid_user_cnt,
        ROUND(SUM(CASE WHEN first_ym IS NOT NULL THEN 1 ELSE 0 END)*100.0/COUNT(*), 2) AS reg_to_paid_rate,
        ROUND(AVG(total_gmv), 2) AS avg_gmv_per_user, SUM(total_gmv) AS total_gmv
    FROM dwd_dim_user u
    LEFT JOIN (SELECT user_id, MIN(order_ym) AS first_ym, SUM(pay_amount) AS total_gmv
        FROM dwd_fact_orders WHERE pay_amount > 0 GROUP BY user_id) o
    ON u.user_id = o.user_id
    GROUP BY register_channel ORDER BY reg_user_cnt DESC
    """
    return run_sql(sql, "dws_channel_analysis")


def dws_category_cross():
    sql = """
    CREATE TABLE dws_category_cross AS
    WITH user_category AS (SELECT DISTINCT user_id, category_l1 FROM dwd_fact_order_items)
    SELECT a.category_l1 AS from_category, b.category_l1 AS to_category,
        COUNT(DISTINCT a.user_id) AS from_users, COUNT(DISTINCT b.user_id) AS cross_users,
        ROUND(COUNT(DISTINCT b.user_id)*100.0/NULLIF(COUNT(DISTINCT a.user_id), 0), 2) AS cross_rate
    FROM user_category a JOIN user_category b ON a.user_id = b.user_id AND a.category_l1 != b.category_l1
    GROUP BY a.category_l1, b.category_l1 ORDER BY from_category, cross_users DESC
    """
    return run_sql(sql, "dws_category_cross")


def dws_refund_analysis():
    sql = """
    CREATE TABLE dws_refund_analysis AS
    SELECT order_ym AS ym, category_l1, COUNT(*) AS total_orders,
        SUM(CASE WHEN status_code = 'refunded' THEN 1 ELSE 0 END) AS refund_orders,
        ROUND(SUM(CASE WHEN status_code = 'refunded' THEN 1 ELSE 0 END)*100.0/COUNT(*), 2) AS refund_rate,
        SUM(pay_amount) AS total_gmv,
        SUM(CASE WHEN status_code = 'refunded' THEN pay_amount ELSE 0 END) AS refund_amount,
        ROUND(SUM(CASE WHEN status_code = 'refunded' THEN pay_amount ELSE 0 END)*100.0/SUM(pay_amount), 2) AS refund_gmv_rate
    FROM dwd_fact_orders o LEFT JOIN (SELECT DISTINCT order_id, category_l1 FROM dwd_fact_order_items) i ON o.order_id = i.order_id
    GROUP BY order_ym, category_l1 ORDER BY ym, total_gmv DESC
    """
    return run_sql(sql, "dws_refund_analysis")


def dws_product_turnover():
    sql = """
    CREATE TABLE dws_product_turnover AS
    SELECT sku_id, sku_name, category_l1, category_l2, SUM(quantity) AS total_sold_qty,
        COUNT(DISTINCT order_id) AS order_cnt, COUNT(DISTINCT user_id) AS buyer_cnt,
        SUM(item_pay_amount) AS total_gmv,
        ROUND(SUM(quantity)*1.0/456, 2) AS avg_daily_sales,
        ROUND(1000.0/NULLIF(SUM(quantity)*1.0/456, 0), 1) AS turnover_days,
        ROUND(SUM(quantity)*100.0/1000, 2) AS sell_through_rate
    FROM dwd_fact_order_items GROUP BY sku_id, sku_name, category_l1, category_l2 ORDER BY total_sold_qty DESC
    """
    return run_sql(sql, "dws_product_turnover")


ALL_TABLES = [
    ("日销售汇总表", dws_sale_daily),
    ("周销售汇总表", dws_sale_weekly),
    ("月销售汇总表", dws_sale_monthly),
    ("用户购买行为汇总表", dws_user_purchase),
    ("商品销售汇总表", dws_product_sale),
    ("省份销售汇总表", dws_province_sale),
    ("品类销售汇总表", dws_category_sale),
    ("新老用户分析表", dws_newold_user),
    ("复购分析表", dws_repurchase),
    ("用户生命周期价值表", dws_user_ltv),
    ("留存分析表", dws_retention),
    ("GMV拆解表", dws_gmv_decompose),
    ("支付方式分析表", dws_payment_analysis),
    ("设备类型分析表", dws_device_analysis),
    ("会员等级分析表", dws_member_analysis),
    ("城市销售TOP表", dws_city_top),
    ("用户行为漏斗表", dws_behavior_funnel),
    ("时段分析表", dws_hour_analysis),
    ("RFM用户分层表", dws_rfm_segment),
    ("用户活跃度分层表", dws_user_active_segment),
    ("渠道分析表", dws_channel_analysis),
    ("品类交叉购买分析表", dws_category_cross),
    ("退货退款分析表", dws_refund_analysis),
    ("商品库存周转表", dws_product_turnover),
]


def run_dws_layer():
    print("\n" + "=" * 60)
    print("【DWS汇总层】24张主题宽表生成")
    print("=" * 60)
    print("  DWS层原则：面向分析主题，预聚合汇总，星型模型\n")
    total = 0
    start = time.time()
    for i, (name, func) in enumerate(ALL_TABLES, 1):
        t0 = time.time()
        try:
            count = func()
            elapsed = time.time() - t0
            total += count
            print(f"  {i:>2}. dws_{name:<18} {count:>10,} 条  ({elapsed:.2f}s)")
        except Exception as e:
            print(f"  {i:>2}. dws_{name:<18} 错误: {e}")
    elapsed = time.time() - start
    print(f"\n  DWS层完成: {len(ALL_TABLES)}张宽表, 共 {total:,} 条, 耗时 {elapsed:.2f}s")
    print("=" * 60)
    return len(ALL_TABLES), total


if __name__ == '__main__':
    run_dws_layer()
