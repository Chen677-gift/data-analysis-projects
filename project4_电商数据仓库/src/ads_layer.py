# -*- coding: utf-8 -*-
"""
ADS应用层（Application Data Store）
面向业务需求，输出核心指标表，直接支撑看板和报表
"""

import sqlite3
import pandas as pd
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
POWERBI_DIR = os.path.join(DATA_DIR, 'powerbi')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def get_conn():
    return sqlite3.connect(DB_PATH)


def run_sql(sql, table_name):
    conn = get_conn()
    conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    conn.execute(sql)
    conn.commit()
    count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    conn.close()
    return count


def query_to_df(sql):
    conn = get_conn()
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df


# ========== 1. GMV趋势看板数据 ==========
def ads_gmv_trend():
    c1 = run_sql("""
    CREATE TABLE ads_gmv_daily AS
    SELECT dt, gmv, order_cnt, paid_user_cnt, avg_order_amount,
        gmv_last_day, ROUND((gmv - gmv_last_day)*100.0/NULLIF(gmv_last_day, 0), 2) AS gmv_mom_pct,
        gmv_7d_ma, CAST(strftime('%Y', dt) AS INTEGER) AS yr,
        CAST(strftime('%m', dt) AS INTEGER) AS mth,
        CAST(strftime('%W', dt) AS INTEGER) AS wk,
        CASE strftime('%w', dt) WHEN '0' THEN '周日' WHEN '1' THEN '周一' WHEN '2' THEN '周二'
        WHEN '3' THEN '周三' WHEN '4' THEN '周四' WHEN '5' THEN '周五' WHEN '6' THEN '周六' END AS weekday
    FROM dws_sale_daily ORDER BY dt
    """, "ads_gmv_daily")

    c2 = run_sql("""
    CREATE TABLE ads_gmv_monthly AS
    SELECT ym, yr, mth, gmv, order_cnt, paid_user_cnt, avg_order_amount, gmv_last_month,
        ROUND((gmv - gmv_last_month)*100.0/NULLIF(gmv_last_month, 0), 2) AS mom_pct,
        gmv_yoy_month, ROUND((gmv - gmv_yoy_month)*100.0/NULLIF(gmv_yoy_month, 0), 2) AS yoy_pct,
        SUM(gmv) OVER (PARTITION BY yr ORDER BY ym) AS ytd_gmv
    FROM dws_sale_monthly ORDER BY ym
    """, "ads_gmv_monthly")
    return c1 + c2


# ========== 2. 转化漏斗 ==========
def ads_conversion_funnel():
    c1 = run_sql("""
    CREATE TABLE ads_funnel_overall AS
    SELECT SUM(uv) AS total_uv, SUM(click_uv) AS total_click_uv,
        SUM(cart_uv) AS total_cart_uv, SUM(order_uv) AS total_order_uv,
        SUM(order_cnt) AS total_order_cnt, ROUND(SUM(gmv), 2) AS total_gmv,
        ROUND(SUM(click_uv)*100.0/NULLIF(SUM(uv), 0), 2) AS uv_to_click_rate,
        ROUND(SUM(cart_uv)*100.0/NULLIF(SUM(click_uv), 0), 2) AS click_to_cart_rate,
        ROUND(SUM(order_uv)*100.0/NULLIF(SUM(cart_uv), 0), 2) AS cart_to_order_rate,
        ROUND(SUM(order_uv)*100.0/NULLIF(SUM(uv), 0), 2) AS overall_conversion_rate,
        ROUND(SUM(gmv)/NULLIF(SUM(order_cnt), 0), 2) AS avg_order_value,
        ROUND(SUM(gmv)/NULLIF(SUM(uv), 0), 4) AS uv_value
    FROM dws_gmv_decompose
    """, "ads_funnel_overall")

    c2 = run_sql("""
    CREATE TABLE ads_funnel_monthly AS
    SELECT CAST(strftime('%Y%m', dt) AS INTEGER) AS ym,
        SUM(uv) AS uv, SUM(click_uv) AS click_uv, SUM(cart_uv) AS cart_uv,
        SUM(order_uv) AS order_uv, SUM(order_cnt) AS order_cnt, ROUND(SUM(gmv), 2) AS gmv,
        ROUND(AVG(uv_to_click_rate), 2) AS uv_to_click_rate,
        ROUND(AVG(click_to_cart_rate), 2) AS click_to_cart_rate,
        ROUND(AVG(cart_to_order_rate), 2) AS cart_to_order_rate,
        ROUND(AVG(uv_to_order_rate), 2) AS overall_conversion_rate,
        ROUND(AVG(avg_order_value), 2) AS avg_order_value
    FROM dws_gmv_decompose GROUP BY ym ORDER BY ym
    """, "ads_funnel_monthly")
    return c1 + c2


# ========== 3. 用户活跃 ==========
def ads_user_active():
    c1 = run_sql("""
    CREATE TABLE ads_dau AS
    SELECT event_date AS dt, COUNT(DISTINCT user_id) AS dau,
        COUNT(*) AS total_events, COUNT(DISTINCT session_id) AS session_cnt,
        ROUND(AVG(duration_sec), 1) AS avg_session_duration,
        COUNT(DISTINCT user_id) OVER (ORDER BY event_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS wau_7d,
        COUNT(DISTINCT user_id) OVER (ORDER BY event_date ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS mau_30d
    FROM dwd_fact_user_behavior GROUP BY event_date ORDER BY event_date
    """, "ads_dau")

    c2 = run_sql("""
    CREATE TABLE ads_retention_avg AS
    SELECT cohort_date, cohort_size, d1_rate, d3_rate, d7_rate, d14_rate, d30_rate,
        ROUND(AVG(d1_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d1_ma7,
        ROUND(AVG(d7_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d7_ma7,
        ROUND(AVG(d30_rate) OVER (ORDER BY cohort_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 2) AS d30_ma7
    FROM dws_retention ORDER BY cohort_date
    """, "ads_retention_avg")

    c3 = run_sql("""
    CREATE TABLE ads_user_segment AS
    SELECT active_level, COUNT(*) AS user_cnt,
        ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER (), 2) AS user_pct,
        ROUND(AVG(total_events), 1) AS avg_events,
        ROUND(AVG(active_days), 1) AS avg_active_days,
        ROUND(AVG(total_duration), 1) AS avg_duration
    FROM dws_user_active_segment GROUP BY active_level
    ORDER BY CASE active_level WHEN '高活跃' THEN 1 WHEN '中活跃' THEN 2 WHEN '低活跃' THEN 3 WHEN '沉睡' THEN 4 ELSE 5 END
    """, "ads_user_segment")
    return c1 + c2 + c3


# ========== 4-7 其他ADS表 ==========
def ads_repurchase_dashboard():
    c1 = run_sql("""
    CREATE TABLE ads_repurchase_overall AS
    SELECT COUNT(*) AS total_users, SUM(is_repurchase) AS repurchase_users,
        ROUND(SUM(is_repurchase)*100.0/COUNT(*), 2) AS repurchase_rate,
        ROUND(AVG(CASE WHEN is_repurchase=1 THEN avg_repurchase_days END), 1) AS avg_repurchase_days,
        ROUND(AVG(total_orders), 2) AS avg_orders_per_user, MAX(total_orders) AS max_orders
    FROM dws_repurchase
    """, "ads_repurchase_overall")
    return c1


def ads_new_user():
    return run_sql("""
    CREATE TABLE ads_new_user AS
    SELECT register_date AS dt, CAST(strftime('%Y%m', register_date) AS INTEGER) AS ym,
        COUNT(*) AS new_reg_cnt,
        SUM(CASE WHEN gender='M' THEN 1 ELSE 0 END) AS male_cnt,
        SUM(CASE WHEN gender='F' THEN 1 ELSE 0 END) AS female_cnt,
        SUM(CASE WHEN age_range='18-24' THEN 1 ELSE 0 END) AS age_18_24,
        SUM(CASE WHEN age_range='25-34' THEN 1 ELSE 0 END) AS age_25_34,
        SUM(CASE WHEN age_range='35-44' THEN 1 ELSE 0 END) AS age_35_44,
        SUM(CASE WHEN age_range='45+' OR age_range='55+' THEN 1 ELSE 0 END) AS age_45_plus,
        SUM(CASE WHEN register_channel='APP' THEN 1 ELSE 0 END) AS ch_app,
        SUM(CASE WHEN register_channel='小程序' THEN 1 ELSE 0 END) AS ch_miniapp,
        SUM(CASE WHEN register_channel='H5' THEN 1 ELSE 0 END) AS ch_h5,
        SUM(CASE WHEN register_channel='PC网站' THEN 1 ELSE 0 END) AS ch_pc,
        SUM(COUNT(*)) OVER (ORDER BY register_date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS new_reg_7d
    FROM dwd_dim_user GROUP BY register_date, ym ORDER BY register_date
    """, "ads_new_user")


def ads_rfm_dashboard():
    return run_sql("""
    CREATE TABLE ads_rfm_dashboard AS
    SELECT rfm_segment, COUNT(*) AS user_cnt,
        ROUND(COUNT(*)*100.0/SUM(COUNT(*)) OVER (), 2) AS user_pct,
        ROUND(AVG(recency), 1) AS avg_recency,
        ROUND(AVG(frequency), 1) AS avg_frequency,
        ROUND(AVG(monetary), 2) AS avg_monetary,
        ROUND(SUM(monetary), 2) AS segment_gmv,
        ROUND(SUM(monetary)*100.0/SUM(SUM(monetary)) OVER (), 2) AS gmv_pct
    FROM dws_rfm_segment GROUP BY rfm_segment ORDER BY gmv_pct DESC
    """, "ads_rfm_dashboard")


def ads_kpi_overview():
    return run_sql("""
    CREATE TABLE ads_kpi_overview AS
    SELECT
        (SELECT ROUND(SUM(gmv), 2) FROM dws_sale_daily) AS total_gmv,
        (SELECT COUNT(DISTINCT order_id) FROM dwd_fact_orders WHERE pay_amount > 0) AS total_orders,
        (SELECT COUNT(DISTINCT user_id) FROM dwd_fact_orders WHERE pay_amount > 0) AS total_paid_users,
        (SELECT ROUND(AVG(pay_amount), 2) FROM dwd_fact_orders WHERE pay_amount > 0) AS avg_order_value,
        (SELECT COUNT(DISTINCT user_id) FROM dwd_fact_user_behavior WHERE event_date >= '2024-03-01') AS mau_202403,
        (SELECT ROUND(AVG(d1_rate), 2) FROM dws_retention) AS avg_d1_retention,
        (SELECT ROUND(AVG(d7_rate), 2) FROM dws_retention) AS avg_d7_retention,
        (SELECT ROUND(AVG(d30_rate), 2) FROM dws_retention) AS avg_d30_retention,
        (SELECT ROUND(SUM(is_repurchase)*100.0/COUNT(*), 2) FROM dws_repurchase) AS repurchase_rate,
        (SELECT COUNT(*) FROM dwd_dim_user) AS total_reg_users,
        (SELECT COUNT(DISTINCT user_id) FROM dwd_fact_user_behavior WHERE event_date = (SELECT MAX(event_date) FROM dwd_fact_user_behavior)) AS latest_dau
    """, "ads_kpi_overview")


# ========== Power BI 导出 ==========
def export_powerbi_data():
    print("\n  --- 导出Power BI数据文件 ---")
    os.makedirs(POWERBI_DIR, exist_ok=True)

    # 1. GMV趋势
    df_gmv = query_to_df("SELECT * FROM ads_gmv_daily ORDER BY dt")
    filepath = os.path.join(POWERBI_DIR, 'pb_gmv_trend.csv')
    with open(filepath, 'w', encoding='utf-8-sig') as f:
        f.write("#dt:日期,gmv:成交额,order_cnt:订单数,paid_user_cnt:支付人数,avg_order_amount:客单价,gmv_last_day:昨日GMV,gmv_mom_pct:环比%,gmv_7d_ma:7日均值,yr:年,mth:月,wk:周,weekday:星期\n")
    df_gmv.to_csv(filepath, index=False, encoding='utf-8-sig', mode='a')
    print(f"  ✓ pb_gmv_trend.csv  ({len(df_gmv)} 行)")

    # 2. 转化漏斗
    df_funnel = query_to_df("""
        SELECT dt, uv, click_uv, cart_uv, order_uv, order_cnt, gmv,
            uv_to_click_rate, click_to_cart_rate, cart_to_order_rate,
            uv_to_order_rate, avg_order_value FROM dws_gmv_decompose ORDER BY dt""")
    filepath = os.path.join(POWERBI_DIR, 'pb_conversion_funnel.csv')
    with open(filepath, 'w', encoding='utf-8-sig') as f:
        f.write("#dt:日期,uv:访客数,click_uv:点击人数,cart_uv:加购人数,order_uv:下单人数,order_cnt:订单数,gmv:成交额,uv_to_click_rate:UV->点击%,click_to_cart_rate:点击->加购%,cart_to_order_rate:加购->下单%,uv_to_order_rate:总转化率%,avg_order_value:客单价\n")
    df_funnel.to_csv(filepath, index=False, encoding='utf-8-sig', mode='a')
    print(f"  ✓ pb_conversion_funnel.csv  ({len(df_funnel)} 行)")

    # 3. 用户活跃
    df_active = query_to_df("SELECT * FROM ads_dau ORDER BY dt")
    filepath = os.path.join(POWERBI_DIR, 'pb_user_active.csv')
    with open(filepath, 'w', encoding='utf-8-sig') as f:
        f.write("#dt:日期,dau:日活跃用户,total_events:总事件数,session_cnt:会话数,avg_session_duration:平均会话时长秒,wau_7d:7日活跃,mau_30d:30日活跃\n")
    df_active.to_csv(filepath, index=False, encoding='utf-8-sig', mode='a')
    print(f"  ✓ pb_user_active.csv  ({len(df_active)} 行)")

    # 4. 用户价值
    df_value = query_to_df("""
        SELECT r.user_id, r.rfm_segment, r.r_score, r.f_score, r.m_score,
            r.recency, r.frequency, r.monetary,
            l.value_segment, l.est_ltv_24m, l.arpu_monthly
        FROM dws_rfm_segment r LEFT JOIN dws_user_ltv l ON r.user_id = l.user_id ORDER BY r.monetary DESC""")
    filepath = os.path.join(POWERBI_DIR, 'pb_user_value.csv')
    with open(filepath, 'w', encoding='utf-8-sig') as f:
        f.write("#user_id:用户ID,rfm_segment:RFM分层,r_score:R评分,f_score:F评分,m_score:M评分,recency:距今天数,frequency:购买次数,monetary:累计消费,value_segment:价值分层,est_ltv_24m:预估LTV,arpu_monthly:月均ARPU\n")
    df_value.to_csv(filepath, index=False, encoding='utf-8-sig', mode='a')
    print(f"  ✓ pb_user_value.csv  ({len(df_value)} 行)")

    return len(df_gmv) + len(df_funnel) + len(df_active) + len(df_value)


ALL_ADS = [
    ("GMV趋势看板数据", ads_gmv_trend),
    ("转化漏斗看板数据", ads_conversion_funnel),
    ("用户活跃看板数据", ads_user_active),
    ("复购率看板数据", ads_repurchase_dashboard),
    ("新客获取看板数据", ads_new_user),
    ("RFM价值看板数据", ads_rfm_dashboard),
    ("核心KPI总览", ads_kpi_overview),
]


def run_ads_layer():
    print("\n" + "=" * 60)
    print("【ADS应用层】7张业务看板指标表")
    print("=" * 60)
    print("  ADS层原则：面向业务需求，指标预计算，直接支撑看板\n")
    total = 0
    start = time.time()
    for i, (name, func) in enumerate(ALL_ADS, 1):
        t0 = time.time()
        try:
            count = func()
            elapsed = time.time() - t0
            total += count
            print(f"  {i}. ads_{name:<18} {count:>10,} 条  ({elapsed:.2f}s)")
        except Exception as e:
            print(f"  {i}. ads_{name:<18} 错误: {e}")
    pb_total = export_powerbi_data()
    elapsed = time.time() - start
    print(f"\n  ADS层完成: {len(ALL_ADS)}张指标表, {total:,} 条")
    print(f"  Power BI数据导出: 4个文件, {pb_total:,} 行")
    print(f"  导出路径: {POWERBI_DIR}")
    print("=" * 60)
    return len(ALL_ADS), total


if __name__ == '__main__':
    run_ads_layer()
