# -*- coding: utf-8 -*-
"""查询效率对比模块"""

import sqlite3
import time
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
DB_PATH = os.path.join(DATA_DIR, 'warehouse.db')


def get_conn():
    return sqlite3.connect(DB_PATH)


def benchmark(sql_ods, sql_ads, description):
    conn = get_conn()
    t0 = time.time()
    for _ in range(3):
        conn.execute(sql_ods).fetchall()
    ods_time = (time.time() - t0) / 3

    t0 = time.time()
    for _ in range(3):
        conn.execute(sql_ads).fetchall()
    ads_time = (time.time() - t0) / 3
    conn.close()

    improvement = (ods_time - ads_time) / ods_time * 100 if ods_time > 0 else 0
    return ods_time, ads_time, improvement


def run_benchmark():
    print("\n" + "=" * 60)
    print("【查询效率对比】直接查源库 vs 查ADS层")
    print("=" * 60)

    tests = [
        {
            'desc': '日GMV查询',
            'ods': "SELECT order_date, SUM(pay_amount), COUNT(DISTINCT order_id) FROM ods_orders WHERE status IN ('已完成','已支付','已退款') GROUP BY order_date ORDER BY order_date",
            'ads': "SELECT dt, gmv, order_cnt FROM ads_gmv_daily ORDER BY dt"
        },
        {
            'desc': '月度销售汇总',
            'ods': "SELECT strftime('%Y%m', order_date), SUM(pay_amount), COUNT(DISTINCT order_id) FROM ods_orders WHERE pay_amount > 0 GROUP BY strftime('%Y%m', order_date)",
            'ads': "SELECT ym, gmv, order_cnt, paid_user_cnt FROM ads_gmv_monthly ORDER BY ym"
        },
        {
            'desc': '用户购买汇总',
            'ods': "SELECT user_id, COUNT(DISTINCT order_id), SUM(pay_amount) FROM ods_orders WHERE pay_amount > 0 GROUP BY user_id",
            'ads': "SELECT user_id, frequency, monetary, recency FROM dws_rfm_segment"
        },
    ]

    total_ods = 0
    total_ads = 0
    print(f"\n  {'测试场景':<16} {'直接查ODS':>12} {'查ADS层':>12} {'提升幅度':>12}")
    print(f"  {'-'*52}")

    for test in tests:
        try:
            ods_t, ads_t, imp = benchmark(test['ods'], test['ads'], test['desc'])
            total_ods += ods_t
            total_ads += ads_t
            print(f"  {test['desc']:<14} {ods_t*1000:>10.1f}ms {ads_t*1000:>10.1f}ms {imp:>10.1f}%")
        except Exception as e:
            print(f"  {test['desc']:<14} 跳过: {e}")

    overall_imp = (total_ods - total_ads) / total_ods * 100 if total_ods > 0 else 0
    print(f"  {'-'*52}")
    print(f"  {'总计':<14} {total_ods*1000:>10.1f}ms {total_ads*1000:>10.1f}ms {overall_imp:>10.1f}%")
    print(f"\n  ADS层较直接查源库提升约 {overall_imp:.0f}%")
    print("=" * 60)
    return overall_imp


if __name__ == '__main__':
    run_benchmark()
