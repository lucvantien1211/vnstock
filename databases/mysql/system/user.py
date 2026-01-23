import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from mysql_base import SessionLocal
from sqlalchemy import text
import pandas as pd
import json

def get_user_list():
    session = SessionLocal()
    try:
        query = """
            SELECT
                u.id,
                u.email,
                w.availableBalance,
                (
                    SELECT
                        CASE 
                            WHEN COUNT(*) > 0 THEN JSON_OBJECT(
                                'stock_holding_id', JSON_ARRAYAGG(sh.id),
                                'symbol', JSON_ARRAYAGG(sh.symbol),
                                'avg_buy_price', JSON_ARRAYAGG(sh.avgBuyPrice),
                                'quantity', JSON_ARRAYAGG(sh.volume),
                                'last_update', JSON_ARRAYAGG(sh.updatedAt)
                            )
                            ELSE NULL
                        END
                    FROM tbl_stock_holding AS sh
                    WHERE sh.userId = u.id
                ) AS stockHoldings
            FROM tbl_users AS u
            LEFT JOIN tbl_wallet AS w ON u.id = w.userId
            WHERE u.status = 1;
        """
        resp = session.execute(text(query))
        rows = resp.fetchall()  # lấy toàn bộ dữ liệu

        # format du lieu
        data = []
        for row in rows:
            _row = dict(row._mapping)
            _row['stockHoldings'] = json.loads(_row['stockHoldings']) if _row['stockHoldings'] else None
            data.append(_row)

        # convert dataFrame
        df = pd.DataFrame.from_records(data)
        return df
    except Exception as e:
        print(f"❌ Lỗi khi query: {e}")
        return pd.DataFrame()
    finally:
        session.close()
