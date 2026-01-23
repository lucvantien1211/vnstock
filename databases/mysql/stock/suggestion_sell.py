import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from mysql_base import SessionLocal
from datetime import datetime
from sqlalchemy import text, tuple_
import uuid
from orm.orm import SuggestSellUser

def inserts_suggest_sell_user(data):
    """
    Hàm insert hoặc update dữ liệu vào bảng tbl_suggest_sell_user
    """
    session = SessionLocal()
    try:
        now = datetime.utcnow()
        to_insert = []
        keys = [(d['userId'], d['stockHoldingId'], d['strategy']) for d in data]

        # lay exists
        existings = session.query(SuggestSellUser.userId, SuggestSellUser.stockHoldingId, SuggestSellUser.strategy).filter(
            tuple_(SuggestSellUser.userId, SuggestSellUser.stockHoldingId, SuggestSellUser.strategy).in_(keys)
        ).all()
        exist_set = set((e.userId, e.stockHoldingId, e.strategy) for e in existings)

        for item in data:
            item['updatedAt'] = now
            key = (item['userId'], item['stockHoldingId'], item['strategy'])

            if key in exist_set:
                session.query(SuggestSellUser).filter_by(
                    userId=item['userId'],
                    stockHoldingId=item['stockHoldingId'],
                    strategy=item['strategy'],
                ).update({
                    SuggestSellUser.ATR_14: item.get('ATR_14'),
                    SuggestSellUser.safeSellPrice: item.get('safeSellPrice'),
                    SuggestSellUser.pTarget: item.get('pTarget'),
                    SuggestSellUser.pStop: item.get('pStop'),
                    SuggestSellUser.targetStop: item.get('targetStop'),
                    SuggestSellUser.probaSellQuantity: item.get('probaSellQuantity'),
                    SuggestSellUser.predProba: item.get('predProba'),
                    SuggestSellUser.status: item.get('status', 1),
                    SuggestSellUser.updatedAt: now,
                    SuggestSellUser.daysSinceLastUpdate: item.get('daysSinceLastUpdate'),
                    SuggestSellUser.volume: item.get('volume')
                })
            else:
                item['id'] = item.get('id') or str(uuid.uuid4())
                item['createdAt'] = now
                to_insert.append(item)

        if to_insert:
            session.bulk_insert_mappings(SuggestSellUser, to_insert)

        session.commit()
    except Exception as e:
        session.rollback()
        print(f"❌ Lỗi insert/update suggest_sell_user: {e}")
    finally:
        session.close()