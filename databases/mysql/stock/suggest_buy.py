import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from orm.orm import SuggestBuy, SuggestBuyUser
from mysql_base import SessionLocal
from sqlalchemy import text, tuple_, func
from sqlalchemy.exc import SQLAlchemyError
from datetime import datetime
import uuid
import logging
logger = logging.getLogger(__name__)

def inserts_suggest_buy(data):
    """
        Hàm insert nhiều bản ghi vào bảng tbl_suggest_buy.
        Nếu (symbol, targetDate) đã tồn tại thì cập nhật,
        nếu không thì insert mới.

        Parameters:
            data (list of dict): Danh sách các bản ghi cần insert.
                Mỗi dict gồm các key sau:
                    - symbol (str): Mã cổ phiếu
                    - strategy
                    - predProba (float): Xác suất mô hình dự đoán
                    - entryLower (float): Giá khuyến nghị mua thấp
                    - entryUpper (float): Giá khuyến nghị mua cao
                    - targetDate (str YYYY-MM-DD hoặc datetime.date): Ngày mục tiêu
        """
    session = SessionLocal()
    try:
        to_insert = []
        keys = []
        now = datetime.utcnow()

        for item in data:
            if isinstance(item['targetDate'], str):
                item['targetDate'] = datetime.strptime(item['targetDate'], "%Y-%m-%d").date()
            keys.append((item['symbol'], item['targetDate'], item['strategy']))

        existings = session.query(SuggestBuy.symbol, SuggestBuy.targetDate, SuggestBuy.strategy).filter(
            tuple_(SuggestBuy.symbol, SuggestBuy.targetDate, SuggestBuy.strategy).in_(keys)
        ).all()
        exist_set = set((e.symbol, e.targetDate, e.strategy) for e in existings)

        for item in data:
            key = (item['symbol'], item['targetDate'], item['strategy'])
            item['updatedAt'] = now

            if key in exist_set:
                session.query(SuggestBuy).filter_by(
                    symbol=item['symbol'],
                    targetDate=item['targetDate'],
                    strategy=item['strategy']
                ).update({
                    SuggestBuy.predProba: item['predProba'],
                    SuggestBuy.entryLower: item['entryLower'],
                    SuggestBuy.entryUpper: item['entryUpper'],
                    SuggestBuy.ATR_14: item["ATR_14"],
                    SuggestBuy.updatedAt: item['updatedAt'],
                })
            else:
                item['id'] = item.get('id') or str(uuid.uuid4())
                item['createdAt'] = now
                to_insert.append(item)

        if to_insert:
            session.bulk_insert_mappings(SuggestBuy, to_insert)

        session.commit()
        logger.info(f"Inserted {len(to_insert)} new records into tbl_suggest_buy")
    except Exception as e:
        session.rollback()
        logger.error(f"❌ Lỗi khi insert tbl_suggest_buy: {e}")
    finally:
        session.close()
    
def get_latest_suggest_buy(strategy):
    session = SessionLocal()
    try:
        # Lấy ngày tạo mới nhất cho từng mã cổ phiếu và chiến lược
        max_created_at = session.query(func.max(SuggestBuy.createdAt)).filter(SuggestBuy.strategy == strategy).scalar()
        results = session.query(SuggestBuy).filter(SuggestBuy.createdAt == max_created_at, SuggestBuy.strategy == strategy).all()

        data = []
        for record in results:
            data.append({
                'id': record.id,
                'symbol': record.symbol,
                'predProba': float(record.predProba) if record.predProba else None,
                'entryLower': float(record.entryLower) if record.entryLower else None,
                'entryUpper': float(record.entryUpper) if record.entryUpper else None,
                'targetDate': record.targetDate.strftime('%Y-%m-%d') if record.targetDate else None,
                'createdAt': record.createdAt,
                'updatedAt': record.updatedAt
            })
        logger.info(f"Retrieved {len(data)} records from tbl_suggest_buy with latest createdAt")
        return data
        
    except Exception as e:
        logger.error(f"❌ Lỗi khi query suggest_buy: {e}")
        return []
    finally:
        session.close()

def inserts_suggest_buy_user(data):
    """
    Hàm insert nhiều bản ghi vào bảng tbl_suggest_buy.
    Nếu (userId, suggestBuyId) đã tồn tại thì update.
    Nếu chưa tồn tại thì insert mới.

    Parameters:
        data (list of dict): Danh sách các bản ghi cần insert.
            - userId (str)
            - suggestBuyId (str)
            - volume (float)
            - status (int) (optional)
    """
    session = SessionLocal()
    try:
        now = datetime.utcnow()
        keys = [(d['userId'], d['suggestBuyId']) for d in data]

        # Lấy các bản ghi đã tồn tại
        existing = session.query(SuggestBuyUser.userId, SuggestBuyUser.suggestBuyId).filter(
            tuple_(SuggestBuyUser.userId, SuggestBuyUser.suggestBuyId).in_(keys)
        ).all()
        existing_set = set(existing)

        to_insert = []
        for item in data:
            key = (item['userId'], item['suggestBuyId'])
            item['updatedAt'] = now

            if key in existing_set:
                # Update nếu đã tồn tại
                session.query(SuggestBuyUser).filter_by(
                    userId=item['userId'],
                    suggestBuyId=item['suggestBuyId'],
                ).update({
                    SuggestBuyUser.volume: item.get('volume'),
                    SuggestBuyUser.status: item.get('status', 1),
                    SuggestBuyUser.updatedAt: item['updatedAt'],
                })
            else:
                # Insert nếu chưa có
                item['id'] = str(uuid.uuid4())
                item['createdAt'] = now
                to_insert.append(item)

        if to_insert:
            session.bulk_insert_mappings(SuggestBuyUser, to_insert)
        session.commit()
        logger.info(f"Inserted {len(to_insert)} new records into tbl_suggest_buy_user")
    except Exception as e:
        session.rollback()
        logger.error(f"❌ Lỗi khi insert tbl_suggest_buy_user: {e}")
    finally:
        session.close()

def get_suggest_buy():
    session = SessionLocal()
    try:
        query = """SELECT * FROM tbl_suggest_buy"""
        resp = session.execute(text(query))
        rows = resp.fetchall()
        return [dict(row._mapping) for row in rows]
    except Exception as e:
        logger.error(f"❌ Lỗi khi lấy dữ liệu tbl_suggest_buy: {e}")
        return []
    finally:
        session.close()