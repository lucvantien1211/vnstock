import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from sqlalchemy import Column, String, DateTime, Integer, Numeric, ForeignKey, UniqueConstraint
from orm.base import Base, table_args
from datetime import datetime

class SuggestSellUser(Base):
    __tablename__ = "tbl_suggest_sell_user"
    __table_args__ = (
        UniqueConstraint('userId', 'stockHoldingId', 'strategy', name='uq_userId_stockHoldingId_strategy'),
        table_args
    )

    id = Column(String(50), primary_key=True)
    userId = Column(String(50), ForeignKey("vnstock.tbl_users.id"), nullable=False)
    stockHoldingId = Column(String(50), ForeignKey("vnstock.tbl_stock_holding.id"), nullable=False)

    strategy = Column(Integer)
    ATR_14 = Column(Numeric(12, 2))
    safeSellPrice = Column(Numeric(12, 2))
    pTarget = Column(Numeric(12, 2), comment='Giá mục tiêu')              # Giá mục tiêu
    pStop = Column(Numeric(12, 2), comment='Giá cắt lỗ')                # Giá cắt lỗ
    targetStop = Column(String(20),  comment='hold, sell all')               # hold, sell all
    probaSellQuantity = Column(Numeric(12, 2), comment='So luong khuyen nghi ban')    # Tỷ lệ khuyến nghị bán
    predProba = Column(Numeric(12, 2))            # Xác suất dự đoán

    status = Column(Integer, default=1)

    createdAt = Column(DateTime, default=datetime.utcnow)
    updatedAt = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    daysSinceLastUpdate = Column(Integer)
    volume = Column(Numeric(20,2))