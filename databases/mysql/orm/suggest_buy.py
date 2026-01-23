import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from sqlalchemy import Column, String, DateTime, Integer, Numeric, Date, UniqueConstraint
from orm.base import Base, table_args
from datetime import datetime
import uuid

class SuggestBuy(Base):
    __tablename__ = "tbl_suggest_buy"
    __table_args__ = (
        UniqueConstraint('symbol', 'targetDate', 'strategy', name='uq_symbol_targetDate_strategy'),
        table_args
    )

    id = Column(String(50), primary_key=True, default=lambda: str(uuid.uuid4()))
    symbol = Column(String(255), nullable=False)
    predProba = Column(Numeric(12, 4))
    entryLower = Column(Numeric(12, 2))
    entryUpper = Column(Numeric(12, 2))
    ATR_14 = Column(Numeric(12, 2), nullable=True)
    targetDate = Column(Date)
    strategy = Column(Integer)
    createdAt = Column(DateTime, default=datetime.utcnow, nullable=False)
    updatedAt = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)