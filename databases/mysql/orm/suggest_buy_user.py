import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from sqlalchemy import Column, String, DateTime, Integer, Numeric, UniqueConstraint, ForeignKey
from orm.base import Base, table_args
from datetime import datetime

class SuggestBuyUser(Base):
    __tablename__ = 'tbl_suggest_buy_user'
    __table_args__ = (
        UniqueConstraint('userId', 'suggestBuyId', name='uq_user_suggest'),
        {**table_args}
    )

    id = Column(String(50), primary_key=True)
    userId = Column(String(50), ForeignKey('vnstock.tbl_users.id', ondelete='CASCADE', onupdate='CASCADE'), nullable=False)
    suggestBuyId = Column(String(50), ForeignKey('vnstock.tbl_suggest_buy.id', ondelete='CASCADE', onupdate='CASCADE'),
                          nullable=False)

    volume = Column(Numeric(12, 2))
    status = Column(Integer, default=1)

    createdAt = Column(DateTime, default=datetime.utcnow, nullable=False)
    updatedAt = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)