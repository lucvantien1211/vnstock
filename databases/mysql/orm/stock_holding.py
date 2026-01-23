import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from sqlalchemy import Column, String, Numeric, DateTime, ForeignKey, UniqueConstraint, Integer
from orm.base import Base, table_args

class StockHolding(Base):
    __tablename__ = 'tbl_stock_holding'
    __table_args__ = (
        UniqueConstraint('symbol', 'userId', name='tbl_stock_holding_symbol_userid_unique'),
        table_args,
    )

    id = Column(String(50), primary_key=True)
    symbol = Column(String(255), nullable=False)
    userId = Column(String(50), ForeignKey('vnstock.tbl_users.id'), nullable=False)

    volume = Column(Numeric(8, 2), nullable=False, comment='Tổng Khối lượng Tn+')
    volumeT0 = Column(Numeric(8, 2), nullable=False, default=0.00, comment='Tổng Khối lượng T0')
    volumeT1 = Column(Numeric(8, 2), nullable=False, default=0.00, comment='Tổng Khối lượng T1')
    volumeT2 = Column(Numeric(8, 2), nullable=False, default=0.00, comment='Tổng Khối lượng T2')

    lockedVolume = Column(Numeric(8, 2), nullable=True, default=0.00, comment='Khối lượng treo')
    avgBuyPrice = Column(Numeric(8, 2), nullable=True, comment='Giá mua trung bình = (Tổng tiền đã mua) / (Tổng khối lượng đã mua)')

    createdAt = Column(DateTime, nullable=False)
    updatedAt = Column(DateTime, nullable=False)

    status = Column(Integer, nullable=False, default=1, comment='0: không sẵn sàng, 1: sẵn sàng')