import os
import sys
MY_SQL_DIR = os.path.join(os.path.dirname(__file__), os.pardir)
sys.path.insert(0, MY_SQL_DIR)
from sqlalchemy import Column, String, DateTime, Integer, UniqueConstraint, SmallInteger
from orm.base import Base, table_args

class User(Base):
    __tablename__ = 'tbl_users'
    __table_args__ = (
        UniqueConstraint('userName', name='userName_UNIQUE'),
        {**table_args}
    )

    id = Column(String(50), primary_key=True)
    firstName = Column(String(255))
    lastName = Column(String(255))
    fullName = Column(String(255))
    userName = Column(String(255))
    email = Column(String(255))
    account = Column(String(255))
    password = Column(String(255))
    phoneNumber = Column(String(15))
    createdBy = Column(String(50))
    updatedBy = Column(String(50))
    createdAt = Column(DateTime)
    updatedAt = Column(DateTime)
    status = Column(Integer)
    isDeleted = Column(Integer, default=0)
    description = Column(String(255))
    code = Column(String(50), comment='Mã nhân viên')
    type = Column(SmallInteger, comment='0: user, 1: api')