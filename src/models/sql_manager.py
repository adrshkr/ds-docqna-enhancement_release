from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class SQLManager(Base):
    __tablename__ = 'sql_manager'

    id = Column(Integer, primary_key=True)
    ip = Column(TEXT)
    port = Column(TEXT)
    username = Column(TEXT)
    password = Column(TEXT)
    database = Column(TEXT)
    table_name = Column(TEXT)
