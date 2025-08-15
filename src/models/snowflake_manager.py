from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class SnowflakeManager(Base):
    __tablename__ = 'snowflake_manager'

    id = Column(Integer, primary_key=True)
    user = Column(TEXT)
    password = Column(TEXT)
    account = Column(TEXT)
    warehouse = Column(TEXT)
    database = Column(TEXT)
    schema = Column(TEXT)
    table_name = Column(TEXT)
