from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class DBManager(Base):
    __tablename__ = 'db_manager'

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    displayname = Column(TEXT)
    name = Column(TEXT)
    db_type = Column(TEXT)
    prompt = Column(TEXT)
    column_descriptions = Column(TEXT)
    description = Column(TEXT)
    ext_id = Column(Integer)
