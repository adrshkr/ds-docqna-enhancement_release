from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class UrlManager(Base):
    __tablename__ = 'url_manager'
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    displayname = Column(TEXT)
    name = Column(TEXT)
    url = Column(TEXT)
