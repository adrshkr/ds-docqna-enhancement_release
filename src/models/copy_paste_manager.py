from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class CopyPasteManager(Base):
    __tablename__ = 'copy_paste_manager'

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    displayname = Column(TEXT)
    name = Column(TEXT)
    file_url = Column(TEXT)
