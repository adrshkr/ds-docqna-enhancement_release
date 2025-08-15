from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class GoogleDriveManager(Base):
    __tablename__ = 'google_drive_manager'

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    displayname = Column(TEXT)
    name = Column(TEXT)
    url = Column(TEXT)
    audio_url = Column(TEXT)
    file_url = Column(TEXT)