from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class FileManager(Base):
    __tablename__ = 'file_manager'

    id = Column(Integer, primary_key=True)
    file_url = Column(TEXT)
    project_id = Column(Integer)
    created_at = Column(DateTime)
    file_name = Column(TEXT)
    internal_name = Column(TEXT)
    file_type = Column(TEXT)
    type = Column(TEXT)
    ext_id = Column(Integer)
    process_images = Column(BOOLEAN)
    is_delete = Column(BOOLEAN)
    is_queued = Column(BOOLEAN)
    task_id = Column(TEXT)
