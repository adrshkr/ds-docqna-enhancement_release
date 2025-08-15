from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class CsvFileManager(Base):
    __tablename__ = 'csv_file_manager'

    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    file_name = Column(TEXT)
    table_name = Column(TEXT)
    prompt = Column(TEXT)
    column_descriptions = Column(TEXT)
    description = Column(TEXT)
