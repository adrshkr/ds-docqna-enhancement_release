from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class ExcelFileManager(Base):
    __tablename__ = 'excel_file_manager'
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime)
    sheet_name = Column(TEXT)
    file_name = Column(TEXT)
    table_name = Column(TEXT)
    prompt = Column(TEXT)
    column_descriptions = Column(TEXT)
    description = Column(TEXT)
