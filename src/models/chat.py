from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, TEXT, DateTime, BOOLEAN

Base = declarative_base()

class Chat(Base):

    __tablename__ = 'chat'

    id = Column(Integer, primary_key=True)
    dialog = Column(TEXT)
    user_id = Column(Integer)
    session_id = Column(String(120))
    project_id = Column(Integer)
    dialog_created_at = Column(DateTime)
    feedback = Column(String(10))
    feedback_message = Column(TEXT)
    is_delete = Column(BOOLEAN)
