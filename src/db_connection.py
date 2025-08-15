from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from src.models.chat import Chat
from src.models.file_manager import FileManager

def get_session(db_url):
    engine = create_engine(db_url)
    return sessionmaker(bind=engine)()
