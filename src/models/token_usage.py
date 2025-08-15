from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, Integer, TEXT, DateTime

Base = declarative_base()


class TokenUsage(Base):
    __tablename__ = 'token_usage'

    id = Column(Integer, primary_key=True)
    project_id = Column(Integer)
    user_id = Column(Integer)
    client_id = Column(Integer)
    request_id = Column(TEXT)
    module_name = Column(TEXT)
    function_name = Column(TEXT)
    input_tokens = Column(TEXT)
    output_tokens = Column(TEXT)
    model_name = Column(TEXT)
    credit_used = Column(TEXT)
    created_at = Column(DateTime)
