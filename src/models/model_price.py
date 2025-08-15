from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, Integer, TEXT, Date

Base = declarative_base()


class ModelPrice(Base):
    __tablename__ = 'model_price'

    id = Column(Integer, primary_key=True)
    model_name = Column(TEXT)
    cost_per_1M_input_tokens = Column(TEXT)
    cost_per_1M_output_tokens = Column(TEXT)
    start_date = Column(Date, nullable=True)
    end_date = Column(Date, nullable=True)