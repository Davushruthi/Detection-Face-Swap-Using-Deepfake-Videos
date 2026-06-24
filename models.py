from sqlalchemy import Column, Integer, String, DateTime
from database import Base
from sqlalchemy.sql import func

class Prediction(Base):
    __tablename__ = 'predictions'

    id = Column(Integer, primary_key=True)
    filename = Column(String(100))
    result = Column(String(50))
    timestamp = Column(DateTime, default=func.now())

    def __init__(self, filename=None, result=None, timestamp=None):
        self.filename = filename
        self.result = result
        self.timestamp = timestamp

    def __repr__(self):
        return '<Prediction %r>' % (self.filename)
