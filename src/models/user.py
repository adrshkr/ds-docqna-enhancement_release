from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, String, Boolean, Integer, Text, DateTime, Date, func
from datetime import datetime, timedelta

Base = declarative_base()

class User(Base):
    __tablename__ = 'user'

    id = Column(Integer, primary_key=True)
    name = Column(String(50))
    first_name = Column(String(50))
    last_name = Column(String(50))
    password = Column(String(120))
    client_id = Column(Integer)
    role = Column(String(120))
    plan = Column(String(120))
    is_active = Column(Boolean)
    is_first_time = Column(Boolean, default=True)
    created_at = Column(String(120))
    failed_login_attempts = Column(Integer, default=0)
    account_locked_until = Column(DateTime, nullable=True)
    account_valid_until = Column(Date, nullable=True, default=None)
    mfa_enabled = Column(Boolean, default=False)
    mfa_secret = Column(Text, default=None)
    mfa_reset_token = Column(String(100), nullable=True, default=None)
    mfa_reset_expiration = Column(DateTime, nullable=True, default=None)
    credit_used = Column(Text)

    def is_account_valid(self):
        if self.account_valid_until:
            return datetime.utcnow().date() <= self.account_valid_until
        return True

    def is_account_locked(self):
        if self.account_locked_until:
            return datetime.utcnow() < self.account_locked_until
        return False

    def lock_account(self, session, duration_minutes=15):
        self.account_locked_until = datetime.utcnow() + timedelta(minutes=duration_minutes)
        session.commit()

    def reset_failed_attempts(self, session):
        self.failed_login_attempts = 0
        self.account_locked_until = None
        session.commit()
