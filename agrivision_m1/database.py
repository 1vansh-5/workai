from contextlib import contextmanager
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase,sessionmaker
from agrivision_m1.config import settings
class Base(DeclarativeBase): pass
engine=create_engine(settings.database_url,pool_pre_ping=True)
SessionLocal=sessionmaker(bind=engine,autoflush=False,autocommit=False)
@contextmanager
def session_scope():
 db=SessionLocal()
 try:
  yield db; db.commit()
 except Exception:
  db.rollback(); raise
 finally: db.close()
def ensure_schema():
 from agrivision_m1 import models
 Base.metadata.create_all(bind=engine)
