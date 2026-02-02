import os
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from app.models import Base

# Загружаем переменные окружения из .env при старте приложения
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./sber_mvp.db")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """
    Инициализирует базу данных, создавая все таблицы на основе моделей.
    """
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """
    Зависимость FastAPI для получения сессии БД.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


