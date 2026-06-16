"""
database/db.py
SQLAlchemy engine, session factory, and declarative base.

All heavy lifting (table creation, connection pooling) lives here so that
other modules just import `SessionLocal` and `Base`.
"""

import os
from dotenv import load_dotenv
from loguru import logger

# Load environment variables from .env file
load_dotenv()
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

# ─── Connection URL (Cloud Ready) ────────────────────────────────────────────
# When deploying, set the DATABASE_URL environment variable (e.g. from Aiven)
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "mysql+pymysql://root:tejasvi123@localhost:3306/infant_pain?charset=utf8mb4"
)

# ─── Engine ──────────────────────────────────────────────────────────────────
# Aiven requires SSL. We pass this via connect_args for PyMySQL compatibility.
connect_args = {}
if "aivencloud.com" in DATABASE_URL:
    connect_args["ssl"] = {}  # This enables SSL without the 'ssl_mode' error

engine = create_engine(
    DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=False,
    connect_args=connect_args
)


# ─── Keep connections alive ───────────────────────────────────────────────────
@event.listens_for(engine, "connect")
def set_charset(dbapi_connection, connection_record):  # noqa: ARG001
    cursor = dbapi_connection.cursor()
    cursor.execute("SET NAMES utf8mb4")
    cursor.close()


# ─── Session factory ──────────────────────────────────────────────────────────
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


# ─── Declarative base ─────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ─── Dependency ──────────────────────────────────────────────────────────────
def get_db():
    """FastAPI dependency that yields a database session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ─── Health check ─────────────────────────────────────────────────────────────
def check_db_connection() -> bool:
    """Returns True if the database is reachable."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Database connection OK")
        return True
    except Exception as exc:
        logger.error(f"Database connection FAILED: {exc}")
        return False
