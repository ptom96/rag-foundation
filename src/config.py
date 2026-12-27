import os
from dotenv import load_dotenv
load_dotenv()

POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_DB = os.getenv("POSTGRES_DB", "postgres")

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen3.5:4b")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", "ollama")