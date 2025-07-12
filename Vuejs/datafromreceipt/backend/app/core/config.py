# environment variables, settings
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings (BaseSettings):
    GEMINI_API_KEY: str 
    TESSERACT_CMD: str = "tesseract"

    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()