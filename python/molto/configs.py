from typing import Annotated

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_HS256_SECRET_BYTES = 32


class EnvConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    # External services
    anthropic_api_key: SecretStr = ""
    aws_bearer_token_bedrock: Annotated[
        SecretStr,
        Field(validation_alias=AliasChoices("aws_bearer_token_bedrock", "BEDROCK_API_KEY")),
    ] = ""
    cohere_api_key: SecretStr = ""
    deepseek_api_key: SecretStr = ""
    fireworks_api_key: SecretStr = ""
    gemini_api_key: SecretStr = ""
    jina_api_key: SecretStr = ""
    openai_api_key: SecretStr = ""
    openrouter_api_key: SecretStr = ""
    together_ai_api_key: SecretStr = ""
    voyage_api_key: SecretStr = ""


ENV_CONFIG = EnvConfig()
