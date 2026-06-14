"""Together AI engine client. Subclass of OpenAICompatibleClient.

The user consolidated everything (brain + engine) on
moonshotai/Kimi-K2.6 via Together on 2026-05-30. This file is the
engine half of that — see openai_compat_llm.py at the project root
for the brain half.
"""

from __future__ import annotations

from typing import Optional

from .openai_compat import OpenAICompatibleClient


class TogetherClient(OpenAICompatibleClient):
    BACKEND_NAME  = "together"
    BASE_URL      = "https://api.together.xyz/v1"
    API_KEY_ENV   = "TOGETHER_API_KEY"
    DEFAULT_MODEL = "moonshotai/Kimi-K2.6"

    def __init__(self, *, model: Optional[str] = None,
                 api_key: Optional[str] = None) -> None:
        super().__init__(
            provider_name=self.BACKEND_NAME,
            base_url=self.BASE_URL,
            api_key_env=self.API_KEY_ENV,
            default_model=self.DEFAULT_MODEL,
            api_key=api_key,
            extra_headers=None,
            model=model,
        )
