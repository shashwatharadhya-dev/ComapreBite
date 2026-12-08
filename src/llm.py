"""Phase 5: Groq Free-Tier LLM Integration (openai/gpt-oss-20b) for CompareBite."""

import os
import time
from typing import Optional
from dotenv import load_dotenv

from src.prompts import SYSTEM_PROMPT


GROQ_MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.2
MAX_COMPLETION_TOKENS = 500
REASONING_EFFORT = "low"


class GroqLLMClient:
    """Wrapper around Groq API with rate-limit, timeout, and key validation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        load_dotenv()
        self.api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        self.model = (model or os.getenv("GROQ_MODEL", GROQ_MODEL)).strip() or GROQ_MODEL
        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is not configured. Please add your free-tier Groq API key to .env."
            )
        from groq import Groq

        self._client = Groq(api_key=self.api_key, timeout=30.0)

    def generate(
        self,
        user_prompt: str,
        system_prompt: str = SYSTEM_PROMPT,
        max_retries: int = 2,
    ) -> str:
        """Send grounded prompt to Groq and return the text response."""
        last_error: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=TEMPERATURE,
                    max_completion_tokens=MAX_COMPLETION_TOKENS,
                    reasoning_effort=REASONING_EFFORT,
                )
                content = response.choices[0].message.content
                if not content or not content.strip():
                    raise RuntimeError("Groq returned an empty response.")
                return content.strip()
            except Exception as exc:
                last_error = exc
                err_str = str(exc).lower()
                if "429" in err_str or "rate limit" in err_str:
                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue
                    raise RuntimeError("Groq rate limit exceeded. Please wait a moment and try again.") from exc
                if "401" in err_str or "invalid api key" in err_str or "authentication" in err_str:
                    raise RuntimeError("Invalid GROQ_API_KEY. Please check your .env configuration.") from exc
                if "timeout" in err_str:
                    raise RuntimeError("Groq API request timed out. Please try again.") from exc
                raise RuntimeError(f"Groq API error: {exc}") from exc

        raise RuntimeError(f"Groq API failed after retries: {last_error}")
