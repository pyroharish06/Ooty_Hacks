"""HTTP client for Adaption AI.

Reads ADAPTION_API_KEY exclusively from environment variables or Streamlit
secrets via `config.settings`. Never hardcodes credentials.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import requests

from config.settings import settings


class AdaptionClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 25,
    ) -> None:
        self._api_key = api_key if api_key is not None else settings.adaption_api_key
        self.base_url = (base_url or settings.adaption_api_base_url).rstrip("/")
        self.model = model or settings.adaption_model
        self.timeout_sec = timeout_sec

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._api_key.strip())

    def get_status(self) -> Dict[str, Any]:
        return {
            "configured": self.is_configured,
            "base_url": self.base_url,
            "model": self.model,
            "message": (
                "Adaption AI API key detected."
                if self.is_configured
                else "ADAPTION_API_KEY is not set. App runs with grounded local report fallback."
            ),
        }

    def generate_chat_completion(
        self, system_prompt: str, user_prompt: str
    ) -> Tuple[Optional[str], Optional[str]]:
        """Call OpenAI-compatible chat completion endpoint on Adaption AI."""
        if not self.is_configured:
            return None, "ADAPTION_API_KEY is not configured."

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return str(content), None
        except Exception as exc:
            return None, f"Adaption AI request failed: {exc}"
