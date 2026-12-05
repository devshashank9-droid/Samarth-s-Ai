"""Ollama API Client for Sovereign AI Workbench.

Provides a robust, typed interface around Ollama for local LLM inference
with connection retries, error normalization, structured output parsing,
and model availability validation.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Iterator, List, Optional, Type, TypeVar, Union

import httpx
import ollama
from pydantic import BaseModel

from backend.config.loader import get_config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class OllamaClientError(Exception):
    """Base exception for all Ollama client errors."""


class OllamaConnectionError(OllamaClientError):
    """Raised when the Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaClientError):
    """Raised when an Ollama request times out."""


class OllamaModelNotFoundError(OllamaClientError):
    """Raised when the requested model is not found on the local Ollama instance."""


class OllamaClient:
    """Production-grade client for local Ollama server communication."""

    def __init__(
        self,
        host: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_delay_seconds: Optional[float] = None,
    ) -> None:
        config = get_config()
        self.host = host or config.ollama.host
        self.timeout_seconds = timeout_seconds or config.ollama.timeout_seconds
        self.max_retries = max_retries if max_retries is not None else config.ollama.max_retries
        self.retry_delay_seconds = (
            retry_delay_seconds if retry_delay_seconds is not None else config.ollama.retry_delay_seconds
        )

        # Initialize underlying client with custom host and timeout
        self._raw_client = ollama.Client(
            host=self.host,
            timeout=self.timeout_seconds,
        )

    def is_alive(self) -> bool:
        """Check if local Ollama daemon is reachable and responding."""
        try:
            self._raw_client.list()
            return True
        except Exception as e:
            logger.debug("Ollama is_alive check failed: %s", e)
            return False

    def list_models(self) -> List[str]:
        """Retrieve list of model names currently installed on Ollama."""
        try:
            resp = self._execute_with_retry(lambda: self._raw_client.list())
            models: List[str] = []
            # resp may contain a 'models' attribute or dict key
            raw_models = getattr(resp, "models", None) or resp.get("models", [])
            for item in raw_models:
                name = getattr(item, "model", None) or getattr(item, "name", None)
                if not name and isinstance(item, dict):
                    name = item.get("model") or item.get("name")
                if name:
                    models.append(name)
            return models
        except Exception as e:
            logger.error("Failed to list models from Ollama: %s", e)
            raise self._normalize_exception(e)

    def model_exists(self, model_name: str) -> bool:
        """Verify if a specific model tag or base name is available locally."""
        try:
            available = self.list_models()
            clean_target = model_name.strip().lower()
            for m in available:
                m_clean = m.lower()
                if m_clean == clean_target or m_clean.startswith(f"{clean_target}:"):
                    return True
                if clean_target.endswith(":latest") and m_clean == clean_target.replace(":latest", ""):
                    return True
                if not clean_target.endswith(":latest") and m_clean == f"{clean_target}:latest":
                    return True
            return False
        except Exception:
            return False

    def ensure_model_available(self, model_name: str) -> None:
        """Check that the model exists locally; raise OllamaModelNotFoundError if missing."""
        if not self.model_exists(model_name):
            available = self.list_models()
            raise OllamaModelNotFoundError(
                f"Model '{model_name}' is not installed in local Ollama instance at {self.host}. "
                f"Available models: {available}. Run 'ollama pull {model_name}' to install it."
            )

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        format: Optional[Union[str, Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: str = "1h",
    ) -> str:
        """Execute a conversational completion request and return message text."""
        prepared_messages: List[Dict[str, str]] = []
        if system:
            prepared_messages.append({"role": "system", "content": system})

        prepared_messages.extend(messages)

        opts: Dict[str, Any] = {"num_thread": 6, "num_ctx": 4096, "num_predict": 2048}
        if options:
            opts.update(options)
        if temperature is not None:
            opts["temperature"] = float(temperature)

        def call():
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": prepared_messages,
                "options": opts,
                "keep_alive": keep_alive,
            }
            if format:
                kwargs["format"] = format

            return self._raw_client.chat(**kwargs)

        try:
            response = self._execute_with_retry(call)
            # Response may be ChatResponse object or dict
            if hasattr(response, "message") and hasattr(response.message, "content"):
                return str(response.message.content)
            elif isinstance(response, dict) and "message" in response:
                return str(response["message"]["content"])
            return str(response)
        except Exception as e:
            norm_err = self._normalize_exception(e, model_name=model)
            if isinstance(norm_err, OllamaTimeoutError) and model != "llama3.2:latest":
                logger.warning(
                    "Model '%s' timed out after %ss. Auto-recovering using fast VRAM model 'llama3.2:latest'...",
                    model,
                    self.timeout_seconds,
                )
                try:
                    return self.chat(
                        model="llama3.2:latest",
                        messages=messages,
                        system=system,
                        temperature=temperature,
                        format=format,
                        options=options,
                        keep_alive=keep_alive,
                    )
                except Exception:
                    pass
            raise norm_err

    def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: str = "1h",
        callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Execute a streaming completion request, calling callback on each token, and return full text."""
        prepared_messages: List[Dict[str, str]] = []
        if system:
            prepared_messages.append({"role": "system", "content": system})

        prepared_messages.extend(messages)

        opts: Dict[str, Any] = {"num_thread": 6, "num_ctx": 4096, "num_predict": 2048}
        if options:
            opts.update(options)
        if temperature is not None:
            opts["temperature"] = float(temperature)

        def call_stream():
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": prepared_messages,
                "stream": True,
                "options": opts,
                "keep_alive": keep_alive,
            }
            return self._raw_client.chat(**kwargs)

        try:
            stream_resp = self._execute_with_retry(call_stream)
            collected: List[str] = []
            for chunk in stream_resp:
                content = ""
                if hasattr(chunk, "message") and hasattr(chunk.message, "content"):
                    content = chunk.message.content
                elif isinstance(chunk, dict) and "message" in chunk:
                    content = chunk["message"].get("content", "")

                if content:
                    collected.append(content)
                    if callback:
                        try:
                            callback(content)
                        except Exception:
                            pass
            return "".join(collected)
        except Exception as e:
            norm_err = self._normalize_exception(e, model_name=model)
            if isinstance(norm_err, OllamaTimeoutError) and model != "llama3.2:latest":
                logger.warning(
                    "Model '%s' timed out in streaming. Auto-recovering using fast VRAM model 'llama3.2:latest'...",
                    model,
                )
                try:
                    return self.chat_stream(
                        model="llama3.2:latest",
                        messages=messages,
                        system=system,
                        temperature=temperature,
                        options=options,
                        keep_alive=keep_alive,
                        callback=callback,
                    )
                except Exception:
                    pass
            raise norm_err

    def chat_structured(
        self,
        model: str,
        messages: List[Dict[str, str]],
        schema: Optional[Type[T]] = None,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> Union[T, Dict[str, Any]]:
        """Generate structured JSON output and optionally validate into Pydantic model."""
        format_param: Union[str, Dict[str, Any]] = "json"
        if schema is not None:
            try:
                # Ollama 0.5+ supports schema dictionary in format parameter
                format_param = schema.model_json_schema()
            except Exception:
                format_param = "json"

        content = self.chat(
            model=model,
            messages=messages,
            system=system,
            temperature=temperature,
            format=format_param,
        )

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            # Attempt to extract JSON substring if fenced in ```json ... ```
            cleaned = content.strip()
            if "```json" in cleaned:
                cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
            elif "```" in cleaned:
                cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
            try:
                parsed = json.loads(cleaned)
            except json.JSONDecodeError:
                logger.error("Failed to parse JSON response: %s", content)
                raise OllamaClientError(f"Model response was not valid JSON: {content}") from e

        if schema is not None:
            try:
                return schema.model_validate(parsed)
            except Exception as val_err:
                raise OllamaClientError(f"JSON response failed schema validation: {val_err}") from val_err

        return parsed

    def generate(
        self,
        model: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        format: Optional[Union[str, Dict[str, Any]]] = None,
    ) -> str:
        """Execute single-turn generation request."""
        options: Dict[str, Any] = {"num_thread": 6, "num_ctx": 4096, "num_predict": 2048}
        if temperature is not None:
            options["temperature"] = float(temperature)

        def call():
            kwargs: Dict[str, Any] = {
                "model": model,
                "prompt": prompt,
            }
            if system:
                kwargs["system"] = system
            if options:
                kwargs["options"] = options
            if format:
                kwargs["format"] = format

            return self._raw_client.generate(**kwargs)

        try:
            response = self._execute_with_retry(call)
            if hasattr(response, "response"):
                return str(response.response)
            elif isinstance(response, dict) and "response" in response:
                return str(response["response"])
            return str(response)
        except Exception as e:
            raise self._normalize_exception(e, model_name=model)


    def _execute_with_retry(self, fn: Any) -> Any:
        """Execute a function with exponential backoff retry for transient network errors."""
        last_error: Optional[Exception] = None
        delay = self.retry_delay_seconds

        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                ConnectionError,
            ) as e:
                last_error = e
                if attempt == self.max_retries:
                    break
                logger.warning(
                    "Ollama connection failed on attempt %d/%d: %s. Retrying in %.1fs...",
                    attempt,
                    self.max_retries,
                    e,
                    delay,
                )
                time.sleep(delay)
                delay *= 1.5
            except (
                httpx.ReadTimeout,
                httpx.WriteTimeout,
                TimeoutError,
            ) as e:
                logger.warning("Ollama read timed out on attempt %d/%d: %s", attempt, self.max_retries, e)
                raise e
            except Exception as e:
                # Non-retryable error (e.g. model not found, invalid argument)
                raise e

        if last_error is not None:
            raise last_error

    def _normalize_exception(self, e: Exception, model_name: Optional[str] = None) -> OllamaClientError:
        """Convert third-party exceptions to domain-specific OllamaClientError."""
        if isinstance(e, OllamaClientError):
            return e

        msg = str(e)
        if isinstance(e, (httpx.ConnectError, ConnectionRefusedError)):
            return OllamaConnectionError(
                f"Cannot connect to Ollama server at {self.host}. Please verify Ollama is running. Error: {msg}"
            )

        if isinstance(e, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.ConnectTimeout, TimeoutError)):
            return OllamaTimeoutError(
                f"Ollama request timed out after {self.timeout_seconds}s at {self.host}. Error: {msg}"
            )

        if isinstance(e, ollama.ResponseError):
            if "not found" in msg.lower() or e.status_code == 404:
                return OllamaModelNotFoundError(
                    f"Model '{model_name or 'unknown'}' was not found on Ollama server at {self.host}: {msg}"
                )
            return OllamaClientError(f"Ollama returned API error ({e.status_code}): {msg}")

        if "not found" in msg.lower() and model_name:
            return OllamaModelNotFoundError(f"Model '{model_name}' was not found on Ollama server: {msg}")

        return OllamaClientError(f"Unexpected Ollama client error: {msg}")
