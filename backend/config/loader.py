"""Configuration loader module for Sovereign AI Workbench.

Loads settings from YAML configuration with environment variable overrides
and typed Pydantic models with defensive fallback defaults.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class OllamaConfig(BaseModel):
    """Ollama local server configuration."""

    host: str = Field(default="http://localhost:11434", description="Ollama API base URL")
    timeout_seconds: int = Field(default=120, description="HTTP request timeout in seconds")
    max_retries: int = Field(default=3, description="Maximum retry attempts on connection error")
    retry_delay_seconds: float = Field(default=2.0, description="Delay between retry attempts")


class ModelsConfig(BaseModel):
    """Configured local LLMs by primary operational role."""

    coding: str = Field(default="qwen2.5-coder:latest", description="Primary coding specialist model")
    router: str = Field(default="llama3.2:latest", description="Router and classification model")
    reasoning: str = Field(default="llama3.1:latest", description="General reasoning and planning model")


class SandboxConfig(BaseModel):
    """Subprocess execution sandbox constraints and security policy."""

    timeout_seconds: int = Field(default=30, description="Maximum execution timeout in seconds")
    max_memory_mb: int = Field(default=512, description="Maximum resident memory limit in megabytes")
    workspace_dir: str = Field(
        default="./generated/workspace",
        description="Path to isolated workspace directory for generated code",
    )
    max_output_length: int = Field(
        default=65536,
        description="Maximum character length captured from stdout/stderr",
    )
    blocked_modules: List[str] = Field(
        default_factory=lambda: [
            "socket",
            "subprocess",
            "ctypes",
            "winreg",
            "pty",
            "paramiko",
            "requests",
            "urllib",
            "http.client",
            "ftplib",
            "telnetlib",
            "smtplib",
        ],
        description="Python modules forbidden in sandboxed execution AST",
    )
    blocked_builtins: List[str] = Field(
        default_factory=lambda: ["eval", "exec", "compile", "__import__"],
        description="Dangerous built-in calls forbidden in sandboxed execution AST",
    )


class AgentConfig(BaseModel):
    """Autonomous coding agent operating parameters."""

    max_retries: int = Field(default=3, description="Maximum self-healing repair iterations")
    coding_temperature: float = Field(default=0.2, description="Sampling temperature for code generation")
    reasoning_temperature: float = Field(default=0.5, description="Sampling temperature for planning")
    router_temperature: float = Field(default=0.0, description="Sampling temperature for routing/classification")


class WorkbenchConfig(BaseModel):
    """Root configuration for Sovereign AI Workbench."""

    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)


_CONFIG_CACHE: Optional[WorkbenchConfig] = None


def resolve_config_path(explicit_path: Optional[str | Path] = None) -> Path:
    """Resolve the configuration YAML path."""
    if explicit_path:
        return Path(explicit_path).resolve()

    env_path = os.getenv("SOVEREIGN_CONFIG_PATH")
    if env_path:
        return Path(env_path).resolve()

    # Search common locations
    candidate_paths = [
        Path(__file__).parent / "config.yaml",
        Path.cwd() / "backend" / "config" / "config.yaml",
        Path.cwd() / "config.yaml",
    ]

    for path in candidate_paths:
        if path.is_file():
            return path.resolve()

    # Default fallback path
    return (Path(__file__).parent / "config.yaml").resolve()


def apply_env_overrides(raw_data: dict) -> dict:
    """Apply environment variable overrides to raw configuration dictionary."""
    ollama_data = raw_data.setdefault("ollama", {})
    models_data = raw_data.setdefault("models", {})
    sandbox_data = raw_data.setdefault("sandbox", {})
    agent_data = raw_data.setdefault("agent", {})

    if host := os.getenv("SOVEREIGN_OLLAMA_HOST"):
        ollama_data["host"] = host
    if timeout := os.getenv("SOVEREIGN_OLLAMA_TIMEOUT"):
        try:
            ollama_data["timeout_seconds"] = int(timeout)
        except ValueError:
            logger.warning("Invalid SOVEREIGN_OLLAMA_TIMEOUT value: %s", timeout)

    if coding_model := os.getenv("SOVEREIGN_CODING_MODEL"):
        models_data["coding"] = coding_model
    if router_model := os.getenv("SOVEREIGN_ROUTER_MODEL"):
        models_data["router"] = router_model
    if reasoning_model := os.getenv("SOVEREIGN_REASONING_MODEL"):
        models_data["reasoning"] = reasoning_model

    if sandbox_timeout := os.getenv("SOVEREIGN_SANDBOX_TIMEOUT"):
        try:
            sandbox_data["timeout_seconds"] = int(sandbox_timeout)
        except ValueError:
            logger.warning("Invalid SOVEREIGN_SANDBOX_TIMEOUT value: %s", sandbox_timeout)

    if workspace_dir := os.getenv("SOVEREIGN_WORKSPACE_DIR"):
        sandbox_data["workspace_dir"] = workspace_dir

    if max_retries := os.getenv("SOVEREIGN_AGENT_MAX_RETRIES"):
        try:
            agent_data["max_retries"] = int(max_retries)
        except ValueError:
            logger.warning("Invalid SOVEREIGN_AGENT_MAX_RETRIES value: %s", max_retries)

    return raw_data


def load_config(config_path: Optional[str | Path] = None) -> WorkbenchConfig:
    """Load configuration from YAML file with environment variable overrides.

    Falls back to safe default configuration if file is absent or invalid.
    """
    path = resolve_config_path(config_path)
    raw_data: dict = {}

    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    raw_data = loaded
                else:
                    logger.warning("Config file %s did not parse into a dictionary; using defaults", path)
        except Exception as e:
            logger.error("Failed to read config file %s: %s; using defaults", path, e)
    else:
        logger.info("Config file not found at %s; using default configuration", path)

    overridden_data = apply_env_overrides(raw_data)

    try:
        config = WorkbenchConfig.model_validate(overridden_data)
    except Exception as e:
        logger.error("Configuration validation error: %s; falling back to default WorkbenchConfig", e)
        config = WorkbenchConfig()

    return config


def get_config(reload: bool = False, config_path: Optional[str | Path] = None) -> WorkbenchConfig:
    """Retrieve the cached configuration singleton or load a fresh copy."""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is None or reload:
        _CONFIG_CACHE = load_config(config_path)
    return _CONFIG_CACHE
