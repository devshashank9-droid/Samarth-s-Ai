"""Model Registry for Sovereign AI Workbench.

Maintains model capabilities, operational priorities, and role bindings,
allowing dynamic resolution of models based on task tags (e.g. coding,
planning, routing, classification).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set

from pydantic import BaseModel, Field

from backend.config.loader import get_config

logger = logging.getLogger(__name__)


class ModelSpec(BaseModel):
    """Specification and capabilities of an LLM registered in the system."""

    name: str = Field(..., description="Unique model identifier (e.g. qwen2.5-coder:latest)")
    capabilities: List[str] = Field(
        default_factory=list,
        description="List of capability tags supported by this model",
    )
    priority: int = Field(
        default=50,
        description="Selection priority when multiple models match (higher is chosen first)",
    )
    context_window: int = Field(default=8192, description="Maximum context tokens")
    description: str = Field(default="", description="Human-readable description of model role")

    def has_capability(self, capability: str) -> bool:
        """Check if model supports a given capability tag (case-insensitive)."""
        cap_clean = capability.strip().lower()
        return any(c.strip().lower() == cap_clean for c in self.capabilities)

    def matches_all_capabilities(self, capabilities: List[str]) -> bool:
        """Check if model satisfies all given capability tags."""
        return all(self.has_capability(c) for c in capabilities)

    def matches_any_capability(self, capabilities: List[str]) -> bool:
        """Check if model satisfies at least one given capability tag."""
        return any(self.has_capability(c) for c in capabilities)


class ModelRegistry:
    """Registry maintaining available models and mapping task capabilities."""

    def __init__(self) -> None:
        self._models: Dict[str, ModelSpec] = {}

    def register(self, spec: ModelSpec) -> None:
        """Register or update a model specification, merging capabilities if model exists."""
        if spec.name in self._models:
            existing = self._models[spec.name]
            merged_caps = list(dict.fromkeys(existing.capabilities + spec.capabilities))
            existing.capabilities = merged_caps
            existing.priority = max(existing.priority, spec.priority)
            existing.context_window = max(existing.context_window, spec.context_window)
            if spec.description and spec.description not in existing.description:
                existing.description += f"; {spec.description}"
        else:
            self._models[spec.name] = spec
        logger.debug("Registered model: %s with capabilities %s", spec.name, self._models[spec.name].capabilities)

    def unregister(self, name: str) -> bool:
        """Remove a model from the registry."""
        return bool(self._models.pop(name, None))

    def get_spec(self, name: str) -> Optional[ModelSpec]:
        """Retrieve model specification by exact model name."""
        return self._models.get(name)

    def list_all(self) -> List[ModelSpec]:
        """List all registered model specifications."""
        return list(self._models.values())

    def get_model_for_capability(self, capability: str, min_priority: int = 0) -> str:
        """Find the highest-priority model supporting the given capability tag.

        Raises KeyError if no registered model satisfies the capability.
        """
        matches = [
            spec
            for spec in self._models.values()
            if spec.has_capability(capability) and spec.priority >= min_priority
        ]

        if not matches:
            raise KeyError(
                f"No model registered with capability '{capability}' (min_priority={min_priority}). "
                f"Available models: {list(self._models.keys())}"
            )

        # Sort descending by priority
        matches.sort(key=lambda s: s.priority, reverse=True)
        return matches[0].name

    def find_models(
        self,
        capabilities: Optional[List[str]] = None,
        min_priority: int = 0,
        match_all: bool = True,
    ) -> List[ModelSpec]:
        """Query models matching capabilities sorted by priority."""
        if not capabilities:
            candidates = [s for s in self._models.values() if s.priority >= min_priority]
        elif match_all:
            candidates = [
                s
                for s in self._models.values()
                if s.matches_all_capabilities(capabilities) and s.priority >= min_priority
            ]
        else:
            candidates = [
                s
                for s in self._models.values()
                if s.matches_any_capability(capabilities) and s.priority >= min_priority
            ]

        candidates.sort(key=lambda s: s.priority, reverse=True)
        return candidates

    def get_coding_model(self) -> str:
        """Shortcut to retrieve the primary coding model."""
        try:
            return self.get_model_for_capability("coding")
        except KeyError:
            return get_config().models.coding

    def get_router_model(self) -> str:
        """Shortcut to retrieve the primary routing/classification model."""
        try:
            return self.get_model_for_capability("router")
        except KeyError:
            return get_config().models.router

    def get_reasoning_model(self) -> str:
        """Shortcut to retrieve the primary general reasoning/planning model."""
        try:
            return self.get_model_for_capability("reasoning")
        except KeyError:
            return get_config().models.reasoning


_DEFAULT_REGISTRY: Optional[ModelRegistry] = None


def get_default_registry(reload: bool = False) -> ModelRegistry:
    """Initialize and return the default ModelRegistry populated from config."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is not None and not reload:
        return _DEFAULT_REGISTRY

    config = get_config(reload=reload)
    registry = ModelRegistry()

    # Primary coding engine
    registry.register(
        ModelSpec(
            name=config.models.coding,
            capabilities=["coding", "python", "debug", "refactor", "repair", "syntax", "generation"],
            priority=100,
            context_window=4096,
            description="High-speed code generator, troubleshooter, and repair agent",
        )
    )

    # Deep coding fallback if different from primary
    if config.models.coding != "qwen2.5-coder:latest":
        registry.register(
            ModelSpec(
                name="qwen2.5-coder:latest",
                capabilities=["deep_coding", "heavy_coding"],
                priority=70,
                context_window=4096,
                description="Secondary deep multi-language coding engine",
            )
        )

    # Fast router / classification
    registry.register(
        ModelSpec(
            name=config.models.router,
            capabilities=["router", "classification", "intent", "triage", "fast"],
            priority=90,
            context_window=2048,
            description="Lightweight routing, intent extraction, and classification model",
        )
    )

    # Deep reasoning / planning
    registry.register(
        ModelSpec(
            name=config.models.reasoning,
            capabilities=["reasoning", "general", "planning", "analysis", "evaluation"],
            priority=90,
            context_window=4096,
            description="Fast reasoning, plan synthesis, and conversational logic",
        )
    )

    _DEFAULT_REGISTRY = registry
    return _DEFAULT_REGISTRY
