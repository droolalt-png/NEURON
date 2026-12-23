from __future__ import annotations

from dataclasses import dataclass

from .models import Capability


class CapabilityDenied(PermissionError):
    pass


@dataclass(frozen=True)
class CapabilitySet:
    """Capabilities assigned by trusted orchestration code only."""

    granted: frozenset[Capability]

    def __post_init__(self) -> None:
        if any(type(item) is not Capability for item in self.granted):
            raise TypeError("capabilities must be trusted Capability enum values")

    def require(self, capability: Capability) -> None:
        if capability not in self.granted:
            raise CapabilityDenied(f"capability not granted: {capability.value}")


RESEARCH_CAPABILITIES = CapabilitySet(frozenset({Capability.READ_SOURCE}))
ORCHESTRATOR_CAPABILITIES = CapabilitySet(frozenset({
    Capability.READ_SOURCE,
    Capability.WRITE_RUN_ARTIFACT,
    Capability.WRITE_MEMORY,
}))
