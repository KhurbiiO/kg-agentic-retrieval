"""Optional helpers for evaluating agents with BrowserGym."""

from .aria import aria_from_observation

__all__ = ["AriaObservationWrapper", "aria_from_observation"]


def __getattr__(name: str):
    if name == "AriaObservationWrapper":
        from .wrapper import AriaObservationWrapper

        return AriaObservationWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

