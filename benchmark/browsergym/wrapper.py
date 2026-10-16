"""Gym wrapper exposing ARIA-with-bid instead of BrowserGym tree objects."""

from __future__ import annotations

from typing import Any

try:
    import gymnasium as gym
except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
    raise ModuleNotFoundError(
        "AriaObservationWrapper requires Gymnasium and BrowserGym. Install a "
        "BrowserGym benchmark package before importing this module."
    ) from exc

from .aria import aria_from_observation


class AriaObservationWrapper(gym.Wrapper):
    """Replace model-facing DOM/AXTree objects with compact ARIA text.

    BrowserGym still creates its native observations internally. By default,
    this wrapper removes ``axtree_object`` and ``dom_object`` from the returned
    dictionary and adds the generated text under ``aria``.
    """

    def __init__(
        self,
        env,
        *,
        visible_only: bool = True,
        clickable: bool = True,
        max_chars: int | None = None,
        remove_source_trees: bool = True,
    ) -> None:
        super().__init__(env)
        self.visible_only = visible_only
        self.clickable = clickable
        self.max_chars = max_chars
        self.remove_source_trees = remove_source_trees

    def _convert(self, observation: dict[str, Any]) -> dict[str, Any]:
        converted = dict(observation)
        converted["aria"] = aria_from_observation(
            observation,
            visible_only=self.visible_only,
            clickable=self.clickable,
            max_chars=self.max_chars,
        )
        if self.remove_source_trees:
            converted.pop("axtree_object", None)
            converted.pop("dom_object", None)
        return converted

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return self._convert(observation), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return (
            self._convert(observation),
            reward,
            terminated,
            truncated,
            info,
        )

