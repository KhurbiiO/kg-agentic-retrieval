"""Builder for wrapped BrowserGym observations."""

from __future__ import annotations

from agents.models import ControllerResult, KnowledgeGraph, RetrievalPlan
from agents.playwright.builder import BuilderAgent


class BrowserGymBuilderAgent(BuilderAgent):
    """Build content facts directly from wrapped BrowserGym observations."""

    def build_observation(
        self,
        plan: RetrievalPlan,
        observation: dict,
    ) -> KnowledgeGraph:
        aria = str(observation.get("aria", ""))
        if not aria.strip():
            self.tracer.emit("browsergym_builder", "skipped", reason="missing_aria")
            return KnowledgeGraph(
                summary="The BrowserGym observation contained no ARIA evidence.",
                unresolved=list(plan.success_criteria),
            )
        result = ControllerResult(
            final_url=str(observation.get("url", "")),
            final_aria=aria,
            builder_aria=aria,
            observations=[],
            stopped_reason="BrowserGym observation",
            filter_status="browsergym_aria",
        )
        self.tracer.emit(
            "browsergym_builder",
            "observation_received",
            source_url=result.final_url,
            aria_chars=len(aria),
        )
        return self.build(plan, result)
