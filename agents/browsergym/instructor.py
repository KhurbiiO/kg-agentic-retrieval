"""Instructor for BrowserGym retrieval episodes."""

from __future__ import annotations

import json
from time import perf_counter

from langchain_core.language_models.chat_models import BaseChatModel

from agents.browsergym.builder import BrowserGymBuilderAgent
from agents.browsergym.controller import BrowserGymControllerAgent
from agents.models import (
    BrowserGymTriAgentResult,
    GoalVerification,
    GraphTriple,
    KnowledgeGraph,
    RetrievalPlan,
    StageMetric,
)
from agents.playwright.instructor import InstructorAgent, INSTRUCTOR_PROMPT
from store.hyperedge_vector_store import ONTOLOGY_FACETS

BROWSERGYM_INSTRUCTOR_PROMPT = INSTRUCTOR_PROMPT.replace(
    "Extract exactly one literal HTTP(S) seed URL from the\nrequest",
    "Use the supplied environment_url exactly as seed_url and analyze the\nbenchmark task",
).replace(
    "Do not\ninvent or modify a URL.",
    "Do not invent or modify environment_url.",
)


class BrowserGymInstructorAgent(InstructorAgent):
    """Coordinate graph retrieval while BrowserGym owns browser execution."""

    def __init__(
        self,
        model: BaseChatModel,
        controller: BrowserGymControllerAgent,
        builder: BrowserGymBuilderAgent,
        **kwargs,
    ) -> None:
        super().__init__(model, controller, builder, **kwargs)
        self.controller: BrowserGymControllerAgent = controller
        self.builder: BrowserGymBuilderAgent = builder

    @staticmethod
    def _goal_text(observation: dict) -> str:
        goal = observation.get("goal", "")
        return goal if isinstance(goal, str) else str(goal)

    def _browsergym_plan(
        self,
        prompt: str,
        observation: dict,
    ) -> RetrievalPlan:
        """Plan from the benchmark task and environment-owned start URL."""

        current_url = str(observation.get("url", ""))
        if not current_url:
            raise ValueError("BrowserGym observation has no current URL")
        plan = self.model.invoke([
            ("system", BROWSERGYM_INSTRUCTOR_PROMPT),
            ("user", json.dumps({
                "prompt": prompt.strip() or self._goal_text(observation),
                "browsergym_goal": self._goal_text(observation),
                "environment_url": current_url,
            }, ensure_ascii=False)),
        ], config={"callbacks": [self.usage_tracker]})
        if plan.seed_url != current_url:
            raise ValueError("Instructor modified the BrowserGym environment URL")

        factual_criteria = [
            criterion for criterion in plan.success_criteria
            if not any(term in criterion.casefold() for term in (
                "aria", "html element", "text node", "landmark", "content container",
                "clear indicator", "tag, link", "heading section",
            ))
        ] or [plan.goal]
        navigation_goals = sorted(
            [goal.model_copy(update={"source": "instructor"})
             for goal in plan.navigation_goals if goal.goal.strip()],
            key=lambda item: item.priority,
        )
        retrieval_facets = []
        for facet in plan.retrieval_facets:
            normalized = facet.strip().casefold()
            if normalized in ONTOLOGY_FACETS and normalized not in retrieval_facets:
                retrieval_facets.append(normalized)
            if len(retrieval_facets) == 6:
                break
        return plan.model_copy(update={
            "success_criteria": factual_criteria,
            "navigation_goals": navigation_goals,
            "retrieval_facets": retrieval_facets,
        })

    def invoke(
        self,
        prompt: str,
        env,
        *,
        submit_answer: bool = True,
    ) -> BrowserGymTriAgentResult:
        """Run one bounded BrowserGym episode using only wrapped ARIA evidence."""

        started = perf_counter()
        metrics: list[StageMetric] = []
        steps: list[dict] = []
        self.tracer.emit("browsergym_workflow", "started", prompt=prompt)

        observation, info = env.reset()
        if "aria" not in observation:
            raise ValueError(
                "BrowserGymInstructorAgent requires an environment wrapped with "
                "AriaObservationWrapper"
            )
        task_prompt = prompt.strip() or self._goal_text(observation)

        stage_started = perf_counter()
        plan = self._browsergym_plan(task_prompt, observation)
        metrics.append(self.usage_tracker.metric("browsergym_instructor.plan", stage_started))

        initial_instruction = "Inspect the current page for the requested evidence."
        self.controller.configure(
            plan,
            instruction=initial_instruction,
            missing_information=list(plan.success_criteria),
        )
        self.controller.reset(observation, info)

        accumulated: list[GraphTriple] = []
        seen: set[tuple[str, str, str, str]] = set()
        verification_history: list[GoalVerification] = []
        verification = GoalVerification(
            sufficient=False,
            answer=None,
            missing_information=list(plan.success_criteria),
            controller_instruction=initial_instruction,
            reasoning="No BrowserGym ARIA evidence has been processed yet.",
        )
        graph = KnowledgeGraph(
            triples=[],
            summary="No BrowserGym ARIA evidence has been processed yet.",
            unresolved=list(plan.success_criteria),
        )
        observed_states: set[tuple[str, str]] = set()
        reward = 0.0
        terminated = False
        truncated = False

        while True:
            state_key = (
                str(observation.get("url", "")),
                str(observation.get("aria", "")),
            )
            if state_key not in observed_states:
                observed_states.add(state_key)
                stage_started = perf_counter()
                page_graph = self.builder.build_observation(plan, observation)
                self._accumulate(page_graph, accumulated, seen)
                graph = KnowledgeGraph(
                    triples=list(accumulated),
                    summary=page_graph.summary,
                    unresolved=page_graph.unresolved,
                )
                metrics.append(self.usage_tracker.metric(
                    f"browsergym_builder.build.{len(observed_states)}", stage_started
                ))

                stage_started = perf_counter()
                verification = self._verify(task_prompt, plan, graph)
                verification_history.append(verification)
                metrics.append(self.usage_tracker.metric(
                    f"browsergym_instructor.verify.{len(observed_states)}", stage_started
                ))

            if verification.sufficient or terminated or truncated:
                break
            if len(observed_states) >= self.max_retrieval_rounds:
                self.tracer.emit(
                    "browsergym_workflow",
                    "retrieval_limit_reached",
                    observed_states=len(observed_states),
                )
                break

            self.controller.update_instruction(
                verification.controller_instruction
                or "Navigate to find the missing information.",
                verification.missing_information,
            )
            stage_started = perf_counter()
            action = self.controller.act(observation, info, len(steps) + 1)
            metrics.append(self.usage_tracker.metric(
                f"browsergym_controller.act.{len(steps) + 1}", stage_started
            ))
            if self.controller.stopped:
                break

            observation, reward, terminated, truncated, info = env.step(action)
            steps.append({
                "sequence": len(steps) + 1,
                "action": action,
                "url": str(observation.get("url", "")),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "error": str(observation.get("last_action_error", "")),
            })

        answer_started = perf_counter()
        grounded_answer, query_trace = self._answer_by_querying_graph(
            task_prompt, plan, verification
        )
        metrics.append(self.usage_tracker.metric(
            "browsergym_instructor.answer", answer_started
        ))
        answer = grounded_answer.answer.strip()
        if grounded_answer.limitations:
            answer += "\n\nMissing or unsupported information:\n" + "\n".join(
                f"- {item}" for item in grounded_answer.limitations
            )

        if submit_answer and answer and not (terminated or truncated):
            answer_action = f"send_msg_to_user({answer!r})"
            observation, reward, terminated, truncated, info = env.step(answer_action)
            steps.append({
                "sequence": len(steps) + 1,
                "action": answer_action,
                "url": str(observation.get("url", "")),
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "error": str(observation.get("last_action_error", "")),
                "final_answer_submission": True,
            })

        browsergym_success = bool(terminated and float(reward) > 0)
        result = BrowserGymTriAgentResult(
            plan=plan,
            graph=graph,
            verification=verification,
            verification_history=verification_history,
            answer=answer,
            completed=verification.sufficient,
            browsergym_success=browsergym_success,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            steps=steps,
            metrics=metrics,
            graph_queries=query_trace,
            total_duration_ms=round((perf_counter() - started) * 1000, 3),
        )
        self.tracer.emit(
            "browsergym_workflow",
            "completed",
            completed=result.completed,
            browsergym_success=result.browsergym_success,
            reward=result.reward,
            steps=len(result.steps),
            total_duration_ms=result.total_duration_ms,
        )
        return result

    def close(self) -> None:
        """Close graph retrieval resources; the caller owns the Gym env."""

        self.hyperedge_index.close()
