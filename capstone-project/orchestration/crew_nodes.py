from __future__ import annotations

import re
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

try:
    from crewai import Agent, BaseLLM, Crew, Process, Task
except Exception:
    Agent = None
    BaseLLM = None
    Crew = None
    Process = None
    Task = None


from langchain_openai import ChatOpenAI


def create_customer_response(user_query: str, agent_context: str) -> str:
    """CrewAI sequential customer communications crew."""
    if Crew is not None:
        try:
            llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
            drafter = Agent(
                role="Prodapt Communications Specialist",
                goal="Draft clear, empathetic customer-facing telecom support responses.",
                backstory="You translate technical NOC, policy, and billing findings into concise customer communication.",
                llm=llm,
                verbose=False,
                allow_delegation=False,
            )
            reviewer = Agent(
                role="Prodapt Quality Reviewer",
                goal="Review customer messages for accuracy, tone, and policy compliance.",
                backstory="You ensure Prodapt responses are professional, grounded in the supplied context, and escalation-safe.",
                llm=llm,
                verbose=False,
                allow_delegation=False,
            )
            draft_task = Task(
                description=(
                    "Draft a customer-ready response for this inquiry:\n"
                    f"{user_query}\n\nUse this specialist context only:\n{agent_context}"
                ),
                expected_output="A professional customer support response.",
                agent=drafter,
            )
            review_task = Task(
                description=(
                    "Review the drafted response for clarity, empathy, factual grounding, and compliance. "
                    "Return final text only."
                ),
                expected_output="Final approved customer response text only.",
                agent=reviewer,
                context=[draft_task],
            )
            crew = Crew(
                agents=[drafter, reviewer],
                tasks=[draft_task, review_task],
                process=Process.sequential,
                verbose=False,
            )
            return str(crew.kickoff())
        except Exception as exc:
            return f"CustomerCommsCrew failed: {exc}"
    return "CrewAI is not available."
