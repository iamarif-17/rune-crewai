from pydantic import BaseModel
from crewai.flow.flow import Flow, listen, or_, router, start
from .crew import planner_crew, research_crew, critic_crew

MAX_REVISIONS = 2


class State(BaseModel):
    question: str = ""
    plan: str = ""
    draft: str = ""
    verdict: str = ""
    feedback: str = ""
    revisions: int = 0


class ResearchFlow(Flow[State]):
    """planner -> research+synthesis -> critic -> (revise | done). Same shape as the Rune graph."""

    @start()
    def plan(self):
        self.state.plan = planner_crew(self.state.question).kickoff().raw

    @listen(or_(plan, "revise"))
    def research(self):
        out = research_crew(self.state.question, self.state.plan, self.state.feedback).kickoff()
        self.state.draft = out.raw

    @router(research)
    def critique(self):
        raw = critic_crew(self.state.question, self.state.draft).kickoff().raw
        lines = [l for l in raw.strip().splitlines() if l.strip()]
        verdict = "\n".join(lines[:2])  # keep only PASS/FAIL + one reason, never the draft
        self.state.verdict = verdict
        if verdict.strip().upper().startswith("PASS") or self.state.revisions >= MAX_REVISIONS:
            return "done"
        self.state.revisions += 1
        self.state.feedback = verdict
        return "revise"

    @listen("done")
    def finish(self):
        return self.state.draft