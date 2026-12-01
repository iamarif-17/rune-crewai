import sys
from src.flow import ResearchFlow

if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What is the Model Context Protocol and who supports it?"
    flow = ResearchFlow()
    flow.state.question = q
    answer = flow.kickoff()
    print("\n=== ANSWER ===\n", answer)
    print("\n=== CRITIC ===\n", flow.state.verdict, f"\n(revisions: {flow.state.revisions})")
