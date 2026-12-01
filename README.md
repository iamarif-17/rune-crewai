# rune-crew

A small CrewAI port of the planner → research → synthesis → critique loop from Rune (my LangGraph research agent). Built to compare the two frameworks on the same problem.

## Run
```
pip install -r requirements.txt
export GEMINI_API_KEY=...          # or set MODEL=anthropic/claude-sonnet-4-5 and ANTHROPIC_API_KEY
python main.py "What is the Model Context Protocol and who supports it?"
```

## Shape
- `src/crew.py`: three small crews (planner, researcher+synthesizer, critic), each with narrow roles.
- `src/flow.py`: a CrewAI Flow wires them together. The critic is a `@router`: PASS ends the run, FAIL loops back to research with the critic's feedback, capped at 2 revisions.
- `src/tools.py`: one web search tool. Research agent is told to treat page content as data, not instructions (same prompt-injection stance as Rune).

## CrewAI vs LangGraph (from porting this)
- **Less boilerplate for role-based work.** Agents, tasks and a sequential process are a few lines each. In LangGraph I define state, nodes and edges by hand.
- **Control flow lives in Flows, not crews.** A crew alone has no conditional loop. The critique-and-retry loop needed a Flow with a router, which is the closest equivalent to LangGraph's conditional edges.
- **State is more explicit in LangGraph.** In Rune every node reads and writes one typed graph state and I can trace each step. Here, state passes between crews as strings through the Flow's Pydantic state, so it's easier to lose structure.
- **Tracing.** Rune streams planner→research→synthesis→critique steps to a UI trace panel. That's a node-level hook in LangGraph; I haven't wired an equivalent here.
- **Pick by problem.** Role-based pipelines with a human-readable task split fit CrewAI. Loops with many branches and strict state control fit LangGraph.

## Status
The critic loop revises a draft up to 2 times before accepting it. Run end to end on a live model. Not a drop-in replacement for Rune: no auth, no FAISS retrieval, no persistence.
