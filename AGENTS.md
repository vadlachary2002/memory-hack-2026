# Project rules (for humans and AI coding agents)

The hackathon is over (submitted as commit adac74f on main). Work after it happens on branches
and does not change that submission. Any coding agent and any coding model may now write code
here. The owner directs the memory design; agents implement it and help weigh options.
RULES.md, SPEC.md and README.md are kept as the record of the event's rules.

The rules below are about what the finished system does at runtime.

- Build the memory ourselves. Do not use agent-memory products or libraries: Mem0, Supermemory,
  Letta/MemGPT, Zep/Graphiti, Cognee, LangMem, or memory classes from agent frameworks.
  Databases, vector indexes, embedding/reranking models, BM25 and agent frameworks for the tool
  loop are fine.
- Every LLM call the system makes goes through the one client in memory.py, configured only by
  GEMINI_BASE_URL / GEMINI_API_KEY / GEMINI_MODEL (Gemini's OpenAI-compatible endpoint; the
  compose override passes them into the container). No hard-coded keys, endpoints or model
  names in the system's code.
- Keep the HTTP contract in SPEC.md (/health, /reset, /message, /answer, /act).
- The system must run offline under `docker compose up` (only the LLM proxy and the mock
  world are reachable). Download embedding/reranker models in `build.sh`, which the fixed
  Dockerfile runs once at build time with internet. Do not edit Dockerfile or docker-compose.yml.
- Every model call counts against an 8,000-token input cap (tool schemas included) and per-message /
  per-question / per-job budgets: design for it.
- Never commit keys or `.env` files.
