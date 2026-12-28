# AGENTS.md — FinDoc-Agent Engineering Rules

- **Scope & Blast Radius:** Only modify files required for the current step. Never refactor unrelated code without asking.
- **TDD & Real Verification:** Never mark a step done until `pytest` and real CLI/API commands pass. Never fabricate benchmark metrics or mock away core logic to make tests pass.
- **Security & Guardrails:** All financial math must execute through the AST-sandboxed calculator (never raw `eval`/`exec`). Never commit `.env` or API keys.
- **Anti-Vibe-Coding Check-In:** Pause after each milestone, show exact command outputs, and give a 3-bullet explanation of the core design trade-offs before asking to proceed.
