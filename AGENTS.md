# IRL Fault-Tolerant Control Workspace Instructions

When working in this repository, do not rely on prior chat history as the primary context source.

Always rebuild context in this order:

1. Read `docs/session_state.md` first. Treat it as the single real-time baton for the current task.
2. Read `docs/progress.md` for stable project facts, milestones, and long-lived technical conclusions.
3. If the task depends on experiment evidence, read `results/latest/<mode>/docs/summary.md`.
4. Check current dirty files before editing or summarizing status.

Rules:

- `docs/session_state.md` answers "what is the current task and what is the exact next step".
- `docs/progress.md` answers "what stable project knowledge should persist across sessions".
- `results/.../summary.md` answers "what ran and what the latest evidence says"; do not use it as a task plan.
- If `docs/session_state.md` is missing or stale, update it before ending the session when task state has materially changed.

Default split of responsibilities:

- Claude Code: external reading, paper/PDF/web research, high-level analysis.
- Codex: repository implementation, tests, verification, and converting conclusions into code or durable docs.
