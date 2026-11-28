# Retired agents

cv-agent, backend-agent and ui-agent were retired on 2026-11-28 (Shaked's
call; see `docs/decision-log.md`). In practice the main session did this work
better itself. GuardianEye's changes are tightly coupled and lean on context
from live runs, so a fresh agent had to rebuild everything the main session
already knew.

They're kept here, outside `.claude/agents/`, so Claude Code no longer loads
them, but they can be restored with one `git mv` if a self-contained job
comes up where one fits again. A separate native iOS client might be one.

Active agents live in `.claude/agents/`: `docs-agent` (documentation,
teaching, workflow narrative) and `review-agent` (independent pre-commit
code review).
