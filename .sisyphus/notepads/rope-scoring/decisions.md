# Decisions — rope-scoring

Architectural choices and trade-offs made during implementation.

---

## [2026-02-12 20:50 UTC] Workspace State at Start

**Decision**: Committed all working tree changes together (Task 1+2 + pre-existing).

**Context**: The initial workspace contained extensive uncommitted changes beyond Task 1+2 scope:
- config.py: scoring_strategy field added
- main.py: --scoring-strategy CLI support added
- kv_cache.py: Extensive scoring strategy enhancements (244+ insertions)

**Rationale**:
- All verifications passed
- Task 1+2 RoPE changes ARE present and correct
- Pre-existing changes enable functionality the plan assumes exists (--scoring-strategy CLI)
- Separating would require complex git surgery with no functional benefit
- Code is coherent and working

**Commit**: `5fe107f` includes all changes with explanatory message.
