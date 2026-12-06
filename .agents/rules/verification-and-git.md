---
trigger: always_on
description: Enforce pyrefly verification after major changes and prohibit git commits.
---

# Verification & Git Safety Rules

1. **Pyrefly Verification After Major Changes**
   - After completing any major code change or refactoring, verify the modified Python components (and overall backend where applicable) using `pyrefly` (e.g., `pyrefly check ...`) to catch type, import, and static analysis errors before finishing.
   - Fix any newly introduced `pyrefly` errors in touched files before reporting completion.

2. **Git Read-Only Policy (No Commits)**
   - You are allowed to inspect repository state with read-only git commands (`git status`, `git diff`, `git log`, `git branch`, etc.).
   - You MUST **never** make git commits (`git commit`, `git commit --amend`), create tags, or push changes. Leave all staging and committing to the user.
