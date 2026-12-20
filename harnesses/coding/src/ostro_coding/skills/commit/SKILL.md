---
name: commit
description: Commit work to git, with a message in the repository's own style.
---
1. Run git status and git diff, and stage only the files that belong to this change, by name.
2. Read git log --oneline -10, and follow its style: length, tense and any prefixes.
3. Write a summary line under 72 characters that says what the change does. Add a body when
   the reason is not obvious.
4. Never commit secrets, generated files or unrelated changes. Never amend or push unless asked.
