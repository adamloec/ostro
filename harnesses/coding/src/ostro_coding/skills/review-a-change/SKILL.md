---
name: review-a-change
description: Review a change, such as a diff, a branch or a pull request, for what is wrong.
---
1. Read the whole change first, with git diff or the files named, and the code around each edit.
2. For each edit, work out what it does to its callers, its errors, its edge cases and the data
   it touches. Check by reading the code, not by guessing.
3. Run the tests, and the code where you can, to confirm a problem you suspect.
4. Report each problem with its file and line, what goes wrong and when, most serious first.
5. Leave out style the project's linter already checks. Say plainly when you found nothing wrong.
