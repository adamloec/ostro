---
name: fix-a-failing-test
description: Fix a failing test or a reported bug, by finding its cause and proving the fix with the test.
---
1. Run the failing test on its own, and read the whole error and trace before changing anything.
2. Find where the wrong value comes from: read the code the trace names, and grep for its callers.
3. Decide whether the code or the test is wrong. Fix the code, unless the test contradicts what
   the code documents.
4. Change only what the fix needs.
5. Run the test again, then the tests around it, to check that nothing else broke.
6. Say what the cause was, what you changed, and which tests now pass.
