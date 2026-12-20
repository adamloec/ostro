---
name: write-tests
description: Write tests for new or changed code, in the style the project already uses.
---
1. Find the project's tests: glob for test files, and read the ones beside the code you test.
2. Use the same runner, layout, naming and fixtures. Add no new test library.
3. Test what callers rely on: each kind of input, each error, and the edges, such as empty,
   one, many and the limit.
4. Name each test for what it shows.
5. Check that each test can fail: it should fail without the change it covers.
6. Run the whole suite before you finish.
