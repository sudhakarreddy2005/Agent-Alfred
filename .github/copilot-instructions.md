# Project code-navigation guidance

- For repository questions, use `find_code` to locate relevant symbols and `analyze_code_relationships` to trace callers or dependencies before reading source files.
- Read only the relevant function or line range; avoid opening whole files when a focused excerpt answers the question.
- If CodeGraphContext is unavailable or its index is stale, use targeted search and inspect the smallest relevant source range.
- Use `README.md` for the project overview and file map.
- Keep code changes focused, preserve existing routing and tool-result behavior, and summarize only the changed behavior.
