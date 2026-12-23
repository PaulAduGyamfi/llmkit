# Project rules for coding agents
## Commands
- make setup · make test · make lint · make fmt
## Conventions
- Python 3.12, type hints everywhere, Pydantic models for all data crossing a boundary
- This is a library: never import FastAPI or application code, and never call `configure()` from library code
- All provider HTTP calls go through `llmkit.client.LLMClient`
- Public names are re-exported in src/llmkit/__init__.py
- Code must pass pyright in strict mode
- Every new function gets a test in tests/
## Rules
- Do not add dependencies without asking me first
- Do not edit .env unless I ask
- Make the smallest change that satisfies the task; show me the plan before large edits
## Code Style & Simplicity
- Keep implementations as simple, direct, and readable as possible. Favor boring, obvious code over cleverness.
- Do not over-engineer, add speculative features, or build abstractions for hypothetical future needs.
- Match the existing codebase style, formatting, and conventions. Keep changes tightly scoped to what was requested.
- Prefer plain functions, clear data structures, and direct control flow over heavy OOP, design patterns, or multi-file indirection unless clearly needed.
- Only add new dependencies or extra files when strictly necessary.
- In Python: prefer clear functions, explicit `Pydantic` models or simple dicts where appropriate, and straightforward error handling over deep class hierarchies or metaprogramming.
- When choosing between a clever/flexible design and a plain/direct one, always choose plain and direct.
