# Contributing to roomscan-recon

Thank you for considering a contribution to roomscan-recon! This project is a 3D room
reconstruction and spatial understanding pipeline (Part 3: spatial, Part 4: recon).

## How to contribute

1. **Read the charter first** — `docs/00-PROJECT-CHARTER.md` and `docs/CLAUDE.md` define the
   project scope, rules, and workflow. No work outside charter scope without a change request.
2. **Pick a task** — Tasks live in `docs/04-TASKS.md` with IDs like `T-NNN`. Claim a task
   before starting work.
3. **Create a branch** — Branch from `main`: `git checkout -b feat/T-NNN-description`
4. **Implement** — Follow the code style in `docs/05-CONVENTIONS.md`. Run `uv run ruff check`
   and `uv run pytest -m light` before committing.
5. **Commit** — Use conventional commit messages: `feat(scope): ...`, `fix(scope): ...`,
   `docs: ...`, `test: ...`. Include the task ID when applicable.

### Conventional Commit Conventions

We follow the Conventional Commits specification:
- `feat(scope)`: New features or major capabilities (e.g. `feat(spatial): add depth alignment filter`)
- `fix(scope)`: Bug fixes (e.g. `fix(recon): correct UV coordinate flip in obj texturing`)
- `docs`: Documentation updates or additions (e.g. `docs: update quick start instructions`)
- `test(scope)`: Adding or updating tests (e.g. `test(qa): add unit tests for thresholds`)
- `refactor(scope)`: Code refactoring without behavioral changes (e.g. `refactor(formats): add __all__ exports`)
- `tooling`: Scripts, pre-commit, environment, or CI updates (e.g. `tooling: add verification script`)

Valid scopes: `spatial`, `recon`, `formats`, `router`, `qa`, `export`, `eval`, or omitted for repo-wide changes.
6. **Open a PR** — Use `.github/pull_request_template.md`. Agents never push; the owner merges.

## Code style

- Formatter/linter: **ruff** (line length 100, target py311)
- Type hints: Use `from __future__ import annotations` and `Path | None` style
- Docstrings: Module-level docstrings on every public module
- Tests: pytest with resource markers (`light`, `heavy`, `gpu`, ...)

## Documentation

- `docs/README.md` — fact map and ownership
- `docs/01-TECH-STACK.md` — dependency versions and rationale
- `docs/02-ARCHITECTURE.md` — module boundaries and data flow
- `docs/03-PHASES.md` — pipeline phase descriptions
- `docs/04-TASKS.md` — task board
- `docs/05-CONVENTIONS.md` — git, code style, definition of done
- `docs/INTERFACES.md` — on-disk formats and CLI flags
- `docs/SCAN_BUNDLE.md` — scan bundle specification

## Questions

Open a discussion or contact the project owner. Do not push directly to `main`.