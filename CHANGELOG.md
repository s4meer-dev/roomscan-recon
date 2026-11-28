# Changelog

All notable changes to roomscan-recon will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- CONTRIBUTING.md with project workflow and code style guidelines
- LICENSE (MIT)
- SECURITY.md with vulnerability reporting policy
- CODE_OF_CONDUCT.md
- CI workflow (`.github/workflows/ci.yml`) for ruff check and light tests
- `docs/GLOSSARY.md` defining 3D computer vision, coordinate frames, and photogrammetry terms
- Unit tests for `formats.util` (`tests/test_formats_util.py`) and QA thresholds (`tests/test_qa_thresholds.py`)
- Sanity check tool `scripts/quick_verify.py` for subpackage imports
- `.editorconfig` for cross-editor indentation and line ending consistency

### Changed
- Added explicit `__all__` exports and enriched docstrings across `router`, `qa`, `export`, `spatial.geometry`, `spatial.io.scanbundle`, `spatial.utils`, and `recon.sparse`
- Documented conventional commit types, scopes, and examples in `CONTRIBUTING.md`

### Deprecated
- None

### Removed
- None

### Fixed
- Root relative path handling and multi-extension stem splitting in `spatial.utils` (`posix_key`, `safe_stem`)
- Cleaned unescaped docstring quotes in `formats.util.sha256_file`

### Security
- None

## [0.1.0] - 2026-11-26

### Added
- Initial project structure with spatial/ and recon/ pipelines
- Pydantic schemas in formats/
- Test suite in tests/
- Documentation in docs/
- CLI entry points for spatial and recon