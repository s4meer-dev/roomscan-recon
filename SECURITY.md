# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please report security vulnerabilities to the project owner directly. Do not
open a public issue for security-related concerns.

We will acknowledge receipt within 48 hours and provide an initial assessment
within 7 business days.

## Security best practices for contributors

- Never commit API keys, tokens, or secrets (see `.mcp.json` — user-local only)
- Dependencies are pinned in `pyproject.toml` / `uv.lock`; upgrade only with an ADR
- Scan Bundle and dataset paths should not contain sensitive personal data
- GPU workers should run in isolated environments