# Security Policy

## Supported versions

This is a portfolio of notebooks and scripts with no released packages. Only the latest commit on `main` is maintained.

## Reporting a vulnerability or leaked secret

If you find a **leaked credential, API key, token or personal information** anywhere in the repository (including git history or notebook outputs), please **do not open a public issue**.

Instead, use GitHub's private reporting: **Security tab → Report a vulnerability** ([direct link](https://github.com/oceanakash007/My-Work/security/advisories/new)).

You can expect an acknowledgement within 7 days. Leaked secrets are revoked first, then removed from the repo.

## How this repo protects secrets

- Azure keys and endpoints are read from environment variables. See [`.env.example`](.env.example). `.env` is git-ignored.
- `scripts/privacy_guard.py` runs in CI on every push and pull request. It blocks API-key patterns, private keys, email addresses and local user paths.
- Pre-commit hooks (`detect-private-key`, the privacy guard) catch problems before they are committed.
