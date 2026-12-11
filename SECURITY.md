# Security Policy

## Supported Versions

This is a research-only paper trading information system. No live trading support.

| Version | Supported          |
| ------- | ------------------ |
| 165.x   | :white_check_mark: |
| < 165   | :x:                |

## Reporting a Vulnerability

Please open an issue on GitHub for any security concerns related to the research code. Do not use this system with real private keys, API keys with withdrawal permissions, or live trading accounts.

**Important:** This codebase is designed for educational and research purposes only. It includes simulated zero-trust features (redaction, HMAC, Merkle, DP noise, circuit breaker with backoff, policy checks, identity verification, expanded anomaly detection) but is not a production security system.

Never commit secrets. Always use synthetic data or paper accounts.
