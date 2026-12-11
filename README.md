# AIxTech Crypto Trading System v165

> Enhanced paper-only automated cryptocurrency trading information system with advanced multi-factor adaptive strategies per asset class (incl. enhanced Supertrend proxy, VWAP with deviation bands, Parabolic SAR proxy, improved funding rate proxy, correlation-adaptive indicator weighting, multi-horizon agreement score over 5/10/20/50/100/200 periods, volume profile/POC proxy, refined indicators from prior versions including CCI, Williams %R, MACD histogram, Bollinger, StochRSI, Ichimoku, TEMA, ADX, Keltner, OBV), and strengthened zero-trust cyber and data security architecture with dedicated security module for expanded redaction (incl. wallets/txs/seeds/private keys/AWS/SSH/PEM/JWT/API tokens/base58/Telegram/Discord/GitHub PATs/Slack/Azure/more hex keys), entropy, HMAC rotation sim with timestamp and nonce, improved Merkle tree audits, differential privacy noise sim, multi-stat + kurtosis + skewness + correlation + z-score + autocorrelation + Jarque-Bera + vol-price + rolling anomaly + Hurst exponent proxy detection, audit chaining, rate limit sim, circuit breaker with exponential backoff sim, simulated policy checks, simulated identity verification, and AI-agent harness principles for safe development.

**Disclaimer:** Research and educational purposes only. No live order execution, no withdrawal permissions, no financial advice. Cryptocurrency trading involves substantial risk of loss. This is a paper-only information and signal system.

## Overview
Builds on previous versions (v11–v164) and the AI coding-agent harness from [zeekiankok92/aixtech-agent-harness-demo](https://github.com/zeekiankok92/aixtech-agent-harness-demo). Features:

- Asset-class specific strategies: Majors (BTC/ETH), Large Alts, DeFi tokens, Stablecoins, High-Volatility alts, Perpetual Futures, with refined thresholds, dynamic/correlation-adaptive weights, trend strength adjustment, and funding proxy for perps
- Advanced multi-factor signals with Supertrend, VWAP, Parabolic SAR, ADX, Keltner, OBV, CCI, Williams %R, volume confirmation/profile, MACD hist, Bollinger position, StochRSI and Ichimoku proxies for better momentum, overbought/oversold, trend strength, and support/resistance confirmation, plus multi-period regime detection and TEMA cycle/trend tools
- Adaptive sizing based on volatility targeting, regime, trend strength (ADX), anomalies (z-score + kurtosis + skewness + indicator disagreement + autocorr + normality + volume + vol-price divergence + rolling stats + Hurst), multi-horizon agreement, and asset class
- Adaptive risk gates with volatility-adjusted and trend-strength-adjusted thresholds and anomaly veto and multi-stat detection
- Zero-trust security enhancements including expanded redaction, entropy checks, simulated Merkle tree, HMAC rotation via dedicated module, DP noise, audit chaining, rate limiting simulation, circuit breaker with backoff, key derivation sim, policy checks, identity verification sim
- Synthetic data mode by default

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python -m crypto_trading demo
```

## Security
See SECURITY.md and src/crypto_trading/security.py. Paper-only; no live keys or execution.

## Licence
MIT
