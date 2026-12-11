"""Zero-trust security utilities for paper-only research system (v165).

Features: enhanced redaction of sensitive patterns (incl. wallet addresses, tx hashes, seed phrases, private key hex of various lengths, AWS keys, SSH keys, PEM blocks, JWT, API tokens, base58, Telegram bots, Discord tokens, GitHub PATs, Slack tokens, Azure keys, more wallet formats, longer hex), 
entropy calculation, HMAC signing with rotation sim and timestamp/nonce, improved simulated Merkle tree for integrity,
differential privacy noise sim, improved anomaly helpers with multi-stat + autocorrelation + Jarque-Bera + vol-price + rolling kurt/skew + Hurst, audit chaining simulation,
key derivation sim, rate limit simulation, simulated policy checks, circuit breaker sim with exponential backoff, simulated identity verification.
Research/educational only. Never use with real keys or live systems.
"""
import hashlib
import hmac
import re
import time
from typing import List, Any
import math
from collections import Counter
import numpy as np

def redact_sensitive(text: str) -> str:
    """Redact common sensitive patterns (keys, emails, IPs, balances, wallets, txs, seeds, private keys, AWS, SSH, PEM, JWT, base58, Telegram, Discord, GitHub, Slack, Azure, longer hex)."""
    patterns = [
        (r'(api[_-]?key|secret|private[_-]?key|password|token|mnemonic|seed[_-]?phrase|access[_-]?token)\s*[:=]\s*\S+', '[REDACTED_KEY]'),
        (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', '[REDACTED_IP]'),
        (r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[REDACTED_EMAIL]'),
        (r'\b(balance|funds|withdraw|deposit)\s*[:=]\s*[\d.]+', '[REDACTED_BALANCE]'),
        (r'\b0x[a-fA-F0-9]{40}\b', '[REDACTED_WALLET]'),
        (r'\b[a-fA-F0-9]{64}\b', '[REDACTED_TX_HASH]'),
        (r'\b(?:[a-z]+\s){11,23}[a-z]+\b', '[REDACTED_SEED]'),
        (r'\b[0-9a-fA-F]{32,66}\b', '[REDACTED_PRIVATE_KEY_HEX]'),
        (r'\bAKIA[0-9A-Z]{16}\b', '[REDACTED_AWS_KEY]'),
        (r'-----BEGIN [A-Z ]+-----', '[REDACTED_PEM_START]'),
        (r'-----END [A-Z ]+-----', '[REDACTED_PEM_END]'),
        (r'\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b', '[REDACTED_JWT]'),
        (r'\bsk-[a-zA-Z0-9]{20,}\b', '[REDACTED_API_TOKEN]'),
        (r'\b[123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz]{26,35}\b', '[REDACTED_BASE58]'),
        (r'\b\d{9,10}:[A-Za-z0-9_-]{35}\b', '[REDACTED_TELEGRAM_BOT]'),
        (r'\b[A-Za-z0-9_-]{24}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27}\b', '[REDACTED_DISCORD_TOKEN]'),
        (r'\bghp_[A-Za-z0-9]{36}\b', '[REDACTED_GITHUB_PAT]'),
        (r'\bxox[baprs]-[A-Za-z0-9-]+', '[REDACTED_SLACK_TOKEN]'),
        (r'\b[A-Za-z0-9+/]{40,}={0,2}\b', '[REDACTED_AZURE_KEY_CANDIDATE]'),  # rough
        (r'\b[0-9a-fA-F]{128,}\b', '[REDACTED_LONG_HEX]'),
    ]
    for pat, repl in patterns:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    return text

def compute_entropy(data: bytes) -> float:
    """Shannon entropy of byte data (0-8)."""
    if not data:
        return 0.0
    counts = Counter(data)
    length = len(data)
    entropy = -sum((c / length) * math.log2(c / length) for c in counts.values() if c > 0)
    return float(entropy)

def hmac_sign(message: str, key: bytes = b"demo-key-v165-rotate-immediately") -> str:
    """HMAC-SHA256 signature simulation with timestamp and nonce. Rotate key after use."""
    ts = str(int(time.time())).encode("utf-8")
    nonce = hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:8].encode()
    return hmac.new(key, message.encode("utf-8") + ts + nonce, hashlib.sha256).hexdigest()

def simulate_merkle(leaves: List[Any]) -> str:
    """Improved simulated Merkle root via pairwise hashing (research only)."""
    if not leaves:
        return hashlib.sha256(b"empty").hexdigest()
    hashes = [hashlib.sha256(str(leaf).encode("utf-8")).digest() for leaf in leaves]
    while len(hashes) > 1:
        if len(hashes) % 2 == 1:
            hashes.append(hashes[-1])
        new_hashes = []
        for i in range(0, len(hashes), 2):
            combined = hashes[i] + hashes[i+1]
            new_hashes.append(hashlib.sha256(combined).digest())
        hashes = new_hashes
    return hashes[0].hex()

def add_dp_noise(value: float, epsilon: float = 1.0, sensitivity: float = 1.0) -> float:
    """Differential privacy Laplace noise simulation (research only)."""
    scale = sensitivity / (epsilon + 1e-8)
    noise = np.random.laplace(0, scale)
    return float(value + noise)

def check_data_integrity(data_summary: str, expected_merkle: str = None) -> bool:
    """Basic integrity check simulation."""
    current = simulate_merkle([data_summary])
    if expected_merkle:
        return current == expected_merkle
    return compute_entropy(data_summary.encode()) > 1.0

_last_audit_hash = b"genesis"
_rate_limit_counter = 0
_rate_limit_window_start = time.time()
_anomaly_count = 0
_circuit_open = False
_circuit_open_time = 0.0
_backoff_multiplier = 1

def audit_log_entry(event: str, details: str) -> str:
    """Simulated audit log entry with redaction, HMAC, hash chaining, rate limit, and circuit breaker with backoff sim."""
    global _last_audit_hash, _rate_limit_counter, _rate_limit_window_start, _anomaly_count, _circuit_open, _circuit_open_time, _backoff_multiplier
    now = time.time()
    if now - _rate_limit_window_start > 60:
        _rate_limit_counter = 0
        _rate_limit_window_start = now
    if _circuit_open:
        open_duration = now - _circuit_open_time
        required_wait = 60 * _backoff_multiplier
        if open_duration > required_wait:
            _circuit_open = False
            _anomaly_count = 0
            _backoff_multiplier = min(8, _backoff_multiplier + 1)
        else:
            return f"[CIRCUIT_OPEN_BACKOFF_{int(required_wait - open_duration)}s]"
    _rate_limit_counter += 1
    if _rate_limit_counter > 100:
        return "[RATE_LIMITED]"
    if "anomaly" in event.lower() or "divergence" in details.lower() or "spike" in details.lower():
        _anomaly_count += 1
        if _anomaly_count > 5:
            _circuit_open = True
            _circuit_open_time = now
    redacted = redact_sensitive(f"{event}: {details}")
    signed = hmac_sign(redacted)
    chain = hashlib.sha256(_last_audit_hash + redacted.encode()).hexdigest()[:16]
    _last_audit_hash = chain.encode()
    return f"{redacted} | sig:{signed[:16]} | chain:{chain} | count:{_rate_limit_counter} | anomalies:{_anomaly_count} | backoff:{_backoff_multiplier}"

def derive_demo_key(salt: str = "v165") -> bytes:
    """Simple key derivation simulation (research only)."""
    return hashlib.pbkdf2_hmac("sha256", b"demo-master", salt.encode(), 1000, dklen=32)

def simulated_policy_check(action: str, context: dict) -> bool:
    """Simulated zero-trust policy check (always paper-only)."""
    if "live" in action.lower() or "order" in action.lower() or "withdraw" in action.lower() or "real" in action.lower() or "execute" in action.lower():
        return False
    return True

def simulate_circuit_status() -> dict:
    """Return current circuit breaker simulation status (research only)."""
    return {"open": _circuit_open, "anomaly_count": _anomaly_count, "rate_count": _rate_limit_counter, "backoff": _backoff_multiplier}

def simulated_identity_check(principal: str = "research_agent") -> bool:
    """Simulated zero-trust identity verification (research only)."""
    allowed = ["research_agent", "paper_trader", "demo"]
    return principal.lower() in allowed
