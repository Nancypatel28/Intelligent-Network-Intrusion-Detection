"""
dns_tls_inspector.py - DNS Tunneling / DGA Detector & Adversarial Robustness Tester
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import math
from collections import Counter
import numpy as np
from sklearn.metrics import accuracy_score


def shannon_entropy(text: str) -> float:
    """Calculate Shannon entropy (bits per character) of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def inspect_domain_dga(domain: str) -> dict:
    """
    Analyze a domain name for DGA (Domain Generation Algorithm) or DNS Tunneling.

    Flags high-entropy subdomains, excessive length, or unusual digit ratios.
    """
    domain = str(domain).strip().lower()
    parts = [p for p in domain.split(".") if p]
    subdomain = parts[0] if parts else domain

    entropy = round(shannon_entropy(subdomain), 3)
    digit_ratio = round(sum(ch.isdigit() for ch in subdomain) / max(1, len(subdomain)), 3)
    length = len(subdomain)

    reasons = []
    if entropy >= 3.5:
        reasons.append(f"High entropy ({entropy} >= 3.5)")
    if length >= 20:
        reasons.append(f"Long subdomain ({length} chars)")
    if digit_ratio >= 0.25:
        reasons.append(f"High digit ratio ({digit_ratio:.0%})")

    is_suspicious = len(reasons) >= 1 and (entropy >= 3.5 or length >= 24)
    verdict = "SUSPICIOUS (DGA / DNS Tunneling)" if is_suspicious else "BENIGN DOMAIN"

    return {
        "domain": domain,
        "subdomain": subdomain,
        "entropy": entropy,
        "length": length,
        "digit_ratio": digit_ratio,
        "is_suspicious": is_suspicious,
        "verdict": verdict,
        "reasons": reasons or ["Normal character distribution"],
    }


def test_adversarial_robustness(model, X, y, epsilon: float = 0.2, seed: int = 42) -> dict:
    """
    Evaluate model robustness against evasion perturbations (Gaussian / sign noise).

    Returns:
        dict with clean_accuracy, adversarial_accuracy, accuracy_drop, robustness_pct.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y)

    clean_preds = model.predict(X_arr)
    clean_acc = float(accuracy_score(y_arr, clean_preds))

    rng = np.random.RandomState(seed)
    noise = rng.choice([-1.0, 1.0], size=X_arr.shape) * epsilon
    X_adv = X_arr + noise

    adv_preds = model.predict(X_adv)
    adv_acc = float(accuracy_score(y_arr, adv_preds))

    drop = max(0.0, clean_acc - adv_acc)
    robustness = (adv_acc / clean_acc * 100.0) if clean_acc > 0 else 0.0

    return {
        "epsilon": epsilon,
        "samples_tested": len(y_arr),
        "clean_accuracy": round(clean_acc, 4),
        "adversarial_accuracy": round(adv_acc, 4),
        "accuracy_drop": round(drop, 4),
        "robustness_pct": round(robustness, 2),
    }
