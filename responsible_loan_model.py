import numpy as np
from typing import Dict, List, Tuple, Optional

APPROVAL_THRESHOLD = 0.65
EXPLAINABILITY_THRESHOLD = 1
FAIRNESS_GAP_LIMIT = 0.10
CONFIDENCE_THRESHOLD = 0.70
STABILITY_LIMIT = 0.10

FEATURE_WEIGHTS = {
    "income_stability": 0.65,
    "credit_score": 0.35,
    "existing_emi_ratio": -0.3,
    "relationship_years": 0.2
}


def sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))


def predict_approval_probability(user: Dict[str, float]) -> float:
    score = sum(user[f] * w for f, w in FEATURE_WEIGHTS.items())
    return sigmoid(score)


def generate_reason_codes(user: Dict[str, float]) -> List[str]:
    reasons = []

    if user["income_stability"] > 0.7:
        reasons.append("STABLE_INCOME")
    if user["credit_score"] > 0.75:
        reasons.append("HIGH_CREDIT_SCORE")
    if user["existing_emi_ratio"] < 0.3:
        reasons.append("LOW_EXISTING_EMI")
    if user["relationship_years"] > 2:
        reasons.append("LOYAL_CUSTOMER")

    return reasons


def explainability_score(reasons: List[str]) -> int:
    return len(reasons)


def estimate_confidence(prob: float) -> float:
    return abs(prob - 0.5) * 2


def fairness_check(group_rates: Dict[str, float]) -> bool:
    gap = abs(group_rates["group_A"] - group_rates["group_B"])
    return gap <= FAIRNESS_GAP_LIMIT


def calculate_psi(expected: np.ndarray,
                  actual: np.ndarray,
                  buckets: int = 10) -> float:

    breakpoints = np.linspace(0, 1, buckets + 1)

    expected_dist = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_dist = np.histogram(actual, breakpoints)[0] / len(actual)

    psi = np.sum(
        (expected_dist - actual_dist) *
        np.log((expected_dist + 1e-6) / (actual_dist + 1e-6))
    )

    return float(psi)


def stability_check(prev_batch: np.ndarray,
                    current_batch: np.ndarray) -> Tuple[bool, float]:

    psi_score = calculate_psi(prev_batch, current_batch)
    return psi_score <= STABILITY_LIMIT, psi_score


def responsible_loan_decision(
    user: Dict[str, float],
    prev_batch_probs: Optional[np.ndarray] = None,
    current_batch_probs: Optional[np.ndarray] = None,
    group_rates: Optional[Dict[str, float]] = None
) -> Dict:

    prob = predict_approval_probability(user)
    reasons = generate_reason_codes(user)
    explain_score = explainability_score(reasons)
    confidence = estimate_confidence(prob)

    if prob < APPROVAL_THRESHOLD:
        return {"approved": False, "reason": "LOW_PROBABILITY"}

    if explain_score < EXPLAINABILITY_THRESHOLD:
        return {"approved": False, "reason": "INSUFFICIENT_EXPLANATION"}

    if confidence < CONFIDENCE_THRESHOLD:
        return {"approved": False, "reason": "LOW_CONFIDENCE"}

    if prev_batch_probs is not None and current_batch_probs is not None:
        stable, psi_score = stability_check(prev_batch_probs, current_batch_probs)
        if not stable:
            return {
                "approved": False,
                "reason": "POPULATION_DRIFT_DETECTED",
                "psi_score": round(psi_score, 4)
            }

    if group_rates is not None and not fairness_check(group_rates):
        return {"approved": False,
                "reason": "FAIRNESS_CONSTRAINT_VIOLATION"}

    return {
        "approved": True,
        "approval_probability": round(prob, 3),
        "confidence": round(confidence, 3),
        "reason_codes": reasons
    }
