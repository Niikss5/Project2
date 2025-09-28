from typing import Dict, List, Tuple


RULES_CONFIG = {
    "amount_threshold": 2000,
    "transactions_threshold": 3,
    "high_risk_merchants": ["electronics", "jewelry", "crypto"],
    "points": {
        "amount": 30,
        "transactions": 20,
        "merchant": 20,
        "location": 20
    }
}

HYBRID_WEIGHTS = {
    "ml": 0.7,
    "rule": 0.3
}

def rule_contributions(transaction: Dict, config: Dict = RULES_CONFIG) -> Tuple[float, List[Tuple[str, int]]]:

    details: List[Tuple[str, int]] = []

    amt = float(transaction.get('Amount') or 0)
    txh = int(transaction.get('Transactions_last_hour') or transaction.get('Trans_last_hour') or 0)
    cat = str(transaction.get('Merchant_Category') or '').lower()
    unl = bool(transaction.get('Unusual_Location', False))

    # apply rules
    if amt > config["amount_threshold"]:
        details.append((f"Amount > {config['amount_threshold']}", config["points"]["amount"]))
    if txh > config["transactions_threshold"]:
        details.append((f"> {config['transactions_threshold']} tx in last hour", config["points"]["transactions"]))
    if cat in config["high_risk_merchants"]:
        details.append((f"High-risk merchant: {cat}", config["points"]["merchant"]))
    if unl:
        details.append(("Unusual location", config["points"]["location"]))

    total = min(sum(p for _, p in details), 100)
    return total, details


def rule_based_risk(transaction: Dict, config: Dict = RULES_CONFIG) -> float:
    """Return only the total rule-based risk score"""
    total, _ = rule_contributions(transaction, config)
    return total

def hybrid_risk_score(ml_prob: float, rule_score: float, weights: Dict = HYBRID_WEIGHTS) -> float:

    ml_contrib = ml_prob * 100 * weights["ml"]
    rule_contrib = rule_score * weights["rule"]
    score = ml_contrib + rule_contrib
    return float(min(score, 100.0))

if __name__ == "__main__":
    sample_tx = {
        "Amount": 2500,
        "Transactions_last_hour": 4,
        "Merchant_Category": "electronics",
        "Unusual_Location": True
    }

    rule_total, details = rule_contributions(sample_tx)
    print("Rule-based risk:", rule_total)
    print("Details:", details)

    ml_prob = 0.8  # ML model probability for fraud
    final_score = hybrid_risk_score(ml_prob, rule_total)
    print("Hybrid risk score:", final_score)
