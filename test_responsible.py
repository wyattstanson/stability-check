import numpy as np
from responsible_loan_model import responsible_loan_decision


def main():

    user_profile = {
        "income_stability": 0.8,
        "credit_score": 0.85,
        "existing_emi_ratio": 0.2,
        "relationship_years": 3
    }

    group_approval_rates = {
        "group_A": 0.62,
        "group_B": 0.58
    }

    previous_batch = np.random.normal(0.70, 0.05, 1000)
    current_batch = np.random.normal(0.55, 0.10, 1000)

    decision = responsible_loan_decision(
        user=user_profile,
        prev_batch_probs=previous_batch,
        current_batch_probs=current_batch,
        group_rates=group_approval_rates
    )

    print("Loan Decision Result:")
    print(decision)


if __name__ == "__main__":
    main()
