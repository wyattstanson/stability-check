# stability-check
A responsible AI-based loan approval engine integrating risk scoring, probabilistic modeling, fairness constraints, explainability rules, confidence thresholds, and PSI-based model drift monitoring for financial governance simulation.
This project implements a governance-aware loan approval engine designed to simulate how responsible AI systems operate in financial environments.

Instead of making a simple approve/reject decision, the system evaluates:

Risk probability

Model confidence

Explainability

Fairness across groups

Population-level stability (PSI drift detection)

The goal is to demonstrate how machine learning systems in lending must satisfy not only predictive performance, but also regulatory and ethical constraints.

System Design Philosophy

Traditional ML models optimize accuracy.

Financial systems must optimize:

Risk control

Transparency

Fairness

Stability over time

This project encodes those governance principles directly into the decision pipeline.

Mathematical Framework
1. Linear Risk Score

Each applicant is evaluated using a weighted linear model.

The score is calculated by multiplying each feature by its assigned weight and then adding all the results together.

For this implementation:

Score =
(0.65 × income_stability)

(0.35 × credit_score)
− (0.30 × existing_emi_ratio)

(0.20 × relationship_years)

The weights represent relative importance.

Positive weights increase approval likelihood.

Negative weights decrease approval likelihood.

This structure mirrors traditional credit scorecard modeling.

2. Sigmoid Probability Transformation

The linear score is converted into a probability using the logistic (sigmoid) function:

P = 1 / (1 + e^(−Score))

Why sigmoid?

It converts any real number into a value between 0 and 1

It produces interpretable probabilities

It is smooth and stable

It is widely used in credit risk modeling

This allows the system to say:

“The applicant has an 82% probability of approval.”

3. Approval Threshold (0.65)

Approval requires:

Probability ≥ 0.65

This reflects a conservative credit risk stance.

In lending:

Approving high-risk borrowers can cause financial loss

Rejecting low-risk borrowers reduces revenue

The threshold encodes risk appetite.

In real-world systems, this would be calibrated using expected loss calculations, ROC analysis, and business strategy.

4. Confidence Estimation

Confidence is calculated as:

Confidence = absolute value of (Probability − 0.5) multiplied by 2

Reasoning:

The model is most uncertain when probability equals 0.5

Distance from 0.5 represents certainty

Multiplying by 2 rescales the result to between 0 and 1

Approval requires:

Confidence ≥ 0.70

This avoids decisions in the uncertainty zone.

5. Explainability Requirement

Each approval must produce at least one interpretable reason code.

Explainability score equals the number of triggered explanation rules.

Approval requires at least one valid reason.

This ensures that every approval is justifiable and transparent, aligning with responsible AI principles.

6. Fairness Monitoring

Fairness is evaluated using group approval rate parity.

Fairness gap equals the absolute difference between:

Approval rate of Group A
and
Approval rate of Group B

Constraint:

Gap ≤ 0.10

This controls statistical disparity across groups.

Interpretation:

0 to 5% difference → strong fairness

5 to 10% → monitored range

Above 10% → intervention required

The 10% threshold reflects moderate governance tolerance.

7. Population Stability Index (PSI)

PSI monitors distribution drift between historical and current model outputs.

For each probability bucket:

Take the difference between expected proportion and actual proportion.
Multiply it by the natural logarithm of expected proportion divided by actual proportion.

Add these values across all buckets to obtain total PSI.

PSI interpretation:

Below 0.10 → Stable

Between 0.10 and 0.25 → Moderate shift

Above 0.25 → Significant drift

This implementation triggers intervention at 0.10, reflecting conservative monitoring.

Governance Logic

A loan is approved only if all conditions are satisfied:

Probability meets threshold

Confidence meets threshold

At least one explanation is available

Fairness gap remains within limit

PSI indicates stable distribution

This creates a layered governance structure rather than a single-model decision.

Why This Matters

AI systems in finance must go beyond prediction accuracy.

They must also ensure:

Transparency

Fairness

Stability

Risk alignment

This project demonstrates how those principles can be encoded directly into system logic.

Intended Use

This repository is designed for:

Responsible AI demonstrations

Fintech prototypes

Academic presentations

Governance-aware ML experimentation

All thresholds reflect conservative assumptions and would be calibrated empirically in real-world deployment.
