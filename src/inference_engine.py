"""
inference_engine.py
Implements a Forward-Chaining Inference Engine with Certainty Factor (CF)
scoring and an Explanation Facility for clinical auditability.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Set
from knowledge_base import DIAGNOSIS_RULES


@dataclass
class WorkingMemory:
    """Stores dynamic patient facts asserted during a session."""
    patient_name: str
    age: int
    symptoms: Set[str] = field(default_factory=set)
    medical_history: Set[str] = field(default_factory=set)

    def assert_fact(self, category: str, value: str):
        if category == "symptom":
            self.symptoms.add(value)
        elif category == "history":
            self.medical_history.add(value)


@dataclass
class InferenceResult:
    """Represents a fired rule and its reasoning trace."""
    rule_id: str
    disease: str
    category: str
    confidence: float
    urgency: str
    recommendation: str
    matched_primary: List[str]
    matched_secondary: List[str]
    matched_risk_factors: List[str]
    reasoning_trace: str


class ForwardChainingEngine:
    """Evaluates production rules against Working Memory."""

    def __init__(self, rules: List[Dict] = DIAGNOSIS_RULES):
        self.rules = rules

    def diagnose(self, wm: WorkingMemory) -> List[InferenceResult]:
        results: List[InferenceResult] = []

        for rule in self.rules:
            primary = set(rule["primary_symptoms"])
            secondary = set(rule["secondary_symptoms"])
            risks = set(rule["risk_factors"])

            matched_primary = list(primary.intersection(wm.symptoms))
            matched_secondary = list(secondary.intersection(wm.symptoms))
            matched_risks = list(risks.intersection(wm.medical_history))

            # Rule firing threshold: At least 50% of primary symptoms must match
            if not primary:
                continue
            primary_ratio = len(matched_primary) / len(primary)

            if primary_ratio >= 0.5:
                # Calculate Certainty Factor (CF)
                score = rule["base_confidence"] * primary_ratio

                # Add weight for secondary symptoms (up to +0.15)
                if secondary:
                    secondary_ratio = len(matched_secondary) / len(secondary)
                    score += 0.15 * secondary_ratio

                # Add weight for medical history risk factors (up to +0.15)
                if risks:
                    risk_ratio = len(matched_risks) / len(risks)
                    score += 0.15 * risk_ratio

                # Age modifier for geriatric patients (>65) on respiratory/cardiac rules
                if wm.age >= 65 and rule["category"] in [
                    "Respiratory Infection",
                    "Cardiovascular Emergency",
                ]:
                    score += 0.05

                # Cap certainty at 0.99 (100% certainty is avoided in clinical AI)
                final_confidence = round(min(score, 0.99) * 100, 1)

                trace = self._build_explanation(
                    rule, matched_primary, matched_secondary, matched_risks, wm.age
                )

                results.append(
                    InferenceResult(
                        rule_id=rule["rule_id"],
                        disease=rule["disease"],
                        category=rule["category"],
                        confidence=final_confidence,
                        urgency=rule["urgency"],
                        recommendation=rule["recommendation"],
                        matched_primary=matched_primary,
                        matched_secondary=matched_secondary,
                        matched_risk_factors=matched_risks,
                        reasoning_trace=trace,
                    )
                )

        # Sort hypotheses from highest confidence to lowest
        results.sort(key=lambda r: r.confidence, reverse=True)
        return results

    def _build_explanation(
        self,
        rule: Dict,
        primary: List[str],
        secondary: List[str],
        risks: List[str],
        age: int,
    ) -> str:
        """Generates a human-readable logic trace for the Explanation Facility."""
        lines = [f"Rule [{rule['rule_id']}] fired for **{rule['disease']}**:"]
        lines.append(
            f"- **Primary Symptoms Matched ({len(primary)}/{len(rule['primary_symptoms'])}):** {', '.join(primary)}"
        )
        if secondary:
            lines.append(f"- **Supporting Symptoms:** {', '.join(secondary)}")
        if risks:
            lines.append(f"- **Medical History Risk Amplifiers:** {', '.join(risks)}")
        if age >= 65 and rule["category"] in ["Respiratory Infection", "Cardiovascular Emergency"]:
            lines.append("- **Demographic Modifier:** Patient age >= 65 increased clinical risk weight.")
        return "\n".join(lines)