"""
inference_engine.py
Upgraded Forward-Chaining Inference Engine supporting 30+ multi-system rules,
100% primary match bonuses, dynamic emergency modifiers, and urgency tie-breaking.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
from knowledge_base import DIAGNOSIS_RULES

URGENCY_PRIORITY = {
    "CRITICAL": 5,
    "High": 4,
    "Moderate-High": 3,
    "Moderate": 2,
    "Low-Moderate": 1,
    "Low": 0,
}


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

    def __init__(self, rules: Optional[List[Dict]] = None):
        self.rules = DIAGNOSIS_RULES if rules is None else rules

    def diagnose(self, wm: WorkingMemory) -> List[InferenceResult]:
        results: List[InferenceResult] = []

        for rule in self.rules:
            primary = set(rule["primary_symptoms"])
            secondary = set(rule["secondary_symptoms"])
            risks = set(rule["risk_factors"])

            if not primary:
                continue

            matched_primary = sorted(primary.intersection(wm.symptoms))
            matched_secondary = sorted(secondary.intersection(wm.symptoms))
            matched_risks = sorted(risks.intersection(wm.medical_history))
            primary_ratio = len(matched_primary) / len(primary)

            # Minimum rule firing threshold: 50% of primary symptoms
            if primary_ratio >= 0.5:
                score = rule["base_confidence"] * primary_ratio

                # Specificity bonus when all primary symptoms are present
                if primary_ratio == 1.0:
                    score += 0.05

                # Secondary supporting symptoms weight (up to +0.15)
                if secondary:
                    secondary_ratio = len(matched_secondary) / len(secondary)
                    score += 0.15 * secondary_ratio

                # Medical history risk factor weight (up to +0.15)
                if risks:
                    risk_ratio = len(matched_risks) / len(risks)
                    score += 0.15 * risk_ratio

                # Dynamic geriatric modifier for emergency/cardiopulmonary/neurological rules
                is_high_risk_category = (
                    "Emergency" in rule["category"]
                    or "Respiratory" in rule["category"]
                    or "Cardiovascular" in rule["category"]
                )
                if wm.age >= 65 and is_high_risk_category:
                    score += 0.05

                final_confidence = round(min(score, 0.99) * 100, 1)

                trace = self._build_explanation(
                    rule,
                    matched_primary,
                    matched_secondary,
                    matched_risks,
                    wm.age,
                    primary_ratio == 1.0,
                    is_high_risk_category,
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

        results.sort(
            key=lambda result: (
                -result.confidence,
                -URGENCY_PRIORITY.get(result.urgency, -1),
                result.disease,
            )
        )
        return results
    
    @staticmethod
    def get_confidence_label(score: float) -> str:
        """Convert a numeric confidence score (0-1 or 0-100) into a readable label."""
        normalized = score * 100 if score <= 1.0 else score
        if normalized >= 80:
            return "High"
        elif normalized >= 50:
            return "Moderate"
        return "Low"

    def _build_explanation(
        self,
        rule: Dict,
        matched_primary: List[str],
        matched_secondary: List[str],
        matched_risks: List[str],
        age: int,
        all_primary_matched: bool,
        is_high_risk_category: bool,
    ) -> str:
        lines = [
            f"**Rule fired:** {rule['rule_id']} ({rule['disease']})",
            f"**Primary symptoms matched:** {', '.join(matched_primary) if matched_primary else 'None'}",
        ]

        if all_primary_matched:
            lines.append("All primary symptoms were present (+5% specificity bonus).")
        else:
            lines.append(
                f"{len(matched_primary)} of {len(set(rule['primary_symptoms']))} "
                "primary symptoms were present."
            )

        if rule["secondary_symptoms"]:
            lines.append(
                "**Supporting symptoms matched:** "
                f"{', '.join(matched_secondary) if matched_secondary else 'None'} "
                f"({len(matched_secondary)} of {len(set(rule['secondary_symptoms']))})."
            )

        if rule["risk_factors"]:
            lines.append(
                "**Medical-history risk factors matched:** "
                f"{', '.join(matched_risks) if matched_risks else 'None'} "
                f"({len(matched_risks)} of {len(set(rule['risk_factors']))})."
            )

        if age >= 65 and is_high_risk_category:
            lines.append("Geriatric high-risk modifier applied (+5%).")

        lines.append(f"**Final confidence:** calculated from rule base confidence and matched factors.")
        return "\n\n".join(lines)