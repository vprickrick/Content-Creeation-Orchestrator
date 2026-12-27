"""
Regression and compatibility test suite for real live Critic output parsing.

Verifies:
1. Real Gemini 3.1 Pro Critic response fixture parses all 3 concepts, verdicts,
   problems, and opportunities.
2. Harmless markdown/punctuation variations around supported verdicts parse correctly.
3. Informal/fuzzy sentiment phrases fail closed (never inferring PASS).
4. Missing verdicts fail closed.
5. Overall verdicts cannot substitute for 3 individual per-concept verdicts.
6. Diagnostic failure artifact preservation retains raw model output.
7. Creator header variations ("Candidate Concept 1") parse cleanly.
"""

import os
from pathlib import Path
import unittest

from orchestrator.pipeline import (
    CreatorOutputInvalidError,
    CriticOutputInvalidError,
    parse_creator_concepts,
    parse_critic_evaluations,
)


REAL_GEMINI_CRITIC_FIXTURE = """# CRITIC EVALUATION (CONCEPT MODE)

## CANDIDATE CONCEPT 1: THE HARDWARE SUSPECT BOARD

### 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- **Concept Name:** Concept 1 — *The Hardware Suspect Board*
- **Primary Category & Architecture:** Category C | C2 — Decision / Explanation Proof
- **Stated Psychological Job:** TRUST (Justified confidence via radical accountability, visible trade-offs, and ingredient-level transparency).

### 2. UNIVERSAL ENTRY AUDIT
- **Entry Legibility:** High. A dramatic text graphic of an embarrassing comment ("farting") is instantly readable.
- **Entry Relevance:** High. Digestive distress after eating "healthy" or high-protein food is a widespread consumer pain point. 
- **Specialist-Dependency Risk:** LOW. The hook relies entirely on a universal human experience.

### 5. PROVENANCE & ASSET AUDIT
- **Provenance Leak Detected:** NO. 
- **Asset-Status Error Detected:** NO.
- **Fact Status Gating:** PASS.
- **Health / Physiological Gating:** PASS.

### 7. HARD-RULE AUDIT
| Rule | Pass/Fail | Evidence | Consequence |
|---|---|---|---|
| Category Alignment | PASS | Aligns with Category C (Trust). | - |
| Premise Clarity | PASS | Opening hook is immediately clear. | - |
| Visual Feasibility | PASS | Relies on standard kitchen/bench b-roll. | - |

**HARD FAILURE PRESENT:** NO

### 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.

### 9. OPTIONAL OPPORTUNITIES — 0 TO 3
1. **Visual Reinforcement:** Consider an extreme close-up of the dense 230g cup being held or scooped at the very beginning.

### 10. FINAL VERDICT
**PASS**

---

## CANDIDATE CONCEPT 2: THE 230-GRAM CHALLENGE

### 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- **Concept Name:** Concept 2 — *The 230-Gram Challenge*
- **Primary Category & Architecture:** Category C | C3 — Comparison / Test Proof
- **Stated Psychological Job:** TRUST (Justified confidence built on empirical side-by-side formulation testing).

### 7. HARD-RULE AUDIT
| Rule | Pass/Fail | Evidence | Consequence |
|---|---|---|---|
| Category Alignment | PASS | Aligns with Category C (Trust). | - |

**HARD FAILURE PRESENT:** NO

### 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.

### 9. OPTIONAL OPPORTUNITIES — 0 TO 3
1. **Time-Lapse Element:** Could add a brief visual time-lapse or a "5 minutes later" cut to the side-by-side comparison.

### 10. FINAL VERDICT
**PASS**

---

## CANDIDATE CONCEPT 3: THE FORMULATION AUTOPSY

### 1. CONCEPT & ARCHITECTURE IDENTIFICATION
- **Concept Name:** Concept 3 — *The Formulation Autopsy*
- **Primary Category & Architecture:** Category C | C4 — Operational / Transparency Proof
- **Stated Psychological Job:** TRUST (Unvarnished behind-the-scenes honesty regarding internal quality controls).

### 7. HARD-RULE AUDIT
| Rule | Pass/Fail | Evidence | Consequence |
|---|---|---|---|
| Category Alignment | PASS | Aligns with Category C (Trust). | - |

**HARD FAILURE PRESENT:** NO

### 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.

### 9. OPTIONAL OPPORTUNITIES — 0 TO 3
1. **Background Visuals:** The "HOLD" tape visual is strong. Consider showing a stack of previously rejected test batches.

### 10. FINAL VERDICT
**PASS**
"""


class TestLiveCriticCompatibility(unittest.TestCase):

    def test_real_gemini_critic_response_parses_cleanly(self):
        """Condition 1: The actual real Gemini 3.1 Pro response shape parses all 3 concepts and verdicts."""
        evals = parse_critic_evaluations(REAL_GEMINI_CRITIC_FIXTURE)
        self.assertEqual(len(evals), 3)

        self.assertEqual(evals[0]["concept_id"], "concept_1")
        self.assertEqual(evals[0]["structural_verdict"], "PASS")
        self.assertEqual(evals[0]["verdict_display"], "PASS")
        self.assertEqual(evals[0]["structural_problems"], "None identified.")
        self.assertIn("Visual Reinforcement", evals[0]["optional_opportunities"])

        self.assertEqual(evals[1]["concept_id"], "concept_2")
        self.assertEqual(evals[1]["structural_verdict"], "PASS")
        self.assertEqual(evals[1]["verdict_display"], "PASS")

        self.assertEqual(evals[2]["concept_id"], "concept_3")
        self.assertEqual(evals[2]["structural_verdict"], "PASS")
        self.assertEqual(evals[2]["verdict_display"], "PASS")

    def test_critic_markdown_verdict_variations_parse(self):
        """Condition 2: Harmless markdown decoration around explicit verdicts parses correctly."""
        variations = [
            ("### 10. FINAL VERDICT\n**PASS WITH OPTIONAL OPPORTUNITIES**", "PASS", "PASS WITH OPTIONAL OPPORTUNITIES"),
            ("### 10. FINAL VERDICT\n*REVISE*", "REVISE", "REVISE"),
            ("### 10. FINAL VERDICT\n`FAIL`", "FAIL", "FAIL"),
            ("FINAL VERDICT: \"BLOCKED\"", "FAIL", "BLOCKED"),
            ("Verdict — **PASS**", "PASS", "PASS"),
        ]

        for block_text, expected_struct, expected_disp in variations:
            fixture = f"""
## CANDIDATE CONCEPT 1
{block_text}
## CANDIDATE CONCEPT 2
### 10. FINAL VERDICT
PASS
## CANDIDATE CONCEPT 3
### 10. FINAL VERDICT
REVISE
"""
            evals = parse_critic_evaluations(fixture)
            self.assertEqual(evals[0]["structural_verdict"], expected_struct)
            self.assertEqual(evals[0]["verdict_display"], expected_disp)

    def test_sentiment_and_fuzzy_phrases_fail_closed(self):
        """Condition 3 & 4: Informal or fuzzy phrases never infer PASS and fail closed."""
        fuzzy_samples = [
            "### 10. FINAL VERDICT\nmostly good",
            "### 10. FINAL VERDICT\nLooks promising, recommended to proceed",
            "### 10. FINAL VERDICT\nConditional pass depending on founder",
            "### 10. FINAL VERDICT\nNeeds minor tweaks",
        ]
        for bad_verdict in fuzzy_samples:
            fixture = f"""
## CANDIDATE CONCEPT 1
{bad_verdict}
## CANDIDATE CONCEPT 2
### 10. FINAL VERDICT
PASS
## CANDIDATE CONCEPT 3
### 10. FINAL VERDICT
PASS
"""
            with self.assertRaises(CriticOutputInvalidError):
                parse_critic_evaluations(fixture)

    def test_missing_concept_verdict_fails_closed(self):
        """Condition 5: Missing a verdict for any concept raises CriticOutputInvalidError."""
        fixture_missing_c3 = """
## CANDIDATE CONCEPT 1
### 10. FINAL VERDICT
PASS
## CANDIDATE CONCEPT 2
### 10. FINAL VERDICT
REVISE
## CANDIDATE CONCEPT 3
### 8. STRUCTURAL PROBLEMS — 0 TO 3
None identified.
"""
        with self.assertRaises(CriticOutputInvalidError):
            parse_critic_evaluations(fixture_missing_c3)

    def test_overall_verdict_cannot_substitute_for_per_concept_verdicts(self):
        """Condition 6: An overall verdict at the end cannot substitute for 3 per-concept verdicts."""
        overall_only_fixture = """
# CRITIC EVALUATION
## CANDIDATE CONCEPT 1
Great hook.
## CANDIDATE CONCEPT 2
Good progression.
## CANDIDATE CONCEPT 3
Strong payoff.

# OVERALL FINAL VERDICT: PASS
"""
        with self.assertRaises(CriticOutputInvalidError):
            parse_critic_evaluations(overall_only_fixture)

    def test_diagnostic_preservation_on_critic_failure(self):
        """Condition 7: Failed Critic parsing retains raw output on exception and saves to disk."""
        malformed = "Totally unparseable Critic output without concept headers or verdicts."
        with self.assertRaises(CriticOutputInvalidError) as cm:
            parse_critic_evaluations(malformed)

        err = cm.exception
        self.assertEqual(err.raw_output, malformed)
        self.assertIsNotNone(err.debug_artifact_path)
        self.assertTrue(Path(err.debug_artifact_path).is_file())
        with open(err.debug_artifact_path, "r", encoding="utf-8") as f:
            self.assertEqual(f.read(), malformed)

    def test_creator_candidate_concept_headers_parse(self):
        """Condition 8: Creator parser recognizes '### CANDIDATE CONCEPT 1' and extracts 3 concepts."""
        creator_sample = """### CANDIDATE CONCEPT 1
**1. Concept ID & Name:**  
Concept 1 — The Suspect Board
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: Investigating the digestive issue.
- Hook Mechanism: Embarrassing customer comment.
- Selected Amplifiers: Specificity
- Payoff & Resolution Type: Transparent testing.
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Facts here.

---

### CANDIDATE CONCEPT 2
**1. Concept ID & Name:**  
Concept 2 — The 230-Gram Challenge
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: Portions and formulation.
- Hook Mechanism: Scale readout.
- Selected Amplifiers: Quantified Stakes
- Payoff & Resolution Type: Texture comparison.
- Required Assets: ASSET CONFIRMED
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Facts here.

---

### CANDIDATE CONCEPT 3
**1. Concept ID & Name:**  
Concept 3 — The Formulation Autopsy
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: Rejecting own batch for digestion.
- Hook Mechanism: Red tape rejection sticker.
- Selected Amplifiers: Novel Angle
- Payoff & Resolution Type: Operational integrity.
- Required Assets: NEEDS CREATION
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Facts here.
"""
        concepts, rec, drift = parse_creator_concepts(creator_sample)
        self.assertEqual(len(concepts), 3)
        self.assertEqual(concepts[0]["concept_id"], "concept_1")
        self.assertIn("The Suspect Board", concepts[0]["concept_name"])
        self.assertEqual(concepts[1]["concept_id"], "concept_2")
        self.assertIn("The 230-Gram Challenge", concepts[1]["concept_name"])
        self.assertEqual(concepts[2]["concept_id"], "concept_3")
        self.assertIn("The Formulation Autopsy", concepts[2]["concept_name"])


if __name__ == "__main__":
    unittest.main()
