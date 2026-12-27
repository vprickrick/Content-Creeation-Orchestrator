"""
Regression tests for Codex Script Critic Compatibility.

Verifies:
1. Actual Codex format now parses correctly.
2. Supported verdicts are preserved exactly (PASS, REVISE, FAIL, PASS WITH OPTIONAL OPPORTUNITIES).
3. Vague sentiment still fails closed ("looks good", "strong script", etc.).
4. Missing verdict still fails closed.
5. Unsupported verdict wording still fails closed.
6. Directed CORE IDEA FIDELITY remains deterministic (PASS / FAIL).
7. Diagnostic failure artifact is recorded on failure.
"""

import os
import unittest
from pathlib import Path

from orchestrator.script_pipeline import (
    CriticScriptOutputInvalidError,
    parse_critic_script_evaluation,
)

# Actual sanitized Codex Script Critic output from session_northstar_sample
CODEX_SCRIPT_CRITIC_FIXTURE = """
# CRITIC SCRIPT EVALUATION

## 1. SCRIPT CONTEXT & RETENTION AUDIT
- Format: Instagram Reels
- Tone: Direct, human, transparent
- Entry: Comic opening with immediate fictional disclosure

## 8. STRUCTURAL PROBLEMS — 0 TO 3

1. **The alternative list becomes technical inventory rather than explanation.**  
   Four unfamiliar ingredients arrive within seven seconds without explaining what decision criterion connects them to the eating experience.

2. **The script shows evidence classification more strongly than actual testing.**  
   Cards and formulation notes prove organized thinking, but not that alternatives were meaningfully tested.

## 9. OPTIONAL OPPORTUNITIES — 0 TO 3

1. Preserve the blank **CONCLUSION** column in multiple shots; it is the strongest trust-producing visual.
2. Reduce the four-alternative section to a single grouped visual.

## 10. DIRECTED CREATIVE ANCHORS AUDIT

- Real founder test experience preserved: **PASS**
- Roughly 230g portion preserved: **PASS**
- Formulation investigation remains central: **PASS**
- Firmware and sensor gain remain possibilities, not proven causes: **PASS**
- No final cause or fix invented: **PASS**
- Fictional comment disclosed: **PASS**
- Required humorous hook executed: **PASS**
- Required ongoing-investigation ending executed: **PASS**
- No invented complaints, metrics, percentages, or solved outcomes: **PASS**

**CORE IDEA FIDELITY: PASS**

## 11. READINESS MATRIX

| Readiness level | Status | Reason |
|---|---|---|
| **DIRECTION_SCRIPT** | **PASS** | The concept, trust mechanism, sequence, and truth boundaries are sufficiently defined for pre-production. |
| **READY_TO_SHOOT** | **NO** | Required assets have not been created. |

## 12. PRESERVE IN REVISION
- The immediate comic opening with simultaneous fictional disclosure.
- The visibly blank conclusion.

## 13. FINAL VERDICT

**REVISE**

The core concept and trust payoff work. Revision should concentrate on the technical section.
""".strip()


class TestCodexScriptCriticCompatibility(unittest.TestCase):
    """Test suite verifying parser compatibility with Codex Script Critic output format."""

    def test_actual_codex_format_parses(self):
        """1. Actual Codex Script Critic format parses successfully."""
        parsed = parse_critic_script_evaluation(CODEX_SCRIPT_CRITIC_FIXTURE)
        self.assertEqual(parsed["structural_verdict"], "REVISE")
        self.assertEqual(parsed["verdict_display"], "REVISE")
        self.assertEqual(parsed["core_idea_fidelity"], "PASS")
        self.assertIn("The alternative list becomes technical inventory", parsed["structural_problems"])
        self.assertGreaterEqual(len(parsed["structural_issues_list"]), 2)
        self.assertIn("Preserve the blank **CONCLUSION** column", parsed["optional_opportunities"])

    def test_supported_verdicts_preserved_exactly(self):
        """2. Supported verdicts (PASS, REVISE, FAIL, PASS WITH OPTIONAL OPPORTUNITIES) preserved."""
        # PASS
        raw_pass = "## 13. FINAL VERDICT\n\n**PASS**\n\nLooks solid."
        self.assertEqual(parse_critic_script_evaluation(raw_pass)["structural_verdict"], "PASS")

        # REVISE
        raw_revise = "## 13. FINAL VERDICT\n\n**REVISE**\n\nNeed adjustments."
        self.assertEqual(parse_critic_script_evaluation(raw_revise)["structural_verdict"], "REVISE")

        # FAIL / SCRIPT FAILURE
        raw_fail = "## 13. FINAL VERDICT\n\n**FAIL**\n\nFundamental concept drift."
        self.assertEqual(parse_critic_script_evaluation(raw_fail)["structural_verdict"], "FAIL")

        raw_blocked = "## FINAL VERDICT\n\n**BLOCKED**"
        self.assertEqual(parse_critic_script_evaluation(raw_blocked)["structural_verdict"], "FAIL")

        # PASS WITH OPTIONAL OPPORTUNITIES
        raw_pass_opt = "## 13. FINAL VERDICT\n\n**PASS WITH OPTIONAL OPPORTUNITIES**"
        res_opt = parse_critic_script_evaluation(raw_pass_opt)
        self.assertEqual(res_opt["structural_verdict"], "PASS_WITH_OPTIONAL_OPPORTUNITIES")
        self.assertEqual(res_opt["verdict_display"], "PASS WITH OPTIONAL OPPORTUNITIES")

    def test_vague_sentiment_fails_closed(self):
        """3. Vague sentiments ('looks good', 'strong script', etc.) fail closed."""
        vague_phrases = [
            "## 13. FINAL VERDICT\n\nLooks good to me!",
            "## 13. FINAL VERDICT\n\nStrong script, ready to shoot.",
            "## 13. FINAL VERDICT\n\nMostly passes all checks.",
            "## 13. FINAL VERDICT\n\nProduction ready and approved.",
            "## 13. FINAL VERDICT\n\nGreat job on this revision.",
        ]
        for text in vague_phrases:
            with self.assertRaises(CriticScriptOutputInvalidError):
                parse_critic_script_evaluation(text)

    def test_missing_verdict_fails_closed(self):
        """4. Missing verdict section or empty text fails closed."""
        # Empty text
        with self.assertRaises(CriticScriptOutputInvalidError):
            parse_critic_script_evaluation("")

        with self.assertRaises(CriticScriptOutputInvalidError):
            parse_critic_script_evaluation("   \n  ")

        # Missing verdict section altogether
        no_verdict = """
# CRITIC SCRIPT EVALUATION
## 1. SCRIPT CONTEXT & RETENTION AUDIT
Everything looks thorough.
## 8. STRUCTURAL PROBLEMS
None identified.
"""
        with self.assertRaises(CriticScriptOutputInvalidError):
            parse_critic_script_evaluation(no_verdict)

    def test_unsupported_verdict_wording_fails_closed(self):
        """5. Unsupported verdict words fail closed."""
        unsupported = [
            "## FINAL VERDICT\n\n**MAYBE**",
            "## FINAL VERDICT\n\n**UNCERTAIN**",
            "## FINAL VERDICT\n\n**APPROVED_WITH_CONDITIONS**",
            "## FINAL VERDICT: ACCEPTABLE",
        ]
        for text in unsupported:
            with self.assertRaises(CriticScriptOutputInvalidError):
                parse_critic_script_evaluation(text)

    def test_directed_core_idea_fidelity_deterministic(self):
        """6. Directed CORE IDEA FIDELITY remains deterministic (PASS / FAIL)."""
        # PASS
        raw_pass = "## 10. DIRECTED AUDIT\n\n**CORE IDEA FIDELITY: PASS**\n\n## 13. FINAL VERDICT\n\nPASS"
        self.assertEqual(parse_critic_script_evaluation(raw_pass)["core_idea_fidelity"], "PASS")

        # FAIL
        raw_fail = "## 10. DIRECTED AUDIT\n\n**CORE IDEA FIDELITY: FAIL**\n\n## 13. FINAL VERDICT\n\nREVISE"
        self.assertEqual(parse_critic_script_evaluation(raw_fail)["core_idea_fidelity"], "FAIL")

        # Unaudited / OPEN mode
        raw_none = "## 13. FINAL VERDICT\n\nPASS"
        self.assertIsNone(parse_critic_script_evaluation(raw_none)["core_idea_fidelity"])

    def test_failure_artifact_recorded_on_error(self):
        """7. Diagnostic failure artifact is written to sessions/script_critic_failure_debug.txt on failure."""
        debug_path = Path("sessions/script_critic_failure_debug.txt")
        bad_output = "## 13. FINAL VERDICT\n\nInvalid sentiment here."
        with self.assertRaises(CriticScriptOutputInvalidError) as cm:
            parse_critic_script_evaluation(bad_output)

        self.assertTrue(debug_path.exists())
        self.assertIn("Invalid sentiment here.", debug_path.read_text(encoding="utf-8"))
        self.assertIsNotNone(cm.exception.debug_artifact_path)
        self.assertIn("script_critic_failure_debug.txt", cm.exception.debug_artifact_path)


if __name__ == "__main__":
    unittest.main()
