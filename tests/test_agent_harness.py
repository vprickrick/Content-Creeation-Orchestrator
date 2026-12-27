"""
Unit tests for Agent Execution Harness layer (Phase 4).
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.agent_harness import (
    AgentExecutionResult,
    FakeModelExecutor,
    ModelExecutor,
    RecommendationRedactionError,
    build_creator_concept_context,
    build_creator_script_context,
    build_critic_concept_context,
    build_critic_script_context,
    format_reference_mechanisms,
    load_agent_spec,
    redact_creator_recommendation,
    run_creator_concept_generation,
    run_critic_concept_evaluation,
)
from orchestrator.brief_normalizer import normalize_content_brief
from orchestrator.integrity import (
    IntegrityViolationError,
    get_default_project_root,
)
from orchestrator.models import (
    AssetItem,
    AssetStatus,
    FactStatus,
    LockedCategory,
    PipelineStage,
    ProvenanceItem,
    PsychologicalObjective,
    RetrievedReference,
    SelectedConceptState,
)


class TestFakeModelExecutor(unittest.TestCase):
    """Tests provider-agnostic ModelExecutor interface and FakeModelExecutor."""

    def test_fake_executor_records_call_history(self):
        executor = FakeModelExecutor(default_response="Generated output")
        response = executor.execute(prompt="Hello prompt", system_prompt="System instructions")

        self.assertEqual(response, "Generated output")
        self.assertEqual(len(executor.call_history), 1)
        self.assertEqual(executor.call_history[0]["prompt"], "Hello prompt")
        self.assertEqual(executor.call_history[0]["system_prompt"], "System instructions")

    def test_fake_executor_pattern_matching_responses(self):
        executor = FakeModelExecutor(
            default_response="Default",
            responses={
                "CONCEPT GENERATION": "Concepts: 1, 2, 3",
                "SCRIPT GENERATION": "Script text",
            }
        )
        res1 = executor.execute(prompt="Please run CONCEPT GENERATION now")
        res2 = executor.execute(prompt="Please run SCRIPT GENERATION now")
        res3 = executor.execute(prompt="Other request")

        self.assertEqual(res1, "Concepts: 1, 2, 3")
        self.assertEqual(res2, "Script text")
        self.assertEqual(res3, "Default")


class TestAgentSpecificationLoading(unittest.TestCase):
    """Tests integrity-gated agent specification loading and isolation."""

    def test_load_creator_spec_matches_disk(self):
        root = get_default_project_root()
        creator_spec = load_agent_spec("creator", project_root=root)
        expected_text = (root / "creator_agent_v1.md").read_text(encoding="utf-8")
        self.assertEqual(creator_spec, expected_text)
        self.assertIn("CREATOR AGENT", creator_spec)

    def test_load_critic_spec_matches_disk(self):
        root = get_default_project_root()
        critic_spec = load_agent_spec("critic", project_root=root)
        expected_text = (root / "critic_agent_v1_4.md").read_text(encoding="utf-8")
        self.assertEqual(critic_spec, expected_text)
        self.assertIn("CRITIC AGENT", critic_spec)

    def test_creator_critic_spec_isolation(self):
        root = get_default_project_root()
        creator_spec = load_agent_spec("creator", project_root=root)
        critic_spec = load_agent_spec("critic", project_root=root)

        # Creator spec does not contain Critic's evaluation scoring rubric
        self.assertNotIn("DIAGNOSTIC RUBRICS & AUTOMATED DECISION GATES", creator_spec)
        # Critic spec does not contain Creator's primary operational directives
        self.assertNotIn("PRIMARY OPERATIONAL DIRECTIVES", critic_spec)

    def test_invalid_role_raises_value_error(self):
        with self.assertRaises(ValueError):
            load_agent_spec("unknown_role")

    def test_tampered_project_fails_closed(self):
        root = get_default_project_root()
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            shutil.copy(root / "creator_agent_v1.md", temp_root / "creator_agent_v1.md")
            shutil.copy(root / "critic_agent_v1_4.md", temp_root / "critic_agent_v1_4.md")
            shutil.copy(root / "short_form_reference_library.md", temp_root / "short_form_reference_library.md")

            orch_dir = temp_root / "orchestrator"
            orch_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(root / "orchestrator" / "version_manifest.json", orch_dir / "version_manifest.json")

            # Tamper creator
            with open(temp_root / "creator_agent_v1.md", "a", encoding="utf-8") as f:
                f.write("\n# TAMPERED\n")

            with self.assertRaises(IntegrityViolationError):
                load_agent_spec("creator", project_root=temp_root)

    def test_integrity_failure_prevents_execution(self):
        root = get_default_project_root()
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)
            shutil.copy(root / "creator_agent_v1.md", temp_root / "creator_agent_v1.md")
            shutil.copy(root / "critic_agent_v1_4.md", temp_root / "critic_agent_v1_4.md")
            shutil.copy(root / "short_form_reference_library.md", temp_root / "short_form_reference_library.md")

            orch_dir = temp_root / "orchestrator"
            orch_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(root / "orchestrator" / "version_manifest.json", orch_dir / "version_manifest.json")

            # Tamper critic spec
            with open(temp_root / "critic_agent_v1_4.md", "a", encoding="utf-8") as f:
                f.write("\n# TAMPERED UNVERIFIED\n")

            brief = normalize_content_brief({"brand": "Northstar Lab", "product": "Creator Camera"})
            executor = FakeModelExecutor(default_response="Mock output")

            # Must fail closed with IntegrityViolationError before executing
            with self.assertRaises(IntegrityViolationError):
                run_creator_concept_generation(brief, None, executor, project_root=temp_root)

            with self.assertRaises(IntegrityViolationError):
                run_critic_concept_evaluation(brief, "Concept 1", executor, project_root=temp_root)


class TestRecommendationRedaction(unittest.TestCase):
    """Tests deterministic recommendation redaction to prevent Critic anchoring."""

    def test_no_recommendation_unchanged(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: The Kitchen Trial\nPremise: Making high-protein dessert.\n\n"
            "### Concept 2: The Street Comparison\nPremise: Taste test against bakery.\n"
        )
        redacted = redact_creator_recommendation(sample)
        self.assertEqual(redacted, sample)

    def test_redacts_header_recommendation(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: The Kitchen Trial\nPremise: Making high-protein dessert.\n\n"
            "### Concept 2: The Street Comparison\nPremise: Taste test against bakery.\n\n"
            "## Recommendation\n"
            "I strongly recommend Concept 1 because it fits Northstar Lab best.\n"
        )
        redacted = redact_creator_recommendation(sample)
        self.assertNotIn("Recommendation", redacted)
        self.assertNotIn("strongly recommend Concept 1", redacted)
        self.assertIn("Concept 1: The Kitchen Trial", redacted)
        self.assertIn("Concept 2: The Street Comparison", redacted)

    def test_redacts_recommended_direction_header(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: Trial\nPremise: P1\n\n"
            "# Recommended Direction\n"
            "Concept 2 is the winning angle.\n"
        )
        redacted = redact_creator_recommendation(sample)
        self.assertNotIn("Recommended Direction", redacted)
        self.assertNotIn("Concept 2 is the winning angle", redacted)
        self.assertIn("Concept 1: Trial", redacted)

    def test_redacts_inline_creator_recommendation(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: Trial\nPremise: P1\n\n"
            "CREATOR RECOMMENDATION: Concept 1 should be selected.\n"
        )
        redacted = redact_creator_recommendation(sample)
        self.assertNotIn("CREATOR RECOMMENDATION", redacted)
        self.assertIn("Concept 1: Trial", redacted)

    def test_redacts_recommended_concept_trigger(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: Trial\nPremise: P1\n\n"
            "**Recommended Concept:** Concept 1\n"
        )
        redacted = redact_creator_recommendation(sample)
        self.assertNotIn("Recommended Concept:", redacted)
        self.assertIn("Concept 1: Trial", redacted)

    def test_unredactable_trigger_fails_closed(self):
        # Trigger embedded inside an un-stripable inline sentence without standard delimiters
        embedded_bad = "The concept uses CREATOR RECOMMENDATION as its core narrative hook."
        with self.assertRaises(RecommendationRedactionError) as ctx:
            redact_creator_recommendation(embedded_bad)
        self.assertIn("RECOMMENDATION_REDACTION_FAILED", str(ctx.exception))

    def test_concept_order_preserved_after_redaction(self):
        sample = (
            "# Candidate Concepts\n\n"
            "### Concept 1: First Idea\nPremise: P1\n\n"
            "### Concept 2: Second Idea\nPremise: P2\n\n"
            "### Concept 3: Third Idea\nPremise: P3\n\n"
            "## Recommendation\nI recommend Concept 2.\n"
        )
        redacted = redact_creator_recommendation(sample)
        idx1 = redacted.find("Concept 1: First Idea")
        idx2 = redacted.find("Concept 2: Second Idea")
        idx3 = redacted.find("Concept 3: Third Idea")
        self.assertTrue(0 <= idx1 < idx2 < idx3, "Concept order was altered during redaction.")


class TestReferenceContract(unittest.TestCase):
    """Tests reference constraints (max 3, mechanism only, no raw transcripts)."""

    def test_maximum_3_references_enforced(self):
        ref = RetrievedReference(
            reference_id="A1",
            authoritative_abstract_mechanism="Abstract mechanism text",
            forbidden_surface_elements=["Bullet 1", "Bullet 2"],
        )
        # 3 is valid
        formatted = format_reference_mechanisms([ref, ref, ref])
        self.assertIn("### Reference Mechanism: A1", formatted)

        # 4 raises ValueError
        with self.assertRaises(ValueError) as ctx:
            format_reference_mechanisms([ref, ref, ref, ref])
        self.assertIn("Maximum 3 references", str(ctx.exception))

    def test_reference_output_purity(self):
        ref = RetrievedReference(
            reference_id="A6",
            authoritative_abstract_mechanism="Disgruntled Feedback Recontextualized",
            forbidden_surface_elements=["Pizza box", "Alleyway cats"],
        )
        formatted = format_reference_mechanisms([ref])

        # Authoritative fields present
        self.assertIn("A6", formatted)
        self.assertIn("Disgruntled Feedback Recontextualized", formatted)
        self.assertIn("Pizza box", formatted)
        self.assertIn("Alleyway cats", formatted)

        # Forbidden fields absent
        for forbidden in ["transcript", "literal_summary", "anchor", "source_narrative"]:
            self.assertNotIn(forbidden, formatted.lower())

    def test_raw_reference_leakage_prevention_in_prompts(self):
        brief = normalize_content_brief({"brand": "Northstar Lab", "product": "Creator Camera"})
        ref = RetrievedReference(
            reference_id="A6",
            authoritative_abstract_mechanism="Disgruntled Feedback Recontextualized",
            forbidden_surface_elements=["Pizza box", "Alleyway cats"],
        )
        _, creator_user_prompt = build_creator_concept_context(brief, [ref])
        _, critic_user_prompt = build_critic_concept_context(brief, "### Concept 1: Idea", [ref])

        for prompt in [creator_user_prompt, critic_user_prompt]:
            self.assertIn("A6", prompt)
            self.assertIn("Disgruntled Feedback Recontextualized", prompt)
            self.assertIn("Pizza box", prompt)
            for forbidden_term in ["transcript", "literal source summary", "source narrative", "transcript anchor"]:
                self.assertNotIn(forbidden_term, prompt.lower())


class TestContextBuilders(unittest.TestCase):
    """Tests Creator and Critic context builders and Fact/Asset separation."""

    def setUp(self):
        self.brief = normalize_content_brief({
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "product_facts": ["18g protein", "No added sugar"],
            "known_story_facts": ["Founder baked 100 trays"],
            "available_assets": ["B-roll of espresso pouring"],
            "unknown_assets": ["Finished retail box"],
            "constraints": ["No medical claims"],
            "requested_category": "B",
        })
        self.reference = RetrievedReference(
            reference_id="B1",
            authoritative_abstract_mechanism="Guilt-Triggered Revival",
            forbidden_surface_elements=["Jarir store", "China factories"],
        )

    def test_creator_concept_context_separates_facts_and_assets(self):
        sys_prompt, user_prompt = build_creator_concept_context(
            brief=self.brief,
            references=[self.reference],
            stage=PipelineStage.CREATOR_CONCEPT_GENERATION,
        )

        self.assertIn("CREATOR AGENT", sys_prompt)
        # Fact section present with verified facts
        self.assertIn("## VERIFIED PRODUCT & KNOWN STORY FACTS", user_prompt)
        self.assertIn("18g protein", user_prompt)
        self.assertIn("Founder baked 100 trays", user_prompt)

        # Asset section present with assets
        self.assertIn("## PRODUCTION ASSET INVENTORY", user_prompt)
        self.assertIn("B-roll of espresso pouring", user_prompt)
        self.assertIn("Finished retail box", user_prompt)

        # Reference included
        self.assertIn("### Reference Mechanism: B1", user_prompt)
        self.assertIn("Guilt-Triggered Revival", user_prompt)

    def test_critic_concept_context_redacts_recommendation(self):
        creator_output = (
            "# Candidate Concepts\n\n"
            "### Concept 1: The Midnight Kitchen\n"
            "Premise: Founder baking late at night.\n\n"
            "### Concept 2: The Gym Bag Test\n"
            "Premise: Eating camera post-workout.\n\n"
            "## Recommendation\n"
            "I recommend Concept 1 as the strongest direction.\n"
        )
        sys_prompt, user_prompt = build_critic_concept_context(
            brief=self.brief,
            creator_output=creator_output,
            references=[self.reference],
        )

        self.assertIn("CRITIC AGENT", sys_prompt)
        # Candidate concepts preserved
        self.assertIn("Concept 1: The Midnight Kitchen", user_prompt)
        self.assertIn("Concept 2: The Gym Bag Test", user_prompt)

        # Recommendation section strictly stripped
        self.assertNotIn("## Recommendation", user_prompt)
        self.assertNotIn("I recommend Concept 1 as the strongest direction.", user_prompt)

    def test_creator_concept_request_explicitly_requires_exactly_3_concepts(self):
        """Test A: Creator Concept request explicitly requires exactly 3 concepts."""
        _, user_prompt = build_creator_concept_context(
            brief=self.brief,
            references=[self.reference],
            stage=PipelineStage.CREATOR_CONCEPT_GENERATION,
        )
        self.assertIn("Generate EXACTLY 3 distinct concept candidates", user_prompt)
        self.assertIn("Concept ID (e.g. Concept 1, Concept 2, Concept 3)", user_prompt)

    def test_critic_context_contains_sentinel_from_original_normalized_brief_unchanged(self):
        """Test B: Critic context contains sentinel values from original normalized ContentBrief unchanged."""
        sentinel_brief = normalize_content_brief({
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "other_notes": "ORIGINAL_BRIEF_SENTINEL_7812",
            "audience": "SENTINEL_AUDIENCE_9934",
            "product_facts": ["SENTINEL_FACT_1234"],
            "available_assets": ["SENTINEL_ASSET_5678"],
        })
        creator_output = (
            "# Candidate Concepts\n\n"
            "### Concept 1: Concept One\nPremise: P1\n\n"
            "### Concept 2: Concept Two\nPremise: P2\n\n"
            "### Concept 3: Concept Three\nPremise: P3\n"
        )
        _, user_prompt = build_critic_concept_context(
            brief=sentinel_brief,
            creator_output=creator_output,
        )

        # Sentinels from original normalized brief appear unchanged
        self.assertIn("ORIGINAL_BRIEF_SENTINEL_7812", user_prompt)
        self.assertIn("SENTINEL_AUDIENCE_9934", user_prompt)
        self.assertIn("SENTINEL_FACT_1234", user_prompt)
        self.assertIn("SENTINEL_ASSET_5678", user_prompt)

        # Candidate concepts present
        self.assertIn("Concept 1: Concept One", user_prompt)
        self.assertIn("Concept 2: Concept Two", user_prompt)
        self.assertIn("Concept 3: Concept Three", user_prompt)

    def test_critic_concept_context_still_redacts_creator_recommendation(self):
        """Test C: Critic still does NOT contain Creator recommendation after brief integration."""
        sentinel_brief = normalize_content_brief({
            "brand": "Northstar Lab",
            "product": "Creator Camera",
            "other_notes": "ORIGINAL_BRIEF_SENTINEL_7812",
        })
        creator_output = (
            "# Candidate Concepts\n\n"
            "### Concept 1: Concept One\nPremise: P1\n\n"
            "### Concept 2: Concept Two\nPremise: P2\n\n"
            "### Concept 3: Concept Three\nPremise: P3\n\n"
            "## Recommendation\n"
            "I recommend Concept 1.\n"
        )
        _, user_prompt = build_critic_concept_context(
            brief=sentinel_brief,
            creator_output=creator_output,
        )

        # Sentinel preserved
        self.assertIn("ORIGINAL_BRIEF_SENTINEL_7812", user_prompt)

        # Concepts preserved
        self.assertIn("Concept 1: Concept One", user_prompt)
        self.assertIn("Concept 2: Concept Two", user_prompt)
        self.assertIn("Concept 3: Concept Three", user_prompt)

        # Recommendation redacted
        self.assertNotIn("## Recommendation", user_prompt)
        self.assertNotIn("I recommend Concept 1.", user_prompt)

    def test_creator_script_context(self):
        selected_concept = SelectedConceptState(
            concept_id="Concept 1",
            concept_name="The Midnight Kitchen",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Founder baking late at night.",
            hook_mechanism="Late night kitchen montage",
            progression=["Beat 1", "Beat 2", "Beat 3"],
            selected_amplifiers=["Authentic mess"],
            payoff="First perfect slice",
            brand_product_integration="Northstar Lab logo on apron",
            provenance=[
                ProvenanceItem(claim="18g protein", fact_status=FactStatus.REAL_SUPPLIED),
            ],
            assets=[
                AssetItem(asset_name="Kitchen B-roll", asset_status=AssetStatus.ASSET_CONFIRMED),
            ],
            placeholders=["Exact date in October"],
        )
        sys_prompt, user_prompt = build_creator_script_context(
            brief=self.brief,
            selected_concept=selected_concept,
        )

        self.assertIn("CREATOR AGENT", sys_prompt)
        self.assertIn("The Midnight Kitchen", user_prompt)
        self.assertIn("[REAL_SUPPLIED] 18g protein", user_prompt)
        self.assertIn("[ASSET_CONFIRMED] Kitchen B-roll", user_prompt)
        self.assertIn("Exact date in October", user_prompt)

    def test_critic_script_context(self):
        selected_concept = SelectedConceptState(
            concept_id="Concept 1",
            concept_name="The Midnight Kitchen",
            primary_category=LockedCategory.B,
            objective=PsychologicalObjective.ATTACHMENT,
            premise="Founder baking late at night.",
            hook_mechanism="Late night kitchen montage",
            progression=["Beat 1", "Beat 2"],
            payoff="First perfect slice",
        )
        candidate_script = "VISUAL: Founder stirs batter.\nAUDIO: 'Midnight again.'"
        sys_prompt, user_prompt = build_critic_script_context(
            brief=self.brief,
            selected_concept=selected_concept,
            candidate_script=candidate_script,
        )

        self.assertIn("CRITIC AGENT", sys_prompt)
        self.assertIn("The Midnight Kitchen", user_prompt)
        self.assertIn(candidate_script, user_prompt)


class TestHighLevelInvocations(unittest.TestCase):
    """Tests high-level agent invocation functions and raw output preservation."""

    def test_run_creator_concept_generation_preserves_raw_output(self):
        raw_creator_reply = "# Candidate Concepts\n\n### Concept 1\n..."
        executor = FakeModelExecutor(default_response=raw_creator_reply)
        brief = normalize_content_brief({"brand": "Northstar Lab", "product": "Creator Camera"})

        result = run_creator_concept_generation(
            brief=brief,
            references=None,
            executor=executor,
            stage=PipelineStage.CREATOR_CONCEPT_GENERATION,
        )

        self.assertIsInstance(result, AgentExecutionResult)
        self.assertEqual(result.role, "creator")
        self.assertEqual(result.raw_output, raw_creator_reply)
        self.assertIn("CREATOR AGENT", result.system_prompt)
        self.assertIn("Northstar Lab", result.user_prompt)

    def test_run_critic_concept_evaluation_preserves_raw_output(self):
        raw_critic_reply = "# Critic Evaluation\n\nConcept 1: 8.5/10..."
        executor = FakeModelExecutor(default_response=raw_critic_reply)
        brief = normalize_content_brief({"brand": "Northstar Lab", "product": "Creator Camera"})

        result = run_critic_concept_evaluation(
            brief=brief,
            creator_output="### Concept 1: The Midnight Kitchen",
            executor=executor,
        )

        self.assertIsInstance(result, AgentExecutionResult)
        self.assertEqual(result.role, "critic")
        self.assertEqual(result.raw_output, raw_critic_reply)
        self.assertIn("CRITIC AGENT", result.system_prompt)


if __name__ == "__main__":
    unittest.main()
