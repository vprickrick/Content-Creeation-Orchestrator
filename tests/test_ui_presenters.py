"""Focused tests for read-only UI presentation adapters."""

from __future__ import annotations

import unittest

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    ConceptLoopState,
    ContentBrief,
    CreativeDirection,
    FactStatus,
    HumanSelectionState,
    IdeationMode,
    LockedCategory,
    OrchestratorState,
    PipelineStage,
    ProvenanceItem,
    PsychologicalObjective,
    PublicationStatus,
    ReadinessMatrix,
    ScriptLoopState,
    ScriptStatus,
    SelectedConceptState,
)
from orchestrator.ui.presenters import (
    category_label,
    pipeline_badge,
    present_session_card,
    present_session_detail,
    publication_status_badge,
    render_markdown,
    script_status_badge,
)


def make_state(
    session_id: str = "session_ui_fixture",
    *,
    directed: bool = True,
    selected: bool = True,
    script_kind: str = "structured",
) -> OrchestratorState:
    brief = ContentBrief(
        brand="Northstar",
        product="Creator Camera",
        business_goal="Explain the product testing story",
        requested_category="C",
        locked_category="C",
        locked_objective="TRUST",
        audience="Independent creators",
        platform="Instagram Reels",
        desired_length="35 seconds",
        tone="Clear and candid",
        product_facts=["Tested in low light"],
        known_story_facts=["Prototype review happened in June"],
        available_assets=["Prototype camera"],
        unknown_assets=["Original test footage"],
        constraints=["No invented performance claims"],
        cta="Follow the next test",
        language="en",
        other_notes="Keep the uncertainty visible",
    )
    direction = CreativeDirection(
        ideation_mode=IdeationMode.DIRECTED if directed else IdeationMode.OPEN,
        core_idea="Investigate the low-light result" if directed else None,
        must_preserve=["Founder observation"] if directed else [],
        desired_hook="Open on the failed frame" if directed else None,
        desired_ending="The test remains open" if directed else None,
        must_avoid=["Claiming a final fix"] if directed else [],
    )
    state = OrchestratorState(
        session_id=session_id,
        content_brief=brief,
        creative_direction=direction,
        pipeline_stage=PipelineStage.READY_TO_SHOOT if script_kind else PipelineStage.AWAITING_CONCEPT_SELECTION,
    )
    state.concept_loop = ConceptLoopState(
        creator_concepts=[
            {
                "concept_id": "concept_1",
                "concept_name": "The Open Test",
                "objective": "Trust",
                "premise": "Show the failed frame and the investigation.",
                "hook_mechanism": "Immediate visual discrepancy",
            },
            {
                "concept_id": "concept_2",
                "concept_name": "Two Frames",
                "objective": "Trust",
                "premise": "Compare the expected and observed results.",
                "hook_mechanism": "Side-by-side evidence",
            },
        ],
        critic_evaluations=[
            {
                "concept_id": "concept_1",
                "structural_verdict": "PASS",
                "verdict_display": "PASS",
                "core_idea_fidelity": "PASS",
                "structural_problems": "None identified.",
                "optional_opportunities": "Keep the failed frame on screen longer.",
            }
        ],
    )
    if selected:
        state.human_selection = HumanSelectionState(selected_concept_id="concept_1")
        state.selected_concept_state = SelectedConceptState(
            concept_id="concept_1",
            concept_name="The Open Test",
            primary_category=LockedCategory.C,
            objective=PsychologicalObjective.TRUST,
            premise="Show the failed frame and the investigation.",
            hook_mechanism="Immediate visual discrepancy",
            payoff="Evidence remains honest",
            provenance=[ProvenanceItem("The prototype was tested", FactStatus.REAL_SUPPLIED)],
            assets=[AssetItem("Failed-frame graphic", AssetStatus.NEEDS_CREATION, "Build from real test data")],
        )

    creator_script = None
    if script_kind == "structured":
        creator_script = {
            "spoken_dialogue": "I expected this frame to hold up. It didn't.",
            "on_screen_text": "TEST STILL OPEN",
            "visual_actions": "0:00–0:04 — Hold on the failed frame.",
            "editing_notes": "Use one clean cut.",
            "cta": "Follow the next test.",
            "provenance_items": [
                {"claim": "The prototype was tested", "fact_status": "REAL_SUPPLIED", "notes": "Saved test record"}
            ],
            "asset_items": [
                {"asset_name": "Failed-frame graphic", "asset_status": "NEEDS_CREATION", "description": "Use real source data"}
            ],
            "unresolved_conflicts": [],
            "raw_text": "# Complete script\n\nStructured version.",
        }
    elif script_kind == "raw":
        creator_script = {
            "spoken_dialogue": "",
            "on_screen_text": "",
            "visual_actions": "",
            "raw_text": "# Direction Script\n\n| Time | Dialogue |\n| --- | --- |\n| 0:00 | Keep testing. |\n\n<script>alert('unsafe')</script>",
        }

    state.script_loop = ScriptLoopState(
        creator_script=creator_script,
        critic_script_evaluation={
            "structural_verdict": "PASS",
            "verdict_display": "PASS",
            "core_idea_fidelity": "PASS",
            "structural_problems": "None identified.",
            "optional_opportunities": "Tighten the middle beat.",
        } if creator_script else None,
        placeholder_resolutions=[
            {
                "item": "Confirm the test date",
                "resolution_action": "VERIFY",
                "is_resolved": False,
                "remaining_requirement": "Check the saved test log",
            }
        ] if creator_script else [],
    )
    state.readiness_matrix = ReadinessMatrix(
        script_status=ScriptStatus.READY_TO_SHOOT if creator_script else ScriptStatus.DIRECTION_SCRIPT,
        publication_status=PublicationStatus.NOT_READY,
        needs_creation=["Failed-frame graphic"] if creator_script else [],
        unresolved_factual_claims=["Confirm the test date"] if creator_script else [],
    )
    return state


class TestUiPresenters(unittest.TestCase):
    def test_open_mode_displays_explanatory_copy(self):
        detail = present_session_detail(make_state(directed=False), 1_700_000_000)
        self.assertEqual(detail["direction"]["mode"]["label"], "OPEN")
        self.assertIn("allowed to invent concepts", detail["direction"]["description"])

    def test_directed_mode_displays_core_idea_and_anchors(self):
        detail = present_session_detail(make_state(), 1_700_000_000)
        self.assertEqual(detail["direction"]["core_idea"], "Investigate the low-light result")
        self.assertEqual(detail["direction"]["must_preserve"], ["Founder observation"])
        self.assertEqual(detail["direction"]["desired_hook"], "Open on the failed frame")

    def test_concepts_include_critic_review(self):
        concepts = present_session_detail(make_state(), 1_700_000_000)["concepts"]
        self.assertEqual(len(concepts), 2)
        self.assertEqual(concepts[0]["verdict"], "PASS")
        self.assertEqual(concepts[0]["fidelity"], "PASS")
        self.assertIn("failed frame", str(concepts[0]["opportunities"]))

    def test_selected_concept_is_distinct(self):
        detail = present_session_detail(make_state(), 1_700_000_000)
        self.assertTrue(detail["concepts"][0]["selected"])
        self.assertEqual(detail["selected_concept"]["title"], "The Open Test")

    def test_no_selected_concept_is_none(self):
        detail = present_session_detail(make_state(selected=False), 1_700_000_000)
        self.assertIsNone(detail["selected_concept"])

    def test_structured_script_fields_are_preferred(self):
        script = present_session_detail(make_state(script_kind="structured"), 1_700_000_000)["script"]
        self.assertEqual(script["mode"], "structured")
        labels = [section["label"] for section in script["sections"]]
        self.assertIn("Spoken Audio", labels)
        self.assertIn("Timeline / Shot Plan", labels)

    def test_raw_text_is_fallback_when_structured_fields_are_empty(self):
        script = present_session_detail(make_state(script_kind="raw"), 1_700_000_000)["script"]
        self.assertEqual(script["mode"], "raw")
        self.assertIn("Direction Script", str(script["raw_html"]))
        self.assertIn("<h3>Direction Script</h3>", str(script["raw_html"]))
        self.assertIn("<table>", str(script["raw_html"]))

    def test_untrusted_html_is_escaped_and_images_are_disabled(self):
        rendered = str(render_markdown("<script>alert(1)</script>\n\n<img src=x onerror=alert(2)>\n\n![track](https://example.test/pixel.png)"))
        self.assertNotIn("<script>", rendered)
        self.assertNotIn("<img", rendered)
        self.assertIn("&lt;script&gt;", rendered)

    def test_status_mapping_is_presentational(self):
        self.assertEqual(script_status_badge("DIRECTION_SCRIPT")["label"], "DIRECTION SCRIPT — ACTION REQUIRED")
        self.assertEqual(publication_status_badge("NOT_READY")["label"], "NOT READY FOR PUBLICATION")
        self.assertEqual(publication_status_badge("NOT_READY")["tone"], "warning")
        self.assertEqual(pipeline_badge("SCRIPT_CONTEXT_CHECK")["label"], "Ready for script generation")

    def test_category_uses_persisted_value(self):
        self.assertEqual(category_label(make_state()), "C — Trust / Proof")

    def test_session_card_uses_core_idea_for_directed_mode(self):
        card = present_session_card(
            {"session_id": "session_ui_fixture", "modified_timestamp": 1_700_000_000},
            make_state(),
        )
        self.assertEqual(card["summary_label"], "Core idea")
        self.assertEqual(card["summary"], "Investigate the low-light result")

    def test_readiness_lists_only_persisted_items(self):
        readiness = present_session_detail(make_state(), 1_700_000_000)["readiness"]
        self.assertEqual(readiness["unresolved_claims"], ["Confirm the test date"])
        self.assertEqual(readiness["needs_creation"], ["Failed-frame graphic"])
        self.assertEqual(readiness["unresolved_placeholders"][0]["item"], "Confirm the test date")

    def test_asset_markdown_artifacts_are_cleaned_for_display_only(self):
        state = make_state()
        state.script_loop.creator_script["asset_items"] = [
            {"asset_name": "**:", "asset_status": "NEEDS_CREATION"},
            {"asset_name": "**NOT CONFIRMED** mark", "asset_status": "NEEDS_CREATION"},
        ]
        state.readiness_matrix.needs_creation = ["**:", "**NOT CONFIRMED** mark"]

        detail = present_session_detail(state, 1_700_000_000)

        self.assertEqual([item["name"] for item in detail["assets"]], ["NOT CONFIRMED mark"])
        self.assertEqual(detail["readiness"]["needs_creation"], ["NOT CONFIRMED mark"])
        self.assertEqual(state.script_loop.creator_script["asset_items"][0]["asset_name"], "**:")


if __name__ == "__main__":
    unittest.main()
