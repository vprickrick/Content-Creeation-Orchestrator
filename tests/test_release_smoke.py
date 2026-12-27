"""
Full End-to-End Release Smoke Test for Short-Form Content Orchestrator V1 (Phase 7).

Exercises the complete, integrated V1 system from RAW BRIEF to READY_TO_PUBLISH:
1. Intake & Normalization from raw Northstar Lab brief.
2. Category Routing: Intent-aware AUTO router resolves to Category C (Trust).
3. Reference Retrieval: Extracts abstract mechanism without surface text.
4. Creator Concept Generation: Generates exactly 3 concepts.
5. Critic Independent Evaluation: Evaluates without Creator recommendation.
6. Revision Gating: 0 automatic revisions (Concept 1 & 3 PASS).
7. Mid-flight Session Persistence & Resume at AWAITING_CONCEPT_SELECTION.
8. Human Selection: User chooses Concept 1 ("The Comment Investigation").
9. Creative Foundation Lock & Production Context at SCRIPT_CONTEXT_CHECK.
10. Mid-flight Session Persistence & Resume at SCRIPT_CONTEXT_CHECK.
11. Script Generation & Independent Critic Evaluation: PASS WITH OPTIONAL OPPORTUNITIES.
12. Revision Gating: 0 automatic script revisions.
13. Deterministic Truth & Asset Gating:
    - Founder gas symptom remains REAL_SUPPLIED.
    - Customer comment quote remains REENACTMENT_HYPOTHETICAL.
    - No false firmware causation or premature fix.
    - Assets: Needs creation assets do NOT block shoot readiness.
    - Script Readiness: READY_TO_SHOOT.
    - Publication Status: NOT_READY.
14. Explicit Human Publication Clearance Gate:
    - Authoritative clearance transitions to READY_TO_PUBLISH.
15. Verification of zero duplicate model calls and strict revision budget maximums:
    - Concept Creator <= 2, Concept Critic <= 2, Script Creator <= 2, Script Critic <= 2.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.agent_harness import FakeModelExecutor
from orchestrator.models import (
    AssetStatus,
    FactStatus,
    LockedCategory,
    PipelineStage,
    PsychologicalObjective,
    PublicationStatus,
    ScriptStatus,
)
from orchestrator.runtime import (
    CheckpointType,
    approve_script,
    confirm_for_publication,
    continue_script_loop,
    resume_session,
    start_session,
    submit_concept_selection,
)
from tests.test_script_pipeline import CLEAN_CREATOR_SCRIPT, CRITIC_PASS_WITH_OPPORTUNITIES
from tests.test_smoke_pipeline import FAKE_CRITIC_NORTHSTAR_OUTPUT, NORTHSTAR_BRIEF_DICT


NORTHSTAR_RELEASE_CREATOR_CONCEPTS = """# CONCEPT 1: The Comment Investigation
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: The video opens on a dramatized customer comment about digestive discomfort, followed by transparent investigation into the formulation.
- Hook Mechanism: Honest acknowledgement of an uncomfortable product symptom.
- Amplifier Strategy: Visual Proof, Specificity
- Payoff: The founder tests formulation adjustments openly, proving continuous quality obsession without falsely claiming an instant miracle cure.
- Required Assets: NEEDS CREATION (Dramatized comment graphic, founder talking head, kitchen b-roll)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Northstar Lab is a high-protein, low-sugar camera-style dessert cup.
- A roughly 230g portion caused gas for the founder/user during testing.
- The formulation included ingredients being investigated as possible contributors, including firmware and sensor gain.
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- Dramatic reenactment of a customer comment: 'I couldn\\'t stop farting after eating it.'
VERIFY BEFORE PUBLISHING:
- None

# CONCEPT 2: The Ingredient Audit
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: Laying all formulation ingredients on a table and explaining why each exists.
- Hook Mechanism: Counter-intuitive transparency.
- Amplifier Strategy: Visual Proof, Contrast
- Payoff: Builds trust by demystifying food science.
- Required Assets: NEEDS CREATION (Kitchen bench, ingredient jars)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Northstar Lab is a high-protein, low-sugar camera-style dessert cup.
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- None
VERIFY BEFORE PUBLISHING:
- None

# CONCEPT 3: Why We Changed the Recipe
- Primary Category: Category C
- Psychological Objective: Trust
- Core Premise: A direct founder address explaining why a recipe had to be reworked because of physical digestive experience.
- Hook Mechanism: Counter-intuitive honesty.
- Amplifier Strategy: Progress
- Payoff: Prioritizes eating experience over shortcuts.
- Required Assets: ASSET CONFIRMED (Product cups in kitchen)
# CONCEPT PROVENANCE NOTES
REAL / SUPPLIED:
- Northstar Lab is a high-protein, low-sugar camera-style dessert cup.
CREATIVE PLACEHOLDERS:
- None
REENACTMENTS / HYPOTHETICALS:
- None
VERIFY BEFORE PUBLISHING:
- None

## Recommendation
CREATOR RECOMMENDATION: Concept 1
"""


class TestReleaseSmoke(unittest.TestCase):

    def setUp(self):
        self.temp_dir = Path(tempfile.mkdtemp(prefix="orch_release_smoke_"))

        def _handler(prompt: str, system_prompt: str | None = None) -> str:
            p = prompt or ""
            if "CRITIC SCRIPT" in p or "CRITIC INTAKE: SCRIPT" in p or "SCRIPT EVALUATION" in p:
                return CRITIC_PASS_WITH_OPPORTUNITIES
            if "CRITIC INTAKE: CONCEPT" in p:
                return FAKE_CRITIC_NORTHSTAR_OUTPUT
            if "CREATOR SCRIPT" in p or "SCRIPT GENERATION" in p:
                return CLEAN_CREATOR_SCRIPT
            if "CREATOR INTAKE: CONCEPT" in p:
                return NORTHSTAR_RELEASE_CREATOR_CONCEPTS
            return NORTHSTAR_RELEASE_CREATOR_CONCEPTS

        self.executor = FakeModelExecutor(handler=_handler)

    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_northstar_end_to_end_release_with_persistence_and_publication(self):
        """
        Complete end-to-end integration smoke test from raw brief with mid-flight
        saves and resumes, verifying zero lost state, zero duplicate model calls,
        and human publication clearance.
        """
        # Intake, routing, references & concept generation
        res1 = start_session(
            brief_input=NORTHSTAR_BRIEF_DICT,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )

        # Verify Stage & Checkpoint
        self.assertEqual(res1.current_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(res1.checkpoint_type, CheckpointType.CONCEPT_SELECTION_REQUIRED)
        self.assertTrue(res1.human_action_required)

        # Verify AUTO Routing
        state = res1.state
        self.assertEqual(state.system_locked_state.locked_category, LockedCategory.C)
        self.assertEqual(state.system_locked_state.locked_objective, PsychologicalObjective.TRUST)

        # Verify References
        self.assertGreater(len(state.retrieved_references), 0)
        self.assertTrue(all(r.reference_id.startswith("C") for r in state.retrieved_references))

        # Verify Creator Concepts (exactly 3)
        self.assertEqual(len(state.concept_loop.creator_concepts), 3)

        # Verify Critic Evaluations (independent)
        self.assertEqual(len(state.concept_loop.critic_evaluations), 3)

        # Model call counts so far: 1 Creator concept pass + 1 Critic concept pass = 2
        calls_at_concept_checkpoint = len(self.executor.call_history)
        self.assertEqual(calls_at_concept_checkpoint, 2)

        session_id = res1.session_id

        # Mid-flight resume at awaiting_concept_selection
        resumed_1 = resume_session(session_id, sessions_dir=self.temp_dir)
        self.assertEqual(resumed_1.current_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)
        self.assertEqual(resumed_1.checkpoint_type, CheckpointType.CONCEPT_SELECTION_REQUIRED)
        # Ensure zero model calls were made upon resume
        self.assertEqual(len(self.executor.call_history), calls_at_concept_checkpoint)

        # Human concept selection gate
        res2 = submit_concept_selection(
            session_id=session_id,
            selected_concept_id="concept_1",
            user_notes="Direct consumer engagement on physical digestive comfort.",
            sessions_dir=self.temp_dir,
        )

        self.assertEqual(res2.current_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertEqual(res2.state.selected_concept_state.concept_id, "concept_1")
        self.assertEqual(res2.state.selected_concept_state.concept_name, "The Comment Investigation")
        # Ensure zero model calls during concept selection
        self.assertEqual(len(self.executor.call_history), calls_at_concept_checkpoint)

        # Mid-flight resume at script_context_check
        resumed_2 = resume_session(session_id, sessions_dir=self.temp_dir)
        self.assertEqual(resumed_2.current_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)
        self.assertEqual(len(self.executor.call_history), calls_at_concept_checkpoint)

        # Script generation & readiness gating
        res3 = continue_script_loop(
            session_id=session_id,
            executor=self.executor,
            sessions_dir=self.temp_dir,
        )

        # Total model calls: 1 Creator concept + 1 Critic concept + 1 Creator script + 1 Critic script = 4
        self.assertEqual(len(self.executor.call_history), 4)

        self.assertEqual(res3.current_stage, PipelineStage.SCRIPT_REVIEW)
        self.assertEqual(res3.checkpoint_type, CheckpointType.SCRIPT_REVIEW)
        res3 = approve_script(session_id, sessions_dir=self.temp_dir)

        self.assertEqual(res3.current_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(res3.script_status, ScriptStatus.READY_TO_SHOOT)
        self.assertEqual(res3.publication_status, PublicationStatus.NOT_READY)
        self.assertEqual(res3.checkpoint_type, CheckpointType.READY_TO_SHOOT)

        # Verify Truth Integrity in Final Script
        script = res3.state.script_loop.creator_script
        script_body = script.get("spoken_dialogue") or script.get("raw_text", "")
        self.assertIn("roughly 230g portion caused gas", script_body)
        self.assertIn("Reenacted customer comment", script.get("raw_text", ""))
        self.assertIn("we do not claim one cause was proven", script_body)
        self.assertIn("nor do we claim a full fix", script_body)

        # Verify Provenance and Asset Tagging
        prov_statuses = {
            (p.claim if hasattr(p, "claim") else p["claim"]): (p.fact_status.value if hasattr(p.fact_status, "value") else p["fact_status"])
            for p in script["provenance_items"]
        }
        self.assertEqual(
            prov_statuses.get("A roughly 230g portion caused gas for the founder/user during testing."),
            FactStatus.REAL_SUPPLIED.value,
        )
        self.assertEqual(
            prov_statuses.get('Reenacted customer comment: "I tried your camera and couldn\'t stop farting."'),
            FactStatus.REENACTMENT_HYPOTHETICAL.value,
        )

        asset_statuses = {
            (a.asset_name if hasattr(a, "asset_name") else a["asset_name"]): (a.asset_status.value if hasattr(a.asset_status, "value") else a["asset_status"])
            for a in script["asset_items"]
        }
        self.assertEqual(asset_statuses.get("Product cups can be filmed."), AssetStatus.ASSET_CONFIRMED.value)
        self.assertEqual(asset_statuses.get("Comment graphic on screen"), AssetStatus.NEEDS_CREATION.value)
        self.assertEqual(asset_statuses.get("Founder talking head in kitchen"), AssetStatus.NEEDS_CREATION.value)

        # Human publication clearance gate
        # Attempt publication without explicit human confirmation flag -> blocked
        pub_blocked = confirm_for_publication(
            session_id=session_id,
            human_confirmation=False,
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(pub_blocked.publication_status, PublicationStatus.NOT_READY)

        # Provide explicit human clearance
        pub_cleared = confirm_for_publication(
            session_id=session_id,
            human_confirmation=True,
            confirmation_notes="All legal, ingredient, and production verifications signed off by Product Director.",
            sessions_dir=self.temp_dir,
        )
        self.assertEqual(pub_cleared.publication_status, PublicationStatus.READY_TO_PUBLISH)
        self.assertEqual(pub_cleared.checkpoint_type, CheckpointType.READY_TO_PUBLISH)
        self.assertFalse(pub_cleared.human_action_required)

        # Verify state persisted on disk matches READY_TO_PUBLISH
        final_disk_state = resume_session(session_id, sessions_dir=self.temp_dir)
        self.assertEqual(final_disk_state.publication_status, PublicationStatus.READY_TO_PUBLISH)

    def test_unresolved_direction_script_blocks_ready_to_shoot(self):
        """
        Tests that an unresolved asset blocker (required unknown without fallback)
        keeps the script at DIRECTION_SCRIPT and CheckpointType.SCRIPT_REVIEW.
        """
        script_with_unresolved_asset = """# SCRIPT GENERATION: THE COMMENT INVESTIGATION
- Concept ID: concept_1
- Primary Category: Category C
- Objective: Trust
- Core Premise: Founder investigates symptom
- Hook Mechanism: Real archival footage
- Payoff: Direct proof

### Visual Actions & Shot Direction
Cut to archival video of first kitchen test.

### Required Assets:
- ASSET UNKNOWN: Archival footage of first recipe test
"""
        def _unresolved_handler(prompt: str, system_prompt: str | None = None) -> str:
            p = prompt or ""
            if "CRITIC SCRIPT" in p or "CRITIC INTAKE: SCRIPT" in p:
                return CRITIC_PASS_WITH_OPPORTUNITIES
            if "CRITIC INTAKE: CONCEPT" in p:
                return FAKE_CRITIC_NORTHSTAR_OUTPUT
            if "CREATOR SCRIPT" in p or "SCRIPT GENERATION" in p:
                return script_with_unresolved_asset
            return NORTHSTAR_RELEASE_CREATOR_CONCEPTS

        unresolved_exec = FakeModelExecutor(handler=_unresolved_handler)

        res1 = start_session(NORTHSTAR_BRIEF_DICT, executor=unresolved_exec, sessions_dir=self.temp_dir)
        submit_concept_selection(res1.session_id, "concept_1", sessions_dir=self.temp_dir)
        res_script = continue_script_loop(res1.session_id, executor=unresolved_exec, sessions_dir=self.temp_dir)
        self.assertEqual(res_script.current_stage, PipelineStage.SCRIPT_REVIEW)
        res_script = approve_script(res1.session_id, sessions_dir=self.temp_dir)

        # Must remain DIRECTION_SCRIPT
        self.assertEqual(res_script.script_status, ScriptStatus.DIRECTION_SCRIPT)
        self.assertEqual(res_script.checkpoint_type, CheckpointType.SCRIPT_REVIEW)
        self.assertEqual(res_script.current_stage, PipelineStage.PLACEHOLDER_RESOLUTION)
        self.assertTrue(res_script.human_action_required)
        self.assertTrue(any("ASSET_UNKNOWN" in b or "Archival footage" in b for b in res_script.blocking_reasons))

    def test_persistence_across_all_checkpoints(self):
        """Verifies clean atomic persistence and reload across all 5 key stages."""
        from orchestrator.session_store import load_session, save_session

        # 1. Start session -> AWAITING_CONCEPT_SELECTION
        res = start_session(NORTHSTAR_BRIEF_DICT, executor=self.executor, sessions_dir=self.temp_dir)
        s1 = load_session(res.session_id, directory=self.temp_dir)
        self.assertEqual(s1.pipeline_stage, PipelineStage.AWAITING_CONCEPT_SELECTION)

        # 2. Select Concept -> SCRIPT_CONTEXT_CHECK
        submit_concept_selection(res.session_id, "concept_1", sessions_dir=self.temp_dir)
        s2 = load_session(res.session_id, directory=self.temp_dir)
        self.assertEqual(s2.pipeline_stage, PipelineStage.SCRIPT_CONTEXT_CHECK)

        # 3. Continue Script -> SCRIPT_REVIEW -> explicit approval -> READY_TO_SHOOT
        continue_script_loop(res.session_id, executor=self.executor, sessions_dir=self.temp_dir)
        review_state = load_session(res.session_id, directory=self.temp_dir)
        self.assertEqual(review_state.pipeline_stage, PipelineStage.SCRIPT_REVIEW)
        approve_script(res.session_id, sessions_dir=self.temp_dir)
        s3 = load_session(res.session_id, directory=self.temp_dir)
        self.assertEqual(s3.pipeline_stage, PipelineStage.READY_TO_SHOOT)
        self.assertEqual(s3.readiness_matrix.script_status, ScriptStatus.READY_TO_SHOOT)

        # 4. Publication clearance -> READY_TO_PUBLISH
        confirm_for_publication(res.session_id, human_confirmation=True, sessions_dir=self.temp_dir)
        s4 = load_session(res.session_id, directory=self.temp_dir)
        self.assertEqual(s4.readiness_matrix.publication_status, PublicationStatus.READY_TO_PUBLISH)

    def test_concept_budget_remains_capped_but_script_revisions_are_human_controlled(self):
        """Concept auto-revision stays capped; script revisions have no automatic cap."""
        from orchestrator.models import ConceptLoopState, ScriptLoopState
        c_loop = ConceptLoopState()
        self.assertEqual(c_loop.max_iterations, 1)

        s_loop = ScriptLoopState()
        self.assertIsNone(s_loop.max_iterations)


    def test_release_manifest_hash_verification(self):
        """Verifies that all 20 components recorded in release_manifest_v1.json match current disk files."""
        import hashlib
        from orchestrator.integrity import get_default_project_root

        root = get_default_project_root()
        manifest_path = root / "orchestrator" / "release_manifest_v1.json"
        self.assertTrue(manifest_path.is_file())

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest_data = json.load(f)

        self.assertEqual(manifest_data["release_version"], "1.0.0")
        self.assertEqual(manifest_data["status"], "FROZEN_RELEASE_COMPLETE")
        components = manifest_data["components"]
        self.assertEqual(len(components), 20)

        for rel_path, comp_info in components.items():
            full_path = root / rel_path
            self.assertTrue(full_path.is_file(), f"Component file missing: {rel_path}")
            data = full_path.read_bytes()
            computed_sha = hashlib.sha256(data).hexdigest()
            self.assertEqual(
                computed_sha,
                comp_info["sha256"],
                f"Cryptographic hash mismatch for {rel_path}: expected {comp_info['sha256']}, got {computed_sha}",
            )


if __name__ == "__main__":
    unittest.main()
