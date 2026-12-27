"""
Unit tests for Reference Library Retrieval Layer (Phase 3).
"""

import dataclasses
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.integrity import (
    AUTHORITATIVE_REFERENCE_IDS,
    IntegrityViolationError,
    get_default_project_root,
)
from orchestrator.models import (
    LockedCategory,
    RequestedCategory,
    RetrievedReference,
)
from orchestrator.reference_retriever import (
    AUTHORITATIVE_LIBRARY_FILENAME,
    CANONICAL_FIELDS,
    EXPECTED_EXAMPLE_COUNT,
    EXPECTED_REFERENCE_IDS,
    INVALID_ARCHIVE_FILENAME,
    ReferenceEntry,
    parse_reference_library,
    retrieve_references,
    search_entries,
)


class TestReferenceLibraryParser(unittest.TestCase):
    """Validates low-level parsing of the authoritative reference library."""

    def setUp(self):
        self.project_root = get_default_project_root()
        self.library_path = self.project_root / AUTHORITATIVE_LIBRARY_FILENAME

    def test_parses_exactly_25_authoritative_references(self):
        entries = parse_reference_library(self.library_path)
        self.assertEqual(len(entries), EXPECTED_EXAMPLE_COUNT)
        self.assertEqual(len(entries), 25)

    def test_parsed_ids_match_authoritative_set(self):
        entries = parse_reference_library(self.library_path)
        parsed_ids = set(entries.keys())
        expected_ids = {
            "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9",
            "A10", "A11", "A12", "A13", "A14", "A15",
            "B1", "B2", "B3", "B5", "B6", "B7",
            "C1", "C2", "C3", "C4",
        }
        self.assertEqual(parsed_ids, expected_ids)
        self.assertEqual(parsed_ids, EXPECTED_REFERENCE_IDS)

    def test_no_b4_exists(self):
        entries = parse_reference_library(self.library_path)
        self.assertNotIn("B4", entries)

    def test_every_entry_uses_exact_canonical_schema(self):
        text = self.library_path.read_text(encoding="utf-8")
        matches = list(re.finditer(r'^#\s+([A-C]\d+)\s+[\u2014-]\s+.*$', text, re.MULTILINE))
        self.assertEqual(len(matches), 25)
        for index, match in enumerate(matches):
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            body = text[match.start():end]
            headings = re.findall(r'^##\s+(.+?)\s*$', body, re.MULTILINE)
            self.assertEqual(headings, list(CANONICAL_FIELDS), match.group(1))

    def test_entries_have_non_empty_mechanisms_and_forbidden_surface(self):
        entries = parse_reference_library(self.library_path)
        for ref_id, entry in entries.items():
            self.assertIsInstance(entry, ReferenceEntry)
            self.assertEqual(entry.reference_id, ref_id)
            self.assertTrue(len(entry.title) > 0, f"Empty title for {ref_id}")
            self.assertIn(entry.category, {"A", "B", "C"})
            self.assertTrue(len(entry.abstract_mechanism) > 0, f"Empty abstract mechanism for {ref_id}")
            self.assertTrue(len(entry.forbidden_surface_elements) >= 3, f"Insufficient forbidden elements for {ref_id}")
            self.assertTrue(len(entry.mechanism_index_tags) >= 1, f"Missing index tags for {ref_id}")

    def test_prohibits_parsing_invalid_archive(self):
        archive_path = self.project_root / INVALID_ARCHIVE_FILENAME
        with self.assertRaises(ValueError) as ctx:
            parse_reference_library(archive_path)
        self.assertIn("invalid archive", str(ctx.exception).lower())

    def test_nonexistent_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            parse_reference_library(self.project_root / "nonexistent_library.md")


class TestParserNegativeFixtures(unittest.TestCase):
    """Validates that parser fails closed on structural defects in fixtures."""

    def setUp(self):
        self.project_root = get_default_project_root()
        self.valid_text = (self.project_root / AUTHORITATIVE_LIBRARY_FILENAME).read_text(encoding="utf-8")

    def test_missing_canonical_field_fails_closed(self):
        corrupt_text = self.valid_text.replace("## Audio / Editing Mechanism", "## OMITTED FIELD", 1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "corrupt_library.md"
            tmp_path.write_text(corrupt_text, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                parse_reference_library(tmp_path)
            self.assertIn("canonical schema invalid", str(ctx.exception).lower())
            self.assertIn("audio / editing mechanism", str(ctx.exception).lower())

    def test_missing_transferable_principles_fails_closed(self):
        corrupt_text = self.valid_text.replace("## Transferable Principles", "## OMITTED", 1)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "corrupt_library.md"
            tmp_path.write_text(corrupt_text, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                parse_reference_library(tmp_path)
            self.assertIn("transferable principles", str(ctx.exception).lower())

    def test_missing_do_not_copy_bullets_fails_closed(self):
        corrupt_text = re.sub(
            r'## Do Not Copy\s*\n.*?(?=\n##|\Z)',
            "## Do Not Copy\nNo bullets in this corrupt field.\n",
            self.valid_text,
            count=1,
            flags=re.DOTALL,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "corrupt_library.md"
            tmp_path.write_text(corrupt_text, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                parse_reference_library(tmp_path)
            self.assertIn("bullet points", str(ctx.exception).lower())

    def test_duplicate_id_fails_closed(self):
        # Duplicate A1
        corrupt_text = self.valid_text.replace("# A2 — ", "# A1 — ")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "corrupt_library.md"
            tmp_path.write_text(corrupt_text, encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                parse_reference_library(tmp_path)
            self.assertIn("duplicate reference id", str(ctx.exception).lower())

    def test_presence_of_b4_fails_closed(self):
        corrupt_text = self.valid_text.replace("# B3 — ", "# B4 — Injected Example\n\n# B3 — ")

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "corrupt_library.md"
            tmp_path.write_text(corrupt_text, encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_reference_library(tmp_path)

    def test_source_packets_are_separate_and_cleaned(self):
        self.assertNotIn("### 1. Raw Transcript", self.valid_text)
        source_root = self.project_root / "reference_sources"
        source_files = sorted(source_root.glob("new-video-*/evidence.md"))
        self.assertEqual(len(source_files), 15)
        for source_file in source_files:
            source_text = source_file.read_text(encoding="utf-8")
            self.assertNotRegex(source_text, r"\[cite(?::|_start|_end)")
            self.assertNotIn("google.com/search?q=", source_text)


class TestProductionReferenceRetrieval(unittest.TestCase):
    """Validates production retrieve_references API against real authoritative library."""

    def test_production_retrieval_succeeds_after_integrity_verification(self):
        results = retrieve_references(query="craft process proof", max_results=3)
        self.assertIsInstance(results, list)
        self.assertTrue(len(results) > 0)
        for r in results:
            self.assertIsInstance(r, RetrievedReference)

    def test_known_query_retroactive_reinterpretation(self):
        results = retrieve_references(query="retroactive reinterpretation", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # In Mechanism Index: Retroactive Reinterpretation via Expanded Context: A4, A6, A7
        self.assertEqual(retrieved_ids, ["A4", "A6", "A7"])

    def test_known_query_delayed_realization(self):
        results = retrieve_references(query="delayed realization", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # In Mechanism Index: Delayed Environmental Realization: A5
        self.assertIn("A5", retrieved_ids)

    def test_known_query_founder_journey_external_validation(self):
        results = retrieve_references(query="founder journey external validation", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # External Validation includes B1, B2, B5
        self.assertTrue(any(bid in retrieved_ids for bid in ["B1", "B2", "B5"]))

    def test_known_query_social_catalyst(self):
        results = retrieve_references(query="social catalyst", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # Social Reaction as Progression Catalyst: B1, B2
        self.assertIn("B1", retrieved_ids)
        self.assertIn("B2", retrieved_ids)

    def test_known_query_craft_process_proof(self):
        results = retrieve_references(query="craft process proof", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # Micro-Precision Craft Trance / Tactile Process Proof: C1, C2
        self.assertIn("C1", retrieved_ids)
        self.assertIn("C2", retrieved_ids)

    def test_known_query_operational_transparency(self):
        results = retrieve_references(query="operational transparency", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # Conspicuous Intentionality in Mundane Operations / Operational Transparency: C2
        self.assertIn("C2", retrieved_ids)

    def test_known_query_screen_reality_boundary(self):
        results = retrieve_references(query="screen reality boundary interaction", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # Screen / Physical Reality Boundary Dissolution: A2
        self.assertIn("A2", retrieved_ids)

    def test_known_query_stitch_kinetic(self):
        results = retrieve_references(query="stitch kinetic continuation", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        # Kinetic Vector Hijacking / Match-Cut Escalation (Stitch): A3
        self.assertIn("A3", retrieved_ids)

    def test_direct_id_query_retrieval(self):
        for expected_id in ["A6", "B1", "C1"]:
            results = retrieve_references(query=expected_id, max_results=1)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].reference_id, expected_id)


class TestCategoryFilter(unittest.TestCase):
    """Validates category filtering rules."""

    def test_category_a_only_excludes_b_and_c(self):
        results = retrieve_references(query="retroactive reinterpretation", category="A", max_results=3)
        for r in results:
            self.assertTrue(r.reference_id.startswith("A"), f"Unexpected non-A result: {r.reference_id}")

    def test_category_b_only_excludes_a_and_c(self):
        results = retrieve_references(query="social catalyst", category="B", max_results=3)
        for r in results:
            self.assertTrue(r.reference_id.startswith("B"), f"Unexpected non-B result: {r.reference_id}")

    def test_category_c_only_excludes_a_and_b(self):
        results = retrieve_references(query="craft process proof", category="C", max_results=3)
        for r in results:
            self.assertTrue(r.reference_id.startswith("C"), f"Unexpected non-C result: {r.reference_id}")

    def test_category_filter_prevents_cross_category_matches(self):
        # Craft process proof belongs to Category C; querying with category="A" must return empty
        results = retrieve_references(query="craft process proof", category="A", max_results=3)
        self.assertEqual(results, [])

    def test_category_filter_with_enum(self):
        results_enum = retrieve_references(query="social catalyst", category=RequestedCategory.B, max_results=3)
        results_str = retrieve_references(query="social catalyst", category="B", max_results=3)
        self.assertEqual([r.reference_id for r in results_enum], [r.reference_id for r in results_str])

    def test_invalid_category_raises_value_error(self):
        with self.assertRaises(ValueError) as ctx:
            retrieve_references(query="test", category="D")
        self.assertIn("invalid category filter", str(ctx.exception).lower())


class TestMechanismAndSurfacePurity(unittest.TestCase):
    """Validates that mechanism text and forbidden surface elements are authoritative stored values."""

    def setUp(self):
        self.project_root = get_default_project_root()
        self.entries = parse_reference_library(self.project_root / AUTHORITATIVE_LIBRARY_FILENAME)

    def test_mechanism_text_is_exact_stored_text(self):
        for test_id in ["A6", "B1", "C1"]:
            stored_entry = self.entries[test_id]
            results = retrieve_references(query=test_id, max_results=1)
            self.assertEqual(len(results), 1)
            retrieved = results[0]
            self.assertEqual(
                retrieved.authoritative_abstract_mechanism,
                stored_entry.abstract_mechanism,
                f"Mechanism text was rewritten or mismatched for {test_id}"
            )

    def test_forbidden_surface_elements_are_exact_stored_elements(self):
        for test_id in ["A6", "B1", "C1"]:
            stored_entry = self.entries[test_id]
            results = retrieve_references(query=test_id, max_results=1)
            self.assertEqual(len(results), 1)
            retrieved = results[0]
            self.assertEqual(
                retrieved.forbidden_surface_elements,
                list(stored_entry.forbidden_surface_elements),
                f"Forbidden surface elements were modified or mismatched for {test_id}"
            )

    def test_no_raw_transcript_or_unapproved_fields(self):
        results = retrieve_references(query="A6", max_results=1)
        self.assertEqual(len(results), 1)
        retrieved_ref = results[0]

        # Check dataclass fields
        field_names = {f.name for f in dataclasses.fields(retrieved_ref)}
        expected_fields = {
            "reference_id", "authoritative_abstract_mechanism", "forbidden_surface_elements",
            "structural_architecture", "why_this_works", "strongest_elements", "critic_use",
        }
        self.assertEqual(field_names, expected_fields)

        # Check serialized dictionary
        as_dict = dataclasses.asdict(retrieved_ref)
        forbidden_field_names = [
            "transcript",
            "transcript_anchor",
            "literal_summary",
            "original_story",
            "raw_reference",
            "source_story",
        ]
        for field in forbidden_field_names:
            self.assertNotIn(field, as_dict)
            self.assertFalse(hasattr(retrieved_ref, field))


class TestRetrievalConstraints(unittest.TestCase):
    """Validates hard caps, weak match behavior, and determinism."""

    def test_max_results_hard_cap_validation(self):
        # 1 and 3 are valid
        res1 = retrieve_references(query="retroactive reinterpretation", max_results=1)
        self.assertTrue(len(res1) <= 1)

        res3 = retrieve_references(query="retroactive reinterpretation", max_results=3)
        self.assertTrue(len(res3) <= 3)

        # 4 is invalid (> 3)
        with self.assertRaises(ValueError) as ctx:
            retrieve_references(query="retroactive reinterpretation", max_results=4)
        self.assertIn("between 1 and 3", str(ctx.exception))

        # 0 is invalid (< 1)
        with self.assertRaises(ValueError) as ctx:
            retrieve_references(query="retroactive reinterpretation", max_results=0)
        self.assertIn("between 1 and 3", str(ctx.exception))

        # Negative is invalid
        with self.assertRaises(ValueError):
            retrieve_references(query="retroactive reinterpretation", max_results=-1)

        # Boolean is invalid
        with self.assertRaises(ValueError):
            retrieve_references(query="retroactive reinterpretation", max_results=True)

    def test_weak_or_unrelated_query_returns_empty(self):
        # Unrelated query must not force closest match
        results = retrieve_references(
            query="completely unrelated query about quantum mechanics and astrophysical dark matter",
            max_results=3
        )
        self.assertEqual(results, [])

    def test_empty_query_returns_empty(self):
        results = retrieve_references(query="", max_results=3)
        self.assertEqual(results, [])

        results_spaces = retrieve_references(query="   ", max_results=3)
        self.assertEqual(results_spaces, [])

    def test_stopwords_only_query_returns_empty(self):
        results = retrieve_references(query="the in on at and or", max_results=3)
        self.assertEqual(results, [])

    def test_determinism_across_repeated_calls(self):
        query = "retroactive reinterpretation via expanded context"
        first_run = [r.reference_id for r in retrieve_references(query=query, max_results=3)]
        for _ in range(5):
            repeated_run = [r.reference_id for r in retrieve_references(query=query, max_results=3)]
            self.assertEqual(first_run, repeated_run)


class TestSecurityAndIntegrityGate(unittest.TestCase):
    """Validates frozen component verification and tamper fail-closed behavior."""

    def test_invalid_archive_is_never_searched_or_returned(self):
        # Search for unique phrase present in invalid archive but not authoritative library
        results = retrieve_references(query="Saudi App", max_results=3)
        self.assertEqual(results, [])

    def test_tampered_library_fails_closed_before_retrieval(self):
        project_root = get_default_project_root()

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_root = Path(tmp_dir)

            # Copy frozen files and manifest into temp structure
            shutil.copy(project_root / "creator_agent_v1.md", temp_root / "creator_agent_v1.md")
            shutil.copy(project_root / "critic_agent_v1_4.md", temp_root / "critic_agent_v1_4.md")
            shutil.copy(project_root / AUTHORITATIVE_LIBRARY_FILENAME, temp_root / AUTHORITATIVE_LIBRARY_FILENAME)

            orch_dir = temp_root / "orchestrator"
            orch_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(project_root / "orchestrator" / "version_manifest.json", orch_dir / "version_manifest.json")

            # Verify clean temp setup passes first
            clean_res = retrieve_references(query="craft process proof", project_root=temp_root)
            self.assertTrue(len(clean_res) > 0)

            # Tamper the reference library in temp_root
            tampered_file = temp_root / AUTHORITATIVE_LIBRARY_FILENAME
            with open(tampered_file, "a", encoding="utf-8") as f:
                f.write("\n\n# TAMPERED UNVERIFIED CONTENT\n")

            # Must fail closed with IntegrityViolationError before retrieval
            with self.assertRaises(IntegrityViolationError):
                retrieve_references(query="craft process proof", project_root=temp_root)


class TestSurfaceSuppressionAndMechanismControls(unittest.TestCase):
    """
    Validates that surface-level overlap alone (props, brand names, characters,
    original scenarios) does NOT cause reference retrieval, while corresponding
    pure mechanism queries reliably retrieve the target reference.
    """

    def test_surface_monster_energy_fishing_does_not_retrieve_a1(self):
        # Surface query from A1 source execution
        results = retrieve_references("Monster Energy fishing", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertNotIn("A1", retrieved_ids)
        self.assertEqual(results, [])

    def test_mechanism_control_participant_substitution_retrieves_a1(self):
        # Corresponding pure mechanism query for A1
        results = retrieve_references("participant substitution recreational ritual", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertIn("A1", retrieved_ids)

    def test_surface_cats_pizza_does_not_retrieve_a6(self):
        # Surface query from A6 source execution
        results = retrieve_references("cats pizza", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertNotIn("A6", retrieved_ids)
        self.assertEqual(results, [])

    def test_mechanism_control_disgruntled_feedback_retrieves_a6(self):
        # Corresponding pure mechanism query for A6
        results = retrieve_references("disgruntled feedback non-human conspiracy", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertIn("A6", retrieved_ids)

        # Exact prompt query: "retroactive reinterpretation self-interested beneficiary"
        results_prompt = retrieve_references("retroactive reinterpretation self-interested beneficiary", max_results=3)
        retrieved_prompt_ids = [r.reference_id for r in results_prompt]
        self.assertIn("A6", retrieved_prompt_ids)

    def test_surface_superman_car_does_not_retrieve_a4(self):
        # Surface query from A4 source execution
        results = retrieve_references("Superman car", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertNotIn("A4", retrieved_ids)
        self.assertEqual(results, [])

    def test_mechanism_control_incamera_illusion_retrieves_a4(self):
        # Corresponding pure mechanism query for A4
        results = retrieve_references("in-camera illusion low-tech physical deconstruction", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertIn("A4", retrieved_ids)

        # Exact prompt query: "behind the scenes reinterpretation frame uncertainty"
        results_prompt = retrieve_references("behind the scenes reinterpretation frame uncertainty", max_results=3)
        retrieved_prompt_ids = [r.reference_id for r in results_prompt]
        self.assertIn("A4", retrieved_prompt_ids)

    def test_surface_lego_fashion_week_does_not_retrieve_b3(self):
        # Surface query from B3 source execution
        results = retrieve_references("Lego fashion week", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertNotIn("B3", retrieved_ids)
        self.assertEqual(results, [])

    def test_mechanism_control_cultural_infiltration_retrieves_b3(self):
        # Corresponding pure mechanism query for B3
        results = retrieve_references("high-status cultural infiltration ludicrous material craft", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertIn("B3", retrieved_ids)

    def test_surface_mrbeast_chocolate_does_not_retrieve_b5(self):
        # Surface query from B5 source execution
        results = retrieve_references("MrBeast chocolate", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertNotIn("B5", retrieved_ids)
        self.assertEqual(results, [])

    def test_mechanism_control_goliath_formulation_retrieves_b5(self):
        # Corresponding pure mechanism query for B5
        results = retrieve_references("goliath-benchmarked formulation quest dominant benchmark challenge", max_results=3)
        retrieved_ids = [r.reference_id for r in results]
        self.assertIn("B5", retrieved_ids)

    def test_accepted_new_reference_mechanisms_are_retrievable(self):
        controls = {
            "A8": "literalized behavioral hyperbole escalation chain",
            "A9": "third-party snowball bounded request inversion",
            "A10": "rule-bound environment progressive cringe reaction ladder",
            "A11": "disproportionate genre escalation low-stakes reality deflation",
            "A12": "public reality-rule overwrite shared physical delusion",
            "A13": "foreground anchor literal time-dilation parody",
            "A14": "meme-riff conversion funnel post-payoff creator CTA",
            "A15": "asymmetric ritual role reversal prankster out-pranked",
            "B7": "trojan-horse promotion narrative camouflage mystery identity",
            "C3": "open-ended stranger reaction sensory evaluation pause",
            "C4": "comment-driven self-testing transparent failed-attempt correction",
        }
        for reference_id, query in controls.items():
            with self.subTest(reference_id=reference_id):
                results = retrieve_references(query, max_results=3)
                self.assertIn(reference_id, [result.reference_id for result in results])

    def test_accepted_new_reference_surfaces_are_negative_only(self):
        controls = {
            "A8": "outfit shirt street fashion",
            "A9": "restaurant closing time bowls",
            "A10": "library headphones security guard",
            "A11": "Instagram passport disguise",
            "A12": "street interview car traffic",
            "A13": "pencil bedroom anime battle",
            "A14": "Uber Lyft cliff stunt",
            "A15": "Turkish ice cream cone vendor",
            "B7": "supermarket grocery musician song",
            "C3": "cookie street seller packaging",
            "C4": "drill shoe foot hammer",
        }
        for reference_id, query in controls.items():
            with self.subTest(reference_id=reference_id):
                results = retrieve_references(query, max_results=3)
                self.assertNotIn(reference_id, [result.reference_id for result in results])

    def test_rejected_source_packets_have_no_active_reference_ids(self):
        entries = parse_reference_library(get_default_project_root() / AUTHORITATIVE_LIBRARY_FILENAME)
        source_root = get_default_project_root() / "reference_sources"
        rejected = ("new-video-07", "new-video-08", "new-video-09b", "new-video-13a")
        for source_id in rejected:
            with self.subTest(source_id=source_id):
                source_text = (source_root / source_id / "evidence.md").read_text(encoding="utf-8")
                self.assertIn("DO NOT ADD — REDUNDANT", source_text)
                self.assertIn("Permanent reference ID: None", source_text)
        self.assertEqual(len(entries), 25)


class TestDirectIDNavigation(unittest.TestCase):
    """Validates direct Reference ID lookup behavior."""

    def test_direct_id_a6_bypasses_scoring(self):
        results = retrieve_references("A6", max_results=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].reference_id, "A6")

    def test_direct_id_b1_bypasses_scoring(self):
        results = retrieve_references("B1", max_results=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].reference_id, "B1")

    def test_direct_id_c1_bypasses_scoring(self):
        results = retrieve_references("C1", max_results=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].reference_id, "C1")

    def test_direct_id_case_insensitive(self):
        results_lower = retrieve_references("a6", max_results=1)
        self.assertEqual(len(results_lower), 1)
        self.assertEqual(results_lower[0].reference_id, "A6")

        results_b1 = retrieve_references("b1", max_results=1)
        self.assertEqual(len(results_b1), 1)
        self.assertEqual(results_b1[0].reference_id, "B1")


if __name__ == "__main__":
    unittest.main()
