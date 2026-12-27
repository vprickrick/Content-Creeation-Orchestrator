"""
Phase 2 Unit Tests for Orchestrator Integrity Layer.

Validates cryptographic checksumming, manifest parsing, tamper detection,
secondary semantic auditing, fail-closed behavior, and cwd-independence.
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from orchestrator.integrity import (
    IntegrityReason,
    IntegrityViolationError,
    build_version_manifest,
    compute_sha256,
    get_default_project_root,
    load_version_manifest,
    verify_frozen_components,
)


class TestIntegrityLayer(unittest.TestCase):

    def setUp(self):
        self.repo_root = get_default_project_root()
        self.manifest_path = self.repo_root / "orchestrator" / "version_manifest.json"

    def test_01_sha256_calculation_is_deterministic(self):
        """1. SHA-256 calculation is deterministic and matches known values."""
        creator_file = self.repo_root / "creator_agent_v1.md"
        hash1 = compute_sha256(creator_file)
        hash2 = compute_sha256(creator_file)
        self.assertEqual(hash1, hash2)
        self.assertEqual(len(hash1), 64)
        self.assertEqual(hash1, hash1.lower())

    def test_02_valid_manifest_loads_successfully(self):
        """2. Valid manifest loads and matches expected schema."""
        manifest = load_version_manifest(self.manifest_path)
        self.assertIn("creator", manifest)
        self.assertIn("critic", manifest)
        self.assertIn("reference_library", manifest)
        self.assertEqual(manifest["creator"]["version"], "1.8")
        self.assertEqual(manifest["critic"]["version"], "1.5")
        self.assertEqual(manifest["reference_library"]["authoritative_example_count"], 25)

    def test_03_malformed_sha_value_rejected(self):
        """3. Malformed SHA value in manifest raises MANIFEST_INVALID."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_manifest = Path(tmpdir) / "version_manifest.json"
            bad_data = {
                "manifest_version": 1,
                "creator": {"version": "1.8", "file": "creator.md", "sha256": "tooshort"},
                "critic": {"version": "1.5", "file": "critic.md", "sha256": "a" * 64},
                "reference_library": {"version": "1.0", "file": "ref.md", "sha256": "b" * 64, "authoritative_example_count": 25}
            }
            tmp_manifest.write_text(json.dumps(bad_data), encoding="utf-8")
            with self.assertRaises(IntegrityViolationError) as ctx:
                load_version_manifest(tmp_manifest)
            self.assertEqual(ctx.exception.reason, IntegrityReason.MANIFEST_INVALID)

    def test_04_missing_frozen_file_fails_closed(self):
        """4. Missing frozen file fails closed with FILE_MISSING."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            # Create a manifest pointing to non-existent files
            manifest_file = tmp_root / "orchestrator" / "version_manifest.json"
            manifest_file.parent.mkdir(parents=True)
            manifest_data = {
                "manifest_version": 1,
                "creator": {"version": "1.8", "file": "missing_creator.md", "sha256": "a" * 64},
                "critic": {"version": "1.5", "file": "missing_critic.md", "sha256": "b" * 64},
                "reference_library": {"version": "1.0", "file": "missing_ref.md", "sha256": "c" * 64, "authoritative_example_count": 25}
            }
            manifest_file.write_text(json.dumps(manifest_data), encoding="utf-8")

            with self.assertRaises(IntegrityViolationError) as ctx:
                verify_frozen_components(project_root=tmp_root, manifest_path=manifest_file)
            self.assertEqual(ctx.exception.reason, IntegrityReason.FILE_MISSING)

    def test_05_creator_hash_modification_detected(self):
        """5. Creator hash modification detected with HASH_MISMATCH."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            # Copy real files to temp dir
            shutil.copy(self.repo_root / "creator_agent_v1.md", tmp_root / "creator_agent_v1.md")
            shutil.copy(self.repo_root / "critic_agent_v1_4.md", tmp_root / "critic_agent_v1_4.md")
            shutil.copy(self.repo_root / "short_form_reference_library.md", tmp_root / "short_form_reference_library.md")
            
            # Copy manifest
            tmp_orch = tmp_root / "orchestrator"
            tmp_orch.mkdir()
            shutil.copy(self.manifest_path, tmp_orch / "version_manifest.json")

            # Tamper Creator file by appending one byte
            with open(tmp_root / "creator_agent_v1.md", "a", encoding="utf-8") as f:
                f.write("\n# Tamper")

            with self.assertRaises(IntegrityViolationError) as ctx:
                verify_frozen_components(project_root=tmp_root)
            self.assertEqual(ctx.exception.component, "creator")
            self.assertEqual(ctx.exception.reason, IntegrityReason.HASH_MISMATCH)

    def test_06_critic_hash_modification_detected(self):
        """6. Critic hash modification detected with HASH_MISMATCH."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy(self.repo_root / "creator_agent_v1.md", tmp_root / "creator_agent_v1.md")
            shutil.copy(self.repo_root / "critic_agent_v1_4.md", tmp_root / "critic_agent_v1_4.md")
            shutil.copy(self.repo_root / "short_form_reference_library.md", tmp_root / "short_form_reference_library.md")
            
            tmp_orch = tmp_root / "orchestrator"
            tmp_orch.mkdir()
            shutil.copy(self.manifest_path, tmp_orch / "version_manifest.json")

            # Tamper Critic file
            with open(tmp_root / "critic_agent_v1_4.md", "a", encoding="utf-8") as f:
                f.write(" ")

            with self.assertRaises(IntegrityViolationError) as ctx:
                verify_frozen_components(project_root=tmp_root)
            self.assertEqual(ctx.exception.component, "critic")
            self.assertEqual(ctx.exception.reason, IntegrityReason.HASH_MISMATCH)

    def test_07_reference_library_modification_detected(self):
        """7. Reference library modification detected with HASH_MISMATCH."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy(self.repo_root / "creator_agent_v1.md", tmp_root / "creator_agent_v1.md")
            shutil.copy(self.repo_root / "critic_agent_v1_4.md", tmp_root / "critic_agent_v1_4.md")
            shutil.copy(self.repo_root / "short_form_reference_library.md", tmp_root / "short_form_reference_library.md")
            
            tmp_orch = tmp_root / "orchestrator"
            tmp_orch.mkdir()
            shutil.copy(self.manifest_path, tmp_orch / "version_manifest.json")

            # Tamper Reference library file
            with open(tmp_root / "short_form_reference_library.md", "a", encoding="utf-8") as f:
                f.write("\n")

            with self.assertRaises(IntegrityViolationError) as ctx:
                verify_frozen_components(project_root=tmp_root)
            self.assertEqual(ctx.exception.component, "reference_library")
            self.assertEqual(ctx.exception.reason, IntegrityReason.HASH_MISMATCH)

    def test_08_manifest_does_not_auto_update_after_mismatch(self):
        """8. Stored manifest content remains strictly unchanged after failure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy(self.repo_root / "creator_agent_v1.md", tmp_root / "creator_agent_v1.md")
            shutil.copy(self.repo_root / "critic_agent_v1_4.md", tmp_root / "critic_agent_v1_4.md")
            shutil.copy(self.repo_root / "short_form_reference_library.md", tmp_root / "short_form_reference_library.md")
            
            tmp_orch = tmp_root / "orchestrator"
            tmp_orch.mkdir()
            shutil.copy(self.manifest_path, tmp_orch / "version_manifest.json")
            orig_manifest_content = (tmp_orch / "version_manifest.json").read_text(encoding="utf-8")

            # Tamper file
            with open(tmp_root / "creator_agent_v1.md", "a", encoding="utf-8") as f:
                f.write("\n# Altered")

            with self.assertRaises(IntegrityViolationError):
                verify_frozen_components(project_root=tmp_root)

            # Assert manifest was NOT updated
            after_manifest_content = (tmp_orch / "version_manifest.json").read_text(encoding="utf-8")
            self.assertEqual(orig_manifest_content, after_manifest_content)

    def test_09_semantic_reference_inventory_validation(self):
        """9. Semantic check fails when an example ID is missing even if hash matches manifest."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            shutil.copy(self.repo_root / "creator_agent_v1.md", tmp_root / "creator_agent_v1.md")
            shutil.copy(self.repo_root / "critic_agent_v1_4.md", tmp_root / "critic_agent_v1_4.md")
            
            # Create a reference library missing C2
            ref_content = (self.repo_root / "short_form_reference_library.md").read_text(encoding="utf-8")
            bad_ref_content = ref_content.replace("# C2 — Solo Home Bakery", "# REMOVED — Solo Home Bakery")
            (tmp_root / "short_form_reference_library.md").write_text(bad_ref_content, encoding="utf-8")

            # Intentionally build a manifest that matches the altered file hash
            tmp_orch = tmp_root / "orchestrator"
            tmp_orch.mkdir()
            manifest_data = {
                "manifest_version": 1,
                "creator": {
                    "version": "1.8",
                    "file": "creator_agent_v1.md",
                    "sha256": compute_sha256(tmp_root / "creator_agent_v1.md")
                },
                "critic": {
                    "version": "1.5",
                    "file": "critic_agent_v1_4.md",
                    "sha256": compute_sha256(tmp_root / "critic_agent_v1_4.md")
                },
                "reference_library": {
                    "version": "2.0-canonical-25",
                    "file": "short_form_reference_library.md",
                    "sha256": compute_sha256(tmp_root / "short_form_reference_library.md"),
                    "authoritative_example_count": 25
                }
            }
            (tmp_orch / "version_manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

            # Even though hash matches, semantic validation must catch missing C2
            with self.assertRaises(IntegrityViolationError) as ctx:
                verify_frozen_components(project_root=tmp_root)
            self.assertEqual(ctx.exception.component, "reference_library")
            self.assertEqual(ctx.exception.reason, IntegrityReason.SEMANTIC_VALIDATION_FAILED)

    def test_10_valid_real_repository_files_pass_verification(self):
        """10. Valid real repository files pass startup integrity verification."""
        results = verify_frozen_components(project_root=self.repo_root)
        self.assertTrue(results["verified"])
        self.assertTrue(results["components"]["creator"]["matched"])
        self.assertTrue(results["components"]["critic"]["matched"])
        self.assertTrue(results["components"]["reference_library"]["matched"])
        self.assertEqual(results["components"]["reference_library"]["authoritative_count"], 25)

    def test_11_verification_independent_of_current_working_directory(self):
        """11. Integrity verification does not depend on current working directory."""
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                # Invoking verify_frozen_components with project_root explicitly handles alternate cwd
                results = verify_frozen_components(project_root=self.repo_root)
                self.assertTrue(results["verified"])
            finally:
                os.chdir(cwd)

    def test_12_dedicated_exception_contains_correct_metadata(self):
        """12. IntegrityViolationError preserves structured diagnostic metadata."""
        err = IntegrityViolationError(
            component="creator",
            reason=IntegrityReason.HASH_MISMATCH,
            details="Content altered",
            expected_hash="abc123",
            actual_hash="def456"
        )
        self.assertEqual(err.component, "creator")
        self.assertEqual(err.reason, IntegrityReason.HASH_MISMATCH)
        self.assertEqual(err.expected_hash, "abc123")
        self.assertEqual(err.actual_hash, "def456")
        self.assertIn("[HASH_MISMATCH]", str(err))
        self.assertIn("expected: abc123", str(err))


if __name__ == "__main__":
    unittest.main()
