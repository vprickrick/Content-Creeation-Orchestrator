"""
Cryptographic frozen-file integrity verification for Short-Form Content Orchestrator V1.

Ensures that Creator Agent V1.8, Critic Agent V1.5, and the Authoritative
25-example Reference Library match their approved SHA-256 cryptographic hashes
and semantic invariants before any orchestration execution is permitted.
"""

from __future__ import annotations

import hashlib
import json
import re
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union


# Constants & enums

HASH_REGEX = re.compile(r"^[a-f0-9]{64}$")
AUTHORITATIVE_REFERENCE_IDS: Set[str] = {
    "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9",
    "A10", "A11", "A12", "A13", "A14", "A15",
    "B1", "B2", "B3", "B5", "B6", "B7",
    "C1", "C2", "C3", "C4"
}
EXPECTED_EXAMPLE_COUNT: int = 25


class IntegrityReason(str, Enum):
    HASH_MISMATCH = "HASH_MISMATCH"
    FILE_MISSING = "FILE_MISSING"
    MANIFEST_INVALID = "MANIFEST_INVALID"
    SEMANTIC_VALIDATION_FAILED = "SEMANTIC_VALIDATION_FAILED"


# Dedicated exception

class IntegrityViolationError(Exception):
    """
    Dedicated exception raised when a frozen component or manifest fails
    cryptographic verification or semantic structural invariant checks.
    """

    def __init__(
        self,
        component: str,
        reason: IntegrityReason,
        details: str,
        expected_hash: Optional[str] = None,
        actual_hash: Optional[str] = None,
    ):
        self.component = component
        self.reason = reason
        self.details = details
        self.expected_hash = expected_hash
        self.actual_hash = actual_hash
        msg = f"[{self.reason.value}] Component '{self.component}' failed integrity check: {self.details}"
        if expected_hash or actual_hash:
            msg += f" (expected: {expected_hash}, actual: {actual_hash})"
        super().__init__(msg)


# Core path & hash functions

def get_default_project_root() -> Path:
    """Resolve repository root robustly relative to this module location."""
    return Path(__file__).resolve().parent.parent


def compute_sha256(file_path: Union[str, Path]) -> str:
    """
    Compute canonical lowercase hexadecimal SHA-256 hash of a file on disk.
    Reads in 64KB chunks to handle arbitrary file sizes efficiently.
    """
    p = Path(file_path)
    if not p.is_file():
        raise IntegrityViolationError(
            component=p.name,
            reason=IntegrityReason.FILE_MISSING,
            details=f"File not found or not a regular file: {p}"
        )
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            while chunk := f.read(65536):
                h.update(chunk)
    except Exception as e:
        raise IntegrityViolationError(
            component=p.name,
            reason=IntegrityReason.FILE_MISSING,
            details=f"Failed to read file '{p}': {e}"
        )
    return h.hexdigest().lower()


# Manifest loading & validation

def load_version_manifest(manifest_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Load and validate version manifest structure.
    Fails closed if the manifest is missing, malformed, or contains invalid hashes.
    """
    p = Path(manifest_path) if manifest_path else get_default_project_root() / "orchestrator" / "version_manifest.json"
    if not p.is_file():
        raise IntegrityViolationError(
            component="manifest",
            reason=IntegrityReason.MANIFEST_INVALID,
            details=f"Version manifest file not found: {p}"
        )

    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        raise IntegrityViolationError(
            component="manifest",
            reason=IntegrityReason.MANIFEST_INVALID,
            details=f"Malformed JSON in manifest '{p}': {e}"
        )

    if not isinstance(data, dict):
        raise IntegrityViolationError(
            component="manifest",
            reason=IntegrityReason.MANIFEST_INVALID,
            details="Manifest root must be a JSON object."
        )

    for comp in ("creator", "critic", "reference_library"):
        if comp not in data or not isinstance(data[comp], dict):
            raise IntegrityViolationError(
                component="manifest",
                reason=IntegrityReason.MANIFEST_INVALID,
                details=f"Missing required component section: '{comp}'"
            )
        comp_data = data[comp]
        for req_field in ("version", "file", "sha256"):
            if req_field not in comp_data or not isinstance(comp_data[req_field], str):
                raise IntegrityViolationError(
                    component="manifest",
                    reason=IntegrityReason.MANIFEST_INVALID,
                    details=f"Component '{comp}' missing valid string field: '{req_field}'"
                )
        sha = comp_data["sha256"].lower()
        if not HASH_REGEX.match(sha):
            raise IntegrityViolationError(
                component="manifest",
                reason=IntegrityReason.MANIFEST_INVALID,
                details=f"Component '{comp}' has invalid SHA-256 format: '{sha}'"
            )

    ref_data = data["reference_library"]
    if "authoritative_example_count" not in ref_data or ref_data["authoritative_example_count"] != EXPECTED_EXAMPLE_COUNT:
        raise IntegrityViolationError(
            component="manifest",
            reason=IntegrityReason.MANIFEST_INVALID,
            details=f"reference_library authoritative_example_count must equal {EXPECTED_EXAMPLE_COUNT}"
        )

    return data


# Secondary semantic auditing

def check_creator_semantic(file_path: Path) -> None:
    """Verify Creator Agent file contains expected V1.8 version declaration."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as e:
        raise IntegrityViolationError(
            component="creator",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details=f"Could not read Creator file: {e}"
        )
    if "# CREATOR AGENT V1.8" not in content:
        raise IntegrityViolationError(
            component="creator",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details="Creator file missing expected '# CREATOR AGENT V1.8' identity header."
        )


def check_critic_semantic(file_path: Path) -> None:
    """Verify Critic Agent file contains expected V1.5 version declaration."""
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as e:
        raise IntegrityViolationError(
            component="critic",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details=f"Could not read Critic file: {e}"
        )
    if "# CRITIC AGENT V1.5" not in content:
        raise IntegrityViolationError(
            component="critic",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details="Critic file missing expected '# CRITIC AGENT V1.5' identity header."
        )


def check_reference_library_semantic(file_path: Path) -> int:
    """
    Verify reference library contains exactly the 25 authoritative examples
    with required '# [ID] —' structure, matching AUTHORITATIVE_REFERENCE_IDS.
    """
    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as e:
        raise IntegrityViolationError(
            component="reference_library",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details=f"Could not read reference library file: {e}"
        )

    # Match primary example section headings: '# A1 —', '# B5 —', etc.
    pattern = re.compile(r"^#\s+([A-C]\d+)\s+—", re.MULTILINE)
    found_ids = set(pattern.findall(content))

    if found_ids != AUTHORITATIVE_REFERENCE_IDS:
        missing = sorted(list(AUTHORITATIVE_REFERENCE_IDS - found_ids))
        unexpected = sorted(list(found_ids - AUTHORITATIVE_REFERENCE_IDS))
        raise IntegrityViolationError(
            component="reference_library",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details=f"Reference inventory mismatch. Missing: {missing}, Unexpected: {unexpected}"
        )

    if len(found_ids) != EXPECTED_EXAMPLE_COUNT:
        raise IntegrityViolationError(
            component="reference_library",
            reason=IntegrityReason.SEMANTIC_VALIDATION_FAILED,
            details=f"Expected {EXPECTED_EXAMPLE_COUNT} examples, found {len(found_ids)}"
        )

    return len(found_ids)


# Startup verification (read-only)

def verify_frozen_components(
    project_root: Optional[Union[str, Path]] = None,
    manifest_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Startup integrity verification gate.
    Reads the manifest and compares cryptographic SHA-256 hashes and semantic
    invariants against current disk files.
    NEVER regenerates or mutates the manifest.
    """
    root = Path(project_root) if project_root else get_default_project_root()
    manifest = load_version_manifest(manifest_path if manifest_path else root / "orchestrator" / "version_manifest.json")

    results: Dict[str, Any] = {
        "verified": False,
        "components": {}
    }

    # 1. Creator Verification
    creator_entry = manifest["creator"]
    creator_path = root / creator_entry["file"]
    if not creator_path.is_file():
        raise IntegrityViolationError(
            component="creator",
            reason=IntegrityReason.FILE_MISSING,
            details=f"Creator file missing at: {creator_path}"
        )
    actual_creator_hash = compute_sha256(creator_path)
    expected_creator_hash = creator_entry["sha256"].lower()
    if actual_creator_hash != expected_creator_hash:
        raise IntegrityViolationError(
            component="creator",
            reason=IntegrityReason.HASH_MISMATCH,
            details="Cryptographic hash mismatch in Creator Agent.",
            expected_hash=expected_creator_hash,
            actual_hash=actual_creator_hash
        )
    check_creator_semantic(creator_path)
    results["components"]["creator"] = {
        "file": creator_entry["file"],
        "version": creator_entry["version"],
        "sha256": actual_creator_hash,
        "matched": True
    }

    # 2. Critic Verification
    critic_entry = manifest["critic"]
    critic_path = root / critic_entry["file"]
    if not critic_path.is_file():
        raise IntegrityViolationError(
            component="critic",
            reason=IntegrityReason.FILE_MISSING,
            details=f"Critic file missing at: {critic_path}"
        )
    actual_critic_hash = compute_sha256(critic_path)
    expected_critic_hash = critic_entry["sha256"].lower()
    if actual_critic_hash != expected_critic_hash:
        raise IntegrityViolationError(
            component="critic",
            reason=IntegrityReason.HASH_MISMATCH,
            details="Cryptographic hash mismatch in Critic Agent.",
            expected_hash=expected_critic_hash,
            actual_hash=actual_critic_hash
        )
    check_critic_semantic(critic_path)
    results["components"]["critic"] = {
        "file": critic_entry["file"],
        "version": critic_entry["version"],
        "sha256": actual_critic_hash,
        "matched": True
    }

    # 3. Reference Library Verification
    ref_entry = manifest["reference_library"]
    ref_path = root / ref_entry["file"]
    if not ref_path.is_file():
        raise IntegrityViolationError(
            component="reference_library",
            reason=IntegrityReason.FILE_MISSING,
            details=f"Reference library file missing at: {ref_path}"
        )
    actual_ref_hash = compute_sha256(ref_path)
    expected_ref_hash = ref_entry["sha256"].lower()
    if actual_ref_hash != expected_ref_hash:
        raise IntegrityViolationError(
            component="reference_library",
            reason=IntegrityReason.HASH_MISMATCH,
            details="Cryptographic hash mismatch in Reference Library.",
            expected_hash=expected_ref_hash,
            actual_hash=actual_ref_hash
        )
    ref_count = check_reference_library_semantic(ref_path)
    results["components"]["reference_library"] = {
        "file": ref_entry["file"],
        "version": ref_entry["version"],
        "sha256": actual_ref_hash,
        "authoritative_count": ref_count,
        "matched": True
    }

    results["verified"] = True
    return results


# Explicit manifest initialization (maintenance only)

def build_version_manifest(
    project_root: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Explicit development/maintenance operation to build or refresh the manifest
    from current disk files.
    NEVER called implicitly by verification or runtime startup.
    """
    root = Path(project_root) if project_root else get_default_project_root()
    out = Path(output_path) if output_path else root / "orchestrator" / "version_manifest.json"

    creator_file = "creator_agent_v1.md"
    critic_file = "critic_agent_v1_4.md"
    ref_file = "short_form_reference_library.md"

    creator_path = root / creator_file
    critic_path = root / critic_file
    ref_path = root / ref_file

    check_creator_semantic(creator_path)
    check_critic_semantic(critic_path)
    count = check_reference_library_semantic(ref_path)

    manifest_data = {
        "manifest_version": 1,
        "creator": {
            "version": "1.8",
            "file": creator_file,
            "sha256": compute_sha256(creator_path)
        },
        "critic": {
            "version": "1.5",
            "file": critic_file,
            "sha256": compute_sha256(critic_path)
        },
        "reference_library": {
            "version": "2.0-canonical-25",
            "file": ref_file,
            "sha256": compute_sha256(ref_path),
            "authoritative_example_count": count
        }
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return manifest_data
