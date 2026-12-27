"""
Reference library retrieval layer for Short-Form Content Orchestrator V1.

Extracts stored abstract mechanisms and forbidden surface elements from the
authoritative canonical reference library (short_form_reference_library.md).

Safety and Integrity Rules:
- Never reads or parses the invalid archive (short_form_reference_library_INVALID_ARCHIVE.md).
- Production retrieval calls verify_frozen_components() first and fails closed.
- Stored mechanisms and forbidden surface elements are copied directly from the
  authoritative library without rewriting or fabricating new abstractions.
- Raw video transcripts, anchors, and source stories are never passed downstream.
- Deterministic, lexical/token-based mechanism index search. Max results hard-capped at 3.
- No network, LLM, embedding, or external API dependencies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from orchestrator.integrity import (
    AUTHORITATIVE_REFERENCE_IDS,
    IntegrityViolationError,
    get_default_project_root,
    verify_frozen_components,
)
from orchestrator.models import (
    LockedCategory,
    RequestedCategory,
    RetrievedReference,
)

# Authoritative Filenames
AUTHORITATIVE_LIBRARY_FILENAME: str = "short_form_reference_library.md"
INVALID_ARCHIVE_FILENAME: str = "short_form_reference_library_INVALID_ARCHIVE.md"

# Authoritative reference IDs are owned by the integrity layer.
EXPECTED_REFERENCE_IDS: Set[str] = set(AUTHORITATIVE_REFERENCE_IDS)
EXPECTED_EXAMPLE_COUNT: int = len(EXPECTED_REFERENCE_IDS)

CANONICAL_FIELDS: Tuple[str, ...] = (
    "Literal Summary",
    "Universal Entry",
    "Primary Engine",
    "Core Mechanism",
    "Structural Architecture",
    "Viewer Expectation / Information Progression",
    "Active Amplifiers",
    "Visual Mechanism",
    "Audio / Editing Mechanism",
    "Proof Mechanism",
    "Payoff",
    "WHY THIS WORKS",
    "V1 Element Scorecard",
    "Strongest Elements",
    "Transferable Principles",
    "CRITIC USE",
    "Best Retrieval Signals",
    "Do Not Copy",
    "Surface-Negative Signals",
)

# Hard Caps
MIN_RETRIEVAL_RESULTS: int = 1
MAX_RETRIEVAL_RESULTS: int = 3
MIN_SCORE_THRESHOLD: float = 15.0

# Stopwords for lexical tokenization (low-information connector words only)
_STOPWORDS: Set[str] = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by",
    "as", "is", "it", "and", "or", "from", "about", "into", "through", "after",
    "how", "what", "which", "who", "when", "where", "why", "video", "content"
}


# Internal reference entry model

@dataclass(frozen=True)
class ReferenceEntry:
    """
    Internal structured representation of an authoritative reference entry.
    All fields are directly parsed from stored library sections.
    """
    reference_id: str
    title: str
    category: str
    category_architecture: str
    abstract_mechanism: str
    forbidden_surface_elements: Tuple[str, ...]
    mechanism_index_tags: Tuple[str, ...]
    mechanism_index_sections: Tuple[str, ...]
    mechanism_title: str
    structural_architecture: str
    why_this_works: str
    strongest_elements: Tuple[str, ...]
    critic_use: str

    def to_retrieved_reference(self) -> RetrievedReference:
        """Converts to public Phase 1 model, stripping all internal metadata."""
        return RetrievedReference(
            reference_id=self.reference_id,
            authoritative_abstract_mechanism=self.abstract_mechanism,
            forbidden_surface_elements=list(self.forbidden_surface_elements),
            structural_architecture=self.structural_architecture,
            why_this_works=self.why_this_works,
            strongest_elements=list(self.strongest_elements),
            critic_use=self.critic_use,
        )


# Low-level parser (pure & isolated)

def parse_reference_library(library_path: Union[str, Path]) -> Dict[str, ReferenceEntry]:
    """
    Pure parser that reads the canonical authoritative reference library and
    extracts all registered entries.

    Fails closed (raises ValueError) if:
    - Path points to the invalid archive.
    - Any registered ID is missing.
    - Any duplicate or unexpected ID is encountered.
    - Any canonical field is missing or empty.
    - Best Retrieval Signals, Do Not Copy, or Surface-Negative Signals has no bullets.
    """
    path = Path(library_path)

    # Explicitly prohibit invalid archive before touching disk
    if "INVALID_ARCHIVE" in path.name.upper() or path.name == INVALID_ARCHIVE_FILENAME:
        raise ValueError(
            f"Prohibited file access: '{path.name}' is an invalid archive and must never be parsed or searched."
        )

    if not path.is_file():
        raise FileNotFoundError(f"Reference library file not found: {path}")

    content = path.read_text(encoding="utf-8")

    # Parse individual entries
    entry_matches = list(re.finditer(r'^#\s+([A-C]\d+)\s+[\u2014-]\s+(.*)$', content, re.MULTILINE))
    parsed_entries: Dict[str, ReferenceEntry] = {}

    for i, match in enumerate(entry_matches):
        ref_id = match.group(1).strip()
        title = match.group(2).strip()

        if ref_id not in EXPECTED_REFERENCE_IDS:
            raise ValueError(f"Encountered unexpected reference ID '{ref_id}' in library.")
        if ref_id in parsed_entries:
            raise ValueError(f"Encountered duplicate reference ID '{ref_id}' in library.")

        start_pos = match.start()
        end_pos = entry_matches[i + 1].start() if i + 1 < len(entry_matches) else len(content)
        entry_body = content[start_pos:end_pos]

        section_matches = list(re.finditer(r'^##\s+(.+?)\s*\n(.*?)(?=^##\s+|\Z)', entry_body, re.MULTILINE | re.DOTALL))
        sections: Dict[str, str] = {}
        for section_match in section_matches:
            section_name = section_match.group(1).strip()
            if section_name in sections:
                raise ValueError(f"Entry '{ref_id}' has duplicate canonical field '{section_name}'.")
            sections[section_name] = section_match.group(2).strip()

        missing_fields = [field for field in CANONICAL_FIELDS if not sections.get(field, "").strip()]
        unexpected_fields = sorted(set(sections) - set(CANONICAL_FIELDS))
        if missing_fields or unexpected_fields:
            raise ValueError(
                f"Entry '{ref_id}' canonical schema invalid. "
                f"Missing fields: {missing_fields}, Unexpected fields: {unexpected_fields}"
            )

        def _section_bullets(field_name: str) -> List[str]:
            values = [
                line.strip()[2:].strip()
                for line in sections[field_name].splitlines()
                if line.strip().startswith("- ")
            ]
            if not values:
                raise ValueError(f"Entry '{ref_id}' field '{field_name}' has no bullet points.")
            return values

        retrieval_signals = _section_bullets("Best Retrieval Signals")
        do_not_copy = _section_bullets("Do Not Copy")
        surface_negative = _section_bullets("Surface-Negative Signals")
        strongest_elements = _section_bullets("Strongest Elements")
        forbidden_surface = list(dict.fromkeys(do_not_copy + surface_negative))

        arch_line = sections["Structural Architecture"].splitlines()[0].strip()
        abstract_mechanism = sections["Transferable Principles"]
        mechanism_title = sections["Core Mechanism"].splitlines()[0].strip().strip("*.")

        category = ref_id[0]
        if category not in {"A", "B", "C"}:
            raise ValueError(f"Entry '{ref_id}' has invalid category '{category}'.")

        parsed_entries[ref_id] = ReferenceEntry(
            reference_id=ref_id,
            title=title,
            category=category,
            category_architecture=arch_line,
            abstract_mechanism=abstract_mechanism,
            forbidden_surface_elements=tuple(forbidden_surface),
            mechanism_index_tags=tuple(retrieval_signals),
            mechanism_index_sections=(f"Category {category}",),
            mechanism_title=mechanism_title,
            structural_architecture=sections["Structural Architecture"],
            why_this_works=sections["WHY THIS WORKS"],
            strongest_elements=tuple(strongest_elements),
            critic_use=sections["CRITIC USE"],
        )

    # Validate complete set of IDs
    parsed_ids = set(parsed_entries.keys())
    if parsed_ids != EXPECTED_REFERENCE_IDS:
        missing = EXPECTED_REFERENCE_IDS - parsed_ids
        unexpected = parsed_ids - EXPECTED_REFERENCE_IDS
        raise ValueError(
            f"Reference library validation failed. Missing IDs: {missing}, Unexpected IDs: {unexpected}"
        )

    if len(parsed_entries) != EXPECTED_EXAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_EXAMPLE_COUNT} entries, found {len(parsed_entries)}"
        )

    return parsed_entries


# Deterministic lexical matching & search

def _clean_tokens(text: str) -> List[str]:
    """Extracts normalized alphanumeric word tokens excluding low-information stopwords."""
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
    return [w for w in cleaned.split() if w and w not in _STOPWORDS and len(w) > 1]


def _normalize_phrase(text: str) -> str:
    """Normalizes whitespace and casing for exact phrase matching."""
    cleaned = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
    return " ".join(cleaned.split())


def _normalize_category_filter(category: Optional[Union[str, RequestedCategory, LockedCategory]]) -> Optional[str]:
    """Normalizes category filter input to 'A', 'B', 'C', or None."""
    if category is None:
        return None
    if hasattr(category, "value"):
        category = category.value
    if isinstance(category, str):
        cat_str = category.strip().upper()
        if cat_str.startswith("CATEGORY "):
            cat_str = cat_str[len("CATEGORY "):].strip()
        if cat_str in {"AUTO", "UNLOCKED", "ALL", ""}:
            return None
        if cat_str in {"A", "B", "C"}:
            return cat_str
        raise ValueError(f"Invalid category filter: '{category}'. Expected 'A', 'B', 'C', or None.")
    raise ValueError(f"Invalid category filter type: {type(category).__name__}. Expected string or enum.")


def score_reference_entry(query: str, entry: ReferenceEntry) -> float:
    """
    Computes a deterministic relevance score for a reference entry against a query.
    Matches only against stored mechanism metadata:
    - Exact Reference ID match (e.g. 'A6')
    - Stored Mechanism Index tags and category headings
    - Stored Mechanism title (italicized heading)
    - Stored Category Architecture line
    - Stored Abstract Mechanism text body

    Does NOT match on raw video transcripts or fabricated concepts.
    Returns 0.0 if no meaningful match is found.
    """
    query_stripped = query.strip()
    if not query_stripped:
        return 0.0

    # Exact Reference ID lookup (e.g. query is "A6" or "B1")
    if query_stripped.upper() in EXPECTED_REFERENCE_IDS:
        return 1000.0 if entry.reference_id == query_stripped.upper() else 0.0

    q_tokens = _clean_tokens(query_stripped)
    if not q_tokens:
        return 0.0

    # If query contains the entry ID as a standalone token
    if entry.reference_id.lower() in q_tokens:
        return 500.0

    q_phrase = _normalize_phrase(query_stripped)

    # Stored mechanism-level searchable fields ONLY
    # Example/source title, transcripts, summaries, and surface execution are strictly excluded (weight 0).
    tags_text = " ".join(entry.mechanism_index_tags)
    tags_norm = _normalize_phrase(tags_text)

    sections_text = " ".join(entry.mechanism_index_sections)
    sections_norm = _normalize_phrase(sections_text)

    mech_title_norm = _normalize_phrase(entry.mechanism_title)
    arch_norm = _normalize_phrase(entry.category_architecture)
    body_norm = _normalize_phrase(entry.abstract_mechanism)

    score = 0.0

    # 1. Exact Phrase Overlap (Mechanism fields only)
    if len(q_tokens) >= 2:
        if q_phrase in tags_norm:
            score += 60.0
        if q_phrase in sections_norm:
            score += 45.0
        if q_phrase in mech_title_norm:
            score += 50.0
        if q_phrase in arch_norm:
            score += 40.0
        if q_phrase in body_norm:
            score += 25.0

    # 2. Token Overlap (Mechanism fields only)
    tag_tokens = set(_clean_tokens(tags_text))
    sec_tokens = set(_clean_tokens(sections_text))
    mech_title_tokens = set(_clean_tokens(entry.mechanism_title))
    arch_tokens = set(_clean_tokens(entry.category_architecture))
    body_tokens = set(_clean_tokens(entry.abstract_mechanism))

    matched_tokens = 0
    high_signal_matches = 0
    for qt in q_tokens:
        token_score = 0.0
        if qt in tag_tokens:
            token_score = max(token_score, 15.0)
            high_signal_matches += 1
        if qt in sec_tokens:
            token_score = max(token_score, 12.0)
        if qt in mech_title_tokens:
            token_score = max(token_score, 12.0)
        if qt in arch_tokens:
            token_score = max(token_score, 10.0)
        if qt in body_tokens:
            token_score = max(token_score, 3.0)

        if token_score > 0.0:
            matched_tokens += 1
            score += token_score

    # Broad words in long mechanism prose may refine a match, but they may not
    # create one. At least one canonical retrieval signal or architecture token
    # must match before an entry is eligible.
    if high_signal_matches == 0:
        return 0.0
    if len(q_tokens) >= 3 and high_signal_matches < 2:
        return 0.0

    # Multi-token queries require sufficient coverage unless strong phrase match occurred
    if len(q_tokens) >= 3 and matched_tokens < 2 and score < 40.0:
        return 0.0

    return score


def search_entries(
    query: str,
    entries: Dict[str, ReferenceEntry],
    category: Optional[Union[str, RequestedCategory, LockedCategory]] = None,
    max_results: int = MAX_RETRIEVAL_RESULTS,
) -> List[RetrievedReference]:
    """
    Deterministically searches parsed reference entries against query and optional category filter.

    Enforces:
    - max_results between 1 and 3.
    - Category filtering strictly before final ranking (A-only query cannot return B/C).
    - Minimum score threshold (returns [] rather than forcing weak matches).
    - Deterministic tie-breaking: score descending, then reference_id ascending.
    """
    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise ValueError(f"max_results must be an integer, got: {type(max_results).__name__}")
    if max_results < MIN_RETRIEVAL_RESULTS or max_results > MAX_RETRIEVAL_RESULTS:
        raise ValueError(
            f"max_results must be between {MIN_RETRIEVAL_RESULTS} and {MAX_RETRIEVAL_RESULTS} (inclusive), got: {max_results}"
        )

    cat_filter = _normalize_category_filter(category)

    candidates: List[Tuple[float, ReferenceEntry]] = []
    for entry in entries.values():
        if cat_filter and entry.category != cat_filter:
            continue

        score = score_reference_entry(query, entry)
        if score >= MIN_SCORE_THRESHOLD:
            candidates.append((score, entry))

    if not candidates:
        return []

    # Deterministic sorting: highest score first, ties broken by reference_id ascending
    candidates.sort(key=lambda item: (-item[0], item[1].reference_id))

    selected = candidates[:max_results]
    return [entry.to_retrieved_reference() for _, entry in selected]


# Production retrieval API (integrity-gated)

def retrieve_references(
    query: str,
    category: Optional[Union[str, RequestedCategory, LockedCategory]] = None,
    max_results: int = MAX_RETRIEVAL_RESULTS,
    project_root: Optional[Union[str, Path]] = None,
) -> List[RetrievedReference]:
    """
    Production entry point for reference-library retrieval.

    Execution Flow:
    1. Validates max_results (1 <= max_results <= 3).
    2. Runs verify_frozen_components(project_root) FIRST.
       Fails closed on IntegrityViolationError.
    3. Resolves reference library strictly to project_root / short_form_reference_library.md.
       Never accesses or searches short_form_reference_library_INVALID_ARCHIVE.md.
    4. Parses the verified library.
    5. Deterministically ranks stored mechanisms and returns 0–3 RetrievedReference instances.
    """
    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise ValueError(f"max_results must be an integer, got: {type(max_results).__name__}")
    if max_results < MIN_RETRIEVAL_RESULTS or max_results > MAX_RETRIEVAL_RESULTS:
        raise ValueError(
            f"max_results must be between {MIN_RETRIEVAL_RESULTS} and {MAX_RETRIEVAL_RESULTS} (inclusive), got: {max_results}"
        )

    # 1. Resolve project root
    root = Path(project_root) if project_root else get_default_project_root()

    # 2. Cryptographic Integrity Gate (Fails closed)
    verify_frozen_components(project_root=root)

    # 3. Strict Authoritative Library Path Resolution
    library_path = root / AUTHORITATIVE_LIBRARY_FILENAME
    if not library_path.is_file():
        raise FileNotFoundError(f"Authoritative reference library not found at: {library_path}")

    # 4. Parse library (fails closed if structural invariants fail)
    entries = parse_reference_library(library_path)

    # 5. Deterministic Search
    return search_entries(
        query=query,
        entries=entries,
        category=category,
        max_results=max_results,
    )
