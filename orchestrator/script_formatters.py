"""
Script Formatters for Short-Form Content Orchestrator V1 (Phase 6B).

Formats the deterministic Final Script Package combining:
1. Selected Concept Foundation
2. Final Script (beats, spoken dialogue/VO, on-screen text, visual actions, payoff, CTA)
3. Critic Result (verdict, structural problems, optional opportunities)
4. Provenance / Factual Verification (4 strict categories)
5. Asset Plan (3 strict categories)
6. Placeholder Resolution Pass (resolution actions & remaining requirements)
7. Readiness Matrix (DIRECTION_SCRIPT / READY_TO_SHOOT; PublicationStatus.NOT_READY)

INVARIANT:
The formatter strictly organizes existing content.
It MUST NOT improve dialogue, shorten VO, rewrite hook, invent shots,
solve factual claims, or select alternate phrasing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from orchestrator.models import (
    AssetItem,
    AssetStatus,
    FactStatus,
    ProvenanceItem,
    PublicationStatus,
    ScriptStatus,
    SelectedConceptState,
)
from orchestrator.placeholder_resolution import PlaceholderResolutionItem


def format_final_script_package(
    selected_concept: SelectedConceptState,
    final_script: Dict[str, Any],
    critic_evaluation: Dict[str, Any],
    provenance_items: Sequence[ProvenanceItem],
    asset_items: Sequence[AssetItem],
    placeholder_resolutions: Sequence[PlaceholderResolutionItem],
    script_status: ScriptStatus,
    publication_status: PublicationStatus = PublicationStatus.NOT_READY,
    blocking_reasons: Optional[Sequence[str]] = None,
    unresolved_issues: Optional[Sequence[str]] = None,
) -> str:
    """
    Deterministically formats the complete Final Script Package without rewriting
    or modifying any creative text.
    """
    lines: List[str] = [
        "# FINAL SCRIPT PACKAGE",
        f"**Selected Concept:** {selected_concept.concept_name} (`{selected_concept.concept_id}`)",
        f"**Category Architecture:** {selected_concept.primary_category.value} | **Objective:** {selected_concept.objective.value}",
        "",
        "---",
        "",
        "## 1. SELECTED CONCEPT FOUNDATION",
        f"- **Concept ID:** {selected_concept.concept_id}",
        f"- **Concept Name:** {selected_concept.concept_name}",
        f"- **Primary Category:** {selected_concept.primary_category.value}",
        f"- **Psychological Objective:** {selected_concept.objective.value}",
        f"- **Core Premise:** {selected_concept.premise}",
        f"- **Central Hook Mechanism:** {selected_concept.hook_mechanism}",
        f"- **Progression:** {'; '.join(selected_concept.progression)}",
        f"- **Selected Amplifiers:** {', '.join(selected_concept.selected_amplifiers) if selected_concept.selected_amplifiers else 'None specified'}",
        f"- **Payoff:** {selected_concept.payoff}",
        f"- **Brand / Product Integration:** {selected_concept.brand_product_integration}",
        "",
        "---",
        "",
        "## 2. FINAL SCRIPT",
    ]

    # Hook
    hook_text = final_script.get("hook", "").strip() or "Not explicitly isolated."
    lines.extend([
        "### Hook",
        hook_text,
        "",
    ])

    # Beat Progression / Script Body
    beats = final_script.get("progression", [])
    if isinstance(beats, list) and beats:
        lines.append("### Beat-by-Beat Progression")
        for i, beat in enumerate(beats, start=1):
            lines.append(f"{i}. {beat}")
        lines.append("")
    elif final_script.get("script_body"):
        lines.extend([
            "### Script Content",
            final_script["script_body"].strip(),
            "",
        ])

    # Spoken Dialogue / VO
    spoken_dialogue = final_script.get("spoken_dialogue", "").strip()
    if spoken_dialogue:
        lines.extend([
            "### Spoken Dialogue / Voiceover",
            spoken_dialogue,
            "",
        ])

    # On-Screen Text
    on_screen_text = final_script.get("on_screen_text", "").strip()
    if on_screen_text:
        lines.extend([
            "### On-Screen Text (Super)",
            on_screen_text,
            "",
        ])

    # Visual Actions / Shot Direction
    visual_actions = final_script.get("visual_actions", "").strip()
    if visual_actions:
        lines.extend([
            "### Visual Actions & Shot Direction",
            visual_actions,
            "",
        ])

    # Editing Notes
    editing_notes = final_script.get("editing_notes", "").strip()
    if editing_notes:
        lines.extend([
            "### Editing Notes",
            editing_notes,
            "",
        ])

    # Payoff
    payoff_text = final_script.get("payoff", "").strip() or selected_concept.payoff
    lines.extend([
        "### Payoff",
        payoff_text,
        "",
    ])

    # Call to Action (CTA)
    cta_text = final_script.get("cta", "").strip()
    if cta_text and cta_text.lower() not in {"none", "none specified", "unknown"}:
        lines.extend([
            "### Call to Action (CTA)",
            cta_text,
            "",
        ])

    # Raw script if structured components are missing
    if not spoken_dialogue and not visual_actions and not beats:
        raw_text = final_script.get("raw_text", "").strip()
        if raw_text:
            lines.extend([
                "### Full Script Text",
                raw_text,
                "",
            ])

    lines.extend([
        "---",
        "",
        "## 3. CRITIC EVALUATION RESULT",
        f"- **Final Verdict:** `{critic_evaluation.get('verdict_display', critic_evaluation.get('structural_verdict', 'UNKNOWN'))}`",
        f"- **Structural Verdict:** `{critic_evaluation.get('structural_verdict', 'UNKNOWN')}`",
        "",
        "### Structural Issues / Feedback",
    ])

    problems = critic_evaluation.get("structural_problems", "None identified.")
    lines.extend([
        problems.strip() if isinstance(problems, str) else str(problems),
        "",
        "### Optional Opportunities",
    ])
    opportunities = critic_evaluation.get("optional_opportunities", "None identified.")
    lines.extend([
        opportunities.strip() if isinstance(opportunities, str) else str(opportunities),
        "",
        "---",
        "",
        "## 4. PROVENANCE & FACTUAL VERIFICATION",
    ])

    real_supplied = [p.claim for p in provenance_items if p.fact_status == FactStatus.REAL_SUPPLIED]
    placeholders = [p.claim for p in provenance_items if p.fact_status == FactStatus.CREATIVE_PLACEHOLDER]
    reenactments = [p.claim for p in provenance_items if p.fact_status == FactStatus.REENACTMENT_HYPOTHETICAL]
    verify_claims = [p.claim for p in provenance_items if p.fact_status == FactStatus.VERIFY_BEFORE_PUBLISHING]

    lines.append("### Real / Supplied Facts (Verified)")
    if real_supplied:
        for f in real_supplied:
            lines.append(f"- {f}")
    else:
        lines.append("- None verified")
    lines.append("")

    lines.append("### Creative Placeholders")
    if placeholders:
        for p in placeholders:
            lines.append(f"- {p}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("### Reenactments / Hypotheticals")
    if reenactments:
        for r in reenactments:
            lines.append(f"- {r}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("### Verify Before Publishing")
    if verify_claims:
        for v in verify_claims:
            lines.append(f"- {v}")
    else:
        lines.append("- None")
    lines.append("")

    lines.extend([
        "---",
        "",
        "## 5. PRODUCTION ASSET PLAN",
    ])

    confirmed_assets = [a.asset_name for a in asset_items if a.asset_status == AssetStatus.ASSET_CONFIRMED]
    unknown_assets = [a.asset_name for a in asset_items if a.asset_status == AssetStatus.ASSET_UNKNOWN]
    creation_assets = [a.asset_name for a in asset_items if a.asset_status == AssetStatus.NEEDS_CREATION]

    lines.append("### Confirmed Available Assets")
    if confirmed_assets:
        for a in confirmed_assets:
            lines.append(f"- {a}")
    else:
        lines.append("- None verified")
    lines.append("")

    lines.append("### Unknown Assets (Requires Audit)")
    if unknown_assets:
        for a in unknown_assets:
            lines.append(f"- {a}")
    else:
        lines.append("- None")
    lines.append("")

    lines.append("### Assets Requiring Creation (Production Tasks)")
    if creation_assets:
        for a in creation_assets:
            lines.append(f"- {a}")
    else:
        lines.append("- None")
    lines.append("")

    lines.extend([
        "---",
        "",
        "## 6. PLACEHOLDER RESOLUTION PASS",
    ])

    if placeholder_resolutions:
        for r in placeholder_resolutions:
            status_tag = "RESOLVED" if r.is_resolved else "UNRESOLVED"
            lines.append(f"### [{status_tag}] {r.item}")
            lines.append(f"- **Original Status:** `{r.original_status}`")
            lines.append(f"- **Final Status:** `{r.final_status}`")
            lines.append(f"- **Resolution Action:** `{r.resolution_action.value}`")
            if r.remaining_requirement:
                lines.append(f"- **Remaining Requirement:** {r.remaining_requirement}")
            lines.append("")
    else:
        lines.extend([
            "No unresolved placeholders were identified.",
            "",
        ])

    lines.extend([
        "---",
        "",
        "## 7. READINESS MATRIX",
        f"- **Script Status:** `{script_status.value}`",
        f"- **Publication Status:** `{publication_status.value}`",
    ])

    if blocking_reasons:
        lines.append("- **Blocking Conditions (preventing READY_TO_SHOOT):**")
        for b in blocking_reasons:
            lines.append(f"  - {b}")
    else:
        lines.append("- **Readiness Note:** Script fulfills all 7 structural and factual gate conditions for production.")

    if unresolved_issues:
        lines.append("- **Audit Log / Conflicts:**")
        for u in unresolved_issues:
            lines.append(f"  - {u}")

    lines.append("")
    return "\n".join(lines)
