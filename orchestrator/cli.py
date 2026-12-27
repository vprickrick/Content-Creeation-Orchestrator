"""
Command Line Interface for Short-Form Content Orchestrator V1.

Provides a minimal, robust CLI exposing runtime controller operations:
- start: Begin orchestration from a brief file.
- resume: Reload an existing session from disk.
- category: Select category when AUTO routing is ambiguous.
- select: Choose one concept candidate to lock creative foundation.
- continue: Advance from SCRIPT_CONTEXT_CHECK into Script Mode.
- status: Inspect current session state and readiness matrix.
- confirm-item: Explicitly resolve an unverified claim or missing asset.
- publish: Authoritative publication clearance gate.
- list: Inventory saved sessions on disk.

Guarantees:
- Strictly invokes runtime APIs; never bypasses or duplicates state machine logic.
- Optional --debug flag displays metadata and telemetry without dumping secrets.
- Default output is clean, formatted, and human-readable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from orchestrator.models import LockedCategory, OperatingMode, PublicationStatus
from orchestrator.runtime import (
    RuntimeResult,
    confirm_for_publication,
    confirm_publication_item,
    approve_script,
    continue_script_loop,
    resume_session,
    request_script_revision,
    start_session,
    submit_category_selection,
    submit_concept_selection,
)
from orchestrator.session_store import list_sessions


if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def print_result(result: RuntimeResult, debug: bool = False) -> None:
    """Renders runtime response to standard output, optionally appending debug telemetry."""
    try:
        print(result.display_payload)
    except UnicodeEncodeError:
        safe_payload = result.display_payload.encode("ascii", errors="backslashreplace").decode("ascii")
        print(safe_payload)
    if debug:
        print("\n" + "=" * 80)
        print("                           DEBUG TELEMETRY")
        print("=" * 80)
        print(f"Session ID:         {result.session_id}")
        print(f"Pipeline Stage:     {result.current_stage.value}")
        direction = result.state.creative_direction
        mode_val = direction.ideation_mode.value if direction else "OPEN"
        print(f"Ideation Mode:      {mode_val}")
        if direction and direction.core_idea:
            print(f"Core Idea:          {direction.core_idea}")
        print(f"State Revision:     {result.state.state_revision}")
        print(f"Checkpoint:         {result.checkpoint_type.value if result.checkpoint_type else 'None'}")
        print(f"Action Required:    {result.human_action_required}")
        print(f"Script Status:      {result.script_status.value if result.script_status else 'None'}")
        print(f"Publication Status: {result.publication_status.value}")
        if result.blocking_reasons:
            print(f"Blocking Reasons:   {result.blocking_reasons}")
        if result.metadata:
            print(f"Metadata:           {json.dumps(result.metadata, indent=2)}")
        print("=" * 80)


def build_parser() -> argparse.ArgumentParser:
    """Builds the top-level command-line argument parser."""
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument("--debug", action="store_true", help="Print debug metadata and telemetry.")
    common_parser.add_argument("--sessions-dir", type=str, default=None, help="Custom sessions directory.")

    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="Short-Form Content Orchestrator V1 CLI",
        parents=[common_parser],
    )

    subparsers = parser.add_subparsers(dest="command", required=True, help="Subcommand to execute.")

    # 1. start
    p_start = subparsers.add_parser("start", parents=[common_parser], help="Start a new session from a brief file.")
    p_start.add_argument("brief", type=str, help="Path to brief JSON or text file.")
    p_start.add_argument("--category", choices=["A", "B", "C"], default=None, help="Explicit category override.")
    p_start.add_argument("--mode", choices=["INTERACTIVE", "AUTONOMOUS"], default="INTERACTIVE", help="Operating mode.")
    p_start.add_argument("--session-id", type=str, default=None, help="Optional custom session ID.")

    # 2. resume
    p_resume = subparsers.add_parser("resume", parents=[common_parser], help="Resume an existing session from disk.")
    p_resume.add_argument("session_id", type=str, help="ID of session to resume.")

    # 3. category
    p_cat = subparsers.add_parser("category", parents=[common_parser], help="Submit category choice when AUTO routing is ambiguous.")
    p_cat.add_argument("session_id", type=str, help="Session ID.")
    p_cat.add_argument("category", choices=["A", "B", "C"], help="Selected category.")

    # 4. select
    p_select = subparsers.add_parser("select", parents=[common_parser], help="Select one concept candidate at the Loop A gate.")
    p_select.add_argument("session_id", type=str, help="Session ID.")
    p_select.add_argument("concept_id", type=str, help="Selected concept identifier (e.g. concept_1, 1).")
    p_select.add_argument("--notes", type=str, default=None, help="Optional human selection rationale.")

    # 5. continue
    p_cont = subparsers.add_parser("continue", parents=[common_parser], help="Advance into Script Mode from SCRIPT_CONTEXT_CHECK.")
    p_cont.add_argument("session_id", type=str, help="Session ID.")

    p_revise = subparsers.add_parser("revise-script", parents=[common_parser], help="Request one script revision from SCRIPT_REVIEW.")
    p_revise.add_argument("session_id", type=str, help="Session ID.")
    p_revise.add_argument("--feedback", type=str, default=None, help="Optional human revision direction.")

    p_approve = subparsers.add_parser("approve-script", parents=[common_parser], help="Approve the current script and evaluate readiness.")
    p_approve.add_argument("session_id", type=str, help="Session ID.")

    # 6. status
    p_stat = subparsers.add_parser("status", parents=[common_parser], help="Inspect current status of a session.")
    p_stat.add_argument("session_id", type=str, help="Session ID.")

    # 7. confirm-item
    p_item = subparsers.add_parser("confirm-item", parents=[common_parser], help="Resolve an unverified claim or missing asset.")
    p_item.add_argument("session_id", type=str, help="Session ID.")
    p_item.add_argument("item_id", type=str, help="Identifier or substantive text of item to resolve.")
    p_item.add_argument("--resolution", type=str, default="verified", help="Resolution action or proof description.")
    p_item.add_argument("--notes", type=str, default="", help="Optional context or verification notes.")

    # 8. publish
    p_pub = subparsers.add_parser("publish", parents=[common_parser], help="Request publication clearance for a READY_TO_SHOOT script.")
    p_pub.add_argument("session_id", type=str, help="Session ID.")
    p_pub.add_argument("--confirm", action="store_true", help="Explicit human confirmation flag.")
    p_pub.add_argument("--notes", type=str, default="", help="Publication clearance sign-off notes.")

    # 9. list
    subparsers.add_parser("list", parents=[common_parser], help="List all saved sessions on disk.")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI execution entry point. Returns exit code 0 on success, non-zero on failure."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "start":
            brief_path = Path(args.brief)
            if not brief_path.is_file():
                print(f"Error: Brief file not found at: {brief_path}", file=sys.stderr)
                return 1

            with open(brief_path, "r", encoding="utf-8") as f:
                try:
                    brief_data = json.load(f)
                except Exception:
                    # Treat as raw text
                    f.seek(0)
                    brief_data = f.read()

            mode = OperatingMode.AUTONOMOUS if args.mode == "AUTONOMOUS" else OperatingMode.INTERACTIVE
            res = start_session(
                brief_input=brief_data,
                operating_mode=mode,
                session_id=args.session_id,
                sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "resume" or args.command == "status":
            res = resume_session(args.session_id, sessions_dir=args.sessions_dir)
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "category":
            res = submit_category_selection(
                session_id=args.session_id,
                category=args.category,
                sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "select":
            res = submit_concept_selection(
                session_id=args.session_id,
                selected_concept_id=args.concept_id,
                user_notes=args.notes,
                sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "continue":
            res = continue_script_loop(args.session_id, sessions_dir=args.sessions_dir)
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "revise-script":
            res = request_script_revision(
                args.session_id, user_feedback=args.feedback, sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "approve-script":
            res = approve_script(args.session_id, sessions_dir=args.sessions_dir)
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "confirm-item":
            res = confirm_publication_item(
                session_id=args.session_id,
                item_id=args.item_id,
                resolution=args.resolution,
                notes=args.notes,
                sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0

        elif args.command == "publish":
            res = confirm_for_publication(
                session_id=args.session_id,
                human_confirmation=args.confirm,
                confirmation_notes=args.notes,
                sessions_dir=args.sessions_dir,
            )
            print_result(res, debug=args.debug)
            return 0 if res.publication_status == PublicationStatus.READY_TO_PUBLISH else 2

        elif args.command == "list":
            sessions = list_sessions(directory=args.sessions_dir)
            if not sessions:
                print("No saved sessions found.")
                return 0
            print(f"{'SESSION ID':<25} {'STAGE':<25} {'BRAND':<15} {'PRODUCT':<15}")
            print("-" * 80)
            for s in sessions:
                print(f"{s['session_id']:<25} {s['pipeline_stage']:<25} {s['brand']:<15} {s['product']:<15}")
            return 0

        else:
            parser.print_help()
            return 1

    except Exception as e:
        debug_artifact = getattr(e, "debug_artifact_path", None)
        if args.debug:
            import traceback
            traceback.print_exc()
            if debug_artifact:
                print(f"[DEBUG] Diagnostic raw output retained at: {debug_artifact}", file=sys.stderr)
            raw_output = getattr(e, "raw_output", None)
            if raw_output:
                print(f"[DEBUG] Raw output excerpt:\n{raw_output[:500]}...", file=sys.stderr)
        else:
            print(f"Error: {e}", file=sys.stderr)
            if debug_artifact:
                print(f"Diagnostic artifact saved to: {debug_artifact}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
