# Product

## Platform

web

## Stack

Python 3.11, Flask, Jinja, purpose-built CSS, minimal vanilla JavaScript, Waitress, and markdown-it-py. The interface runs locally in a browser and calls the existing Python runtime and session store directly.

## Users

The primary user is a non-technical content creator operating the Short-Form Content Orchestrator locally during everyday creative work. They need to understand saved briefs, concepts, scripts, Critic feedback, and readiness without authoring or reading JSON.

## Product Purpose

The application makes the existing orchestrator usable through a clear local interface while keeping the Python engine authoritative. Success means the user can submit a human-readable brief, supervise required checkpoints, lock a reviewed creative direction, generate and review the saved production script, resolve supported readiness items, and provide explicit publication clearance without terminal output or raw JSON inspection.

## Positioning

This is a human presentation layer over a deterministic, persisted Creator/Critic workflow. It does not replace or reinterpret the orchestration engine.

## Operating Context

The application is launched from Windows with `python -m orchestrator.ui`, binds only to `127.0.0.1`, opens in the default browser, and reads and writes persisted JSON sessions through the existing runtime and session-store APIs. Model work uses an explicitly chosen, locally signed-in CLI profile; provider credentials are never collected or stored by the UI. The CLI remains independently available.

## Capabilities and Constraints

- Persisted session JSON is authoritative.
- The UI may format, group, and label saved state, but orchestration decisions and mutations must go through the existing public runtime APIs.
- Model output is untrusted display content and raw HTML must remain disabled.
- The browser workflow now spans brief intake, category routing, reviewed concept selection, explicit direction confirmation, script generation, script/readiness review, item-level resolution, and human publication confirmation. Home, Sessions, and Session Detail remain available for saved work.
- New Content supports OPEN ideation and DIRECTED execution. DIRECTED preserves the supplied core idea, must-preserve items, desired hook and ending, and must-avoid items; repeatable facts, assets, and constraints are submitted as ordinary fields rather than JSON.
- Content category may be AUTO or an explicit A, B, or C. When AUTO remains ambiguous, the workflow pauses at a human category checkpoint before concept work continues.
- Provider profiles are an allow-listed, explicit choice: Gemini uses the local Gemini CLI (`agy`) and Codex uses the local Codex CLI, with the configured Creator and Critic model pair shown before submission. There is no automatic provider failover.
- Every state-changing runtime call is represented by a durable operation and executed by one serialized background worker. Operations persist QUEUED, RUNNING, SUCCEEDED, or FAILED state, prevent concurrent mutation of the same session, support idempotent submission and safe retry, and resume to the route implied by the saved pipeline stage.
- Concept candidates are equal choices, not ranked recommendations. A candidate may be selected only when it has a reviewable structured summary or persisted full text. When the summary is unavailable, the exact persisted text becomes the review and confirmation fallback.
- Direction selection remains a separate confirmation mutation. At `SCRIPT_CONTEXT_CHECK`, Generate Script starts a durable `CONTINUE_SCRIPT` operation with the provider profile already saved for the session; legacy sessions require one explicit profile choice, which is then persisted. The operation invokes the existing script-loop runtime and redirects to the saved script package when complete.
- The final script package is an authoritative read of persisted state. It presents the final script as structured production sections when useful fields exist, or the complete saved raw text through safe Markdown rendering when they do not. Raw HTML and remote images remain disabled.
- The package keeps the independent Critic result visible, including Structural Verdict, Core Idea Fidelity, structural problems, optional opportunities, and a safe raw-evaluation fallback when structured evaluation fields are unavailable.
- Facts and provenance, production assets, placeholder requirements, unresolved issues, unknown assets, production tasks, and other outstanding items are displayed as saved. Provenance uses the persisted `REAL_SUPPLIED`, `VERIFY_BEFORE_PUBLISHING`, `CREATIVE_PLACEHOLDER`, and `REENACTMENT_HYPOTHETICAL` states; assets use `ASSET_CONFIRMED`, `ASSET_UNKNOWN`, and `NEEDS_CREATION`.
- Readiness remains orthogonal and exact: script status is persisted only as `DIRECTION_SCRIPT` or `READY_TO_SHOOT`; publication status is persisted only as `NOT_READY` or `READY_TO_PUBLISH`. The UI labels these states without recalculating or promoting them.
- Supported outstanding items use the existing runtime item-resolution entry point one at a time. The forms submit the persisted item identifier, a resolution of `verified`, `replaced`, `removed`, or `resolved`, and optional notes; forged or stale item identifiers are rejected.
- Publication confirmation is a human-only gate. It is available only at `READY_TO_SHOOT`, requires the explicit confirmation checkbox, and calls the existing publication runtime. `READY_TO_PUBLISH` is written only when the runtime accepts script readiness, factual-claim, provenance-conflict, asset, and human-confirmation conditions.
- Session resume is stage-aware and read-only: `CATEGORY_ROUTING` returns to category selection, `AWAITING_CONCEPT_SELECTION` to concepts, `SCRIPT_CONTEXT_CHECK` to the direction-selected Generate Script checkpoint, and `PLACEHOLDER_RESOLUTION` or `READY_TO_SHOOT` to the script package. Other stages open the saved session dossier.
- Mutations require signed browser-session CSRF tokens and same-origin checks. A sandboxed browser `Origin: null` is accepted only when both the requested host and remote client address are loopback; non-loopback clients are rejected. Session and operation identifiers are validated, request size is limited, cookies are HTTP-only and same-site, and the content security policy permits only local application resources.
- No database, frontend build system, remote browser deployment, provider-secret storage, automatic provider failover, blind “confirm all” publication action, or UI-inferred readiness.

## Brand Commitments

The tool should feel calm, premium, modern, and creator-focused. It must avoid terminal aesthetics, dense admin-dashboard patterns, generic Bootstrap styling, and third-party storefront branding.

## Evidence on Hand

The repository includes synthetic regression fixtures (such as the Northstar Lab sample briefs), the authoritative orchestrator state models, runtime, session store, and focused regression coverage for the complete Step 3 browser workflow.

## Product Principles

- Keep the engine authoritative.
- Make checkpoints, pending mutations, and operation state legible before adding actions.
- Show saved truth without inference; fall back to exact persisted model text when a structured summary is absent.
- Serialize state-changing work and preserve enough operation state for safe recovery.
- Keep provider choice explicit and local.
- Keep shoot readiness and publication readiness separate, exact, and engine-owned.
- Require specific item resolution and explicit human publication confirmation; never infer clearance from viewing a page.
- Prefer familiar, accessible controls.
- Keep local operation simple and dependable.

## Accessibility & Inclusion

The interface uses semantic structure, keyboard-accessible controls, visible focus states, sufficient contrast, responsive layouts, and text labels in addition to color for important status.
