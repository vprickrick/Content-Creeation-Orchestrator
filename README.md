# Short-Form Content Orchestrator

A deterministic two-agent orchestration and critique engine for short-form video production, built in pure Python with a local Flask web workspace and CLI. It separates creative generation (**Creator**) from adversarial structural review (**Critic**), grounding every concept and script in a cryptographically verified four-layer theory specification and a 25-mechanism reference library while enforcing factual provenance and human-gated publication clearance.

Instead of relying on single-shot prompting that hallucinates product claims, copies reference templates verbatim, or blends drafting with self-evaluation, the engine runs an explicit state machine with recommendation redaction, bounded revision loops, atomic session persistence, and orthogonal shoot-vs-publication readiness gates.

---

## System Architecture

```mermaid
flowchart TD
    A["Raw Brief Input (JSON / Text / Web Form)"] --> B["Brief Normalizer & Direction Extractor (OPEN / DIRECTED)"]
    B --> C["Cryptographic & Semantic Integrity Gate (SHA-256 + version_manifest.json)"]
    C --> D{"Category Router (AUTO vs Explicit A/B/C)"}
    D -- "Ambiguous AUTO" --> D1["Human Gate: CATEGORY_ROUTING"]
    D1 --> E
    D -- "Locked A / B / C" --> E["Deterministic Lexical Reference Retriever (1-3 Abstract Mechanisms, Surface Stripped)"]
    E --> F["Loop A: Creator Concept Generation (3 Candidates + Provenance)"]
    F --> G["Recommendation Redaction (Strips Creator Bias)"]
    G --> H["Loop A: Independent Critic Evaluation (+ Verdict Repair Fallback)"]
    H --> I{"Any Candidate PASS? (Auto-Revision Cap = 1)"}
    I -- "No & Budget Left" --> F
    I -- "Yes or Cap Reached" --> J["Human Gate: AWAITING_CONCEPT_SELECTION"]
    J --> K["Creative Foundation Lock & Production Context Verification (SCRIPT_CONTEXT_CHECK)"]
    K --> L["Loop B: Creator Script Generation"]
    L --> M["Selected Concept Drift Check (verify_selected_concept_integrity)"]
    M --> N["Loop B: Independent Critic Script Evaluation (+ Verdict Repair Fallback)"]
    N --> O["Human Gate: SCRIPT_REVIEW"]
    O -- "Request Revision (+ Feedback)" --> L
    O -- "Approve Script" --> P["Deterministic Placeholder, Provenance & Readiness Gate"]
    P --> Q["Orthogonal Readiness State (DIRECTION_SCRIPT | READY_TO_SHOOT) x (NOT_READY)"]
    Q --> R["Item-Level Resolution (confirm_publication_item)"]
    R --> S["Human Gate: Explicit Publication Clearance (READY_TO_PUBLISH)"]
    J -. "Atomic JSON + Secret Audit" .-> Z[("Session Store (sessions/*.json)")]
    K -. "Atomic JSON + Secret Audit" .-> Z
    O -. "Atomic JSON + Secret Audit" .-> Z
    S -. "Atomic JSON + Secret Audit" .-> Z
```

---

## Interface Previews

### 1. Guided Brief Intake (`OPEN` vs. `DIRECTED` Modes)
![Guided brief intake workspace](assets/ui-brief-intake.png)
*Structured creative intake form separating `OPEN` ideation from `DIRECTED` execution (`Core Idea`, `Must Preserve`, `Desired Hook/Ending`, and `Must Avoid`) without exposing raw JSON.*

### 2. Independent Concept Critique & Human Selection
![Concept candidates with independent Critic verdicts](assets/ui-concept-critique.png)
*Equal-weight candidate cards evaluated after `redact_creator_recommendation()` strips Creator bias, pairing `Structural Verdict`, `Core Idea Fidelity`, architecture mismatch warnings, and optional opportunities.*

### 3. Script Production Dossier & Orthogonal Readiness Gate
![Script production dossier with provenance and readiness gates](assets/ui-script-readiness-dossier.png)
*Engine-authoritative production dossier tracking shoot readiness (`READY_TO_SHOOT`) independently from publication clearance (`NOT_READY`), alongside structured script sections, Critic review, provenance, assets, and item-level resolution controls.*

---

## Reference Library & Theory Architecture

The orchestrator separates **theoretical rubrics**, **abstract mechanism references**, and **raw source evidence** on disk so critiques remain deterministic and surface copying is structurally prevented:

1. **Frozen Agent Theory Specs ([`creator_agent_v1.md`](creator_agent_v1.md) V1.8, [`critic_agent_v1_4.md`](critic_agent_v1_4.md) V1.5):**
   Both agents share a synchronized **Four-Layer Theory Hierarchy**:
   - **Layer 0 — Universal Entry:** Familiarity, relevance, and immediate non-specialist understandability in the opening two seconds.
   - **Layer 1 — Primary Psychological Engine (Locked):** Exactly one active engine per session — **Category A** (Reach / Attention), **Category B** (Brand Story / Attachment), or **Category C** (Proof & Specificity / Trust).
   - **Layer 2 — Cross-Category Amplifier Library:** 14 selective levers (including specificity, quantified stakes, outcome/frame uncertainty, social reaction, visual proof, incongruence taxonomy, and retroactive reinterpretation); concepts select 1–3 rather than stacking all of them.
   - **Layer 3 — Structural Devices & Category Architectures:** Prediction gaps, expectation ladders, causal continuity (*"because"*, not *"and then"*), transition integrity, and payoff debt, paired with explicit category architectures (`A1–A3`, `B1–B3`, `C1–C4`).

2. **Canonical Mechanism Reference Library ([`short_form_reference_library.md`](short_form_reference_library.md), v2.0-canonical-25):**
   - Stores exactly **25 authoritative examples** (`A1–A15`, `B1–B3`, `B5–B7`, `C1–C4`), each validated against a strict **19-field Markdown schema** (`Literal Summary`, `Universal Entry`, `Primary Engine`, `Core Mechanism`, `Structural Architecture`, `Viewer Expectation / Information Progression`, `Active Amplifiers`, `Visual Mechanism`, `Audio / Editing Mechanism`, `Proof Mechanism`, `Payoff`, `WHY THIS WORKS`, `V1 Element Scorecard`, `Strongest Elements`, `Transferable Principles`, `CRITIC USE`, `Best Retrieval Signals`, `Do Not Copy`, `Surface-Negative Signals`).
   - `orchestrator/reference_retriever.py` performs deterministic lexical/tag scoring with zero external API or embedding dependencies, hard-capped at **1–3 results**.
   - **Surface stripping:** Literal summaries, titles, characters, props, `Do Not Copy`, and `Surface-Negative Signals` are excluded from positive retrieval and never forwarded as creative templates—only abstract mechanisms and explicit forbidden-surface guardrails reach the Creator.

3. **Offline Source Evidence (`reference_sources/<source-id>/evidence.md`):**
   - Raw transcripts and frame-by-frame evidence live outside the active library and are never read at runtime. [`reference_sources/README.md`](reference_sources/README.md) documents the inclusion/rejection audit trail for each candidate source.

4. **Fail-Closed Cryptographic Integrity (`orchestrator/version_manifest.json`, `orchestrator/integrity.py`):**
   - Before retrieval or agent execution, `verify_frozen_components()` checks SHA-256 hashes and semantic invariants (version headers and exact 25-ID inventory) for the Creator spec, Critic spec, and Reference Library. Any mismatch raises `IntegrityViolationError` and aborts without auto-updating the manifest.

---

## Concrete Example: Input Brief -> Independent Critique -> Gated Output

The excerpt below is from a `Northstar Lab — Creator Camera` run (Category C / Trust) showing how the Critic flags architectural mismatches and unverified claims before the readiness gate blocks publication.

<details>
<summary><strong>Expand Input -> Critic Verdict -> Readiness Output snippet</strong></summary>

#### 1. Input Brief (JSON)
```json
{
  "brand": "Northstar Lab",
  "product": "Creator Camera",
  "business_goal": "Build trust through transparent product testing.",
  "requested_category": "C",
  "audience": "Independent video creators",
  "platform": "Instagram Reels",
  "desired_length": "30 seconds",
  "product_facts": [
    "A low-light test produced an unexpected soft frame."
  ],
  "known_story_facts": [
    "The creator noticed the issue during a real studio test."
  ],
  "available_assets": ["Camera and test frame"],
  "constraints": ["Do not invent performance claims."],
  "other_notes": "Keep the uncertainty visible."
}
```

#### 2. Independent Critic Evaluation (Concept & Script Loops)
```text
CONCEPT EVALUATION — Concept 1 ("What We Know / What We Don't")
Structural Verdict: REVISE
Core Idea Fidelity: PASS
Structural Problems:
  1. Architecture mismatch: C2 implies an explanation that the available
     evidence cannot yet support. Relabel as C4 or redefine around
     transparent decision boundaries.
  2. Opening ambiguity: The progression holds the frame "without explanation,"
     while the hook supplies explanatory text. Layer 0 legibility is weak.
  3. Observable-proof vulnerability: If softness is subtle, enlargement alone
     may not tell viewers what was expected to be sharp.

SCRIPT EVALUATION — Selected Direction (Concept 2)
Structural Verdict: REVISE
Core Idea Fidelity: PASS
Structural Problems:
  1. Evidence overreach: "One failed test tells you more than a polished claim"
     blurs trust in disclosure with knowledge about product performance.
  2. Pacing redundancy: The first 14 seconds repeat acknowledgment four times
     before advancing to the next testing step.
  3. Unverified testing context: "Studio testing" and "low-light set" risk
     becoming accidental factual claims unless confirmed or neutralized.
```

#### 3. Deterministic Readiness & Gate Output
```json
{
  "pipeline_stage": "PLACEHOLDER_RESOLUTION",
  "script_status": "DIRECTION_SCRIPT",
  "publication_status": "NOT_READY",
  "provenance_policy": "REAL_SUPPLIED facts locked against ContentBrief; unverified context flagged",
  "needs_creation": [
    "Genuine unexpectedly soft test frame.",
    "Original studio-test footage.",
    "Truthful 100% crop treatment.",
    "Closing shot of the camera facing the low-light set."
  ],
  "publication_gate": "Blocked until READY_TO_SHOOT + zero unresolved claims/conflicts + explicit human confirmation"
}
```

</details>

---

## Key Technical Highlights

- **Zero-Dependency Core Engine:** All orchestration, parsing, routing, retrieval, cryptographic verification, session persistence, and HTTP model transport use Python's standard library (`urllib`, `hashlib`, `dataclasses`, `re`, `json`, `argparse`, `threading`).
- **Recommendation-Redacted Independent Critique:** `redact_creator_recommendation()` strips the Creator's self-recommendation before Critic intake so concept evaluation stays unbiased; malformed Critic output triggers a targeted verdict-repair pass (`run_critic_concept_verdict_repair` / `run_critic_script_verdict_repair`) instead of silently passing.
- **Deterministic Provenance & Drift Enforcement:** Creator provenance tags are treated as untrusted claims and revalidated deterministically against brief facts (`REAL_SUPPLIED`, `VERIFY_BEFORE_PUBLISHING`, `CREATIVE_PLACEHOLDER`, `REENACTMENT_HYPOTHETICAL`). In Script Mode, `verify_selected_concept_integrity()` detects category or core-premise drift away from the locked direction.
- **Orthogonal Shoot & Publication State Machine:** `ScriptStatus` (`DIRECTION_SCRIPT` vs `READY_TO_SHOOT`) and `PublicationStatus` (`NOT_READY` vs `READY_TO_PUBLISH`) are tracked independently. Item-level resolution (`confirm_publication_item`) resolves individual claims or assets without auto-promoting readiness; publication requires explicit human clearance (`confirm_for_publication`).
- **Atomic Persistence with Secret Serialization Guards:** `session_store.py` writes session JSON atomically via temporary file + `os.replace`, and `sanitize_and_audit_dict()` raises `CredentialSerializationError` if any nested key resembles an API key, token, bearer credential, or password.
- **Heterogeneous Dual-Model Routing:** `DualModelExecutor` assigns independent providers/models to Creator and Critic roles across OpenAI-compatible HTTP endpoints, Anthropic-compatible HTTP endpoints, local authenticated CLI transports (`GeminiCliExecutor`, `CodexCliExecutor`), and a deterministic `FakeModelExecutor` for offline tests.
- **Hardened Local Web Workspace (`orchestrator/ui`):** Runs locally on `127.0.0.1` via Waitress with serialized durable background jobs (`OperationManager`), signed browser-session CSRF protection, strict Content Security Policy, loopback same-origin validation, and raw-HTML-disabled Markdown rendering (`markdown-it-py`).

---

## Tech Stack

| Layer | Technology | Role |
| --- | --- | --- |
| Core Orchestrator & CLI | Python 3.11+ (Standard Library) | State machine, routing, lexical retriever, SHA-256 integrity, HTTP/CLI executors, atomic JSON store |
| Local Web Server | Flask `3.1.3`, Waitress `3.0.2` | Local `127.0.0.1` server, Jinja2 templates, durable serialized background operations |
| Safe Rendering | `markdown-it-py 4.2.0` | Rendering untrusted model Markdown output with raw HTML and remote images disabled |
| Frontend | Semantic HTML, custom CSS, vanilla JS | Multi-stage creative workspace (`OPEN`/`DIRECTED` intake, concept review, script dossier, readiness forms) |
| Test Suite | Python `unittest` / `pytest` | 550 tests (+ 40 subtests) covering orchestration, retrieval, integrity, UI routes, security, and release smoke checks |

---

## Local Setup & Quickstart

### Prerequisites
- **Python 3.11+**
- Either an **OpenAI-compatible / Anthropic-compatible API key** (for CLI HTTP transport) **or** a locally signed-in CLI (`agy` / `codex`) for the local web UI provider profiles.
- No database server, vector store, or index build step is required: `short_form_reference_library.md` is verified against `orchestrator/version_manifest.json` and parsed deterministically on startup.

### 1. Clone and Install UI Dependencies
```bash
git clone https://github.com/vprickrick/Content-Creeation-Orchestrator.git
cd Content-Creeation-Orchestrator

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

# Required only for the local web UI (core engine + CLI use Python stdlib only)
pip install -r requirements-ui.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` (or export variables in your shell) to configure your Creator and Critic providers. Example using OpenAI-compatible HTTP endpoints:
```bash
export CREATOR_PROVIDER=openai
export CREATOR_MODEL=gpt-4o
export CRITIC_PROVIDER=openai
export CRITIC_MODEL=gpt-4o
export OPENAI_API_KEY="your_api_key_here"
```
See [`.env.example`](.env.example) for heterogeneous Creator/Critic pairings, Anthropic HTTP settings, and local CLI options.

### 3. Run the Local Web UI
```bash
python -m orchestrator.ui
```
Binds exclusively to `http://127.0.0.1:8765` (or the next free port in `8765–8789`) and opens in your default browser.

### 4. Run via CLI
```bash
# Start a new session from one of the included Northstar Lab sample briefs
python -m orchestrator.cli start examples/northstar_open_brief.json

# If AUTO routing pauses for ambiguity, lock a category (A, B, or C)
python -m orchestrator.cli category <session_id> C

# Select a Critic-reviewed concept candidate
python -m orchestrator.cli select <session_id> concept_1 --notes "Strongest proof framing"

# Generate the production script and run Critic script evaluation
python -m orchestrator.cli continue <session_id>

# Optional human-controlled revision pass or script approval
python -m orchestrator.cli revise-script <session_id> --feedback "Tighten first 10 seconds"
python -m orchestrator.cli approve-script <session_id>

# Resolve outstanding readiness items and clear for publication
python -m orchestrator.cli confirm-item <session_id> "<item_id>" --resolution verified
python -m orchestrator.cli publish <session_id> --confirm --notes "Verified all claims"

# Inspect saved sessions
python -m orchestrator.cli list
python -m orchestrator.cli status <session_id> --debug
```

### 5. Run the Test Suite
```bash
pytest
# or with stdlib unittest:
python -m unittest discover -s tests
```
All 550 tests run completely offline using `FakeModelExecutor` and verify cryptographic hashes against `orchestrator/version_manifest.json` and `orchestrator/release_manifest_v1.json`.

---

## Project Structure

```text
.
├── creator_agent_v1.md                  # Frozen Creator Agent V1.8 theory & output specification
├── critic_agent_v1_4.md                 # Frozen Critic Agent V1.5 rubric & audit specification
├── short_form_reference_library.md      # Canonical 25-entry, 19-field mechanism reference library
├── reference_sources/                   # Offline transcript/frame evidence & inclusion audit log
│   ├── README.md
│   └── new-video-01/ ... new-video-13b/
├── examples/                            # Sample JSON briefs (OPEN & DIRECTED Northstar Lab fixtures)
│   ├── northstar_open_brief.json
│   ├── northstar_directed_trust_brief.json
│   └── northstar_directed_story_brief.json
├── orchestrator/
│   ├── integrity.py                     # SHA-256 & semantic startup verification (fail-closed)
│   ├── version_manifest.json            # Approved hashes for frozen specs & reference library
│   ├── release_manifest_v1.json         # Release hash manifest across all 20 core components
│   ├── models.py                        # State machine enums & typed dataclasses
│   ├── brief_normalizer.py              # Raw JSON/text intake & OPEN/DIRECTED extraction
│   ├── reference_retriever.py           # Deterministic lexical mechanism search & surface stripping
│   ├── agent_harness.py                 # Prompt assembly, recommendation redaction, verdict repair
│   ├── pipeline.py                      # Intent-aware category router & Loop A (concept loop)
│   ├── selection.py                     # Human concept selection & creative foundation lock
│   ├── production_context.py            # Provenance & asset revalidation against brief authority
│   ├── script_pipeline.py               # Loop B (script generation, drift check, human revision)
│   ├── placeholder_resolution.py        # Item-level resolution & orthogonal readiness gating
│   ├── formatters.py                    # Deterministic CLI/text formatters (Loop A)
│   ├── script_formatters.py             # Deterministic script package formatters (Loop B)
│   ├── providers.py                     # DualModelExecutor, HTTP (OpenAI/Anthropic), CLI executors
│   ├── runtime.py                       # Authoritative session controller & checkpoint APIs
│   ├── session_store.py                 # Atomic JSON persistence & credential serialization guard
│   ├── cli.py                           # Command-line interface over runtime APIs
│   └── ui/                              # Local Flask + Waitress web workspace
│       ├── app.py, __main__.py, routes.py, forms.py
│       ├── operations.py                # Serialized durable background operation runner
│       ├── presenters.py, preferences.py, provider_profiles.py, security.py
│       ├── templates/                   # Jinja2 views & partials
│       └── static/                      # Purpose-built CSS & minimal vanilla JS
├── tests/                               # 550 unit, integration, UI, security, and smoke tests
├── assets/                              # Interface screenshots embedded in README
├── PRODUCT.md                           # Product specification and operating constraints
├── DESIGN.md                            # UI design system specification
├── requirements-ui.txt                  # Pinned local UI dependencies
└── .env.example                         # Environment variable template for model backends
```

---

## Potential Improvements

1. **Schema-Constrained Model Outputs:** Replace Markdown regex extraction and verdict-repair retries (`parse_creator_concepts`, `parse_critic_evaluations`, `parse_critic_script_evaluation`) with provider JSON Schema / structured-output contracts while retaining the existing parsers as a fallback for CLI transports.
2. **HTTP API Provider Selection in the Web UI:** Extend `orchestrator/ui/provider_profiles.py` to support environment-configured OpenAI/Anthropic HTTP profiles alongside local `agy` and `codex` CLI profiles, plus cross-platform preference paths (`XDG_CONFIG_HOME` / `~/Library/Application Support`) beyond `LOCALAPPDATA`.
3. **Retrieval Evaluation Harness:** Build a labeled brief-to-mechanism benchmark suite to measure recall@3 and category precision for `reference_retriever.py`, allowing quantitative comparison between pure lexical scoring and optional local hybrid ranking without compromising surface stripping.
4. **Packaging & CI Pipeline:** Add a `pyproject.toml` with console entry points (`orchestrator`, `orchestrator-ui`) and a GitHub Actions workflow running `pytest` on Linux and Windows to catch line-ending hash drift (`release_manifest_v1.json`) automatically.
