---
name: Short-Form Content Orchestrator
description: A calm, premium local workspace for guiding and reviewing persisted creative work without exposing the underlying JSON.
colors:
  canvas: "#f2f4f1"
  surface: "#ffffff"
  surface-subtle: "#e9eeeb"
  ink: "#172321"
  ink-soft: "#52615e"
  ink-faint: "#75817e"
  line: "#d8dfdc"
  line-strong: "#bec9c5"
  accent: "#176b61"
  accent-strong: "#0d5149"
  accent-soft: "#dff0ec"
  info: "#2e5f87"
  info-soft: "#e4eef6"
  warning: "#805a16"
  warning-soft: "#f7edcf"
  danger: "#923f3f"
  danger-soft: "#f7e5e3"
  positive: "#22694b"
  positive-soft: "#dff1e7"
  focus-ring: "#65a99f"
typography:
  display:
    fontFamily: 'Aptos, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'
    fontSize: "4.25rem"
    fontWeight: 680
    lineHeight: 1.16
    letterSpacing: "-0.04em"
  headline:
    fontFamily: 'Aptos, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'
    fontSize: "2.7rem"
    fontWeight: 680
    lineHeight: 1.16
    letterSpacing: "-0.025em"
  title:
    fontFamily: 'Aptos, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'
    fontSize: "1.55rem"
    fontWeight: 680
    lineHeight: 1.16
    letterSpacing: "-0.025em"
  body:
    fontFamily: 'Aptos, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'
    fontSize: "1rem"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: 'Aptos, "Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif'
    fontSize: "0.68rem"
    fontWeight: 720
    lineHeight: 1.25
    letterSpacing: "0.015em"
rounded:
  index: "7px"
  sm: "8px"
  control: "10px"
  md: "14px"
  lg: "16px"
  pill: "999px"
spacing:
  xs: "0.45rem"
  sm: "0.75rem"
  md: "1rem"
  lg: "1.5rem"
  xl: "2rem"
  2xl: "2.5rem"
  section: "5rem"
components:
  button-primary:
    backgroundColor: "{colors.accent}"
    textColor: "{colors.surface}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    padding: "0.72rem 1rem"
    height: "2.75rem"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    typography: "{typography.body}"
    rounded: "{rounded.control}"
    padding: "0.72rem 1rem"
    height: "2.75rem"
  content-card:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.lg}"
    padding: "2rem"
  status-badge:
    typography: "{typography.label}"
    rounded: "{rounded.pill}"
    padding: "0.45rem 0.65rem"
---

# Design System: Short-Form Content Orchestrator

## Overview

**Creative North Star: "The Quiet Creative Desk"**

This is an operate-and-read interface for a non-technical creator. It feels like a calm, premium document workspace: generous space, precise hierarchy, warm green neutrals, and restrained state color. The interface now carries a saved direction through durable script generation, independent Critic review, production-readiness resolution, and explicit human publication confirmation without making the orchestration engine feel like a dashboard or terminal.

**Key Characteristics:**

- Editorial breathing room over dashboard density.
- White reading surfaces on a soft sage canvas.
- Deep green-black typography with teal reserved for action and selection.
- Plain-language labels and state cues that remain legible without color.
- Guided disclosure for complex input, with consequential choices confirmed before mutation.
- Production packages that keep the final script, Critic verdict, provenance, assets, placeholders, and outstanding work in one readable dossier.

## Colors

The frontmatter palette is normative. Canvas, surface, ink, line, and accent tokens define the base system; info, warning, danger, and positive each pair a dark semantic color with a pale background.

### Status semantics

- **Neutral:** saved or inactive states; subtle surface with explicit text.
- **Positive:** ready, available, or complete.
- **Warning:** unresolved requirements or attention needed.
- **Danger:** unavailable, invalid, or failed.
- **Info:** informational persisted state.
- **Accent:** selected direction, active context, or the primary action.

**The Color-Plus-Language Rule.** Status is always written as text; the dot and color reinforce meaning but never carry it alone.

**The Rare Accent Rule.** Use teal for primary actions, selected content, links, and small emphasis fields—not as a general page fill.

## Typography

One UI family serves every role: Aptos first, then the Segoe/system stack. The character is modern and quiet, with compact editorial headings and readable long-form copy.

- **Display:** home hero only; bold scale, tight tracking, and a short measure (about 9–12 characters).
- **Headline:** page and session identity.
- **Title:** section and card headings.
- **Body:** interface copy at the base size; markdown increases line-height to `1.7` and stays within the `74ch` reading measure.
- **Label:** compact uppercase metadata and statuses. Use sparingly; never set paragraphs in this style.
- **Technical exception:** raw debug JSON uses `Consolas, "Cascadia Mono", monospace` at `0.75rem/1.55` only inside the collapsed developer panel.

**The One-Family Rule.** Do not introduce a display face or monospace aesthetic into the creator-facing interface.

## Layout

The centered shell is capped at `1180px`, with `2.5rem` total horizontal inset on larger screens and `1.5rem` on small screens. Primary pages use generous vertical rhythm (`4.5rem` top, `6rem` bottom); white surfaces hold discrete records and document sections. Long-form text is capped at `74ch` even when its enclosing card is wider.

The home hero uses a two-column editorial split; list cards divide content from actions; session detail pairs a sticky `12rem` section index with the document. Repeated data grids use two to four equal columns, collapsing before they become cramped.

Workflow forms use numbered, full-width sections separated by strong rules. Choices appear before details: mode and category cards establish intent, DIRECTED-only constraints reveal in place, and the remaining brief unfolds as named subsections. Checkpoint and operation pages narrow to an `880px` reading column; concept candidates may use three equal columns only while each remains comfortably reviewable.

The script result opens with a responsive readiness hero: the saved script status leads at large scale, the shoot and publication badges sit in a separate status column, and the contextual action spans the full width below. The production package then pairs a sticky `13rem` section index with a single document column. Resolution rows use a four-part desktop grid—item, resolution, notes, action—while the publication confirmation stays within a `780px` reading surface.

- **At `1050px`:** the home becomes one column, concepts stack, the detail index becomes a horizontal scroll rail, and auxiliary card columns narrow.
- **At `760px`:** the app bar wraps, the navigation scrolls horizontally, all major cards and data grids become one column, the session status grid remains two columns, section padding drops to `1.4rem`, and long-form production tables become labeled stacked rows. The readiness hero stacks, its primary action becomes full-width, each resolution form becomes one column, and publication actions reverse into a vertical sequence with full-width buttons.

**The Reading-First Rule.** Preserve reading measure and clear section boundaries before preserving column count.

## Elevation & Depth

The system is mostly flat and uses tone, rules, and containment for hierarchy. Standard cards use one quiet ambient shadow (`0 8px 24px rgba(23, 35, 33, 0.06)`); the dark session hero alone uses a stronger contextual shadow (`0 16px 44px rgba(23, 35, 33, 0.12)`). Sticky chrome is separated with a translucent bottom rule, not a large shadow.

**The Quiet Depth Rule.** Shadows communicate grouping, never decoration; nested content uses borders or tonal fills instead of stacking more shadows.

## Shapes

Corners are gently rounded rather than bubbly. Use `16px` for major cards and document sections, `14px` for nested panels, `10px` for controls and alerts, `8px` for compact navigation, and pills only for badges, chips, and mode stamps. Borders are one pixel and cool gray-green; dashed borders belong only to empty states. Circular geometry is limited to status dots and the error mark.

## Components

### Navigation

The sticky app bar uses a translucent canvas fill and a single bottom rule. Navigation links are compact, rounded text controls: soft ink at rest, subtle-surface on hover, and solid dark ink with white text for the current page. Unavailable destinations stay visible, say “Coming next,” and use reduced opacity plus `aria-disabled`.

### Buttons and links

Buttons are at least `2.75rem` high, use semibold text, and move down `1px` on active press. Primary buttons use accent-to-accent-strong hover; secondary buttons are white with a strong border that turns accent on hover. Inline actions remain underlined text links. All keyboard-focusable elements use a `3px` focus ring with `3px` offset.

### Cards and document surfaces

Major content is a white, large-radius surface with `2rem`–`2.5rem` padding and the standard ambient shadow. Nested concept cards use a one-pixel line and a near-white fill; selected content changes both border and background. Dense content is separated by top rules rather than additional containers.

### Choice cards and progressive forms

Choice cards make a radio control, short title, and explanatory copy one generous target. The selected state changes both the inner border and the background; hover and focus remain distinct. Use them for a small set of mutually exclusive, consequential choices—not as decorative cards. Progressive sections expose dependent controls in place; DIRECTED fields use a restrained accent rule and subtle surface rather than a modal or separate page.

Repeatable fields keep each fact, asset, or boundary as a separate plain-text row with a labeled remove action and a quiet “Add another” control. Keep one empty row when the final item is removed, renumber accessible labels after changes, and never ask creators to enter arrays or JSON.

### Operation state

One centered operation surface represents exact persisted `QUEUED`, `RUNNING`, `SUCCEEDED`, or `FAILED` work with profile, direction, category, and a text status. Script continuation uses the title “Generating your script” and explains that Creator, Critic, and readiness review are completing in the background. The animated three-dot mark suggests activity without inventing progress; reduced-motion users receive a static mark. Failure preserves the operation context, exposes one safe retry, and keeps technical detail collapsed.

### Review, confirmation, and completion

Candidate cards give every reviewed direction equal visual weight and keep Critic verdicts descriptive rather than ranked. If a structured summary is unavailable, show a warning note and expand the exact persisted full text as the primary review artifact; disable selection when neither form is reviewable. Confirmation uses a dedicated quiet surface with Back and Confirm actions so the mutation is unmistakable.

Direction-selected success uses one positive check, the locked direction, and a restrained next-step form. At the saved `SCRIPT_CONTEXT_CHECK` boundary, Generate Script continues with the persisted provider profile; only a legacy session without a saved profile reveals the compact provider choice. The action creates a durable script operation, so the checkpoint must not imply that a script already exists.

### Readiness hero and production package

The readiness hero makes the two exact, orthogonal status systems unmistakable: script is `DIRECTION_SCRIPT` or `READY_TO_SHOOT`; publication is `NOT_READY` or `READY_TO_PUBLISH`. The hero uses a warning top rule for action-required scripts and a positive rule for shoot-ready scripts, while badges retain their full language: “DIRECTION SCRIPT — ACTION REQUIRED,” “READY TO SHOOT,” “NOT READY FOR PUBLICATION,” and “READY TO PUBLISH.” It offers publication review only when the saved script is ready to shoot and publication is not ready; a cleared package shows the recorded human confirmation instead.

The production package is one numbered document: Final script, Critic verdict, Facts & provenance, Assets, Readiness & outstanding items, and conditional Resolution actions. Prefer structured production fields—Hook, Spoken Audio, On-Screen Text, Timeline / Shot Plan, Editing Notes, Call to Action, Payoff, and Progression—when they contain useful content. Otherwise render the complete persisted raw script safely. The Critic block keeps Structural Verdict and Core Idea Fidelity side by side, with structural problems, optional opportunities, or safely rendered raw evaluation beneath.

Provenance and asset inventories use compact status-led rows. Readiness lists only persisted unresolved issues, factual claims, provenance conflicts, placeholder requirements, unknown assets, and production tasks; it never reconstructs historical blocking reasons or promotes status after display.

### Resolution and publication forms

Each resolution row represents one existing runtime item and carries its item kind and exact identifier, a required choice of Verified, Replaced, Removed, or Otherwise resolved, optional notes, and a quiet Save resolution action. Never provide a generic “resolve all” control. Saving an item may change the persisted outstanding lists, but the UI explicitly states that this does not promote script readiness on its own.

Publication confirmation is a separate `780px` human gate reached only from a saved `READY_TO_SHOOT` package. Show any remaining resolvable items in a warning block, require the unchecked statement “I explicitly confirm this script is cleared for publication,” allow optional notes, and keep Return to script beside Confirm for publication. The checkbox must never be preselected or inferred from navigation; only the runtime may write `READY_TO_PUBLISH` after all clearance conditions pass.

### Badges, stamps, and chips

Status badges combine a dot, uppercase label, semantic pale fill, and dark semantic text. Mode stamps omit the dot but share pill geometry. Chips are non-interactive bordered pills with neutral near-white fill. Never substitute a badge where a sentence or heading is needed.

### Empty, warning, and error states

Empty states are centered dashed containers or muted inset panels. Warnings use the warning pair and an explicit heading. Errors use the danger pair plus text and, at page level, a clear recovery button.

### Accessibility

Keep semantic headings, lists, descriptions, tables, landmarks, breadcrumbs, and disclosure controls. Preserve the skip link, visible `:focus-visible` treatment, `320px` minimum viewport support, color-plus-text statuses, safely rendered markdown, and reduced-motion override. Horizontal overflow is acceptable only for navigation rails or table content with no readable stacked form.

## Do's and Don'ts

### Do

- **Do** keep the engine’s saved truth visually distinct from explanatory UI copy.
- **Do** use spacing, typography, and rules as the primary hierarchy tools.
- **Do** keep creator-facing language calm, direct, and non-technical.
- **Do** make provider choice, background state, checkpoint ownership, and mutation confirmation explicit.
- **Do** preserve exact persisted full text as the fallback when a structured candidate summary is unavailable.
- **Do** present the saved final script as structured production fields when useful, with the complete safely rendered raw script as the fallback.
- **Do** show Structural Verdict, Core Idea Fidelity, provenance, assets, placeholders, and all persisted outstanding groups beside the script.
- **Do** preserve the exact readiness vocabularies: `DIRECTION_SCRIPT` / `READY_TO_SHOOT` and `NOT_READY` / `READY_TO_PUBLISH`.
- **Do** resume each saved session at the human-actionable screen implied by its pipeline stage.
- **Do** extend existing tokens first; add a token only when a value will recur.
- **Do** test every new component at desktop, `1050px`, and `760px`, including keyboard and reduced-motion behavior.

### Don't

- **Don't** introduce terminal motifs, neon colors, dense metric dashboards, generic Bootstrap patterns, or storefront branding.
- **Don't** invent extra status colors or encode meaning in color alone.
- **Don't** place long-form copy outside the reading measure or compress it to preserve a desktop grid.
- **Don't** add shadows to nested panels, chips, or badges.
- **Don't** show fake progress percentages, rank candidate directions, or collapse confirmation into the selection click.
- **Don't** imply that script generation finished while a `CONTINUE_SCRIPT` operation is queued or running.
- **Don't** reconstruct readiness, accept a forged item identifier, combine outstanding items into a blind approval, or visually imply that saving a resolution promoted readiness.
- **Don't** preselect publication confirmation or treat page arrival as human clearance.
- **Don't** create a new radius, font, or spacing value when an existing token is close enough.

### Extension rules

New screens should reuse the page shell, heading rhythm, document surfaces, buttons, badges, readiness hero, resolution row, and confirmation grammar before defining new patterns. A new primitive belongs in the system only after it appears in more than one context; a one-off should remain local. Any new status must define a plain-language label, accessible text contrast, and a non-color cue. New motion must be brief, state-driven, and disabled by the existing reduced-motion rule.
