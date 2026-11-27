# rea-pcb v1 Spec

Confirmed by Barry on 2026-11-24. Evidence for every measured claim is in `plan/notes.md`.

## Purpose

Clients send physical boards. The team redraws the copper in Altium. rea-pcb turns that
redrawn `.PcbDoc` into a readable schematic. It is the team's own tool, used on boards
clients have handed over.

## Scope

In v1: redrawn copper -> schematic.

Not in v1: photos or scans -> copper, Gerbers, datasheet lookup, repairing an old schematic,
writing to the client's `.PcbDoc`, linking part IDs back to the PCB, any LLM, KiCad.

The LLM decision is deferred by Barry. v1 must work completely without one.

## Input

- Required: one `.PcbDoc` with copper, footprints, designators and Comment values.
  Pad nets may be missing or named `UnNamedNet*`.
- Optional: team `.SchLib` files, past `.SchDoc` files (symbols and style), a saved mapping file.
- Input files are opened read-only and never modified.

## Nets

- Connectivity is computed from copper geometry. Copper is the authority.
- If pads already carry nets, the two are compared. A difference is a warning shown to the
  user. Copper is never changed.
- Pads with no copper connection stay unconnected.

## Decisions the app makes

| Level | When | App does |
|---|---|---|
| Proven | Read from copper, pads or designators | Uses it |
| Strong | Saved choice, symbol name stored in the PCB, exact part-number match, or generic R/C/D/connector; pins equal pads; one candidate | Uses it, shows why, can be undone |
| Likely | Near match, or a guessed GND/power net | Preselects it, user confirms |
| Unknown | Damaged part, no match, conflicting evidence | Generic box, asks the user |

- Pins equal pads is a hard requirement at every level.
- All questions appear together. Generation never stops midway.
- Answers are saved per footprint + value. Damaged or empty values are never saved as a rule.
- Export is allowed with unresolved parts. They are generic boxes, listed in the report.

Symbol source order: team libraries, past `.SchDoc` files, generic box.

## Net names

- Keep meaningful existing names. `UnNamedNet*` and `Net<REF>_<PAD>` are not meaningful.
- Suggest GND and power names at level Likely.
- Name the rest like `NetC9_1`.

## Layout

- HL1111_B1.SchDoc conventions: A3 sheet, power symbols, grouped decoupling capacitors.
- Connectors at left and right edges, power at top, GND at bottom, small parts beside the IC
  they connect to, matching circuits drawn alike, net labels in place of long wires.
- No overlapping text or symbols.
- One sheet up to about 100 parts, then split by block.

## Warnings (never block export)

- Both pins of a part on one net (HL1111_B1: D4).
- Value and marking code disagree (HL1111_B1: R2 `3.3K 5% (103)`).
- Single-pin nets.
- Missing or damaged (`破损`) values. The exact text is kept and no value is guessed.
- Copper and pad nets disagree.

ERC warnings do not fail a run.

## Output

- `.SchDoc`, an SVG image (PDF comes with the window), and a JSON report of evidence,
  warnings, unknowns and questions.
- The export is labelled "not verified in Altium" until a person has opened one.
- Opening in AD25 is not required.

## Application

- Desktop app with its own window, offline, no accounts, no server.
- Assumption, not stated by Barry: Windows first, macOS for development.
- In-app edits: change a symbol, rename a net, move a block, regenerate. Finer edits happen in Altium.
- `altium-monkey` is AGPL-3.0: private team use is the basis here. Recheck before distributing or hosting.
- From REA (`~/rea`): the principles only (local, evidence shown, unknowns stay unknown). No REA code.

## Done when

On HL1111_B1 with symbol names, schematic IDs and net names removed, and on two more boards
not used during development:

1. Every net matches exactly, and unconnected pads stay unconnected.
2. No overlapping text or symbols, and no pins missing from the drawing.
3. Every symbol is correct or flagged.

Generation and cleanup times are logged, not judged. Time the next hand-drawn board as a baseline.

## Build order

1. Command line (`plan/2026-11-24-cli.md`).
2. One generated file opened in Altium by a person. Not an acceptance requirement; it is the
   cheapest way to find a fatal export problem.
3. The window, planned separately after 1 passes.

## Still needed from Barry

- Two more boards with finished schematics.
- One `.PcbDoc` saved before its schematic was drawn.
- `ESD_U.SCHLIB` and `Connect.SCHLIB`.
