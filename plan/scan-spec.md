# rea-pcb scan Spec: physical board -> .PcbDoc

Confirmed by Barry on 2026-11-26 (grilling rounds 1-4, decisions Q1-Q22). Research with sources:
"Board capture research" in `plan/notes.md`. The v1 spec (`plan/spec.md`) still applies to the
`.PcbDoc -> .SchDoc` step.

## Purpose

Today the team redraws a client's physical board in Altium by hand. `rea-pcb scan` replaces that
redraw: scans of the physical board in, a `.PcbDoc` out, then the existing step turns it into a
`.SchDoc`. A person does as little as possible.

## Scope

- In: 1-2 layer boards. The board may be destroyed (parts removed, mask stripped). (Q2, Q3)
- Out: 4+ layer boards, X-ray/CT, a manufacturable clone, Gerber output, controlling the scanner.
- The `.PcbDoc` is schematic-grade: exact connectivity, pads, parts, designators and markings.
  Copper shapes only need to be approximately right. Clone-grade layout is later, if ever. (Q1, Q10)

## Capture (Q4, Q9, Q13, Q16, Q19)

- Flatbed scanner, at least 1200 dpi true optical, with a transparency (backlight) lid.
- Five scans per board, imported as image files (the app does not drive the scanner):
  1. `top` and 2. `bottom` with parts on;
  3. `bare_top` and 4. `bare_bottom` with parts removed, solder mask left on;
  5. `backlit`: bare board lit from behind, showing every hole.
- The solder mask is stripped only when the app asks for it (it cannot see the copper through it).
- The board may lie in any position and rotation. No jig or alignment marks.
- Each scanner is calibrated once; the correction is a settings file a person can edit.
- Scans are client data: kept in a local folder for each board, never committed or uploaded. (Q22)

## What the app does (Q5, Q6, Q7, Q8, Q14, Q15, Q20)

- Aligns the five scans; finds copper, exposed pads, holes and vias; groups pads into parts.
- Classical image processing first. An offline image model only where real scans show classical
  processing fails. Never a network service.
- Reads designators (silkscreen) and part markings with offline OCR. A person fills only what it
  cannot read.
- No designators on the board: assigns them by part type in reading order (U1, R1, C1...), marked
  "assigned", not a person task.
- Pin numbers: package rules (e.g. SOIC counter-clockwise) from the pin-1 dot, notch or bevel;
  polarity marks for diodes and other polarised parts; two-pin passives in any order. Pin 1 not
  visible -> person task.
- Footprints: built from the pads found. Name from the team's `.PcbLib` when one matches, else from
  the pad pattern (`0805`, `SOT223`, `SOP8`...), else `UNKNOWN_<n>PAD`.

## What a person does (Q5, Q8, Q11)

1. Desolder the parts and make the five scans.
2. Answer the items the app flags (accept, change, or "probe").
3. Measure with a meter the connections the app lists as uncertain. The meter wins over the image.

Target: at most 15 minutes of answering and probing on a 40-part board. Everything the app is
confident about passes without review. Unmarked passives get the value `unmeasured` and a list;
measuring them is optional and outside the 15 minutes. `unmeasured` is never saved as a mapping rule.

## Stops and warnings

- A via touching no copper on either outer layer -> stop: "inner layers suspected: not supported". (Q21)
- Scans under 1200 dpi, a missing scan, or a board touching the image edge -> stop with a clear message.
- Everything else uncertain is a flag or a probe task. Generation never stops midway.

## Done when (Q12, Q17)

On HL1111_B1 plus two hand-redrawn boards not used during development:

1. The netlist from scans equals the hand-redrawn `.PcbDoc` netlist exactly (HL1111_B1: 23/23 pad
   groups) after a person answers the flagged items.
2. A person's answering and probing time is at most 15 minutes per board, logged in `plan/notes.md`.

## Build order (Q18)

1. Phase 5: a person opens one generated `.SchDoc` and one test `.PcbDoc` in Altium.
2. `rea-pcb scan` as a command (`plan/2026-11-26-scan.md`). Flags are answered in an answers file,
   with an overlay image per flag.
3. The window, covering both steps.

## Still needed from Barry

- Is the physical HL1111_B1 still in the office? Roughly how many hand-redrawn boards are?
- A scanner with a transparency lid (none owned; check current specs before buying).
- Team `.PcbLib` files, plus `ESD_U.SCHLIB` and `Connect.SCHLIB`.
