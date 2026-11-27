# Task Plan: rea-pcb

## Goal

Turn a physical board into a readable, netlist-exact schematic in an offline desktop app:
scans -> `.PcbDoc` (scan step) -> `.SchDoc` (v1 step).

## Phases

- [x] Phase 1: Interview and feasibility probes (2026-11-24)
- [x] Phase 2: Write spec, notes and CLI plan
- [x] Phase 3: Barry reviews `plan/` and picks an execution method
- [x] Phase 4: Build the command line (`plan/2026-11-24-cli.md`), Tasks 1-10 (2026-11-26)
- [x] Phase 4b: Grill and spec the scan step, physical board -> `.PcbDoc` (`plan/scan-spec.md`, 2026-11-26)
- [ ] Phase 5: A person opens one generated `.SchDoc` and one test `.PcbDoc` in Altium (scan plan Task 1)  <- current
- [x] Phase 5b: Build `rea-pcb scan` (`plan/2026-11-26-scan.md`, Tasks 1-10, synthetic scans; branch `feat/scan`, 2026-11-27)
- [ ] Phase 6: Plan and build the window, covering both steps
- [ ] Phase 7: Acceptance: v1 on HL1111_B1 (stripped) and two unseen boards; scan step on real scans (scan plan Task 11)

## Decisions Made

See `plan/spec.md`. Plan-level choices that Barry has not reviewed yet:

- Python 3.12 + altium-monkey, because it read Barry's files.
- Separate SchDoc reader built on olefile, so the writer is not checked by its own library.
- More than 100 parts: several `.SchDoc` files joined by global labels.
- SVG from the command line; PDF arrives with the window.

## Blocked On Barry

- P0: review of this plan.
- P1: two more boards; one pre-schematic `.PcbDoc`; `ESD_U` and `Connect` libraries.
- P2: LLM decision; confirm Windows first.

## Errors Encountered

See "Traps found" in `plan/notes.md`.

## Status

**Phase 5.** The command line is built and committed on `feat/cli` (70 tests pass, 1 skipped:
BG0249 is not on disk). No generated file has been opened in Altium yet.

Open after the 2026-11-26 review: parts are never rotated (decap orientation is mixed), the top
third of the A3 sheet stays empty, and the SVG overlap test ignores symbol pin names, so unhidden
power pins can overlap body text (U1). pillow 12.3.0 and lxml 6.0.2, pulled in by altium-monkey,
have known CVEs with fixes in 13.0.0 and 6.1.0.
