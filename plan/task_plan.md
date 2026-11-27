# Task Plan: rea-pcb v1

## Goal

Turn a redrawn `.PcbDoc` into a readable, netlist-exact schematic in an offline desktop app.

## Phases

- [x] Phase 1: Interview and feasibility probes (2026-11-24)
- [x] Phase 2: Write spec, notes and CLI plan
- [ ] Phase 3: Barry reviews `plan/` and picks an execution method  <- current
- [ ] Phase 4: Build the command line (`plan/2026-11-24-cli.md`)
- [ ] Phase 5: A person opens one generated file in Altium
- [ ] Phase 6: Plan and build the window
- [ ] Phase 7: Acceptance on HL1111_B1 (stripped) and two unseen boards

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

**Phase 3.** No product code exists. Nothing is committed.
