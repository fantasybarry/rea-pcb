# Notes: measured facts

All probes ran on 2026-11-24 on macOS (M2), Python 3.12, altium-monkey 2026.9.22,
shapely 2.2.0, olefile 0.47. Probe scripts were throwaway and are not in the repo.
No generated file has been opened in Altium.

## HL1111_B1 (Barry's sample, read-only)

SHA-256 prefix: PcbDoc `d4282811e434`, SchDoc `ee34bcb39592`.

- 43 components, 127 pads (123 on components, 4 free), 18 nets, 29 vias, copper on layers 1 and 32.
- PCB and SchDoc netlists: 18/18 groups and names identical. Both read with altium-monkey.
- Copper only: 23/23 groups match (18 nets + 5 unconnected pads:
  U1.1, U1.12, U1.13, U44.1, U5.1).
- The PCB holds symbol names and schematic IDs on 43/43 components. It must be stripped for tests.
- Polygons are named `UnNamedNet4`, `UnNamedNet10`. Inference: copper was redrawn before the schematic.
- D4 (3.0SMBJ36CA) has both pins on GND. R2 reads `3.3K 5% (103)`; 103 means 10K. Check both on the physical board.
- `破损` (damaged) parts: C5, C7, D2, D3, U2.
- Footprint `U3` is used by both U2 (MOSFET symbol) and U3 (regulator symbol). `1206` is used by R and C.
- Expected decisions when stripped (estimate, not run): Strong 40, Likely U1, Unknown U2 and U3.

## altium-monkey behaviour

- `AltiumPcbDoc.from_file(path)`, `AltiumSchDoc(path_or_None)`, `AltiumSchLib(path)`.
- PCB coordinates are 1/10000 mil integers. Pad layer 74 is multilayer; 1 top, 32 bottom.
  Copper layers are 1-32. `component_index` and `net_index` are None when absent.
- SchDoc placement input is in mils. Stored SchDoc units are 10 mil.
- `SchDoc.extract_schlib()` returns an `AltiumSchLib` that must be saved. 10/10 HL1111 symbols came back.
- Symbol names are sanitised (`/` becomes `_`).
- `make_sch_wire`, `make_sch_power_port`, `make_sch_net_label`, `make_sch_no_erc`,
  `make_sch_junction` + `doc.add_object(...)`. Wire + port saved, reloaded and netlisted.
- `make_sch_power_port` wrote `ShowNetName=F` by default. Pass `show_net_name=True`.
- `component.get_pin_hotspot(designator)` gives the electrical end in mils.

### Traps found

1. **Reload counts prove little.** 10/10 symbols reloaded while all were drawn in the wrong place.
   Check positions and look at the image.
2. **PartCount.** Altium files store parts + 1 (Cap = 2, CD4013 = 3). New files got parts (1, 2).
   `set_part_count(parts + 1)` fixes the stored value (checked for CD4013).
3. **LibraryPath** is written as the local path. Set it to `*`.
4. **Hidden shared pins.** CD4013 pin 7 is hidden and shared by both units. Altium omits
   `OwnerPartId` on these records. Not a lost pin.
5. **Open problem:** after unhiding pin 7 and placing a GND port on it, altium-monkey's own
   netlist did not list U1.7 (7/7 attempts, with and without a wire). In HL1111_B1 it does.
   The independent reader must decide; see plan Task 5.
6. **Chinese text.** New files write `Text=??` plus a correct `%UTF8%Text`. Altium's own file
   writes GBK `Text` plus `%UTF8%Text`. Whether Altium accepts ours is unknown.
   U5/U44 descriptions are GBK shown as Latin-1.

## Raw SchDoc format (read with olefile)

Stream `FileHeader`: repeated 4-byte little-endian header (low 24 bits = length) then
`|KEY=VALUE|...` text ending in NUL. Record 0 is the header. Types: 1 component, 2 pin, 17 power
port, 22 no-ERC, 25 net label, 27 wire, 29 junction, 34 designator, 41 parameter.

- Pin owner component index = `OwnerIndex + 1` (137/137).
- Missing `OwnerPartId` on a pin = shared by all units.
- A wire end, pin, port, label or junction on a wire's interior joins that wire. Two wires crossing mid-segment do not join.
- A rectangle without `Color`/`AreaColor` reopens as solid black. Generic boxes use #800000 border, #FFFFB0 fill.
- Pin hotspot = Location + PinLength along `PinConglomerate & 3` (0 right, 1 up, 2 left, 3 down).
- Hidden pin = `PinConglomerate & 4`.

## BG0249 (public Luxonis board)

47 components, 138 pads, 79 vias, copper tracks on layers 1, 3, 32, plus filled regions.
Useful for inner layers and regions, which HL1111_B1 does not have.

## External facts

- Altium PCB-to-schematic sync carries only designator, comment and footprint, plus net changes
  from pin/part swaps: https://www.altium.com/documentation/altium-designer/keeping-schematics-pcb-synchronized
- REA (`morluto/rea`): software targets only. Searching its tracked files for Altium, KiCad,
  PcbDoc, netlist or schematic found nothing.

## Board capture research (2026-11-26, web, for `plan/scan-spec.md`)

Verified unless marked inference.

- No tool, open or commercial, turns scans of a board into an Altium `.PcbDoc` with components and
  nets offline. Best existing route into Altium: image -> copper -> Gerber -> CAM Editor
  "Netlist > Extract" + "Export to PCB": nets and copper, no components
  (https://www.altium.com/documentation/altium-designer/cam-editor-reverse-engineering-pcbs).
- 1200 dpi flatbed is about 21 um/pixel and reads most 0402 markings; scan both sides, register,
  desolder and strip mask where parts hide traces
  (https://jlcpcb.com/blog/pcb-reverse-engineering-guide,
  https://hackaday.com/2020/09/01/perfect-photographs-for-pcb-reverse-engineering).
- 4+ layers need micro-CT (6-layer CT took over 18 hours) or destructive delayering
  (https://en.wikipedia.org/wiki/PCB_reverse_engineering).
- "If a drawn connection disagrees with the meter, the meter wins" (JLCPCB guide above). Shops compare
  a flying-probe netlist with the scan netlist
  (https://iconnect007.com/article/134608/testing-todd-coming-back-to-lifedesign-recovery/134611/pcb).
- Open tools are early: re:trace (MIT) self-reports 40-70% trace recovery on synthetic renders
  (https://github.com/ericrihm/retrace); PCBRE (GPLv2+) undocumented, not working on Windows/macOS
  (https://github.com/pcbre/pcbre).
- Datasets: FICS-PCB (31 boards, components), FPIC (93 boards, components + text), PCB-Vision
  (53 boards). None has copper-trace ground truth for optical scans of 1-2 layer boards
  (https://eprint.iacr.org/2020/366, https://physicaldb.ece.ufl.edu/?p=370,
  https://rodare.hzdr.de/record/2704). Inference: an image model would need our own labelled scans.
- altium-monkey 2026.9.22 has a PcbDoc writer: `add_component`, `add_pad`, `add_track`, `add_via`,
  `add_region`, `add_net`, `set_outline_vertices_mils`, `save`. Not yet tested by us.
  `add_net` documents net-name matching as case-insensitive: `GND` and `gnd` are one net in Altium.

## Scan-step dependencies (2026-11-27)

- opencv-python 5.1.0.95 (Apache-2.0), numpy 2.5.5 (BSD-3-Clause), pillow 12.3.0 (MIT-CMU).
- rapidocr-onnxruntime 1.4.4 (Apache-2.0): PP-OCRv4 detection/recognition models ship inside the
  wheel, so OCR runs offline (tested with sockets disabled). Pulls onnxruntime 1.32.0 and needs
  opencv-python (not -headless): having both installs two copies of `cv2`, and removing one
  deletes the shared files (seen 2026-11-27; fixed with `uv sync --reinstall-package opencv-python`).
- Synthetic designator recall is 24-25 of 31 printed labels (PIL default font); real silkscreen
  recall is unmeasured until scan Task 11. A read designator never went to the wrong part.
- Known limit: a clipped marking can read with high confidence (e.g. "3.0SMBJ36C" at 0.99 when the
  last letter ran under a band). Nothing flags that today.
- pillow and lxml cannot be raised past their known CVEs (fixes: pillow 13.0.0, lxml 6.1.0):
  altium-monkey 2026.9.22 pins `pillow==12.3.0` and `lxml==6.0.2` exactly. Needs a newer
  altium-monkey release, or an override we would have to test ourselves.

## Scan step: state after build and review (2026-11-27)

Branch `feat/scan` (from `8cfe0c3`): Tasks 1-10 built on synthetic scans of HL1111_B1; 156 tests
pass, 1 skipped (BG0249 absent). A fresh whole-branch review found 4 Critical and 6 Important
issues; the 4 Critical and 5 Important were fixed, each with a test that failed first:

- C1/C2 solder bridges (SMD and through-hole) were silent shorts or dropped: now cut across the
  gap, kept per side, and asked about (off by default). Found on the way: through-hole rings read
  as silkscreen, and round pads written as rotated squares touching the next pin.
- C3 silkscreen lying along a gap joined two traces: inferred copper that joins two separately
  seen areas is now unclear (costs about 7 meter checks on synthetic HL1111_B1, all about real
  connections, kept by default).
- C4 chained or three-way unclear areas were never asked about: one graph (scan/probes.py) now
  clusters them and asks one question per extra net; answers never draw a denied connection.
- Unknown packages and polar chip parts (LED in 0805) no longer get confident numbers; the ECC
  fallback stops below 0.7 match; alignment works with tented vias (4 holes, rigid fit, RANSAC);
  bodies without pads and pin-like free pads are flagged.

Deferred minors: first matching team footprint wins; a rescan side loses its parts but the
SchDoc is still written (exit 0); three malformed-input cases exit 3 instead of 2; `calibrate`
has no catch-all; guessed pin-1 corners on rotated ICs.

Constants marked `ponytail:` to retune on the first real scans (scan Task 11): MIN_CONTRAST,
SILK_MAX_STROKE_MILS, _RING_COVER, _BODY_DIFF, THT_MIN_RING, _MIN_CORRELATION, _MAX_RMS,
CATHODE_PAD (team diode footprints), and the designator-recall figure (synthetic 24-25/31).
