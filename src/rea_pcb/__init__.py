"""rea-pcb: Convert redrawn Altium .PcbDoc files into netlist-exact .SchDoc schematics."""

from rea_pcb.board import check_unique, read_board
from rea_pcb.checks import check_drawing, check_netlist
from rea_pcb.copper import declared_groups, find_groups, split_pads
from rea_pcb.findings import Finding, find_findings
from rea_pcb.layout import LayoutConfig, place, place_sheets, text_box
from rea_pcb.model import Board, BoardError, Copper, Groups, PadKey, Part
from rea_pcb.names import NetName, name_nets
from rea_pcb.pipeline import generate
from rea_pcb.report import Answers, Report
from rea_pcb.routing import route
from rea_pcb.sch_reader import DrawnPin, RawPart, SchView, read_sch
from rea_pcb.sch_writer import Drawing, Placed, bounds, pin_points, render_svg, write
from rea_pcb.symbols import Choice, Level, Symbol, choose, load_symbols, mapping_key, normalise

__all__ = [
    "Answers",
    "Board",
    "BoardError",
    "Choice",
    "Copper",
    "Drawing",
    "DrawnPin",
    "Finding",
    "Groups",
    "LayoutConfig",
    "Level",
    "NetName",
    "PadKey",
    "Part",
    "Placed",
    "RawPart",
    "Report",
    "SchView",
    "Symbol",
    "bounds",
    "check_drawing",
    "check_netlist",
    "check_unique",
    "choose",
    "declared_groups",
    "find_findings",
    "find_groups",
    "generate",
    "load_symbols",
    "mapping_key",
    "name_nets",
    "normalise",
    "pin_points",
    "place",
    "place_sheets",
    "read_board",
    "read_sch",
    "render_svg",
    "route",
    "split_pads",
    "text_box",
    "write",
]
