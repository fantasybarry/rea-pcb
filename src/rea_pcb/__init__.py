"""rea-pcb: Convert redrawn Altium .PcbDoc files into netlist-exact .SchDoc schematics."""

from rea_pcb.board import check_unique, read_board
from rea_pcb.model import Board, BoardError, Copper, Groups, PadKey, Part

__all__ = [
    "Board",
    "BoardError",
    "Copper",
    "Groups",
    "PadKey",
    "Part",
    "check_unique",
    "read_board",
]
