"""HFSS integration (Phase 3).

The design loop is: the GUI synthesizes the target, the user models the part in
HFSS, exports a Touchstone .s2p, and the s2p is read back here to extract each
resonator's f / Q and re-solve the physical dimensions that hit the target
(`s2p.read_touchstone`, `s2p.extract_resonances`, `cwg.bind_to_measurement`).
Automated PyAEDT driving is the optional `automation` skeleton.
"""
from .s2p import read_touchstone, extract_resonances, measure_two_port
from .automation import (
    HFSSDriver, classify_variable, pyaedt_available, find_aedt_processes,
    write_touchstone, list_open_projects, scan_aedt_files, AEDT_VERSION,
)

__all__ = ["read_touchstone", "extract_resonances", "measure_two_port",
           "HFSSDriver", "classify_variable", "pyaedt_available",
           "find_aedt_processes", "write_touchstone",
           "list_open_projects", "scan_aedt_files", "AEDT_VERSION"]
