"""Unambiguous CODATA 2018 SI physical constants (layer 2: ir).

SI vector order: [M, L, T, I, Theta, N, J] = [kg, m, s, A, K, mol, cd].
"""
from __future__ import annotations

from typing import Dict, List, Tuple

# Unambiguous CODATA 2018 SI physical constants: symbol -> (value, si_unit, si_dim)
# SI vector order: [kg, m, s, A, K, mol, cd]
STANDARD_SI_CONSTANTS: Dict[str, Tuple[float, str, List[int]]] = {
    "R_gas": (8.314462618, "J/(mol*K)", [1, 2, -2, 0, -1, -1, 0]),
    "F_far": (96485.33212, "C/mol", [0, 0, 1, 1, 0, -1, 0]),
    "k_B": (1.380649e-23, "J/K", [1, 2, -2, 0, -1, 0, 0]),
    "c": (299792458.0, "m/s", [0, 1, -1, 0, 0, 0, 0]),
    "c_light": (299792458.0, "m/s", [0, 1, -1, 0, 0, 0, 0]),
    "N_A": (6.02214076e23, "1/mol", [0, 0, 0, 0, 0, -1, 0]),
    "g0": (9.80665, "m/s^2", [0, 1, -2, 0, 0, 0, 0]),
    "g_0": (9.80665, "m/s^2", [0, 1, -2, 0, 0, 0, 0]),
    "h": (6.62607015e-34, "J*s", [1, 2, -1, 0, 0, 0, 0]),
    "h_planck": (6.62607015e-34, "J*s", [1, 2, -1, 0, 0, 0, 0]),
    "hbar": (1.054571817e-34, "J*s", [1, 2, -1, 0, 0, 0, 0]),
    "sigma_SB": (5.670374419e-8, "W/(m^2*K^4)", [1, 0, -3, 0, -4, 0, 0]),
}

# Strict unambiguous subset allowed for NL auto-binding (Section 5.1):
# Bare `R`, `F`, `c`, `G`, `h` are ambiguous and are NEVER auto-bound in NL.
NL_AUTOBIND_CONSTANTS: Dict[str, Tuple[float, str, List[int]]] = {
    k: STANDARD_SI_CONSTANTS[k]
    for k in ("R_gas", "F_far", "k_B", "c_light", "N_A", "g_0", "h_planck", "hbar", "sigma_SB")
}
