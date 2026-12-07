'''
library.py: the airfoils the GUI offers, and what mshGen does for each of them

mshGen selects built-in behaviour by airfoil *name* (LIMITATIONS_ai.md item 3). Offered are:
  - the name/file pairs that the example scripts use (LIBRARY, files in meshGeneration/airfoils);
  - generic NACA sections (4-digit, 5-digit, symmetric 65A-series; tools_ai/airfoils/naca.py) named "NACA<designation>",
    e.g. NACA4412 or NACA65A004. Their file is generated on first use into tools_ai/airfoils/generated/ (not in git;
    a case keeps its own copy, airfoil.txt). mshGen treats them as airfoils without built-in rules (generic block
    vertices and resolution, straight camber line), except NACA0020, which has built-in vertex positions.
New airfoil files need changes in mshGen (LIMITATIONS_ai.md item 18).
'''
import hashlib
import os
import re

import numpy as np
from scipy.interpolate import splev, splprep

from mshGen.tools_ai import paths
from mshGen.tools_ai.airfoils import naca

paths.enable_mshgen_import()
import mshGen.meshGeneration.aero_functions as af  # noqa: E402

FMC = ["FINE", "MEDIUM", "COARSE"]

# name -> file in meshGeneration/airfoils, description, examples using it
LIBRARY = {
    "Mrev-v2": dict(file="Mrev-v2.txt", description="MegAWES wing airfoil",
                    examples=["MegAWES_WING*", "MREV2_AIRFOIL"]),
    "Mrev-v2_aileron": dict(file="Mrev-v2_aileron.txt", description="MegAWES airfoil, aileron sections",
                            examples=["MegAWES_AILERON_IN", "MegAWES_AILERON_OUT"],
                            # mshGen's generic default exterior vertices cross for this airfoil (blockMesh:
                            # inward-pointing faces); its examples use hand-made settings files
                            defaults=False),
    "NACA0012": dict(file="NACA0012.txt", description="symmetric, 12 % thick (tail surfaces)",
                     examples=["NACA0012_AIRFOIL", "NACA0012_ELEVATOR", "NACA0012_RUDDER_*"]),
    "NACA2420": dict(file="NACA2420.txt", description="2 % camber, 20 % thick",
                     examples=["NACA2420_RIGHT_WING"]),
    "FFA_W3_211": dict(file="FFA_W3_211.txt", description="wind-turbine airfoil, 21 % thick",
                       examples=["FFAW3_AIRFOIL"]),
    # optional: the AP2 files are not in the repository (.gitignore); listed only where the file exists
    "AP2": dict(file="AP2_airfoil.txt", description="AP2 wing airfoil",
                examples=["AP2_WING", "AP2_WING_cut"], optional=True),
}

# Tabulated default resolution/grading (cmesh_default_parameters.py): scale R/c -> levels.
# Other airfoils use one generic set (tuned for R = 10c) for every scale.
DEFAULT_TABLES = {
    "NACA0012": {20.0: FMC, 10.0: FMC, 5.0: FMC, 3.0: FMC, 1.5: FMC, 1.0: ["COARSE"]},
    "Mrev-v2": {10.0: FMC, 5.0: FMC, 3.0: FMC},
}


# Generic NACA sections listed in the GUI next to the library (any other designation can be typed in)
NACA_PRESETS = ["NACA65A004"]
GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generated")


def naca_designation(name):
    '''Designation of a generated NACA airfoil name ("NACA65A004" -> "65A004"), None for library airfoils.'''
    if name in LIBRARY or not re.match(r"NACA", str(name)):
        return None
    try:
        d = naca.parse(name)[0]
    except ValueError:
        return None
    return d if "NACA" + d == name else None


def naca_name(designation):
    '''
    Airfoil name for a NACA designation typed by the user ("4412", "NACA 65A004", ...). Designations in the library
    (NACA0012, NACA2420) give the library airfoil, whose name selects mshGen's built-in rules (NACA0012's point
    order differs from generated files). Raises ValueError if the designation is not supported or its chord line
    leaves the airfoil (see naca.chord_line_problem).
    '''
    name = naca.name_of(designation)
    if name in LIBRARY:
        return name
    problem = naca.chord_line_problem(naca.coordinates(naca.parse(designation)[0]))
    if problem:
        raise ValueError("NACA " + naca.parse(designation)[0] + ": " + problem)
    return name


# mshGen rule set used for the defaults of generated NACA airfoils: NACA0020 gets mshGen's NACA interior vertex
# positions and wake corrections of the exterior vertices, and otherwise behaves as a name without built-in rules
# (file order as written, straight camber line, generic resolution), so the defaults match the mesh built later
# under the airfoil's own name. mshGen's generic exterior vertices fold the upper near-wake block (14) for most
# NACA sections.
NACA_RULES = "NACA0020"


def rules_name(name):
    '''Name under which mshGen is asked for the default vertices and resolution of the airfoil.'''
    return NACA_RULES if naca_designation(name) else name


def available(name):
    '''False for an optional airfoil whose file is not in meshGeneration/airfoils, or an unknown name.'''
    if naca_designation(name):
        return True
    return name in LIBRARY and (not LIBRARY[name].get("optional") or os.path.isfile(library_file(name)))


def names():
    return [n for n in LIBRARY if available(n)] + NACA_PRESETS


def has_defaults(name):
    '''False if mshGen's default block vertices are known not to work for this airfoil.'''
    return LIBRARY.get(name, {}).get("defaults", True)


def names_with_defaults():
    '''Airfoils that can be used for new wings or chosen in step 1 (mshGen's defaults work).'''
    return [n for n in LIBRARY if available(n) and has_defaults(n)] + NACA_PRESETS


def library_file(name):
    '''Coordinate file of a library airfoil, or of a generic NACA airfoil (generated on first use).'''
    d = naca_designation(name)
    if d is None:
        return os.path.join(paths.AIRFOILS_DIR, LIBRARY[name]["file"])
    filename = os.path.join(GENERATED_DIR, name + ".txt")
    if not os.path.isfile(filename):
        os.makedirs(GENERATED_DIR, exist_ok=True)
        tmp = filename + ".{}.tmp".format(os.getpid())
        naca.write(d, tmp)
        os.replace(tmp, filename)              # atomic: parallel sessions never read a half-written file
    return filename


def source(name):
    '''Where the airfoil comes from, as stored in case.json (airfoil.source).'''
    d = naca_designation(name)
    if d:
        return "generated: tools_ai/airfoils/naca.py, NACA " + d
    return "meshGeneration/airfoils/" + LIBRARY[name]["file"]


def info(name):
    '''Description and the examples using the airfoil (dict as LIBRARY values).'''
    d = naca_designation(name)
    if d:
        return dict(description=naca.describe(d), examples=[])
    return LIBRARY.get(name, {})


def file_hash(filename):
    with open(filename, "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()[:12]


def default_levels(name, mesh_scale):
    '''
    (scale used by mshGen's defaults, available levels, note). For NACA0012 and Mrev-v2 mshGen takes
    the nearest tabulated scale; other airfoils use the generic set whatever the scale.
    '''
    table = DEFAULT_TABLES.get(name)
    if table is None:
        return None, FMC, "generic defaults (tuned for R = 10c), used for any scale"
    scales = np.array(sorted(table))
    used = float(scales[np.argmin(np.abs(scales - (mesh_scale + 1e-6)))])
    note = "tabulated scales " + ", ".join("{:g}".format(s) for s in sorted(table))
    if abs(used - mesh_scale) > 1e-9:
        note += "; mshGen uses the nearest one, R = {:g}c".format(used)
    return used, table[used], note


def default_mesh_scale(name):
    return 5.0 if name in DEFAULT_TABLES else 10.0


def support(name):
    '''Rows (topic, what mshGen does) for the airfoil name.'''
    removal = {"Mrev-v2_aileron": "duplicate leading edge point is removed",
               "NACA0012": "duplicate leading edge point is removed"}.get(name, "none (duplicate points only)")
    order = "first half of the points is reversed" if name in ("NACA0012", "Mrev-v2_aileron") else "as in the file"
    camber = ("spline through built-in control points" if name in ("Mrev-v2", "FFA_W3_211", "AP2")
              else "straight line from LE to TE")
    if naca_designation(name):
        return [("point clean-up", "none needed (generated without duplicate points)"),
                ("point order", "as in the file (generated: TE -> upper -> LE -> lower -> TE)"),
                ("camber line", "straight line from LE to TE"),
                ("default airfoil vertices", "built-in NACA positions (mshGen's " + NACA_RULES + " rules)"),
                ("default exterior vertices", "built-in NACA wake corrections (mshGen's " + NACA_RULES + " rules)"),
                ("default resolution/grading", "generic set tuned for R = 10c")]
    interior = ("built-in positions for " + name
                if name in ("NACA0012", "Mrev-v2", "NACA2420", "NACA0020", "AP2", "AP2_aileron", "AP2_H_tail",
                            "AP2_V_tail", "AP2_elevator", "AP2_rudder") else "generic positions")
    exterior = ("built-in corrections for " + name
                if name in ("NACA0012", "NACA0020", "NACA2420", "Mrev-v2", "FFA_W3_211", "AP2", "AP2_aileron",
                            "AP2_elevator", "AP2_rudder", "AP2_H_tail", "AP2_V_tail")
                else "none (normals of the airfoil to the outer boundary)")
    table = DEFAULT_TABLES.get(name)
    resolution = ("tabulated for R/c = " + ", ".join("{:g}".format(s) for s in sorted(table)) if table
                  else "generic set tuned for R = 10c")
    return [("point clean-up", removal), ("point order", order), ("camber line", camber),
            ("default airfoil vertices", interior), ("default exterior vertices", exterior),
            ("default resolution/grading", resolution)]


class AirfoilData:
    '''Airfoil as mshGen reads it: raw points, removed point, splines (normalised chord).'''

    def __init__(self, name, filename, n=401):
        raw = af.RawData(name, filename)
        self.name, self.filename = name, filename
        self.file_points = np.loadtxt(filename)
        self.points = np.asarray(raw.coordinates)
        self.removed = raw.corrupted_point          # removed duplicate point (None if there was none)
        u = np.linspace(0, 1, n)
        self.upper = np.array(splev(u, raw.tck_upper)).T
        self.lower = np.array(splev(u, raw.tck_lower)).T
        self.camber = np.array(splev(u, raw.tck_camber)).T
        self.le = self.points[raw.n]
        self.te = self.points[raw.m]
        # Splines as mshGen evaluates the block vertices (ScaledData: resampled raw splines, refitted with chord-
        # length parameters; rotating and scaling the section keeps these parameters) in normalised coordinates
        self.vertex_tck = {}
        for line, tck in (("s", raw.tck_upper), ("c", raw.tck_camber), ("p", raw.tck_lower)):
            x, z = splev(np.linspace(0, 1, raw.N), tck)
            self.vertex_tck[line] = splprep([x, z], s=0)[0]
        thick = np.interp(self.upper[:, 0], self.lower[:, 0], self.lower[:, 1])
        self.max_thickness = float(np.max(self.upper[:, 1] - thick))
        cam = 0.5 * (self.upper[:, 1] + thick)
        self.max_camber = float(np.max(np.abs(cam)))

    def outline(self):
        '''Closed outline TE -> upper -> LE -> lower -> TE (normalised), for plotting/sections.'''
        return np.vstack((self.upper[::-1], self.lower[1:]))
