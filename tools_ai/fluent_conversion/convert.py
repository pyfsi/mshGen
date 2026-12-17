'''
convert.py: boundary types, inflow and reference values of a Fluent mesh written by foamMeshToFluent

foamMeshToFluent only knows walls and symmetry planes. Every other patch becomes a pressure boundary, and its two
type labels disagree: code 4 (pressure-inlet) in the header of the faces, "(13 (id first last 4 0)", and
pressure-outlet in the zone section at the end of the file, "(39 (id pressure-outlet name)())". convert() sets both
labels by the name of the boundary (TYPES); walls and symmetry planes stay as they are.

The last brackets of a zone hold its conditions. conditions() fills them with the inflow of the test run of step 6
(tools_ai/openfoam/simulation.py, inflow):
  - inlet: the velocity components from V and the angle of attack, and the turbulence;
  - outlet: the turbulence of the flow that comes back in; the gauge pressure stays at Fluent's default 0, the
    pressure of the test run.
The turbulence is given as Fluent does by default, by its intensity and viscosity ratio; the values of the test run are
Fluent's defaults. The other ways to specify the velocity and the turbulence in Fluent (magnitude and direction; k and
omega, k and epsilon, modified turbulent viscosity) are filled with the same inflow. The names of the conditions are
those of a case written by Fluent; checked by reading a mesh in Fluent 2021 R2, 2024 R2 and 2026 R1.

references() gives the reference values of Fluent, the ones of the test run (simulation.reference): the projected area
of the half wing, as the mesh is a half wing with a symmetry plane at the root (2D: chord 1 x width), the mean
aerodynamic chord and V; and the density of Fluent's air with the viscosity of the case (Fluent only uses this
reference viscosity for a Reynolds number, the material is another setting). They are a section of variables,
"(37 ((name value) ...))", the last line of the file. Fluent 2021 R2 then also takes its older mesh adaption method.

The mesh is corrected in place: the codes have the same length, and the zone section, the end of the file, is
rewritten. Running it again gives the same file.

Usage (Allrun.pre does this after foamMeshToFluent):
    python tools_ai/fluent_conversion/convert.py <mesh.msh> [<case folder>]     (no folder: only the types)
'''
import mmap
import os
import re
import sys

if __name__ == "__main__":      # the parent of the mshGen repository: import mshGen.tools_ai
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from mshGen.tools_ai.case.case import RHO_AIR  # noqa: E402
from mshGen.tools_ai.openfoam.simulation import INTENSITY, VISCOSITY_RATIO, inflow, reference  # noqa: E402

# boundary of mshGen -> (type in the zone section, its code in the face section, hexadecimal)
TYPES = {"inlet": ("velocity-inlet", "a"), "outlet": ("pressure-outlet", "5"), "frontAndBack": ("symmetry", "7")}
ZONE = re.compile(r"^\(39 \((\d+) ([\w-]+) ([^\s()]+)\)\((.*)\)\)[ \t]*$", re.M)    # zone id decimal, one line
VARIABLES = re.compile(r"^\(37 \((\(reference-.*\))\)\)[ \t]*\n", re.M)                 # one line, written by convert()
FACES = re.compile(rb"\(13 \(([0-9a-f]+) [0-9a-f]+ [0-9a-f]+ ([0-9a-f]) ")          # zone id hexadecimal
TAIL = 2 ** 20              # the zone section is in the last bytes of the file
COMPONENTS, INTENSITY_AND_RATIO = 1, 2      # velocity-spec, ke-spec


def _value(name, v):
    return '({} (constant . {:.10g}) (profile "" ""))'.format(name, v)


def conditions(case):
    '''{boundary: condition list} with the inflow of the test run (step 6).'''
    inf, V = inflow(case), float(case.flow.U)
    u = inf["U"]
    velocity = (["(velocity-spec . {})".format(COMPONENTS), "(coordinate-system . 0)"]
                + [_value(n, v) for n, v in zip("uvw", u)]
                + [_value("vmag", V)] + [_value(n, v / V if V else 0.0) for n, v in zip(("ni", "nj", "nk"), u)])
    turbulence = (["(ke-spec . {})".format(INTENSITY_AND_RATIO)]
                  + [_value(n, inf[key]) for n, key in (("k", "k"), ("o", "omega"), ("e", "epsilon"),
                                                        ("nut", "nuTilda"))]
                  + ["(turb-intensity . {:g})".format(INTENSITY), "(turb-viscosity-ratio . {:g})".format(VISCOSITY_RATIO),
                     _value("turb-viscosity-ratio-profile", VISCOSITY_RATIO)])
    return {"inlet": " ".join(velocity + turbulence), "outlet": " ".join(turbulence)}


def references(case):
    '''The reference values of Fluent: {name of the variable: value}.'''
    ref = reference(case)
    return {"reference-area": ref["Aref"], "reference-length": ref["lRef"], "reference-velocity": float(case.flow.U),
            "reference-density": RHO_AIR, "reference-viscosity": RHO_AIR * float(case.flow.nu)}


def _variables(case):
    return " ".join("({} {:.10g})".format(k, v) for k, v in references(case).items())


def _zone_section(mm, msh_file):
    '''Start of the zone section, the first line "(39 (".'''
    start = mm.find(b"\n(39 (", max(0, len(mm) - TAIL)) + 1
    if not start:
        raise ValueError("no zone section in " + msh_file + ": not a mesh of foamMeshToFluent?")
    return start


def _tail(msh_file):
    with open(msh_file, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        return mm[_zone_section(mm, msh_file):].decode()


def read_zones(msh_file):
    '''{boundary: (type, text of its conditions)} of the zone section.'''
    return {m.group(3): (m.group(2), m.group(4)) for m in ZONE.finditer(_tail(msh_file))}


def read_references(msh_file):
    '''The reference values in the file: {name of the variable: value}, {} without them.'''
    m = VARIABLES.search(_tail(msh_file))
    return {k: float(v) for k, v in re.findall(r"\((\S+) ([^()\s]+)\)", m.group(1))} if m else {}


def is_current(msh_file, case):
    '''True if the types are right, the inlet and the outlet have the inflow of the case, and the reference values too.'''
    zones = read_zones(msh_file)
    m = VARIABLES.search(_tail(msh_file))
    return (m is not None and m.group(1) == _variables(case)
            and all(zones[n][0] == t for n, (t, _) in TYPES.items() if n in zones)
            and all(zones[n][1] == c for n, c in conditions(case).items() if n in zones))


def convert(msh_file, case=None):
    '''
    Set the types of the boundaries by name (TYPES) and, with a case, the conditions of the inlet and the outlet and
    the reference values.
    Returns {boundary: (type before, type now)}.
    '''
    new_conditions = conditions(case) if case else {}
    types, codes = {}, {}

    def zone(m):
        zid, old, name, values = int(m.group(1)), m.group(2), m.group(3), m.group(4)
        new, code = TYPES.get(name, (old, None))
        if code:
            types[name], codes[zid] = (old, new), code.encode()
        return "(39 ({} {} {})({}))".format(zid, new, name, new_conditions.get(name, values))

    with open(msh_file, "r+b") as f:
        with mmap.mmap(f.fileno(), 0) as mm:
            start = _zone_section(mm, msh_file)
            tail = ZONE.sub(zone, mm[start:].decode())
            if case:
                tail = VARIABLES.sub("", tail).rstrip("\n") + "\n(37 ({}))\n".format(_variables(case))
            at, places = mm.find(b"\n(13 ("), {}
            while at >= 0:
                m = FACES.match(mm, at + 1)
                if m and int(m.group(1), 16) in codes:
                    places[int(m.group(1), 16)] = m.start(2)
                at = mm.find(b"\n(13 (", at + 1)
            if set(places) != set(codes):               # nothing is written yet
                raise ValueError("no faces of zone {} in {}".format(sorted(set(codes) - set(places)), msh_file))
            for zid, k in places.items():
                mm[k:k + 1] = codes[zid]
        f.seek(start)
        f.write(tail.encode())
        f.truncate()
    return types


def main(args):
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    case = None
    if len(args) == 2:
        from mshGen.tools_ai.case.case import Case
        case = Case.load(args[1])
    for name, (old, new) in convert(args[0], case).items():
        print("{}: {}".format(name, new) + (" (was {})".format(old) if old != new else ""))
    if case:
        inf = inflow(case)
        print("inlet velocity: U = ({:.5g}, {:g}, {:.5g}) m/s (V = {:g} m/s, angle of attack {:g} deg)".format(
            *inf["U"], case.flow.U, case.simulation.alpha))
        print("turbulence of the inlet and the outlet: intensity {:g} %, viscosity ratio {:g} (k = {:.4g} m2/s2, "
              "omega = {:.4g} 1/s)".format(100 * INTENSITY, VISCOSITY_RATIO, inf["k"], inf["omega"]))
        ref = references(case)
        print("reference values: area {:.6g} m2 ({}), length {:.6g} m, velocity {:g} m/s, density {:g} kg/m3, viscosity "
              "{:.5g} kg/(m s)".format(ref["reference-area"], "half wing" if case.dim == "3D" else "chord 1 x width",
                                       ref["reference-length"], ref["reference-velocity"], ref["reference-density"],
                                       ref["reference-viscosity"]))


if __name__ == "__main__":
    main(sys.argv[1:])
