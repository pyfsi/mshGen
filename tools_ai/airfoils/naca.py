'''
naca.py: coordinates of generic NACA airfoils, written in the point order mshGen expects

Supported designations (an optional "NACA" prefix, spaces and dashes are ignored):
  - 4-digit  MPTT    e.g. 0006, 2412, 4415     camber M %, at P/10 of the chord, thickness TT %
  - 5-digit  LPQTT   e.g. 23012, 23112         design lift 0.15 L, camber maximum at P/20 (P = 1-5),
                                               Q = 0 standard or 1 reflexed mean line, thickness TT %
  - 65A-series symmetric 65A0TT, e.g. 65A004, 65A010

The 4- and 5-digit sections use the analytic NACA equations with a closed trailing edge (a4 = -0.1036)
and the thickness applied perpendicular to the mean line. The 65A-series has no closed formula: its
thickness distribution is interpolated per station from the tabulated 65A006, 65A008, 65A010, 65A012 and
65A015 sections (Carmichael's recomputation of Abbott & von Doenhoff, "Theory of Airfoil Sections";
https://www.pdas.com/avd.pdf) with a cubic in the thickness through zero (it reproduces the five tables within
0.0001 % of the chord). For 65A004 this is an extrapolation below the thinnest tabulated section (6 %): it
differs by at most 0.03 % of the chord from the 65A010 ordinates scaled linearly to 4 %.

File format (as meshGeneration/airfoils/*.txt, read by mshGen for names without built-in rules): two
columns x/c, z/c; trailing edge -> upper surface -> leading edge -> lower surface -> trailing edge; closed
trailing edge (first and last point at (1, 0)); no duplicate points.
'''
import re

import numpy as np
from scipy.interpolate import CubicSpline

# ---------------- 65A-series tables (percent chord) ---------------- #
_X65A = np.array([0.0, 0.5, 0.75, 1.25, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0,
                  55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0])
_Y65A = {   # thickness (percent) -> half-thickness ordinates at _X65A; leading-edge radius (percent chord)
    6: ([0.0, 0.4785, 0.5757, 0.7279, 0.9890, 1.3199, 1.5958, 1.8282, 2.1962, 2.4754, 2.6872, 2.8415, 2.9439,
         2.9949, 2.9908, 2.9247, 2.7931, 2.6014, 2.3631, 2.0859, 1.7752, 1.4389, 1.0858, 0.7307, 0.3693, 0.0],
        0.2534),
    8: ([0.0, 0.6302, 0.7597, 0.9633, 1.3124, 1.7556, 2.1256, 2.4365, 2.9289, 3.3022, 3.5851, 3.7910, 3.9273,
         3.9942, 3.9866, 3.8946, 3.7143, 3.4545, 3.1338, 2.7623, 2.3473, 1.8997, 1.4320, 0.9627, 0.4873, 0.0],
        0.4370),
    10: ([0.0, 0.7753, 0.9368, 1.1923, 1.6303, 2.1872, 2.6525, 3.0429, 3.6607, 4.1288, 4.4834, 4.7413, 4.9114,
          4.9938, 4.9816, 4.8618, 4.6306, 4.3010, 3.8966, 3.4298, 2.9104, 2.3518, 1.7714, 1.1893, 0.6033, 0.0],
         0.6523),
    12: ([0.0, 0.9120, 1.1052, 1.4133, 1.9415, 2.6134, 3.1755, 3.6465, 4.3911, 4.9550, 5.3819, 5.6920, 5.8961,
          5.9937, 5.9758, 5.8264, 5.5421, 5.1411, 4.6518, 4.0889, 3.4650, 2.7959, 2.1043, 1.4110, 0.7173, 0.0],
         0.8908),
    15: ([0.0, 1.0979, 1.3375, 1.7256, 2.3921, 3.2399, 3.9501, 4.5444, 5.4826, 6.1922, 6.7291, 7.1185, 7.3738,
          7.4938, 7.4655, 7.2686, 6.9009, 6.3898, 5.7712, 5.0631, 4.2819, 3.4477, 2.5920, 1.7352, 0.8854, 0.0],
         1.2515),
}
T65A_RANGE = (2, 18)        # accepted 65A thicknesses (percent); outside 6-15 % the fit extrapolates

# 5-digit mean lines for L = 2 (design lift 0.3): P -> (r, k1) standard, (r, k1, k2/k1) reflexed
_FIVE_STD = {1: (0.0580, 361.400), 2: (0.1260, 51.640), 3: (0.2025, 15.957), 4: (0.2900, 6.643),
             5: (0.3910, 3.230)}
_FIVE_REFLEX = {2: (0.1300, 51.990, 0.000764), 3: (0.2170, 15.793, 0.00677), 4: (0.3180, 6.520, 0.0303),
                5: (0.4410, 3.191, 0.1355)}


def parse(designation):
    '''
    Normalised designation and its parameters: ("4412", {"series": "4", "m":, "p":, "t":}), ...
    Raises ValueError with a readable message for anything not supported.
    '''
    d = re.sub(r"[\s_-]", "", str(designation)).upper()
    if d.startswith("NACA"):
        d = d[4:]
    if re.fullmatch(r"\d{4}", d):
        m, p, t = int(d[0]) / 100.0, int(d[1]) / 10.0, int(d[2:]) / 100.0
        if t <= 0:
            raise ValueError("NACA " + d + ": thickness must be above 0 %")
        if m > 0 and p == 0:
            raise ValueError("NACA " + d + ": a cambered 4-digit section needs the camber position (2nd digit)")
        return d, {"series": "4", "m": m, "p": p, "t": t}
    if re.fullmatch(r"\d{5}", d):
        L, P, Q, t = int(d[0]), int(d[1]), int(d[2]), int(d[3:]) / 100.0
        table = _FIVE_STD if Q == 0 else _FIVE_REFLEX if Q == 1 else None
        if table is None:
            raise ValueError("NACA " + d + ": 3rd digit must be 0 (standard) or 1 (reflexed mean line)")
        if P not in table:
            raise ValueError("NACA " + d + ": 2nd digit must be one of " + ", ".join(map(str, sorted(table)))
                             + (" for a reflexed mean line" if Q else ""))
        if L == 0 or t <= 0:
            raise ValueError("NACA " + d + ": 1st digit (design lift) and thickness must be above 0")
        return d, {"series": "5", "L": L, "P": P, "reflex": Q == 1, "t": t}
    m = re.fullmatch(r"65A(\d)(\d{2})", d)
    if m:
        if m.group(1) != "0":
            raise ValueError("NACA " + d + ": only symmetric 65A sections (65A0xx) are supported, the a = 0.8 "
                             "(modified) mean line of cambered ones is not")
        t = int(m.group(2))
        if not T65A_RANGE[0] <= t <= T65A_RANGE[1]:
            raise ValueError("NACA " + d + ": thickness of 65A sections must be {}-{} %".format(*T65A_RANGE))
        return d, {"series": "65A", "t": t / 100.0}
    raise ValueError("'{}' is not a supported NACA designation: use 4 digits (e.g. 2412), 5 digits (e.g. 23012) "
                     "or 65A0xx (e.g. 65A004)".format(designation))


def name_of(designation):
    '''mshGen airfoil name of a designation, e.g. "NACA65A004".'''
    return "NACA" + parse(designation)[0]


def describe(designation):
    d, p = parse(designation)
    if p["series"] == "4":
        cam = "symmetric" if p["m"] == 0 else "{:g} % camber at {:g} % chord".format(100 * p["m"], 100 * p["p"])
        return "NACA 4-digit, {}, {:g} % thick (generated)".format(cam, 100 * p["t"])
    if p["series"] == "5":
        return "NACA 5-digit, design lift {:g}, camber maximum near {:g} % chord{}, {:g} % thick (generated)".format(
            0.15 * p["L"], 5 * p["P"], ", reflexed mean line" if p["reflex"] else "", 100 * p["t"])
    note = "" if 0.06 <= p["t"] <= 0.15 else ", extrapolated from the 6-15 % tables"
    return "NACA 65A-series, symmetric, {:g} % thick (generated{})".format(100 * p["t"], note)


# ---------------- distributions (x in [0, 1]) ---------------- #
def thickness_4digit(x, t):
    '''Half-thickness of the 4-digit series, closed trailing edge.'''
    return 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)


def mean_line(x, p):
    '''Mean line z_c and slope dz_c/dx.'''
    x = np.asarray(x, dtype=float)
    if p["series"] == "4":
        m, pp = p["m"], p["p"]
        if m == 0:
            return np.zeros_like(x), np.zeros_like(x)
        front = x < pp
        zc = np.where(front, m / pp ** 2 * (2 * pp * x - x ** 2), m / (1 - pp) ** 2 * (1 - 2 * pp + 2 * pp * x - x ** 2))
        dz = np.where(front, 2 * m / pp ** 2 * (pp - x), 2 * m / (1 - pp) ** 2 * (pp - x))
        return zc, dz
    if p["series"] == "5":
        scale = p["L"] / 2.0                       # tables are for L = 2 (design lift 0.3)
        front = None
        if not p["reflex"]:
            r, k1 = _FIVE_STD[p["P"]]
            front = x < r
            zc = np.where(front, k1 / 6 * (x ** 3 - 3 * r * x ** 2 + r ** 2 * (3 - r) * x), k1 * r ** 3 / 6 * (1 - x))
            dz = np.where(front, k1 / 6 * (3 * x ** 2 - 6 * r * x + r ** 2 * (3 - r)), -k1 * r ** 3 / 6)
        else:
            r, k1, k21 = _FIVE_REFLEX[p["P"]]
            front = x < r
            common = -k21 * (1 - r) ** 3 * x - r ** 3 * x + r ** 3
            zc = np.where(front, k1 / 6 * ((x - r) ** 3 + common), k1 / 6 * (k21 * (x - r) ** 3 + common))
            dcommon = -k21 * (1 - r) ** 3 - r ** 3
            dz = np.where(front, k1 / 6 * (3 * (x - r) ** 2 + dcommon), k1 / 6 * (3 * k21 * (x - r) ** 2 + dcommon))
        return scale * zc, scale * dz
    return np.zeros_like(x), np.zeros_like(x)


def _fit_in_thickness(values, t_percent):
    '''Cubic through zero in the thickness, fitted to the tabulated sections, evaluated at t_percent.'''
    ts = np.array(sorted(_Y65A), dtype=float)
    A = np.vstack((ts, ts ** 2, ts ** 3)).T
    coef = np.linalg.lstsq(A, np.asarray(values, dtype=float), rcond=None)[0]
    return coef[0] * t_percent + coef[1] * t_percent ** 2 + coef[2] * t_percent ** 3


def thickness_65a(x, t):
    '''Half-thickness of the symmetric 65A-series section with thickness t (fraction of the chord).'''
    tp = 100.0 * t
    ts = sorted(_Y65A)
    y = np.array([_fit_in_thickness([_Y65A[k][0][i] for k in ts], tp) for i in range(len(_X65A))]) / 100.0
    r_le = _fit_in_thickness([_Y65A[k][1] for k in ts], tp) / 100.0
    # Spline in s = sqrt(x): near the leading edge y = sqrt(2 r x), i.e. linear in s with slope sqrt(2 r)
    s = np.sqrt(_X65A / 100.0)
    y[0], y[-1] = 0.0, 0.0
    spline = CubicSpline(s, y, bc_type=((1, np.sqrt(2 * r_le)), "not-a-knot"))
    return np.maximum(spline(np.sqrt(np.asarray(x, dtype=float))), 0.0) * (np.asarray(x) < 1.0)


def coordinates(designation, n=81):
    '''
    (N, 2) points x/c, z/c: trailing edge -> upper -> leading edge -> lower -> trailing edge, with n points per
    surface (cosine spacing, leading and trailing edge shared): N = 2 n - 1.
    '''
    _, p = parse(designation)
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))                    # 0 (LE) ... 1 (TE)
    yt = thickness_65a(x, p["t"]) if p["series"] == "65A" else thickness_4digit(x, p["t"])
    yt[-1] = 0.0                                    # closed trailing edge
    zc, dz = mean_line(x, p)
    th = np.arctan(dz)
    xu, zu = x - yt * np.sin(th), zc + yt * np.cos(th)
    xl, zl = x + yt * np.sin(th), zc - yt * np.cos(th)
    upper = np.column_stack((xu, zu))[::-1]         # TE -> LE
    lower = np.column_stack((xl, zl))[1:]           # after LE -> TE
    pts = np.vstack((upper, lower))
    pts[0], pts[-1] = (1.0, 0.0), (1.0, 0.0)
    return pts


def chord_line_problem(points):
    '''
    None, or a message if the straight line from LE to TE leaves the airfoil. mshGen uses this line as the camber
    line for airfoil names without built-in rules (LIMITATIONS_ai.md item 3), and places block vertices on it: where it
    leaves the airfoil, blocks fold (e.g. 4409, 6412; 4412 and 2406, just inside, are valid).
    '''
    pts = np.asarray(points)
    i_le = int(np.argmin(pts[:, 0]))
    upper, lower = pts[:i_le + 1][::-1], pts[i_le:]
    le, te = pts[i_le], pts[0]
    # where mshGen places block vertices on the camber line (spline positions about 0.03-0.9)
    x = le[0] + np.linspace(0.02, 0.92, 200) * (te[0] - le[0])
    zu = np.interp(x, upper[:, 0], upper[:, 1])
    zl = np.interp(x, lower[:, 0], lower[:, 1])
    zchord = le[1] + (x - le[0]) * (te[1] - le[1]) / (te[0] - le[0])
    margin = np.minimum(zu - zchord, zchord - zl) / np.maximum(zu - zl, 1e-12)
    worst = int(np.argmin(margin))
    if margin[worst] < 0:
        return ("the straight line from leading to trailing edge, which mshGen uses as the camber line for this "
                "airfoil, leaves the {} surface at x/c = {:.2f} (camber too large for the thickness: the blocks "
                "inside the airfoil would fold)".format(
                    "lower" if zchord[worst] - zl[worst] < zu[worst] - zchord[worst] else "upper", x[worst]))
    return None


def write(designation, filename, n=81):
    '''Write the coordinates to filename (mshGen airfoil file).'''
    np.savetxt(filename, coordinates(designation, n), fmt="%12.8f")
    return filename
