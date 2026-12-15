'''
boundaryplots.py: the boundaries (patches) of the mesh in the plots of step 2

  table         name, type and place of every boundary, with its colour (the legend of all plots)
  root_plane    the domain in the root plane: inlet, outlet, root plane
  from_above    the domain seen from above (3D): inlet, outlet, symRoot, symTip, wing
  root_section  the wing section at the root: boundaries of the upper and lower surface
  wing_sides    upper and lower side of the wing along the span (3D; one plot if equal), tip cap, aileron cut-out
The wing is tiny in the domain plots (R is many chords), hence its own plots. Which boundary a surface belongs to
comes from tools_ai/mesh/boundaries.py. Colours: PATCH_COLORS of ui/common.py, also used by the 3D view of step 5.
'''
import math

import numpy as np
import panel as pn
from bokeh.models import HoverTool
from scipy.interpolate import splev

from mshGen.tools_ai.mesh import boundaries as bd  # noqa: E402
from mshGen.tools_ai.mesh.blocks import radius  # noqa: E402
from mshGen.tools_ai.wing.planform import place, section_params  # noqa: E402
from ui.common import PATCH_COLORS, bfig, bokeh

NO_STATIONS = [[0, 0, 1.0, 0, 0, 0]]
INK, FLUID = "#333333", "#f4f4f4"
TEXT = dict(text_color=INK, text_font_size="12px")


def color(name):
    return PATCH_COLORS.get(name, "#888888")


def table(case):
    '''HTML table of all boundaries: the legend of the plots.'''
    cell = "<td style='padding:3px 14px 3px 0;vertical-align:top'>{}</td>"
    rows = ""
    for b in bd.boundaries(case):
        swatch = ("<span style='display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:7px;"
                  "vertical-align:-1px;background:{}'></span><b>{}</b>".format(color(b["name"]), b["name"]))
        rows += "<tr>" + cell.format(swatch) + cell.format(b["type"]) + cell.format(b["where"]) + "</tr>"
    return pn.pane.HTML("<table style='font-size:13px;border-collapse:collapse'>" + rows + "</table>",
                        sizing_mode="stretch_width")


def _hover(f, renderers):
    f.add_tools(HoverTool(renderers=renderers, tooltips=[("boundary", "$name")], line_policy="nearest"))


def _room(f, xs, ys):
    '''Room for the labels: invisible points that count for the automatic ranges.'''
    f.scatter(xs, ys, alpha=0, size=1)


def _stations(case):
    return case.wing_stations or NO_STATIONS


def root_plane(case, outline):
    R = radius(case)
    dz = section_params(_stations(case), 0.0)[3]
    plane = "symRoot" if case.dim == "3D" else "frontAndBack"
    f = bfig("Domain, {} (R = {:.4g} m = {:g} root chords)".format(
        "root plane" if case.dim == "3D" else "2D slice", R, case.domain.mesh_scale), "x (m)", "z (m)", height=400)
    th = np.linspace(math.pi / 2, 3 * math.pi / 2, 120)
    ix, iz = np.r_[2 * R, R * np.cos(th), 2 * R], dz + np.r_[R, R * np.sin(th), -R]
    f.patch(ix, iz, fill_color=color(plane), fill_alpha=0.08, line_alpha=0)
    _hover(f, [f.line(ix, iz, color=color("inlet"), line_width=4, name="inlet"),
               f.line([2 * R, 2 * R], [dz - R, dz + R], color=color("outlet"), line_width=4, name="outlet")])
    x, z = place(outline, *section_params(_stations(case), 0.0), case.cog)
    f.patch(x, z, fill_color=INK, line_color=INK)
    f.text([-R, 0.9 * R], [dz, dz + R], text=["inlet"] * 2, x_offset=[10, 0], y_offset=[0, 18],
           text_baseline="middle", **TEXT)
    f.text([0.9 * R], [dz - R], text=["inlet"], y_offset=-14, text_baseline="middle", **TEXT)
    f.text([2 * R], [dz], text=["outlet"], x_offset=-10, text_align="right", text_baseline="middle", **TEXT)
    f.text([0.9 * R], [dz + 0.5 * R], text=[plane + " (this plane)" if case.dim == "3D" else plane + " (both sides)"],
           text_baseline="middle", **TEXT)
    f.text([float(x.max())], [dz], text=["wing section (below)"], x_offset=10, text_baseline="middle", **TEXT)
    return bokeh(f)


def _edges(case, ys):
    '''x of the LE and of the TE at the spanwise positions ys.'''
    return [np.array([place(np.array([[p, 0.0]]), *section_params(_stations(case), y), case.cog)[0][0] for y in ys])
            for p in (0.0, 1.0)]


def _runs(case, side):
    '''Neighbouring wing layers with the same boundary on a side: [{"name", "y0", "y1", "cut"}].'''
    out = []
    for w in bd.wing_surface(case):
        if out and out[-1]["name"] == w[side] and not w["cut"] and not out[-1]["cut"]:
            out[-1]["y1"] = w["y1"]
        else:
            out.append({"name": w[side], "y0": w["y0"], "y1": w["y1"], "cut": w["cut"], "layer": w["layer"]})
    return out


def _wing_shapes(f, case, side, cut=None):
    '''The wing surface of a side, one area per boundary; with the faces of the aileron cut-out (cut: vertices).'''
    st, found, lines, ends = np.asarray(_stations(case))[:, 1], [], [], bd.cut_ends(case)
    for r in _runs(case, side):
        ys = np.unique(np.r_[np.linspace(r["y0"], r["y1"], 41), st[(st > r["y0"]) & (st < r["y1"])]])
        le, te = _edges(case, ys)
        if r["cut"] and cut is not None:
            xc = cut[[r["layer"], r["layer"] + 1], 4 if side == "upper" else 6, 0]      # straight between the slices
            rear = np.interp(ys, [r["y0"], r["y1"]], xc)
            f.line(np.r_[ys, ys[::-1]], np.r_[rear, te[::-1]], color="#999999", line_dash="dotted")
            lines.append((ys, rear))
            lines += [([ys[i]] * 2, [rear[i], te[i]]) for i in (0, -1) if ys[i] in ends]
        else:
            rear = te
        found.append(f.patch(np.r_[ys, ys[::-1]], np.r_[le, rear[::-1]], fill_color=color(r["name"]),
                             line_color="white", line_width=1, name=r["name"]))
    return found + [f.line(*xy, color=color("wingCut"), line_width=4, name="wingCut") for xy in lines]


def from_above(case, cut=None):
    R, far = radius(case), float(case.blocks.slice_locations[-1])
    f = bfig("Domain, seen from above (flow downwards)", "y (m)", "x (m)", height=400)
    f.patch([0, far, far, 0], [-R, -R, 2 * R, 2 * R], fill_color=FLUID, line_alpha=0)
    found = [f.line(ys, xs, color=color(name), line_width=4, name=name) for name, ys, xs in (
        ("inlet", [0, far], [-R, -R]), ("outlet", [0, far], [2 * R, 2 * R]),
        ("symRoot", [0, 0], [-R, 2 * R]), ("symTip", [far, far], [-R, 2 * R]))]
    _hover(f, found + _wing_shapes(f, case, "upper", cut))
    f.text([0.5 * far], [-R], text=["inlet"], y_offset=16, text_align="center", text_baseline="middle", **TEXT)
    f.text([0.5 * far], [2 * R], text=["outlet"], y_offset=-14, text_align="center", text_baseline="middle", **TEXT)
    f.text([0, far], [1.2 * R, 1.2 * R], text=["symRoot", "symTip"], x_offset=[14, -14], angle=math.pi / 2,
           text_align="center", text_baseline="middle", **TEXT)
    f.y_range.flipped = True
    return bokeh(f)


def root_section(case, airfoil, cut=None):
    '''Wing section at the root with the boundaries of the first wing layer.'''
    w = bd.wing_surface(case)[0]
    params = section_params(_stations(case), 0.0)
    f = bfig("Wing, section at the root" if case.dim == "3D" else "Wing section", "x (m)", "z (m)", height=230)
    x, z = place(airfoil.outline(), *params, case.cog)
    f.patch(x, z, fill_color=FLUID, line_alpha=0)
    chord, found, lab = float(np.ptp(x)), [], []
    for side, line, v in (("upper", "s", 4), ("lower", "p", 6)):
        u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, 201)))          # 0 = LE, 1 = TE, as mshGen's block edges
        px, pz = place(np.array(splev(u, airfoil.vertex_tck[line])).T, *params, case.cog)
        if w["cut"] and cut is not None:
            f.line(px, pz, color="#999999", line_dash="dotted")
            keep = px < cut[0, v, 0]
            px, pz = np.r_[px[keep], cut[0, v, 0]], np.r_[pz[keep], cut[0, v, 2]]
        found.append(f.line(px, pz, color=color(w[side]), line_width=4, name=w[side]))
        i = int(np.argmin(np.abs(px - (px.min() + 0.35 * chord))))
        if side == "upper" or w["lower"] != w["upper"]:
            lab.append((px[i], pz[i], w[side], -14 if side == "upper" else 14))
    if w["cut"] and cut is not None:
        c = cut[0, [4, 5, 6]]
        found.append(f.line(c[:, 0], c[:, 2], color=color("wingCut"), line_width=4, name="wingCut"))
        f.text([c[1, 0]], [c[1, 2]], text=["wingCut"], x_offset=12, text_baseline="middle", **TEXT)
    _hover(f, found)
    f.text([q[0] for q in lab], [q[1] for q in lab], text=[q[2] for q in lab], y_offset=[q[3] for q in lab],
           text_align="center", text_baseline="middle", **TEXT)
    _room(f, [x.min(), x.min()], [z.min() - 0.08 * chord, z.max() + 0.08 * chord])
    return bokeh(f)


def wing_sides(case, cut=None):
    '''Upper and lower side of the wing along the span (same axes, linked ranges); one plot if they do not differ.'''
    same = all(w["upper"] == w["lower"] and not w["cut"] for w in bd.wing_surface(case))
    b = bd.wing_surface(case)[-1]["y1"]
    le, te = _edges(case, np.linspace(0, b, 41))
    dx = float(te.max() - le.min())
    height = int(np.clip(110 + 620 * dx / (1.2 * b), 190, 420))
    out = []
    for side in ("upper",) if same else ("upper", "lower"):
        f = bfig("Wing, {} side (flow downwards)".format("upper and lower" if same else side), "y (m)", "x (m)", height=height)
        found = _wing_shapes(f, case, side, cut)
        x0, x1 = (float(v[0]) for v in _edges(case, [b]))
        if bd.has_tip_cap(case):
            if bd.wing_surface(case)[-1]["cut"] and cut is not None:            # the cap ends at the cut
                x1 = float(cut[bd.wing_surface(case)[-1]["layer"] + 1, 4 if side == "upper" else 6, 0])
            found.append(f.line([b, b], [x0, x1], color=color("wingTip"), line_width=7, name="wingTip"))
            f.text([b], [0.5 * (x0 + x1)], text=["wingTip"], x_offset=10, text_baseline="middle", **TEXT)
        labelled = {"wingTip"}
        for r in sorted(_runs(case, side), key=lambda r: r["y0"] - r["y1"]):    # widest part of each boundary
            if r["name"] not in labelled and r["y1"] - r["y0"] > 0.1 * b:
                labelled.add(r["name"])
                y = 0.5 * (r["y0"] + r["y1"])
                a, e = (float(v[0]) for v in _edges(case, [y]))
                f.text([y], [a + 0.4 * (e - a)], text=[r["name"]], text_align="center", text_baseline="middle",
                       text_color="white", text_font_size="13px", text_font_style="bold")
        cuts = [w for w in bd.wing_surface(case) if w["cut"]]
        if cuts and cut is not None:
            y = 0.5 * (cuts[0]["y0"] + cuts[-1]["y1"])
            f.text([y], [float(_edges(case, [y])[1][0])], text=["wingCut"], y_offset=12, text_align="center",
                   text_baseline="middle", **TEXT)
        _hover(f, found)
        _room(f, [1.15 * b], [x0])
        f.y_range.flipped = True
        if out:
            f.x_range, f.y_range = out[0].x_range, out[0].y_range
        out.append(f)
    return [bokeh(f) for f in out]
