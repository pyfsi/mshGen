'''
boundaries.py: the boundaries (patches) of the mesh of a case, before it is built

Same rules as Mesh.generate_boundaries (checked against its lists in GUI_ai/tests/test_m2.py):
  - inlet: the C-front and the straight top and bottom (z = +-R); outlet: the plane x = 2R
  - 3D: symRoot (y = 0) and symTip (last slice); 2D: frontAndBack
  - wing surface: "wing", or wingUp / wingDown with options.split
  - layers beyond the tip: the tip cap is wingTip. Without the split, the surface of the last wing layer belongs to
    wingTip too; with the split and options.artificious, the first skip_layer layers are "extra"
  - aileron cut-out layers: no wing surface behind the cut, the faces of the cut-out are wingCut
leftInterface / rightInterface (beyond the tip) are left out: blockMesh joins them (mergePatchPairs), no faces remain.
'''
from mshGen.tools_ai.mesh.blocks import radius
from mshGen.tools_ai.mesh.estimate import layer_types


def wing_surface(case):
    '''Per wing layer (root to tip): {"layer", "y0", "y1", "upper", "lower" (boundary names), "cut" (aileron cut-out)}.'''
    s, types, o = case.blocks.slice_locations, layer_types(case), case.options
    n = sum(t != "flow" for t in types)
    beyond = n < len(types)
    out = []
    for k in range(n):
        if o.split:
            extra = beyond and o.artificious and k < o.skip_layer
            up, low = ("extra", "extra") if extra else ("wingUp", "wingDown")
        else:
            up = low = "wingTip" if beyond and k == n - 1 else "wing"
        out.append({"layer": k, "y0": float(s[k]), "y1": float(s[k + 1]), "upper": up, "lower": low,
                    "cut": types[k] == "aileron"})
    return out


def has_tip_cap(case):
    '''True if the mesh continues beyond the wing tip (the tip cap is a wall, wingTip).'''
    return "flow" in layer_types(case)


def cut_ends(case):
    '''y of the end faces of the aileron cut-out (wingCut): not at the root (symRoot), not at the tip (open).'''
    layers = wing_surface(case)
    cut = [w for w in layers if w["cut"]]
    if not cut or not has_tip_cap(case):
        return []
    return ([cut[0]["y0"]] if cut[0]["layer"] > 0 else []) + ([cut[-1]["y1"]] if cut[-1] is not layers[-1] else [])


def boundaries(case):
    '''[{"name", "type" (OpenFOAM patch type), "where"}] of all boundaries of the mesh that have faces.'''
    R, s, three_d = radius(case), case.blocks.slice_locations, case.dim == "3D"
    layers, cap = wing_surface(case), has_tip_cap(case)
    out = [("inlet", "patch", "C-front and the straight top and bottom (z = ±{:.5g} m)".format(R)),
           ("outlet", "patch", "downstream plane, x = {:.5g} m".format(2 * R))]
    if three_d:
        out += [("symRoot", "symmetry", "root plane, y = {:.5g} m".format(s[0])),
                ("symTip", "symmetry", "far field, y = {:.5g} m".format(s[-1]) if cap else
                 "last slice, y = {:.5g} m (cuts the wing: no slices beyond the tip)".format(s[-1]))]
    else:
        out.append(("frontAndBack", "empty", "both sides of the 2D slice"))

    def span(name, side):
        on = [w for w in layers if w[side] == name]
        return " (y = {:.5g} to {:.5g} m)".format(on[0]["y0"], on[-1]["y1"]) if three_d else ""
    names = {w["upper"] for w in layers} | {w["lower"] for w in layers}
    for name, side, text in (("wing", "upper", "upper and lower wing surface"), ("wingUp", "upper", "upper wing surface"),
                             ("wingDown", "lower", "lower wing surface"),
                             ("extra", "upper", "upper and lower surface of the first wing layers")):
        if name in names:
            out.append((name, "wall", text + span(name, side)))
    if cap:
        tip = "tip cap, y = {:.5g} m".format(layers[-1]["y1"]) if layers else "tip cap"
        if "wingTip" in names:
            tip += ", and the wing surface of the last wing layer" + span("wingTip", "upper")
        out.append(("wingTip", "wall", tip))
    if any(w["cut"] for w in layers):
        cut = [w for w in layers if w["cut"]]
        out.append(("wingCut", "wall", "faces of the aileron cut-out"
                    + (" (y = {:.5g} to {:.5g} m)".format(cut[0]["y0"], cut[-1]["y1"]) if three_d else "")))
    return [{"name": n, "type": t, "where": w} for n, t, w in out]
