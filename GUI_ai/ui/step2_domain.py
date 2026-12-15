'''
step2_domain.py: step 2 of the GUI, domain definition

Inputs:  C-grid radius R/c (mesh_scale), far field (symTip), wing surface as one or two boundaries (SPLIT)
Plots:   all boundaries of the mesh (ui/boundaryplots.py): table, domain in the root plane and from above, wing
Fixed by mshGen (shown): wake length 2R, sizes based on the root chord.
The mesh level (mesh_level) and the flow conditions are set in step 4 (meshing); the exterior block
vertices in step 3b, the slices in step 3a.
'''
import copy
import json

import panel as pn

from mshGen.tools_ai.optimizer import blockopt, meshopt  # noqa: E402
from mshGen.tools_ai.mesh import blocks, boundaries  # noqa: E402
from mshGen.tools_ai.case import geometry  # noqa: E402
from mshGen.tools_ai.mesh.sizing import apply_proposal  # noqa: E402
from mshGen.tools_ai.mesh.estimate import layer_types  # noqa: E402
from ui import boundaryplots
from ui.common import note
from ui.step1_geometry import airfoil_data


MAKE = "Make mesh (slices, block vertices, cells)"


class DomainStep:
    title = "2. Domain"
    intro = 'The size of the domain and its boundaries; Make mesh does steps 3 and 4 in one go.'

    def __init__(self, app):
        self.app = app
        self._updating = False
        self.scale = pn.widgets.FloatInput(name="C-grid radius R / root chord (mesh_scale)", step=0.5, start=0.6)
        self.scale_info = pn.pane.Markdown()
        self.far = pn.widgets.FloatInput(name="Far field (symTip) at y (m)", step=0.5)
        self.far_info = pn.pane.Markdown()
        self.plots = pn.Column(sizing_mode="stretch_width")
        self.far_box = pn.Column(pn.pane.Markdown("### Far field"), self.far, self.far_info)
        self.split = pn.widgets.Checkbox(name="Wing surface as wingUp / wingDown (SPLIT)")
        self.split_info = pn.pane.Markdown()

        self.scale.param.watch(self.on_scale, "value")
        self.far.param.watch(self.on_far, "value")
        self.split.param.watch(self.on_split, "value")
        self.make_btn = pn.widgets.Button(name=MAKE, button_type="primary", sizing_mode="stretch_width")
        self.make_btn.on_click(lambda e: self.on_make())
        self.make_info = pn.pane.Markdown(
            "_Does steps 3 and 4 for you: suggests the slices (3a), suggests the block vertices (3b) and optimises the "
            "cells and gradings for the targets of the mesh level (4). About 1 to 3 minutes; Undo (top right) reverts "
            "it. Check the result in steps 3 and 4, then build in step 5._", styles={"font-size": "13px"})
        self.make_progress = pn.pane.Markdown("", styles={"color": "#2c6e9b"})
        self._progress = None

        self.inputs = pn.Column(
            pn.pane.Markdown("### C-grid"), self.scale, self.scale_info,
            self.far_box,
            pn.pane.Markdown("### Wing surface"), self.split, self.split_info,
            pn.pane.Markdown("### Blocking and meshing"), self.make_btn, self.make_progress, self.make_info,
            width=430, sizing_mode="fixed", margin=(5, 40, 5, 10))

    def load(self):
        c = self.app.case
        self._updating = True
        try:
            self.scale.value = float(c.domain.mesh_scale)
            self.far.value = float(c.blocks.slice_locations[-1])
            self.split.value = bool(c.options.split)
        finally:
            self._updating = False

    def view(self):
        self.render()
        return [pn.Row(self.inputs, self.plots, sizing_mode="stretch_width")]

    def refresh(self):
        self.load()
        self.render()

    # ---------------- callbacks ---------------- #
    def on_scale(self, event):
        if self._updating or event.new is None:
            return
        c = self.app.case
        try:
            blocks.set_mesh_scale(c, event.new)
        except ValueError as e:
            self.app.notify("warning", str(e))
            return
        self.app.changed()
        self.render()

    def on_far(self, event):
        if self._updating or event.new is None:
            return
        try:
            blocks.set_far_field(self.app.case, float(event.new))
        except ValueError as e:
            self.app.notify("warning", str(e))
            return
        self.app.changed()
        self.render()

    def on_split(self, event):
        if self._updating:
            return
        self.app.case.options.split = bool(event.new)
        self.app.changed()
        self.render()

    # ---------------- make mesh (steps 3a, 3b, 4) ---------------- #
    def poll(self):
        if self._progress is not None:
            self.make_progress.object = "**" + self._progress + "**"

    def on_make(self):
        from ui.step1_geometry import airfoil_data
        app = self.app
        c, f = app.case, app.airfoil_file
        problems = c.validate() + meshopt.target_problems(meshopt.targets(c), c.dim)
        if problems:
            app.notify("warning", "Cannot make the mesh: " + "; ".join(problems))
            return
        key = json.dumps(c.to_dict(), sort_keys=True)
        work = copy.deepcopy(c)
        self.make_btn.disabled, self.make_btn.name = True, "Making the mesh ..."
        self._progress = "starting ..."
        notes = []

        def progress(text):
            self._progress = text

        def job():
            a = airfoil_data(work.airfoil.name, f)
            if work.dim == "3D":
                progress("1/4 suggesting the slices")
                blocks.suggest_slices(work)
            if geometry.vertex_state(work, f) == "outdated":
                progress("2/4 recomputing the block vertices (mshGen defaults)")
                geometry.recompute_vertices(work, f)
            progress("3/4 suggesting the block vertices (about 40 s)")
            try:
                r = blockopt.suggest(work, a, f)
                apply_proposal(work, {"interior_points": r["interior_points"],
                                      "exterior_points": r["exterior_points"]})
            except ValueError as e:
                notes.append("block vertices kept (" + str(e) + ")")
            progress("4/4 optimising the cells and gradings")
            try:
                r = meshopt.optimise(work, f, a, meshopt.targets(work),
                                     progress=lambda t: progress("4/4 optimising the cells: " + str(t)))
            except meshopt.HardTargets as e:                # slices and block vertices are kept
                return ["cells and gradings not optimised, do it in step 4. " + str(e)]
            work.meshing.edges = {k: list(v) for k, v in r["edges"].items()}
            if r["layers"] is not None:
                work.meshing.layer_resolution = [int(n) for n in r["layers"][0]]
                work.meshing.layer_grading = [float(g) for g in r["layers"][1]]
            notes.extend(meshopt.notices(r))
            return ["not met: " + x for x in meshopt.missed(r["after"])[0]]

        def done(bad, error):
            self.make_btn.disabled, self.make_btn.name = False, MAKE
            self._progress = None
            self.make_progress.object = ""
            if error:
                app.notify("error", "Make mesh failed: " + str(error))
                return
            if json.dumps(app.case.to_dict(), sort_keys=True) != key:
                app.notify("warning", "The case changed meanwhile: the result was discarded")
                return
            app.apply_case(work)
            msg = "Mesh made (not saved yet): check steps 3 and 4, then build in step 5"
            app.notify("warning" if bad else "success", msg + ("; " + "; ".join(bad) if bad else ""))
            for text in notes:                              # vertices kept, near-wake rule or guidelines broken
                app.notify("warning", text[0].upper() + text[1:])
        app.run_background(job, done)

    # ---------------- view ---------------- #
    def render(self):
        c = self.app.case
        self.far_box.visible = c.dim == "3D"
        b2 = c.half_span
        if c.dim == "3D" and b2:
            flow = sum(t == "flow" for t in layer_types(c))
            self.far_info.object = ("= {:.3g} x half-span; {} layer(s) beyond the tip.".format(c.blocks.slice_locations[-1] / b2, flow)
                                    if flow else "_No slices beyond the tip: the domain ends at the last wing slice "
                                                 "(symTip cuts the wing)._")
        self.scale_info.object = ("_Changing R/c moves the outer boundary; the block vertices follow (see step 3b, "
                                  "Airfoil blocking). Optimise the cells again in step 4 afterwards, or use Make mesh._")
        text = self.split_text()
        self.split_info.object, self.split_info.visible = text, bool(text)
        try:
            self.plots.objects = self.make_plots()
        except Exception as e:  # noqa: BLE001
            self.plots.objects = [note("Cannot draw the domain: " + repr(e), "danger")]

    def split_text(self):
        c = self.app.case
        layers = boundaries.wing_surface(c)
        out = []
        if layers and boundaries.has_tip_cap(c) and not c.options.split:
            out.append("Without the split, mshGen puts the wing surface of the last wing layer (y = {:.4g} to {:.4g} m) in "
                       "wingTip, together with the tip cap; with it, wingTip is only the cap.".format(
                           layers[-1]["y0"], layers[-1]["y1"]))
        if c.options.artificious and not c.options.split:
            out.append("The boundary 'extra' of step 3a exists only with the split.")
        return "_" + " ".join(out) + "_" if out else ""

    def make_plots(self):
        c = self.app.case
        a = airfoil_data(c.airfoil.name, self.app.airfoil_file)
        cut = None
        if c.options.aileron_layers:                # mshGen places the cut: take its vertices
            cut = self.app.layout()["vertices"]
        three_d = c.dim == "3D" and bool(c.wing_stations)
        out = [pn.pane.Markdown("### Boundaries of the mesh"), boundaryplots.table(c),
               pn.pane.Markdown("### Domain"), boundaryplots.root_plane(c, a.outline())]
        out += [boundaryplots.from_above(c, cut)] if three_d else []
        out += [pn.pane.Markdown("### Wing"), boundaryplots.root_section(c, a, cut)]
        out += boundaryplots.wing_sides(c, cut) if three_d else []
        return out
