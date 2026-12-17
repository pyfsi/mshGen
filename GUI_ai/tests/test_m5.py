'''
test_m5.py: M5 test, the full chain driven through the GUI (the Panel app, without a browser)

Creates cases/zz_test_m5 (deleted afterwards) and, step by step as a user would:
  1. new wing (Mrev-v2), planform parameters (half-span, chords, sweep, twist, dihedral)
  2. flow conditions (U, nu)
  3. wing surface split (wingUp/wingDown), an extra slice
  4. mesh optimiser (step 4): level COARSE with target y+ 30
  5. save and build with Fluent export and images; then: cells = estimate, y+ measured on the mesh,
     Fluent zones and inlet values, images, 3D view of the walls
Before that, without OpenFOAM: the boundary types and inlet values on a small text in the format of foamMeshToFluent
(tools_ai/fluent_conversion).
Needs OpenFOAM and ParaView (modules in case.json).
Run: python GUI_ai/tests/test_m5.py [--conversion]      (--conversion: only the check without OpenFOAM)
'''
import glob
import math
import os
import re
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GUI = os.path.dirname(HERE)
sys.path.insert(0, GUI)
sys.path.insert(0, os.path.dirname(os.path.dirname(GUI)))  # parent of the mshGen repository: import mshGen.tools_ai
os.environ.setdefault("MPLBACKEND", "Agg")

NAME = "zz_test_m5"


def load_app():
    src = open(os.path.join(GUI, "app.py")).read().replace("App().template.servable()", "")
    g = {"__file__": os.path.join(GUI, "app.py"), "__name__": "test_m5"}
    exec(compile(src, os.path.join(GUI, "app.py"), "exec"), g)
    return g


MSH = '''(0 "OpenFOAM to Fluent Mesh File")

(13 (0 1 20a 0 0))
(13 (2 1 156 2 0)
(
4 a b c d 4 0
))
(13 (a 157 180 4 0)
(
4 a b c d 4 0
))
(13 (b 181 192 4 0)
(
))
(13 (c 193 1c2 4 0)
(
))
(13 (10 1c3 20a 3 0)
(
))
(39 (1 fluid fluid-1)())
(39 (2 interior interior-1)())
(39 (10 pressure-outlet inlet)())
(39 (11 pressure-outlet outlet)())
(39 (12 pressure-outlet frontAndBack)())
(39 (16 wall wingUp)())
'''


def condition(text, name):
    return float(re.search(r"\({} \(constant \. ([-+.\de]+)\)".format(re.escape(name)), text).group(1))


def check_conversion():
    '''Both type labels, the inlet values, the same file when repeated, nothing written to a file it cannot read.'''
    from mshGen.tools_ai.case.case import Case
    from mshGen.tools_ai.fluent_conversion.convert import convert, is_current, read_references, read_zones
    case = Case()
    case.wing.stations = [[0.0, 0.0, 2.0, 0.0, 0.0, 0.0], [3.0, 3.0, 1.0, 0.0, 0.0, 0.0]]    # half wing: 4.5 m2
    case.flow.U, case.flow.nu, case.simulation.alpha = 40.0, 2e-5, -3.0
    with tempfile.TemporaryDirectory() as tmp:
        msh = os.path.join(tmp, "box.msh")

        def read():
            with open(msh) as f:
                return f.read()

        def write(text):
            with open(msh, "w") as f:
                f.write(text)
        write(MSH)
        assert not is_current(msh, case)
        convert(msh)                                    # only the types
        expected = MSH
        for old, new in (("(13 (a 157 180 4 0)", "(13 (a 157 180 a 0)"), ("(13 (b 181 192 4 0)", "(13 (b 181 192 5 0)"),
                         ("(13 (c 193 1c2 4 0)", "(13 (c 193 1c2 7 0)"),
                         ("pressure-outlet inlet", "velocity-inlet inlet"),
                         ("pressure-outlet frontAndBack", "symmetry frontAndBack")):
            expected = expected.replace(old, new)
        assert read() == expected, read()
        assert not is_current(msh, case)                # no inlet values yet
        convert(msh, case)
        first, text, outlet = read(), read_zones(msh)["inlet"][1], read_zones(msh)["outlet"][1]
        convert(msh, case)
        assert read() == first and is_current(msh, case)
        assert len(first.splitlines()) == len(MSH.splitlines()) + 1 and first.count("(37 (") == 1     # one more line
        ref = read_references(msh)
        for name, value in (("area", 4.5), ("length", 14 / 9), ("velocity", 40), ("density", 1.225),
                            ("viscosity", 1.225 * 2e-5)):
            assert abs(ref["reference-" + name] / value - 1) < 1e-8, ref
        k = 1.5 * (0.05 * 40) ** 2
        for name, value in (("u", 40 * math.cos(math.radians(3))), ("v", 0), ("w", -40 * math.sin(math.radians(3))),
                            ("vmag", 40), ("k", k), ("o", k / 2e-4), ("e", 0.09 * k ** 2 / 2e-4), ("nut", 2e-4)):
            assert abs(condition(text, name) - value) <= 1e-8 * max(1, abs(value)), (name, text)
        assert "(turb-intensity . 0.05) (turb-viscosity-ratio . 10)" in outlet
        assert text.endswith(outlet) and outlet.startswith("(ke-spec . 2) (k "), outlet     # the same turbulence
        case.simulation.alpha = 5.0                     # values of another length
        assert not is_current(msh, case)
        convert(msh, case)
        assert is_current(msh, case) and "\n(39 (16 wall wingUp)())\n(37 ((reference-area 4.5) " in read()
        assert read().count("(37 (") == 1 and read().endswith(")))\n")
        for bad in (MSH.replace("(13 (b 181", "(13 (d 181"), MSH.split("(39 (1 ")[0]):
            write(bad)
            try:
                convert(msh, case)
            except ValueError as e:
                print("  refused:", str(e).replace(tmp, "..."))
            else:
                raise AssertionError("not refused")
            assert read() == bad
    print("OK    Fluent boundary types and inlet values")


def main():
    g = load_app()
    check_conversion()
    if "--conversion" in sys.argv:
        return
    from mshGen.tools_ai.mesh import estimate
    from mshGen.tools_ai import paths
    folder = os.path.join(paths.CASES_DIR, NAME)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    a = g["App"]()

    def wait(cond=lambda: not a.jobs, timeout=900):
        t0 = time.time()
        while time.time() - t0 < timeout:
            a.poll()
            if cond():
                a.poll()
                return
            time.sleep(0.2)
        raise TimeoutError("waited too long")

    try:
        # 1. new wing + planform
        a.new_mode.value = "New wing"
        a.new_name.value = NAME
        a.new_airfoil.value = "Mrev-v2"
        a.on_create(None)
        wait()
        assert a.case.name == NAME, a.case.name
        geo = a.steps[0]
        a.step.value = geo.title
        for k, v in (("half_span", 6.0), ("root_chord", 1.2), ("tip_chord", 0.6), ("kink_y", 1.0),
                     ("le_sweep_deg", 5.0), ("twist_root_deg", 2.0), ("twist_tip_deg", -1.0), ("dihedral_deg", 3.0)):
            geo.params[k].value = v
        print("1 planform:", a.case.wing.stations, "| slices", [round(s, 3) for s in a.case.blocks.slice_locations])
        # 2. flow
        mesh = a.meshing
        a.step.value = mesh.title
        mesh.U.value, mesh.nu.value = 40.0, 1.5e-5
        print("2 flow: U", a.case.flow.U, "nu", a.case.flow.nu)
        # 3. split (step 2), extra slice; save (recomputes the vertices for the new root chord)
        a.step.value = a.domain.title
        a.domain.split.value = True
        slc = a.slicing
        a.step.value = slc.title
        slc.add_y.value = 2.0
        slc.on_add(None)
        a.save()
        wait()
        a.step.value = a.blocking.title                 # step 3b shows the block check
        assert not a.is_dirty() and a.block_problems == [], a.block_problems
        print("3 blocks: slices", [round(s, 3) for s in a.case.blocks.slice_locations], "| split", a.case.options.split,
              "| vertices", a.case.blocks.vertex_source)
        # 4. mesh optimiser: level COARSE with y+ 30
        mesh = a.meshing
        a.step.value = mesh.title
        mesh.view()
        mesh.level.value = "COARSE"
        mesh.tw["yplus"].value = 30.0
        assert a.case.meshing.targets["yplus"] == 30.0
        mesh.on_optimise()
        wait()
        assert mesh.result is not None, "no optimisation result"
        bad = [r["metric"] for r in mesh.result["after"] if r["ok"] is False]
        assert not bad, bad
        c = a.case
        pred = {"cells": estimate.cell_count(c)}
        pred.update({r["metric"]: r["value"] for r in mesh.result["after"] if r["metric"].startswith("y+")})
        print("4 optimiser:", mesh.result["note"], "|", {k: (round(v, 2) if isinstance(v, float) else v)
                                                        for k, v in pred.items()})
        # 5. build with Fluent and images
        b = a.build
        a.step.value = b.title
        b.images_chk.value = True
        b.fluent_chk.value = True
        b.on_build(None)
        wait(lambda: not a.jobs and b.thread is None and b.log_lines and b.log_lines[-1].startswith("=="),
             timeout=1800)
        wait()
        log = "\n".join(b.log_lines)
        assert "== exit code 0" in log, log[-2000:]
        from mshGen.tools_ai.openfoam.runner import checkmesh_summary
        from mshGen.tools_ai.openfoam.results import fluent_zones, measured_yplus
        s = checkmesh_summary(folder)
        assert s["cells"] == estimate.cell_count(a.case) == pred["cells"], (s["cells"], pred["cells"])
        y = measured_yplus(folder, a.case)
        zones = {z["name"]: z["type"] for z in fluent_zones(os.path.join(folder, "fluentInterface", NAME + ".msh"))}
        imgs = sorted(os.path.basename(f) for f in glob.glob(os.path.join(folder, "images", "*.png")))
        print("5 build: {:,} cells, max non-orth {:.1f}, max skew {:.2f}, {}".format(
            s["cells"], s["max_non_orthogonality"], s["max_skewness"],
            "mesh OK" if s["mesh_ok"] else "failed: " + "; ".join(s["warnings"])))
        for k, v in y.items():
            print("  y+ {:9s} median {:.1f} (min {:.1f}, max {:.1f})".format(k, v["y+ median"], v["y+ min"], v["y+ max"]))
            assert 24 <= v["y+ median"] <= 36, (k, v)
        print("  Fluent zones:", zones)
        assert zones.get("wingUp") == "wall" and zones.get("wingDown") == "wall" and zones.get("symRoot") == "symmetry"
        assert zones.get("inlet") == "velocity-inlet" and zones.get("outlet") == "pressure-outlet", zones
        from mshGen.tools_ai.fluent_conversion.convert import is_current, read_zones
        msh = os.path.join(folder, "fluentInterface", NAME + ".msh")
        assert is_current(msh, a.case) and b.fluent_btn not in b.fluent_view()
        a.case.simulation.alpha = 6.0                   # another angle in step 6: the inlet is updated without a build
        assert not is_current(msh, a.case) and b.fluent_btn in b.fluent_view()
        t0 = time.time()
        b.on_fluent_update()
        wait()
        assert is_current(msh, a.case) and b.fluent_btn not in b.fluent_view()
        w = condition(read_zones(msh)["inlet"][1], "w")
        assert abs(w - 40 * math.sin(math.radians(6))) < 1e-7, w
        print("  inlet updated for another angle of attack in {:.1f} s".format(time.time() - t0))
        print("  images:", len(imgs), imgs[:3], "...")
        assert len([i for i in imgs if not i.startswith("mshgen")]) == 14
        b.show_3d()
        wait()
        # no browser: the WebGL probe never answers -> server-rendered image (after the probe timeout)
        v = a.view3d.views["build"]
        assert a.view3d.effective() == "image", a.view3d.effective()
        png = v.image.object
        assert isinstance(png, bytes) and png[:8] == b"\x89PNG\r\n\x1a\n", type(png)
        v.preset.value = "Top (x-y)"
        wait()
        assert v.image.object != png and (v.az.value, v.el.value) == (0, 90)
        print("  3D view as image: {} kB, top view re-rendered".format(len(png) // 1000))
        a.view3d.mode.value = "interactive"
        assert type(v.panel.objects[0]).__name__ == "Plotly", v.panel.objects
        traces = v.panel.objects[0].object.data
        print("  3D view interactive:", len(traces), "traces:", sorted({t.name for t in traces}))
        print("OK    full chain through the GUI")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
