'''
mshGen/tools_ai: tools around mshGen, without any GUI dependency. Imported as mshGen.tools_ai.<category>.<module>
(the parent folder of the repository on sys.path). Used by the Panel GUI (GUI_ai/app.py), the command line
(tools_ai/mshgen_case.py) and the tests (GUI_ai/tests); the GUI imports from tools_ai, never the other way round.

  paths.py, mshgen_case.py   repository locations; command line for cases
  airfoils/      library.py (airfoils offered, what mshGen does per name, airfoil data),
                 naca.py (generic NACA coordinates: 4-digit, 5-digit, symmetric 65A-series)
  case/          case.py (case.json), importer.py, geometry.py, mshgen_io.py, model.py, writer.py, templates/
  wing/          planform.py
  mesh/          blocks.py, blockcheck.py, boundaries.py, estimate.py, preview.py, sizing.py
  optimizer/     blockopt.py (step 3b), meshopt.py (step 4), block_optimiser.md, mesh_optimiser.md
  quality/       quality.py (slice metrics, quality optimiser), meshquality.py (built mesh)
  openfoam/      runner.py (Allrun.pre, checkMesh), results.py, simulation.py (simpleFoam test run)
  ai/            aisummary.py (Claude Code CLI)
  visualization/ views.py (images.json), visualize_mesh.py (ParaView, pvbatch)
'''
# mshGen modules import matplotlib.pyplot; the GUI and the command line never plot interactively.
import matplotlib
matplotlib.use("Agg")
