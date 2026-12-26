"""Interactive 3D viewer for the reconstruction results.

Layout (kept separate so the GUI toolkit can be swapped without touching the rest):

``scene.py``     loads R3 result folders into plain numpy data (no GUI imports)
``commands.py``  view commands shared by keyboard, buttons and gesture recognition
``theme.py``     colours and spacing
``polyscope_viewer.py``  the current front end (Polyscope + Dear ImGui)

Run: ``python -m app`` (see ``python -m app --help``).
"""
