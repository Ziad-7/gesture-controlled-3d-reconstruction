"""R3: surface reconstruction and mesh quality.

Turns R2's point cloud + camera poses (and R1's photos) into a cleaned point
cloud, an exported mesh (PLY / OBJ / GLB), side-by-side comparison figures
and a quality report. Entry point: ``python -m reconstruction.surface``.
"""

from .pipeline import Settings, run_dataset, run_object

__all__ = ["Settings", "run_dataset", "run_object"]
