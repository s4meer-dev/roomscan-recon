"""Room Scanner Part 3: spatial understanding.

Packages:
    spatial.io      - dataset ingestion, keyframe selection, scan bundle I/O
    spatial.sfm     - structure-from-motion pose refinement
    spatial.depth   - depth alignment, filtering, consistency, masks
    spatial.fusion  - TSDF fusion, point cloud cleaning
    spatial.room    - plane fitting, room shell extraction
    spatial.pipeline - end-to-end Part 3 pipeline
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
