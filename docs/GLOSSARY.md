# Glossary of 3D Computer Vision & Photogrammetry Terms

This glossary defines technical terms and acronyms used across `roomscan-recon`.

---

### Photogrammetry & Spatial Understanding

* **SfM (Structure-from-Motion):** The process of estimating 3D camera poses and a sparse 3D point cloud from overlapping 2D images (powered by pycolmap in Phase 2).
* **MVS (Multi-View Stereo):** Dense 3D surface reconstruction and depth estimation from calibrated multi-view camera poses (powered by OpenMVS in Phase 8).
* **TSDF (Truncated Signed Distance Function):** A 3D volumetric representation where each voxel stores the signed distance to the nearest physical surface, truncated at a distance $\delta$ (powered by Open3D ScalableTSDFVolume in Phase 4).
* **3DGS (3D Gaussian Splatting):** A real-time radiance field technique representing 3D scenes as millions of anisotropic 3D Gaussian ellipsoids parameterized by position, opacity, 3D covariance, and spherical harmonics (Phase 9).
* **RANSAC (Random Sample Consensus):** An iterative non-deterministic algorithm used to estimate parameters of a mathematical model (such as architectural wall, floor, or ceiling planes) from data containing outliers.

### Coordinate Systems & Mathematical Conventions

* **OpenCV Camera Frame:** Right-handed coordinate frame where $+X$ points right, $+Y$ points down, and $+Z$ points forward along the optical axis (the canonical convention for this codebase).
* **World Frame:** Right-handed metric frame where $+Z$ points up (opposing gravity), and units are strictly meters.
* **SE(3):** Special Euclidean group in 3D representing rigid body motion (rotation $R \in \text{SO}(3)$ and translation $t \in \mathbb{R}^3$).
* **Sim(3):** Similarity transformation group in 3D representing rigid motion plus global isotropic scale $s \in \mathbb{R}^+$ ($T(p) = s R p + t$).
* **ATE (Absolute Trajectory Error):** Root-mean-square distance metric comparing estimated camera positions against ground-truth trajectories after rigid or similarity alignment.

### System Artifacts

* **Scan Bundle:** The canonical on-disk capture package produced by mobile devices (RGB frames, sensor depth, IMU poses, camera intrinsics).
* **SpatialMap:** The verified hand-off directory created by Part 3 (`spatial/`) containing metric gravity-aligned poses, fused point cloud, TSDF mesh, and architectural plane equations (`room.json`, `planes.json`).
* **Reconstruction:** The final product directory created by Part 4 (`recon/`) containing textured surface meshes (`.obj`, `.glb`), dense clouds, and Gaussian splats (`.ply`).
