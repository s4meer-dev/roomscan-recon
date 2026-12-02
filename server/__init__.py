"""Room Scan server: receives CaptureKit bundles from the phone app and runs the pipeline.

Layers (each importable on its own):
  capturekit  reads a CaptureKit Scan Bundle 1.x (manifest, camera, MCAP streams, keyframes)
  convert     CaptureKit bundle -> Scan Bundle v0.1, the format `spatial` ingests
  products    phone-sized results (point cloud, floor plan, measurements) from a finished run
  job         one scan end to end, run as a separate process (`python -m server.job <scan dir>`)
  store       scans on disk + the single-worker queue that runs jobs
  app         FastAPI application (pairing, tus upload, scan API, dashboard)
"""

__version__ = "1.0.0"
API_VERSION = 1
