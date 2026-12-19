# ASTRADEPTH

Single-view optical RGB imagery to estimated elevation maps and interactive 3D terrain.
FastAPI + Depth Anything V2 + rasterio + Babylon.js, with SRTM calibration and a remote report assistant.

**[Complete installation, usage and technical guide → documentation.md](documentation.md)**

PNG/JPG and unreferenced TIFF produce relative heights. Georeferenced RGB requires
elevation anchors for metric results; unreliable calibration returns a labelled
DEM-only baseline. This is a research prototype, not a demonstrated high-precision
or survey-grade DSM estimator.

Source: `backend/`, `frontend/`, `scripts/`, `tests/`, `examples/`.
Local settings, models, downloaded datasets, results and dependencies are excluded from Git.
