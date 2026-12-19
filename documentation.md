# ASTRADEPTH — complete project documentation

Updated 19 December 2026. This is the single installation and user guide; `README.md` is the repository landing page.

## Contents

- [Overview and limitations](#overview-and-limitations)
- [Project structure](#project-structure)
- [Download and install](#download-and-install)
- [Configuration](#configuration)
- [Using the application](#using-the-application)
- [Datasets and advanced options](#datasets-and-advanced-options)
- [Processing and validation](#processing-and-validation)
- [Training and evaluation](#training-and-evaluation)
- [Docker deployment](#docker-deployment)
- [Development and troubleshooting](#development-and-troubleshooting)
- [Publishing on GitHub](#publishing-on-github)
- [Attribution and evidence](#attribution-and-evidence)

## Overview and limitations

ASTRADEPTH processes optical RGB images on the machine hosting its Python backend and displays textured terrain in a browser.

| Input or feature | Behavior |
|---|---|
| PNG/JPG or TIFF without location metadata | Normalized relative surface, without invented coordinates or metric scale |
| RGB GeoTIFF | Uses CRS/transform to locate elevation anchors; GCPs or an uploaded DEM can override automatic lookup |
| Metric calibration | Robust fitting; unreliable scale returns explicitly labelled coarse DEM terrain |
| Visualization | Babylon.js textured mesh, orbit, WASD first-person camera and native raster sampling |
| Reference validation | Optional RMSE, MAE, Pearson correlation, bias, median error, NMAD and p95 error |
| Assistant | Custom remote chat-completions endpoint; no local language model or fallback |

**High-precision or survey-grade elevation accuracy has not been demonstrated.** Relative depth is not automatically physical height. Georeferencing provides horizontal location, not vertical scale. SRTM's approximately 30 m cells cannot validate individual roofs or trees. Fine visual detail is not evidence of accurate elevations.

The assistant currently requires a completed reconstruction. It receives selected facts extracted from `report.json`, not the whole report or image. General chat without a result is unsupported. There is no hydraulic flood simulation, landslide prediction, disaster-damage assessment or automatic tree/building-height extraction.

## Project structure

```text
ASTRADEPTH/
├── backend/                  FastAPI, inference, calibration, export, remote chat
├── frontend/                 Vite/Babylon.js source and npm lockfile
├── scripts/                  Initialization, downloads, training, tests, packaging
├── tests/                    Regression tests
├── examples/                 Small GAMUS PNG and input-format templates
├── documentation.md          Complete guide
├── README.md                 Repository overview
├── requirements.txt          Pinned Python environment
├── requirements-windows-cuda.lock.txt  Historical CUDA environment snapshot
├── settings.example.json     Blank configuration template
├── setup.ps1 / setup.sh       Install dependencies and download model
├── start.ps1 / start.sh       Start the local application
└── compose.yaml              Backend + frontend containers
```

Local/generated paths excluded from Git are `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `data/`, generated datasets/reports in `examples/`, and root `dist/`. **Never upload `data/settings.local.json`: it contains private credentials.** Ignore rules do not protect files manually uploaded through a website or already tracked by Git.

## Download and install

### Prerequisites

- Python **3.14**, matching the pinned environment. Setup checks this version; other Python versions have not been verified against these pins.
- Node.js **24** with npm, also used by the frontend Docker build.
- Git, or GitHub **Code → Download ZIP**.
- A modern WebGL-capable browser. Internet is required for initial dependency/model downloads.
- CPU works; a compatible NVIDIA GPU is optional. Allow several GB for dependencies, weights and outputs; CUDA dependencies need additional space. Memory needs increase with image size.

Windows with a 6 GB NVIDIA laptop GPU was the original tested environment. Linux/macOS setup and Docker are supplied but not verified end-to-end here. Automatic inference uses CUDA if available, otherwise CPU; macOS therefore uses CPU in this implementation. Check the [PyTorch installer](https://pytorch.org/get-started/locally/) for hardware/wheel support and [Vite requirements](https://vite.dev/guide/) for Node compatibility. The project retains its pinned versions rather than silently upgrading the model stack.

### Get the source

Once the repository is published under `4purv/ASTRADEPTH`, clone it with:

```sh
git clone https://github.com/4purv/ASTRADEPTH.git
cd ASTRADEPTH
```

For Download ZIP, extract it and open a terminal in the folder containing `setup.ps1`. Do not copy another machine's virtual environment or node modules.

### Windows PowerShell

```powershell
python --version
node --version
npm --version
.\setup.ps1
.\start.ps1
```

Setup creates `.venv`, installs pinned CPU PyTorch/Python dependencies, initializes blank local settings without overwriting existing credentials, builds the frontend with `npm ci`, and downloads official Depth Anything V2 Small weights. Open **http://127.0.0.1:8000/**; Ctrl+C stops the server.

To specify a Python installation or select the project's CUDA 13.0 wheel build:

```powershell
.\setup.ps1 -Python 'C:\path\to\Python314\python.exe'
.\setup.ps1 -Cuda
```

Only use CUDA if your driver/GPU supports that build. `-TorchIndex` accepts an alternative compatible wheel index; it must contain `torch==2.14.1` for your Python/platform. Setup reinstalls the selected torch variant: rerunning the default setup after CUDA changes it back to CPU. The CUDA lock snapshot is historical reference, not the universal install file.

### Linux / macOS

```sh
bash setup.sh
bash start.sh
```

Default interpreter: `python3.14`. Override with `PYTHON=/path/to/python3.14 bash setup.sh`. Linux defaults to CPU wheels; macOS uses the default package index. Compatible NVIDIA Linux systems can set `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130` when running setup. Some Linux distributions need their Python venv package installed. Invoke scripts with Bash; executable file permission is not required.

### Manual setup / repair

Create and activate a Python 3.14 virtual environment, then:

```sh
python -m pip install -r requirements.txt
python scripts/init_settings.py
npm ci --prefix frontend
npm run build --prefix frontend
python scripts/download_model.py
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Here and below, `python` means the virtual environment interpreter: `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on Linux/macOS. Select/install a suitable pinned PyTorch wheel first when using a specific CPU/CUDA build. Weights are stored in `data/models/depth-anything-v2-small/` and intentionally omitted from Git. Inference uses local cached weights; it does not silently download a missing model.

## Configuration

Setup creates `data/settings.local.json` from `settings.example.json` only when it does not exist. Edit the local file, keeping valid JSON:

```json
{
  "OPENTOPOGRAPHY_API_KEY": "",
  "ASTRA_DEM_PROVIDER": "auto",
  "ASTRA_LLM_ENDPOINT": "",
  "ASTRA_LLM_API_KEY": "",
  "ASTRA_LLM_MODEL": ""
}
```

Environment variables with these names override the file. `.env` files are not loaded automatically. New requests read updated JSON; refresh the browser to update status. Never paste keys into chat or commit them.

### Elevation providers

| Provider | Behavior |
|---|---|
| `auto` | Uses the configured default; if that is also auto, chooses OpenTopography when a key exists, otherwise Tilezen |
| `opentopography` | SRTM GL1, approximately 30 m, EGM96 datum; obtain your own [OpenTopography key](https://opentopography.org/developers) |
| `tilezen` | Mapzen/Tilezen SRTM-derived **mixed-source** DEM, not pure OpenTopography SRTM |

The UI can override the provider per job. Priority is **GCPs → uploaded DEM → automatic DEM**. Explicit OpenTopography failures do not silently switch provider. Downloads are validated and cached. OpenTopography receives bounding coordinates and a credential, not the optical image. Limits include 0.25 square degrees, 64 MB response size and four million DEM pixels, within supported SRTM coverage. Metadata updates may remove COG layout optimizations from the local cache while preserving a valid GeoTIFF.

Prefetch Tilezen data for a demo region:

```sh
python scripts/download_srtm.py --bbox 77.1 28.5 77.4 28.8
```

Order: west, south, east, north, in WGS84 longitude/latitude. This script downloads Tilezen. OpenTopography downloads automatically for a georeferenced image's extent.

### Remote report assistant

Provide a **full HTTPS URL**, for example `https://your-provider.example/v1/chat/completions`, plus key and model name. No path is appended. The endpoint must accept an OpenAI-compatible Chat Completions request with bearer authentication and JSON `model`, `messages`, `stream: false`; response text must be in `choices[0].message.content`. Other native API formats require an adapter.

Opening a completed reconstruction reads local facts only. Click **Processing summary** or ask a question to call the provider. It receives selected report facts and up to six recent bounded conversation messages. No image, raster, filename, transform or coordinates are automatically attached, but anything typed into chat is transmitted. The provider's retention/privacy policies apply. The key is used only in the backend HTTP header, not the browser or prompt.

There is one request at a time, no retry and no fallback. Missing settings, authentication errors, quotas, timeouts and invalid responses are shown directly. Switching scene/surface resets the conversation. Verify AI claims against the report; advice about disaster management or planning describes further work, not analysis performed by this app.

### Environment paths and device

| Variable | Purpose |
|---|---|
| `ASTRA_DATA` | Alternative absolute data directory, including local settings |
| `ASTRA_MODEL` | Alternative inference model directory |
| `ASTRA_DEVICE` | `auto`, `cpu`, or a supported torch device |

Set these before starting the backend. Setup/download scripts use repository-local `data/`; if overriding it, initialize/copy the corresponding assets yourself.

## Using the application

1. Upload optical RGB PNG/JPG/TIFF, not a single-band elevation reference. Raster uploads are limited to 128 MB each; the image pixel limit is 16 million. Crop larger inputs.
2. Choose landscape category (a report label, not a separate specialized model) and whole-scene or overlapping-tile inference.
3. Optionally provide DEM/GCP/reference inputs, then **Generate terrain**.
4. Inspect the product label and warnings. **DEM BASELINE** means structural scale was not established and individual building heights were not recovered.
5. Drag/scroll to orbit. Fly mode uses WASD, Q/E down/up, mouse look and Escape to release the pointer.
6. Click terrain for a full-resolution raster value. Set a baseline point and click another to compare heights; meaningful building measurements require suitable ground/roof points and reliable elevations.
7. Switch displayed surface where available. Relative model structure remains unitless. Relief exaggeration changes display/export geometry, not numerical raster values.

| Download | Meaning |
|---|---|
| Elevation/relative TIFF | Numerical float32 values, nodata/units and source CRS/transform where available |
| GLB | Decimated preview geometry with embedded optical texture and selected relief; external lighting may differ |
| HTML | Self-contained interactive scene, texture and camera |
| PNG | Current rendered view |
| `report.json` | Processing, calibration, source, warnings and optional reference metrics |
| `slope.tif` | Metric-scene slope degrees; local scene-centre approximation |
| `error.tif` | Prediction minus reference when validation is supplied |
| Conversation TXT | User-exported chat, not a repository guide |

**Grayscale TIFF is expected:** it stores height values, not a colour photograph. Choose GLB/HTML/PNG for visual appearance. The mesh is decimated; numeric rasters retain the processing grid, although grid spacing does not establish effective elevation resolution.

## Datasets and advanced options

First test: upload included `examples/GAMUS_DC_03_26.png` for relative terrain. This needs no SRTM or chat key. `gcps.example.json` has fictional format examples; manifest templates have placeholder paths. Replace them before real use.

Large/generated datasets are excluded from Git. Recreate bounded examples from the root:

```sh
python scripts/download_gamus.py --split test --city DC --limit 2
python scripts/download_test_tiffs.py
python scripts/download_lidar_reference.py
python scripts/download_srtm.py --bbox -77.06 38.89 -77.02 38.98
python scripts/build_optional_test_pack.py
```

Downloads need network and upstream availability. Each GAMUS invocation is limited to 100 pairs; the complete dataset is much larger. The TIFF script obtains bounded NAIP RGB crops and converts already downloaded GAMUS pairs. Catalog changes can alter retrieved imagery.

`examples/test-datasets/` contains georeferenced `washington_urban_RGB.tif` and `rock_creek_woodland_RGB.tif`, plus non-georeferenced GAMUS RGB TIFFs. `*_reference_nDSM.tif` are GAMUS heights above ground; `*_reference_DSM_NAVD88.tif` are DC LiDAR surface elevations. Neither reference belongs in the main optical upload field. NAIP is aerial imagery, not satellite data.

After generating `examples/optional-tests/`, refresh the form between tests:

| Case | Files/settings relative to the test pack |
|---|---|
| Manual DEM | `images/rock_creek_woodland_RGB.tif` + `dem/rock_creek_woodland_native_DEM.tif`; unspecified datum |
| GCP | Same RGB + `gcps/rock_creek_woodland_lidar_NAVD88.json`; NAVD88 datum |
| GCP + validation | Above + `references/rock_creek_woodland_heldout_DSM_NAVD88.tif`; confirm reference alignment/independence |
| GCP priority | Attach both GCP and DEM; report must use GCPs |
| Relative reference | `images/GAMUS_DC_03_26.png` + matching nDSM reference; retrieval off, reference confirmation checked |
| Known-image retrieval | Same PNG, no reference; retrieval on, matching `data/gamus` cache required |
| Orientation/detail | GAMUS PNG/JPG, no anchors; compare reverse orientation and whole-scene/tiled inference |
| Expected failures | Duplicate/out-of-range GCPs, wrong reference datum, missing confirmation, or label reuse during validation |

Urban equivalents are generated too. GCP JSON has zero-based integer `row`, `col` and metre `elevation`, for example `[{"row": 10, "col": 20, "elevation": 100.5}, ...]`. Supply at least four distinct, useful controls with sufficient elevation variation. Controls in this pack are LiDAR-derived, not field-surveyed. The held-out reference is spatially separated from anchors but shares the **same LiDAR acquisition**. This does not demonstrate independent-survey accuracy. LiDAR/optical acquisition dates differ.

Never relabel SRTM as NAVD88: selecting a datum does not transform elevations. The package does not provide verified examples for every supported datum.

With the server running:

```sh
python scripts/check_optional_test_pack.py
python scripts/package_optional_tests.py
```

The checker creates successful and deliberately failed jobs. Packaging requires all 13 expected outcomes to pass and includes this guide. Generated `cases.json`, `provenance.json` and `verification.json` retain exact inputs, source information and outcomes.

## Processing and validation

1. Read RGB, nodata mask and spatial metadata using rasterio/Pillow.
2. Optionally find a strict local known-image match (off by default). Label reuse is explicitly reported and prohibited during independent validation.
3. Run cached Depth Anything V2 Small. Normalize relative features using scene percentiles. Detail mode blends overlapping scale/shift-aligned tiles and rejects inconsistent fits.
4. For georeferenced input, fit GCPs or native-resolution DEM anchors. Robust scale/offset calibrates the features. DEM mode adds high-frequency residuals to broad terrain. Weak fits retain the coarse baseline.
5. Export rasters, mesh, optical texture and report.
6. Optionally compare with a reference over valid overlap, after alignment. Relative references require the same pixel grid and are independently normalized, so their metrics are unitless.

Calibration fit RMSE is **not independent accuracy**. Identical calibration/reference files and known-label reuse are rejected; other independence depends on supplied data and user confirmation. Tagged datum mismatches are rejected; no automatic vertical-datum transformation exists. A DSM includes roofs and canopy. Ground-relative heights require suitable ground data, not merely absolute surface elevations.

When possible, validation compares model RMSE with the DEM baseline; negative improvement means model residuals worsened error. Roof/canopy edges are not ground slopes. Survey-grade accuracy and representative validation across urban, sparse, hilly and forested terrain remain outstanding.

## Training and evaluation

Pretrained inference needs no training dataset. Optional bounded downloads:

```sh
python scripts/download_gamus.py --split train --city PHL --limit 16 --spread
python scripts/download_gamus.py --split val --city DC --limit 6 --spread
```

Create a CSV using `examples/training-manifest.example.csv` with columns `image,height,split,group`; paths are relative to the CSV. Use actual paired RGB/AGL HDF5 files and disjoint geographic groups for training/validation/final testing.

```sh
python scripts/train.py path/to/manifest.csv --epochs 5 --size 294 --output data/models/my-experiment
python scripts/evaluate_gamus.py --quality detail --output examples/gamus-detail-benchmark.json
python scripts/evaluate.py path/to/evaluation.csv --output evaluation.json
```

Evaluate a trained model against the epoch-zero pretrained baseline before adopting it. Set `ASTRA_MODEL` explicitly to the chosen output folder before starting the app; training does not automatically replace the default. GAMUS supervision is relative/above-ground, not absolute geodetic elevation. The batch evaluation CSV uses `prediction,reference,landscape` as in its example template. Compatible units/datums and independence remain the caller's responsibility.

## Docker deployment

Install Docker with Compose, then from the root:

```sh
docker compose build
docker compose run --rm --no-deps backend python scripts/init_settings.py
docker compose run --rm --no-deps backend python scripts/download_model.py
docker compose up
```

Open **http://127.0.0.1:8080/**. The frontend proxies to the backend. `./data` is mounted persistently, including local settings, weights, cache and results. Edit host-side settings for credentials. Fresh clones require the initialization/model-download steps: Compose does not silently download weights at startup.

The backend Docker image uses CPU; GPU passthrough is not configured. Initial build/download needs network. Prepared inference/viewer assets can work offline, while new DEM regions and remote chat still need internet. `docker compose down` stops containers but retains host data. End-to-end Docker operation has not been verified on this machine.

## Development and troubleshooting

```sh
python -m pytest -q
npm run build --prefix frontend
```

Tests cover calibration, geospatial I/O, exports, measurement, relative views, provider cache/COG handling and remote-chat contracts/errors. Synthetic and mocked tests do not establish live service availability or scientific accuracy. For frontend development, run the backend on port 8000 and `npm run dev --prefix frontend` in another terminal; Vite proxies `/api`. Rebuild production assets after frontend changes and restart the backend after Python changes.

API docs: `/docs` and `/openapi.json`. Main routes: `/api/health`, `/api/capabilities`, job create/status/files/terrain/sample/model, `GET /api/jobs/{id}/facts`, and `POST /api/jobs/{id}/chat`. Uploads use multipart; chat accepts a message, surface and bounded user/assistant history. A single inference worker processes a bounded queue; jobs persist under `data/jobs/<uuid>/`.

| Problem | Action |
|---|---|
| Port 8000 occupied | Open the existing server or `.\start.ps1 -Port 8001`; Bash: `PORT=8001 bash start.sh` |
| Missing model/frontend | Run the model downloader or `npm run build --prefix frontend` |
| No matching package wheel | Check Python 3.14, architecture, pinned version availability and selected wheel index |
| PowerShell scripts blocked | Follow device execution policy or use manual commands |
| CUDA memory error | Crop input, choose standard inference, or set `ASTRA_DEVICE=cpu` |
| Flat urban result | Inspect DEM BASELINE status; relative view is illustrative, not a metric accuracy fix |
| Grayscale TIFF | Expected numeric band; use visual exports for colour |
| DEM/key/quota error | Configure provider, reuse valid cache or upload covering DEM/GCPs |
| COG metadata update error | Use current `backend/opentopography.py`, restart backend and resubmit |
| Reference datum mismatch | Supply matching anchors/reference or perform a valid external transformation |
| Chat configuration error | Enter a full HTTPS chat-completions URL, key, model and open a completed job |
| Chat authentication/timeout | Check provider contract, credentials/access and network; no fallback exists |
| Dataset service down | Retry later or supply your own imagery/reference |

This is a trusted local-user application, not an internet-facing multi-user service. Authentication, job ownership, cancellation and automated retention are not implemented. Public deployment needs appropriate access controls, TLS and provider terms. GitHub source hosting does not deploy the app; GitHub Pages cannot run the Python/PyTorch backend.

## Publishing on GitHub

Commit source, dependency manifests, blank settings template and the small attributed demo. Ignore local credentials, models, datasets, generated reports, results and installed dependencies. They remain on disk; preparation does not delete them.

Create an empty repository in your own account, then:

```sh
git init
git add .
git status --short
git diff --cached --stat
git check-ignore data/settings.local.json
```

Review staged files before committing. Already tracked secrets need more than ignore rules; if published, revoke credentials and remediate history. For an existing repository, inspect branches/remotes before changing them.

```sh
git commit -m "Prepare ASTRADEPTH source and documentation"
git branch -M main
git remote add origin https://github.com/4purv/ASTRADEPTH.git
git push -u origin main
```

These are owner-operated instructions; no GitHub repository or push is created automatically. Alternatively create a curated source ZIP:

```sh
python scripts/package_source.py
```

Output: `dist/ASTRADEPTH-source.zip`. It excludes local data/secrets/dependencies and includes source, templates, documentation and the small PNG. Extract it before uploading individual files to GitHub; uploading only a ZIP does not make a browsable source repository. Update the packaging allowlist if adding new source/asset types. Never manually ZIP the whole working directory.

## Attribution and evidence

### Licensing and sources

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [Small model](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf). Small is Apache-2.0; other model sizes may differ. Preserve upstream license files when redistributing weights.
- [Earthflow GAMUS](https://huggingface.co/datasets/earthflow/GAMUS), CC BY 4.0. Paper: [GAMUS: A Geometry-aware Multi-modal Semantic Segmentation Benchmark for Remote Sensing Data](https://arxiv.org/abs/2305.14914). Included `examples/GAMUS_DC_03_26.png` is the unmodified RGB array from [DC_03_26_RGB.h5](https://huggingface.co/datasets/earthflow/GAMUS/blob/main/images/test/DC_03_26_RGB.h5), exported from HDF5 to PNG. Provider: Earthflow / GAMUS research authors. No source georeferencing is used by this pipeline; paired AGL is nDSM.
- [USDA NAIP via Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/naip): public-domain aerial imagery; generated metadata records source/date/asset. Not satellite imagery.
- [DC OCTO 2022 LiDAR DSM](https://opendata.dc.gov/datasets/DCGIS::2022-lidar-digital-surface-model) and [image service](https://imagery.dcgis.dc.gov/dcgis/rest/services/Lidar/DSM_2022/ImageServer): NAVD88 surface reference. Retain source attribution and check terms before redistribution.
- [Tilezen data sources](https://github.com/tilezen/joerd/blob/master/docs/data-sources.md) and [attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md): mixed-source terrain; regional provenance matters.
- [OpenTopography SRTM GL1](https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.042013.4326.1): NASA/USGS data via OpenTopography. Use your own key under the provider's terms.

Third-party data/software retain their licenses. No project-wide source-code license has been selected; the owner should choose one before claiming a specific open-source license. Publishing code does not assign a blanket license to upstream assets.

### Historical evidence and remaining work

Earlier Windows tests exercised genuine NAIP/GAMUS imagery, raster grid preservation, textured exports and mocked provider/client regression tests. Urban NAIP returned coarse DEM terrain; woodland returned a DEM-anchored estimate. The spatially held-out woodland test reported RMSE **16.449 m**, MAE **14.732 m**, Pearson r **0.7105**, with controls and reference from the same LiDAR acquisition. This is not survey-grade accuracy.

Two decoder-training pilots used 16 then 47 Philadelphia training tiles and six Washington DC validation tiles. Both worsened validation against pretrained weights and were not activated. Tiled inference on two GAMUS test tiles changed unitless RMSE from 0.40353 to 0.39292 and 0.28752 to 0.28372; tiled correlations remained poor (-0.08378, 0.14119). No representative four-landscape or final ISRO satellite benchmark has been established.

Historical reports/experiments may remain locally but are excluded from the source distribution. Reproduce them with the scripts and downloaded data; old passing test counts are not fresh-install certifications. Live provider behavior, Docker, and other operating systems require environment-specific testing. Offline HTML was structurally checked, but its local opening was blocked by the testing browser. The December cleanup's full test run did not complete; runtime file presence was checked separately.
