import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv('ASTRA_DATA', ROOT / 'data')).resolve()
JOBS = DATA / 'jobs'
DEM = DATA / 'dem'
MODEL = Path(os.getenv('ASTRA_MODEL', DATA / 'models' / 'depth-anything-v2-small'))
DEVICE = os.getenv('ASTRA_DEVICE', 'auto')
MAX_UPLOAD = 128 * 1024 * 1024
MAX_PIXELS = 16_000_000
for directory in (JOBS, DEM, MODEL):
    directory.mkdir(parents=True, exist_ok=True)
