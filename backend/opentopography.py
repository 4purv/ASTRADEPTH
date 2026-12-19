"""OpenTopography SRTM GL1 GeoTIFF retrieval, strict validation and atomic caching."""
import hashlib
import json
import math
import threading
import uuid
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
import requests
from .settings import setting
from .config import DEM
from scripts.download_srtm import tile_names

URL='https://portal.opentopography.org/API/globaldem'
_lock=threading.Lock()


def request_bounds(bounds):
    tile_names(bounds)  # shared longitude/latitude and size guards
    w,s,e,n=bounds
    # Three source cells around the image support interpolation at its edges.
    pad=3/3600
    bounds=(max(-180,math.floor((w-pad)*10000)/10000),max(-56,math.floor((s-pad)*10000)/10000),
            min(180,math.ceil((e+pad)*10000)/10000),min(60,math.ceil((n+pad)*10000)/10000))
    if (bounds[2]-bounds[0])*(bounds[3]-bounds[1])>.25:
        raise ValueError('OpenTopography requests are limited to 0.25 square degrees in this app. Crop a smaller study area.')
    return bounds


def validate(path,bounds):
    try:
        with rasterio.open(path) as src:
            if src.count!=1 or not src.crs or src.width*src.height>4_000_000 or src.width<2 or src.height<2:
                raise ValueError()
            if np.dtype(src.dtypes[0]).kind not in 'fi':raise ValueError()
            actual=transform_bounds(src.crs,'EPSG:4326',*src.bounds)
            tolerance=2/3600
            if any([actual[0]>bounds[0]+tolerance,actual[1]>bounds[1]+tolerance,
                    actual[2]<bounds[2]-tolerance,actual[3]<bounds[3]-tolerance]):raise ValueError()
            values=src.read(1,masked=True)
            if not np.isfinite(values.compressed()).any():raise ValueError()
    except (OSError,ValueError,rasterio.errors.RasterioError):
        raise ValueError('OpenTopography did not return a valid, covering single-band elevation GeoTIFF.') from None


def fetch_srtm(bounds,progress):
    bounds=request_bounds(bounds)
    identity=json.dumps(dict(dataset='SRTMGL1',bounds=bounds),sort_keys=True)
    key=hashlib.sha256(identity.encode()).hexdigest()[:24]
    cache=DEM/'opentopography';cache.mkdir(parents=True,exist_ok=True)
    path=cache/f'SRTMGL1_{key}.tif';meta=path.with_suffix('.json')
    with _lock:
        cached=False
        if path.exists() and meta.exists():
            try:
                provenance=json.loads(meta.read_text())
                validate(path,bounds)
                cached=provenance['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
            except (ValueError,KeyError,TypeError,OSError):pass
        if not cached:
            api_key=setting('OPENTOPOGRAPHY_API_KEY')
            if not api_key:raise ValueError('OpenTopography needs an API key. Configure OPENTOPOGRAPHY_API_KEY locally, or select the cached Tilezen provider.')
            progress('Downloading SRTM GL1 (30 m) from OpenTopography',16)
            temp=cache/f'{key}.{uuid.uuid4().hex}.part.tif'
            west,south,east,north=bounds
            params=dict(demtype='SRTMGL1',south=south,north=north,west=west,east=east,outputFormat='GTiff',API_Key=api_key)
            try:
                # Never log request URL, params, response bodies or exception text: URL contains a credential.
                with requests.get(URL,params=params,stream=True,timeout=(15,90),allow_redirects=False) as response:
                    if response.status_code in (401,403):raise ValueError('OpenTopography rejected the API key or dataset access. Check your account settings.')
                    if response.status_code==429:raise ValueError('OpenTopography request quota reached. Reuse cache or try again later.')
                    if response.status_code!=200:raise ValueError(f'OpenTopography request failed (HTTP {response.status_code}). No provider substitution was made.')
                    total=0
                    with temp.open('wb') as f:
                        for chunk in response.iter_content(1024*1024):
                            total+=len(chunk)
                            if total>64*1024*1024:raise ValueError('OpenTopography response exceeds the 64 MB safety limit.')
                            f.write(chunk)
                validate(temp,bounds)
                # This local cache needs valid GeoTIFF data, not HTTP range-read
                # optimization. Allow metadata updates to downloaded COGs.
                with rasterio.open(temp,'r+', IGNORE_COG_LAYOUT_BREAK='YES') as dst:
                    dst.set_band_unit(1,'m')
                    dst.update_tags(provider='OpenTopography',dataset='SRTMGL1',vertical_datum='EGM96',source_resolution='1 arc-second (approximately 30 m)')
                provenance=dict(provider='OpenTopography',dataset='SRTMGL1',bounds_wgs84=list(bounds),
                    vertical_datum='EGM96',resolution='1 arc-second (approximately 30 m)',
                    source=URL,sha256=hashlib.sha256(temp.read_bytes()).hexdigest(),
                    attribution='NASA/USGS SRTM GL1 via OpenTopography; https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.042013.4326.1')
                temp.replace(path)
                pending=meta.with_suffix('.json.tmp');pending.write_text(json.dumps(provenance,indent=2));pending.replace(meta)
            except requests.RequestException:
                raise ValueError('OpenTopography could not be reached or the download timed out. Check connectivity and retry; no provider substitution was made.') from None
            finally:
                if temp.exists():temp.unlink()
    return [path],dict(bounds_wgs84=list(bounds),tiles=[path.name],newly_downloaded=[] if cached else [path.name],
                       provider='OpenTopography',dataset='SRTMGL1',vertical_datum='EGM96',cache_hit=cached,
                       matching='coordinate overlap, not visual similarity',source_resolution='1 arc-second (approximately 30 m)')
