import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import re
from pathlib import Path
import threading
import uuid
from typing import Literal
from pydantic import BaseModel, Field
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from .config import ROOT, JOBS, MODEL, MAX_UPLOAD
from .pipeline import run_job, save_json
from .exports import textured_glb
from .measurement import sample
from .surfaces import surface_mesh
from .settings import capabilities
from .assistant import facts, respond, AssistantError

pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='astra')
slots = threading.BoundedSemaphore(3)
logger = logging.getLogger('astradepth')


@asynccontextmanager
async def lifespan(app):
    for f in JOBS.glob('*/status.json'):
        try:
            state = json.loads(f.read_text())
            if state['status'] in ('queued', 'processing'):
                state.update(status='failed', error='Server restarted during processing. Please resubmit.')
                save_json(f, state)
        except (ValueError, OSError):
            pass
    yield
    pool.shutdown(wait=True)


app = FastAPI(title='ASTRADEPTH', version='0.4.0', lifespan=lifespan)


@app.middleware('http')
async def upload_guard(request, call_next):
    if request.method == 'POST':
        from starlette.responses import JSONResponse
        from urllib.parse import urlparse
        origin = request.headers.get('origin')
        if origin and urlparse(origin).netloc != request.headers.get('host'):
            return JSONResponse({'detail': 'Use the same-origin ASTRADEPTH website.'}, status_code=403)
        length = request.headers.get('content-length')
        if length and int(length) > MAX_UPLOAD*3+2_000_000:
            return JSONResponse({'detail': 'Request exceeds upload limit.'}, status_code=413)
    return await call_next(request)


def job_folder(job_id):
    try:
        if str(uuid.UUID(job_id)) != job_id:
            raise ValueError()
    except ValueError:
        raise HTTPException(404, 'Job not found')
    folder = JOBS / job_id
    if not (folder / 'status.json').exists():
        raise HTTPException(404, 'Job not found')
    return folder


def execute(folder, options, state):
    try:
        def progress(message, percent):
            state.update(status='processing', stage=message, progress=percent)
            save_json(folder / 'status.json', state)
        result = run_job(folder, options, progress)
        state.update(status='completed', stage='Ready to explore', progress=100, result=result)
    except Exception as e:
        logger.exception('Job %s failed', folder.name)
        state.update(status='failed', error=str(e), stage='Processing failed')
    finally:
        save_json(folder / 'status.json', state)
        slots.release()


@app.get('/api/health')
def health():
    return {'status': 'ok', 'model_ready': (MODEL / 'model.safetensors').exists(), 'processing': 'local laptop', 'version': '0.4.0', 'automatic_dem_lookup': True}


@app.get('/api/capabilities')
def configuration_status():
    try: return capabilities()
    except ValueError as exc: raise HTTPException(422,str(exc))


@app.get('/api/jobs')
def list_jobs():
    items = []
    for f in sorted(JOBS.glob('*/status.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:25]:
        try:
            s = json.loads(f.read_text())
            items.append({k: s.get(k) for k in ('id', 'name', 'status', 'created', 'progress')})
        except (ValueError, OSError):
            pass
    return items


@app.post('/api/jobs', status_code=202)
async def create_job(image: UploadFile = File(...), dem: UploadFile | None = File(None),
                     gcps: UploadFile | None = File(None), reference: UploadFile | None = File(None),
                     datum: str = Form('unknown'), landscape: str = Form('urban'),
                     invert: bool = Form(False), reference_confirmed: bool = Form(False), auto_match: bool = Form(False),
                     quality: str = Form('standard'), dem_provider: Literal['auto','opentopography','tilezen'] = Form('auto')):
    if quality not in ('standard', 'detail'):
        raise HTTPException(422, 'Unknown inference quality')
    if landscape not in ('urban', 'sparse', 'hilly', 'forested'):
        raise HTTPException(422, 'Unknown landscape type')
    if datum not in ('unknown', 'EGM96', 'EGM2008', 'NAVD88', 'ellipsoidal', 'local'):
        raise HTTPException(422, 'Unknown vertical datum')
    if not slots.acquire(blocking=False):
        raise HTTPException(429, 'Three jobs are already running/queued. Wait for one to finish.')
    folder = JOBS / str(uuid.uuid4())
    folder.mkdir()
    options = dict(datum=datum, landscape=landscape, invert=invert, reference_confirmed=reference_confirmed, auto_match=auto_match, quality=quality, dem_provider=dem_provider)
    try:
        for name, upload in [('image', image), ('dem', dem), ('gcps', gcps), ('reference', reference)]:
            if upload is None or not upload.filename:
                continue
            ext = Path(upload.filename).suffix.lower()
            allowed = {'.json'} if name == 'gcps' else ({'.png', '.jpg', '.jpeg', '.tif', '.tiff'} if name == 'image' else {'.tif', '.tiff', '.hgt'})
            if ext not in allowed:
                raise HTTPException(422, f'Unsupported {name} file type')
            dest = folder / f'{name}{ext}'
            if ext == '.hgt':
                tile_name = Path(upload.filename).name.upper().replace('.HGT','.hgt')
                if name != 'dem' or not re.fullmatch(r'[NS]\d{2}[EW]\d{3}\.hgt', tile_name):
                    raise HTTPException(422, 'HGT DEM must retain its geographic name, for example N28E077.hgt. Use GeoTIFF for reference validation.')
                dest = folder / tile_name
            total = 0
            with dest.open('wb') as f:
                while chunk := await upload.read(1024*1024):
                    total += len(chunk)
                    if total > (1_000_000 if name == 'gcps' else MAX_UPLOAD):
                        raise HTTPException(413, f'{name} exceeds file size limit')
                    f.write(chunk)
            if total == 0:
                raise HTTPException(422, f'{name} is empty')
            options[name] = dest.name
        state = dict(id=folder.name, name=Path(image.filename).name[:150], status='queued', stage='Waiting for local worker', progress=0,
                     created=datetime.now(timezone.utc).isoformat())
        save_json(folder / 'options.json', options)
        save_json(folder / 'status.json', state)
        pool.submit(execute, folder, options, state.copy())
        return state
    except BaseException:
        slots.release()
        # Only remove uploads from this newly created job directory.
        for p in folder.iterdir():
            p.unlink()
        folder.rmdir()
        raise
    finally:
        for upload in (image, dem, gcps, reference):
            if upload:
                await upload.close()


@app.get('/api/jobs/{job_id}')
def status(job_id: str):
    return json.loads((job_folder(job_id) / 'status.json').read_text())


@app.get('/api/jobs/{job_id}/files/{filename}')
def download(job_id: str, filename: str):
    folder = job_folder(job_id)
    allowed = {'dsm.tif', 'relative.tif', 'slope.tif', 'error.tif', 'heightmap.png', 'texture.png', 'terrain.json', 'report.json'}
    if filename not in allowed or not (folder / filename).is_file():
        raise HTTPException(404, 'Output file not found')
    state = json.loads((folder / 'status.json').read_text())
    if state['status'] != 'completed':
        raise HTTPException(409, 'Outputs are available after successful completion')
    return FileResponse(folder / filename, filename=filename if filename.endswith('.tif') else None)


@app.get('/api/jobs/{job_id}/sample')
def raster_sample(job_id: str, row: int = Query(ge=0), col: int = Query(ge=0), surface: Literal['elevation','relative'] = 'elevation'):
    folder = job_folder(job_id)
    if json.loads((folder/'status.json').read_text())['status'] != 'completed':
        raise HTTPException(409, 'Wait for processing to finish')
    try:
        return sample(folder, row, col, surface)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get('/api/jobs/{job_id}/terrain')
def terrain_surface(job_id: str, surface: Literal['elevation','relative'] = 'elevation'):
    folder = job_folder(job_id)
    if json.loads((folder/'status.json').read_text())['status'] != 'completed':
        raise HTTPException(409, 'Wait for processing to finish')
    return surface_mesh(folder, surface)


@app.get('/api/jobs/{job_id}/model.glb')
def model_download(job_id: str, relief: float = Query(1, ge=.2, le=5), surface: Literal['elevation','relative'] = 'elevation'):
    folder = job_folder(job_id)
    state = json.loads((folder/'status.json').read_text())
    if state['status'] != 'completed': raise HTTPException(409, 'Wait for processing to finish')
    mesh = surface_mesh(folder, surface)
    data = textured_glb(mesh,(folder/'texture.png').read_bytes(),relief)
    return Response(data, media_type='model/gltf-binary', headers={'Content-Disposition': 'attachment; filename="astradepth-textured-terrain.glb"'})


class ChatMessage(BaseModel):
    role: Literal['user','assistant']
    content: str = Field(min_length=1,max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1,max_length=2000,pattern=r'\S')
    surface: Literal['elevation','relative'] = 'elevation'
    history: list[ChatMessage] = Field(default_factory=list,max_length=6)


def completed_report(job_id):
    folder=job_folder(job_id)
    if json.loads((folder/'status.json').read_text())['status']!='completed':
        raise HTTPException(409,'Report assistant is available after processing completes')
    return json.loads((folder/'report.json').read_text())


@app.get('/api/jobs/{job_id}/facts')
def report_facts(job_id: str, surface: Literal['elevation','relative']='elevation'):
    return {'facts': facts(completed_report(job_id),surface)}


@app.post('/api/jobs/{job_id}/chat')
def report_chat(job_id: str, request: ChatRequest):
    try:
        return respond(completed_report(job_id),request.message,request.surface,[m.model_dump() for m in request.history])
    except AssistantError as exc: raise HTTPException(exc.status,str(exc))
    except ValueError as exc: raise HTTPException(422,str(exc))


dist = ROOT / 'frontend' / 'dist'
if dist.exists():
    app.mount('/', StaticFiles(directory=dist, html=True), name='frontend')
