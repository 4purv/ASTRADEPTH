import './style.css';
import { openAssistant } from './assistant';
import { Engine } from '@babylonjs/core/Engines/engine';
import { Scene } from '@babylonjs/core/scene';
import { Color3, Color4 } from '@babylonjs/core/Maths/math.color';
import { Vector3 } from '@babylonjs/core/Maths/math.vector';
import { ArcRotateCamera } from '@babylonjs/core/Cameras/arcRotateCamera';
import { UniversalCamera } from '@babylonjs/core/Cameras/universalCamera';
import { HemisphericLight } from '@babylonjs/core/Lights/hemisphericLight';
import { Mesh } from '@babylonjs/core/Meshes/mesh';
import { VertexData } from '@babylonjs/core/Meshes/mesh.vertexData';
import { StandardMaterial } from '@babylonjs/core/Materials/standardMaterial';
import { Texture } from '@babylonjs/core/Materials/Textures/texture';
import { PointerEventTypes } from '@babylonjs/core/Events/pointerEvents';
import '@babylonjs/core/Culling/ray';

const $ = id => document.getElementById(id);
const canvas = $('renderCanvas');
let engine, scene, orbit, fly, mesh, terrain, currentResult, currentJob, pollVersion = 0;
let frame = 0;
let selectedSample, baseSample, sampleVersion=0;
let currentSurface='elevation';
$('surface-choice').onchange=async e=>{if(!currentJob)return;const version=++pollVersion;try{await loadResult(currentJob,version,e.target.value);}catch(error){setStatus(error.message,true);}};
function setStatus(message, error=false) { $('status').textContent=message; $('status').classList.toggle('error', error); }
async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) { let body; try { body = await response.json(); } catch { body = {}; } throw new Error(typeof body.detail === 'string' ? body.detail : `Request failed (${response.status})`); }
  return response.json();
}
function initViewer() {
  if (engine) return;
  engine = new Engine(canvas, true, {preserveDrawingBuffer:true, stencil:true});
  scene = new Scene(engine); scene.clearColor = new Color4(.065,.10,.12,1);
  orbit = new ArcRotateCamera('orbit', -Math.PI/2, .9, 1350, new Vector3(0,60,0), scene);
  orbit.minZ=.1; orbit.maxZ=100000; orbit.lowerRadiusLimit=10; orbit.upperRadiusLimit=6000; orbit.wheelPrecision=1.5; orbit.panningSensibility=25;
  fly = new UniversalCamera('fly', new Vector3(0,400,-750), scene);
  fly.minZ=.1; fly.maxZ=100000; fly.speed=8; fly.inertia=.7; fly.angularSensibility=3000;
  fly.keysUp=[87]; fly.keysDown=[83]; fly.keysLeft=[65]; fly.keysRight=[68]; fly.keysUpward=[69]; fly.keysDownward=[81];
  new HemisphericLight('sky', new Vector3(.2,1,.15), scene).intensity=1.1;
  scene.activeCamera=orbit; orbit.attachControl(canvas,true);
  engine.runRenderLoop(()=>{ scene.render(); if(++frame % 60 === 0) $('fps').textContent=`${Math.round(engine.getFps())} FPS`; });
  window.addEventListener('resize',()=>engine.resize());
  new ResizeObserver(()=>engine.resize()).observe($('viewer'));
  scene.onPointerObservable.add(async info => {
    if(info.type!==PointerEventTypes.POINTERPICK || !terrain || !info.pickInfo?.hit || info.pickInfo.pickedMesh!==mesh) return;
    const pick=info.pickInfo;
    const indices=terrain.indices.slice(pick.faceId*3,pick.faceId*3+3);
    const weights=[pick.bu,pick.bv,1-pick.bu-pick.bv];
    const row=Math.round(indices.reduce((s,i,k)=>s+terrain.rows[i]*weights[k],0));
    const col=Math.round(indices.reduce((s,i,k)=>s+terrain.cols[i]*weights[k],0));
    const version=++sampleVersion, jobId=currentJob.id;
    try {
      const s=await api(`/api/jobs/${jobId}/sample?row=${row}&col=${col}&surface=${currentSurface}`);
      if(version!==sampleVersion||currentJob.id!==jobId)return;
      selectedSample=s; $('measure-base').disabled=false; $('inspection').hidden=false;
      $('inspection').textContent=`RASTER SAMPLE\nRow ${row} · Column ${col}\nElevation: ${s.elevation.toFixed(3)} ${s.units}\n${s.slope_degrees==null?'Metric slope unavailable':`Slope: ${s.slope_degrees.toFixed(1)}° (unexaggerated)`}`;
      updateMeasurement();
    } catch(e) {setStatus(e.message,true);}
  });
}
function updateMeasurement(){
  if(!baseSample||!selectedSample)return;
  const dz=selectedSample.elevation-baseSample.elevation;
  const distance=baseSample.local_east_m==null?null:Math.hypot(selectedSample.local_east_m-baseSample.local_east_m,selectedSample.local_north_m-baseSample.local_north_m);
  const note=currentResult.product_type==='dem_baseline'?'Coarse DEM terrain only: this cannot measure building height.':'Estimated surface difference, not an independently verified building height.';
  $('measurement').textContent=`Height difference: ${dz.toFixed(3)} ${selectedSample.units}${distance==null?'':` · Horizontal distance: ${distance.toFixed(2)} m`}. ${note} Display relief does not affect this measurement.`;
}
$('measure-base').onclick=()=>{baseSample=selectedSample;$('measure-clear').disabled=false;$('measurement').textContent=`Baseline set at row ${baseSample.row}, column ${baseSample.col}. Click another surface point.`;};
$('measure-clear').onclick=()=>{baseSample=null;$('measure-clear').disabled=true;$('measurement').textContent='Baseline cleared. Select a ground point, then a roof point.';};
function setCamera(mode) {
  if(!scene) return;
  scene.activeCamera.detachControl();
  if(mode==='fly') { fly.position.copyFrom(orbit.position); fly.setTarget(orbit.target); scene.activeCamera=fly; }
  else { scene.activeCamera=orbit; document.exitPointerLock?.(); }
  scene.activeCamera.attachControl(canvas,true);
  $('orbit').classList.toggle('active',mode==='orbit'); $('fly').classList.toggle('active',mode==='fly');
  $('controls-hint').textContent=mode==='fly'?'Click view for mouse look · WASD move · Q/E down/up · Esc release':'Drag to orbit · Scroll to zoom · Click to inspect';
  canvas.focus();
}
canvas.addEventListener('click',()=>{if(scene?.activeCamera===fly) canvas.requestPointerLock?.();});
$('orbit').onclick=()=>setCamera('orbit'); $('fly').onclick=()=>setCamera('fly');
$('reset').onclick=()=>{if(!orbit)return; setCamera('orbit'); orbit.alpha=-Math.PI/2;orbit.beta=.9;orbit.radius=1450;orbit.target=new Vector3(0,mesh.getBoundingInfo().boundingBox.maximum.y*.3,0);};
$('wireframe').onclick=()=>{mesh.material.wireframe=!mesh.material.wireframe;$('wireframe').classList.toggle('active',mesh.material.wireframe);};
$('fullscreen').onclick=async()=>{try{if(document.fullscreenElement) await document.exitFullscreen();else await $('viewer').requestFullscreen();}catch(e){setStatus(e.message,true);}};
$('exaggeration').oninput=e=>{if(mesh)mesh.scaling.y=Number(e.target.value);$('exaggeration-value').textContent=`${e.target.value}×`;updateModelLink();};
function updateModelLink(){const a=document.getElementById('model-download');if(a&&currentJob)a.href=`/api/jobs/${currentJob.id}/model.glb?relief=${mesh.scaling.y}&surface=${currentSurface}`;}
function saveBlob(blob,name){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),60000);}
async function downloadViewer(){
  const button=$('viewer-download');button.disabled=true;
  try{
    const [scriptResponse,textureResponse]=await Promise.all([fetch('/offline-viewer.js'),fetch(`/api/jobs/${currentJob.id}/files/texture.png`)]);
    if(!scriptResponse.ok||!textureResponse.ok)throw new Error('Offline viewer asset unavailable. Rebuild the frontend.');
    const script=await scriptResponse.text(),blob=await textureResponse.blob();
    const texture=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(blob);});
    const payload={terrain,texture,name:currentJob.name,product:currentResult.product_type||currentResult.mode,relief:mesh.scaling.y,wireframe:mesh.material.wireframe,
      camera:scene.activeCamera===fly?'fly':'orbit',orbit:{alpha:orbit.alpha,beta:orbit.beta,radius:orbit.radius,target:orbit.target.asArray()},
      fly:{position:fly.position.asArray(),rotation:fly.rotation.asArray()}};
    const json=JSON.stringify(payload).replaceAll('<','\\u003c');
    const html=`<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ASTRADEPTH offline terrain</title><style>body{margin:0;background:#10191e;color:#dfeddd;font:13px system-ui}canvas{width:100vw;height:100vh;display:block;touch-action:none;outline:none}aside{position:absolute;top:16px;left:16px;background:#10191edd;border:1px solid #475e43;border-radius:8px;padding:16px;max-width:75vw}h1{font-size:16px;margin:0 0 6px}small{display:block;color:#adbea5;margin:8px 0}button{padding:8px 12px;margin:5px 5px 0 0;background:#b6ed85;border:0;border-radius:4px;cursor:pointer}</style></head><body><canvas id="canvas" tabindex="0"></canvas><aside><h1 id="name"></h1><div id="mode"></div><small>Offline textured terrain · Drag / scroll · Fly: WASD, Q/E, mouse, Esc</small><button id="orbit">Orbit</button><button id="fly">Fly</button><button id="wire">Wireframe</button></aside><script>window.ASTRA_SCENE=${json};<\/script><script>${script.replaceAll('</script','<\\/script')}<\/script></body></html>`;
    saveBlob(new Blob([html],{type:'text/html'}),'astradepth-interactive-terrain.html');
  }catch(e){setStatus(e.message,true);}finally{button.disabled=false;}
}

async function loadResult(job, version, selectedSurface=null) {
  const source=job.result, base=`/api/jobs/${job.id}/files/`;
  const surface=selectedSurface || (source.product_type==='dem_baseline'?'relative':'elevation');
  const data=await api(`/api/jobs/${job.id}/terrain?surface=${surface}`);
  if(version!==pollVersion)return;
  currentSurface=surface;
  const result=surface==='relative'?{...source,mode:'relative',units:'relative (0-1)',crs:null,product_type:'predicted_relative',statistics:data.statistics,validation:null}:source;
  $('surface-choice').disabled=source.mode!=='absolute';$('surface-choice').value=surface;
  $('surface-choice').options[0].textContent=source.product_type==='dem_baseline'?'Absolute DEM baseline · metres':'Elevation result';
  $('surface-note').textContent=surface==='relative'?'MODEL STRUCTURE ONLY: metric calibration was not applied to this view. Relief is illustrative; heights are unitless. Select the elevation result to inspect the metric output.':source.product_type==='dem_baseline'?'COARSE TERRAIN ONLY: calibration failed, so building heights are unavailable. Select model structure to inspect the relative prediction.':'';
  initViewer();
  if(mesh) {mesh.material?.dispose(true,true);mesh.dispose();}
  terrain=data;currentResult=result;currentJob=job;
  openAssistant(job,surface);
  selectedSample=null;baseSample=null;sampleVersion++;$('measure-base').disabled=true;$('measure-clear').disabled=true;
  $('measurement').textContent=result.product_type==='dem_baseline'?'Coarse DEM terrain only: building heights have not been recovered. Click two terrain points to compare elevations.':'Click terrain to inspect full-resolution heights. Set a ground point as baseline, then click a roof.';
  mesh=new Mesh('terrain',scene); const vertexData=new VertexData();
  vertexData.positions=data.positions;vertexData.indices=data.indices;vertexData.normals=data.normals;vertexData.uvs=data.uvs;vertexData.applyToMesh(mesh);
  const material=new StandardMaterial('optical',scene);material.diffuseTexture=new Texture(base+'texture.png',scene,false,false);
  material.diffuseTexture.hasAlpha=true;material.specularColor=Color3.Black();material.ambientColor=new Color3(.4,.4,.4);material.backFaceCulling=false;mesh.material=material;
  $('empty').hidden=true; $('inspection').hidden=true; $('scene-title').textContent=job.name;
  $('mode').textContent=result.product_type==='dem_baseline'?'ABSOLUTE DEM BASELINE':result.mode==='absolute'?'ABSOLUTE DSM':result.dataset_match?'DATASET-ASSISTED RELATIVE':'RELATIVE DSM';
  $('scene-info').textContent=`${data.vertices.toLocaleString()} VERTICES · ${result.crs || 'IMAGE COORDINATES'}`;
  document.querySelector('.north').textContent=result.crs?'N':'↑';
  document.querySelector('.north').title=result.crs?'North is +Z in scene coordinates':'Image top is +Z; geographic north is unknown';
  for(const id of ['orbit','fly','reset','wireframe','exaggeration'])$(id).disabled=false;
  $('wireframe').classList.remove('active');$('exaggeration').value=1;$('exaggeration-value').textContent='1×';$('reset').click();
  $('min-value').textContent=`${result.statistics.min.toFixed(2)} ${result.units==='m'?'m':'rel.'}`;
  $('max-value').textContent=`${result.statistics.max.toFixed(2)} ${result.units==='m'?'m':'rel.'}`;
  $('size-value').textContent=`${result.width} × ${result.height}`;
  $('rmse-value').textContent=result.validation?`${result.validation.rmse.toFixed(3)} ${result.validation.units==='m'?'m':'rel.'}`:'Not validated';
  $('downloads').replaceChildren();
  const glb=document.createElement('a');glb.id='model-download';glb.textContent='↓ Textured 3D model (.GLB)';glb.download='astradepth-textured-terrain.glb';glb.className='featured-download';$('downloads').append(glb);updateModelLink();
  const offline=document.createElement('button');offline.id='viewer-download';offline.textContent='↓ Interactive viewer (.HTML)';offline.onclick=downloadViewer;$('downloads').append(offline);
  const screenshot=document.createElement('button');screenshot.textContent='↓ Current view (.PNG)';screenshot.onclick=()=>{scene.render();canvas.toBlob(b=>{if(b)saveBlob(b,'astradepth-view.png');},'image/png');};$('downloads').append(screenshot);
  for(const [name,label] of [[surface==='relative'?'relative.tif':'dsm.tif',surface==='relative'?'↓ Relative data (.TIFF)':'↓ Elevation data (.TIFF)'],['report.json','↓ Processing report'],...(result.mode==='absolute'?[['slope.tif','↓ Slope']]:[]),...(result.validation&&result.downloads?.includes('error.tif')?[['error.tif','↓ Reference error raster']]:[])]){
    const link=document.createElement('a');link.href=base+name;link.download=name;link.textContent=label;$('downloads').append(link);
  }
  $('report').replaceChildren();
  const line=(text,cls='')=>{const p=document.createElement('p');p.textContent=text;p.className=cls;$('report').append(p);};
  line(`${result.model.backbone} · ${result.model.device.toUpperCase()} · ${result.elapsed_seconds}s · ${result.landscape} · Input grid preserved in download.`);
  line(`Model: ${result.model.fine_tuned?'experimental aerial fine-tune':'original pretrained backbone'} · ${result.model.quality||'standard'} inference · ${result.model.tiles||0} local tiles. Higher detail does not by itself establish higher accuracy.`);
  if(result.dem_discovery)line(`Automatic DEM lookup: ${result.dem_discovery.provider} · ${result.dem_discovery.tiles.join(', ')} · ${result.dem_discovery.newly_downloaded.length} tiles downloaded.`);
  if(result.dataset_match)line(`Known-image match: ${result.dataset_match.source}. ${result.dataset_match.note}`);
  if(result.calibration)line(`${result.calibration.method} · ${result.calibration.anchor_count} anchors · fit RMSE ${result.calibration.fit_rmse_m?.toFixed(2)??'unavailable'} (not validation) · datum ${result.calibration.vertical_datum}`);
  line('GLB includes geometry + colour texture at the selected relief; lighting depends on its viewer. HTML preserves this viewer and camera offline. PNG captures the current view. TIFF stores numeric heights for GIS.');
  if(result.validation)line(`Reference: MAE ${result.validation.mae.toFixed(3)} ${result.validation.units} · Pearson r ${result.validation.pearson_r?.toFixed(3)??'undefined (constant raster)'} · bias ${result.validation.bias.toFixed(3)} · ${result.validation.count.toLocaleString()} pixels. ${result.validation.alignment}`);
  if(result.validation?.dem_baseline)line(`DEM-only RMSE: ${result.validation.dem_baseline.rmse.toFixed(2)} m · Model improvement: ${result.validation.rmse_improvement_over_dem_m.toFixed(2)} m (negative means worse).`);
  if(result.mode==='relative')line('Relative heights are unitless. Relief is visually amplified by default; building heights and slopes cannot be measured in metres.');
  if(surface==='relative'&&source.mode==='absolute')line('This view shows the saved monocular prediction. The processing report describes the original metric attempt; it is not an accuracy assessment of this relative view.');
  result.warnings.filter(w=>surface!=='relative'||!w.includes('Showing absolute DEM terrain only')).forEach(w=>line(w,'warning'));
}
async function watch(id) {
  const version=++pollVersion;
  $('progress').hidden=false;$('submit').disabled=true;
  try{
    while(version===pollVersion){
      const job=await api(`/api/jobs/${id}`);
      if(version!==pollVersion)return;
      $('progress').value=job.progress;setStatus(job.stage);
      if(job.status==='failed')throw new Error(job.error);
      if(job.status==='completed'){await loadResult(job,version);setStatus('Terrain ready. Explore the scene or download the raster.');break;}
      await new Promise(resolve=>setTimeout(resolve,1400));
    }
  }catch(e){if(version===pollVersion)setStatus(e.message,true);}
  finally{if(version===pollVersion){$('submit').disabled=false;await history();}}
}
async function history(){
  try{const jobs=await api('/api/jobs');$('history').replaceChildren();if(!jobs.length)$('history').textContent='No reconstructions yet';
    for(const job of jobs.slice(0,6)){const button=document.createElement('button');button.className='history-item';const name=document.createElement('span');name.textContent=job.name;const state=document.createElement('small');state.textContent=job.status;button.append(name,state);button.onclick=()=>watch(job.id);$('history').append(button);}
  }catch(e){$('history').textContent='History unavailable';}
}
$('image').onchange=()=>{$('file-label').textContent=$('image').files[0]?.name||'Drop your aerial image here';};
for(const type of ['dragenter','dragover'])$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.add('drag');});
for(const type of ['dragleave','drop'])$('dropzone').addEventListener(type,e=>{e.preventDefault();$('dropzone').classList.remove('drag');});
$('dropzone').addEventListener('drop',e=>{if(e.dataTransfer.files.length){const dt=new DataTransfer();dt.items.add(e.dataTransfer.files[0]);$('image').files=dt.files;$('image').onchange();}});
$('upload-form').onsubmit=async e=>{
  e.preventDefault(); const file=$('image').files[0];if(!file)return;
  if(file.size>128*1024*1024){setStatus('Image exceeds 128 MB. Crop the study area first.',true);return;}
  $('submit').disabled=true;setStatus('Uploading to your local processing server…');
  try{const body=new FormData(e.target);const job=await api('/api/jobs',{method:'POST',body});await history();await watch(job.id);}
  catch(error){setStatus(error.message,true);$('submit').disabled=false;}
};
api('/api/health').then(h=>{$('health').textContent=h.model_ready?'Local engine ready':'Model download needed';}).catch(()=>{$('health').textContent='Backend offline';setStatus('Start the backend with start.ps1, then refresh.',true);});
history();
