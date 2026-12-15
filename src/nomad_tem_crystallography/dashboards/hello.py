"""First crystallography dashboard: calibrated FFT/DP peak exploration."""

# ruff: noqa: PLR0913, PLR2004, PLR0911, PLR0912, PLR0915

import base64
import hashlib
import io
import threading

import h5py
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from nomad.config.models.plugins import DashboardEntryPoint
from starlette.concurrency import run_in_threadpool

from nomad_tem_crystallography.dashboards.nxdata import calibration_for

MAX_BYTES = 64 * 1024**2
MAX_SIDE = 2048
PREVIEW_SIDE = 512
_ANALYSIS_LOCK = threading.Lock()


def _dataset_ok(obj):
    return (
        isinstance(obj, h5py.Dataset)
        and obj.ndim == 2
        and all(8 <= n <= MAX_SIDE for n in obj.shape)
        and obj.dtype.kind in 'buif'
        and not obj.is_virtual
        and not obj.external
    )


def _list_datasets(payload):
    datasets = []
    with h5py.File(io.BytesIO(payload), 'r') as handle:
        def visit(name, obj):
            if _dataset_ok(obj):
                item = {'path': '/' + name, 'shape': list(obj.shape),
                        'dtype': str(obj.dtype)}
                # Retain the generic HDF5 listing API, but identify calibrated
                # NXdata signals separately for the dashboard's automatic mode.
                if obj.parent.attrs.get('NX_class') in ('NXdata', b'NXdata'):
                    try:
                        item['calibration'] = calibration_for(obj)
                    except (ValueError, TypeError, OverflowError) as exc:
                        item['calibration_error'] = str(exc)
                datasets.append(item)

        handle.visititems(visit)
    return datasets


def _read_dataset(payload, path, *, auto_calibration=False):
    with h5py.File(io.BytesIO(payload), 'r') as handle:
        obj = handle
        for component in path.strip('/').split('/'):
            if not isinstance(obj, h5py.Group) or not isinstance(
                obj.get(component, getlink=True), h5py.HardLink
            ):
                raise ValueError('Dataset must be stored inside this NeXus file.')
            obj = obj[component]
        if not _dataset_ok(obj):
            raise ValueError('Choose an internal numeric 2D dataset, at most 2048 × 2048.')
        calibration = calibration_for(obj) if auto_calibration else None
        image = np.asarray(obj[...], dtype=np.float64)
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError('The selected dataset contains no finite values.')
    image[~finite] = np.median(image[finite])
    return image, calibration


def _read_image(payload, path):
    return _read_dataset(payload, path)[0]


def _analyze_nexus(payload, dataset, sensitivity):
    image, calibration = _read_dataset(payload, dataset, auto_calibration=True)
    sx, sy = calibration['pixel_size']
    center = calibration['center_xy']
    result = _analyze(
        image, calibration['kind'], sx, sy, sensitivity,
        cx=center[0] if center else None, cy=center[1] if center else None,
        auto_center=True,
    )
    xsign, ysign = calibration['axis_sign']
    for peak in result['peaks']:
        peak['qx'] *= xsign
        peak['qy'] *= ysign
    result['calibration'] = calibration
    result['source_sha256'] = hashlib.sha256(payload).hexdigest()
    if center is not None:
        result['center_source'] = 'NXdata reciprocal axes (zero coordinate)'
    return result


def _demo():
    y, x = np.mgrid[:256, :256]
    return np.cos(2 * np.pi * 16 * x / 256) + np.cos(2 * np.pi * 24 * y / 256)


def _preview(image, logarithmic=False):
    """Display-only sampling; analysis always uses the original array."""
    step = max(1, int(np.ceil(max(image.shape) / PREVIEW_SIDE)))
    if logarithmic and step > 1:
        # Max pooling retains sharp spots in a display-only downsample.
        h, w = image.shape
        padded = np.pad(image, ((0, (-h) % step), (0, (-w) % step)),
                        constant_values=float(np.min(image)))
        view = padded.reshape(padded.shape[0] // step, step,
                              padded.shape[1] // step, step).max(axis=(1, 3))
    else:
        view = image[::step, ::step]
    if logarithmic:
        view = np.log1p(np.maximum(view, 0))
    lo, hi = np.percentile(view, [1, 99.8])
    # Sparse diffraction patterns may have a zero percentile range.
    if hi <= lo:
        hi = float(np.max(view))
    scaled = np.clip((view - lo) / max(float(hi - lo), 1e-30), 0, 1)
    pixels = (255 * scaled).astype(np.uint8)
    return {'width': pixels.shape[1], 'height': pixels.shape[0],
            'step': step, 'pixels': base64.b64encode(pixels.tobytes()).decode('ascii')}


def _analyze(image, kind, sx, sy, sensitivity, *, cx=None, cy=None, auto_center=False):
    from crystal_resolver.tools import detect_reciprocal_peaks

    if kind not in ('TEM', 'DP'):
        raise ValueError('Unknown image kind.')
    if not np.isfinite([sx, sy, sensitivity]).all() or min(sx, sy) <= 0:
        raise ValueError('Calibration must be finite and positive.')
    if not 3 <= sensitivity <= 30:
        raise ValueError('Sensitivity must be between 3 and 30.')
    center = None
    if kind == 'DP' and not (auto_center and cx is None and cy is None):
        if cx is None or cy is None or not (
            0 <= cx < image.shape[1] and 0 <= cy < image.shape[0]
        ):
            raise ValueError('Enter the diffraction center in original image pixels.')
        center = (cx, cy)
    if not _ANALYSIS_LOCK.acquire(blocking=False):
        raise HTTPException(503, 'Another analysis is running; retry shortly.')
    try:
        result = detect_reciprocal_peaks(
            image, kind, pixel_size=(sx, sy), threshold_sigma=sensitivity,
            center_xy=center, infer_beam_stop=False,
        )
        # Same transform as Crystal Resolver's pinned implementation.
        if kind == 'TEM':
            window = np.hanning(image.shape[0])[:, None] * np.hanning(image.shape[1])[None, :]
            reciprocal = np.abs(np.fft.fftshift(np.fft.fft2((image - image.mean()) * window)))
        else:
            reciprocal = image
        strongest = max((max(0., p.intensity) for p in result.peaks), default=0.)
        peaks = [
            {'x': p.x, 'y': p.y, 'qx': p.qx, 'qy': p.qy, 'q': p.q,
             'amplitude': p.intensity, 'relative': max(0., p.intensity) / strongest if strongest else 0.,
             'response': p.response, 'friedel': p.friedel_status}
            for p in result.peaks
        ]
        return {
            'shape': list(image.shape), 'image': _preview(image),
            'reciprocal': _preview(reciprocal, logarithmic=True),
            'center': list(result.center_xy), 'center_source': result.center_source,
            'peaks': peaks, 'rejected_count': len(result.rejected_peaks),
            'kind': kind, 'pixel_size': [sx, sy], 'sensitivity': sensitivity,
        }
    finally:
        _ANALYSIS_LOCK.release()


async def _payload(request):
    # Bound incoming file size before decoding or opening HDF5.
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, 'Prototype limit: 64 MiB per file.')
        buf.extend(chunk)
    if not buf:
        raise HTTPException(400, 'No file supplied.')
    return bytes(buf)


_PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TEM crystallography</title>
<style>
:root {color-scheme:light; --ink:#192b39; --muted:#526777; --line:#d5dfe6; --accent:#176b86; --surface:#fff; --bg:#f4f7f9}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--ink);font:14px system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:24px} h1{font-size:27px;margin:0 0 5px} h2{font-size:16px;margin:0 0 14px} p{line-height:1.55} .muted{color:var(--muted)}
.grid{display:grid;grid-template-columns:320px minmax(0,1fr);gap:18px;margin-top:20px} .card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:17px;margin-bottom:16px}
label{display:block;font-weight:600;margin:12px 0 5px} input,select,button{font:inherit} input:not([type=checkbox]),select{width:100%;padding:8px;border:1px solid var(--line);border-radius:5px;background:white;color:var(--ink)}
button{border:1px solid var(--accent);border-radius:5px;padding:9px 13px;background:var(--accent);color:white;cursor:pointer;margin-top:12px} button.secondary{background:white;color:var(--accent)} button:disabled{opacity:.5;cursor:default}
.row{display:grid;grid-template-columns:1fr 1fr;gap:8px} .plots{display:grid;grid-template-columns:1fr 1fr;gap:16px} canvas{width:100%;height:auto;background:#111;display:block;image-rendering:pixelated} .stat{font-weight:600;color:var(--accent)} .error{color:#a42626} .scroll{overflow:auto;max-height:400px} table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums} th,td{padding:8px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap} th{position:sticky;top:0;background:#f0f4f7} th:first-child,td:first-child{text-align:center} .small{font-size:12px} [hidden]{display:none!important}
@media(max-width:850px){.grid,.plots{grid-template-columns:1fr} main{padding:12px}}
</style></head>
<body><main><h1>TEM crystallography</h1><p class="muted">Explore calibrated reciprocal-space peaks from TEM images and diffraction patterns. Powered by Crystal Resolver.</p>
<div class="grid"><aside>
<section class="card"><h2>1. Data source</h2>
<label for="source">Source</label><select id="source"><option value="demo">Synthetic TEM example</option><option value="local">Local NeXus file</option><option value="nomad">NOMAD raw NeXus file</option></select>
<div id="local" hidden><label for="file">NeXus / HDF5</label><input id="file" type="file" accept=".nxs,.nx,.h5,.hdf5"></div>
<div id="nomad" hidden><label for="upload">Upload ID</label><input id="upload" placeholder="NOMAD upload ID"><label for="path">Raw file path</label><input id="path" placeholder="folder/image.nxs"></div>
<button class="secondary" id="load" hidden>List datasets</button>
<div id="datasetbox" hidden><label for="dataset">2D dataset</label><select id="dataset"></select></div>
<p class="muted small" id="sourceinfo">Known frequencies: 0.3125 and 0.46875 Å⁻¹.</p></section>
<section class="card"><h2>2. Calibration and detection</h2><label for="kind">Data type</label><select id="kind"><option value="TEM">TEM image → FFT</option><option value="DP">Diffraction pattern</option></select>
<label id="unit" for="sx">Sampling (Å/pixel)</label><div class="row"><input type="number" id="sx" value="0.2" min="0" step="any" aria-label="X sampling"><input type="number" id="sy" value="0.2" min="0" step="any" aria-label="Y sampling"></div>
<div class="small muted">X and Y sampling. Calibration is manual in this version.</div>
<div id="centerbox" hidden><label>Diffraction center (original pixels)</label><div class="row"><input type="number" id="cx" step="any" placeholder="X"><input type="number" id="cy" step="any" placeholder="Y"></div><p class="small muted">Beam-stop masking is not yet implemented in this dashboard.</p></div>
<label for="sensitivity">Detection threshold (σ)</label><input id="sensitivity" type="number" min="3" max="30" step="0.5" value="5">
<button id="analyze">Detect peaks</button><p id="status" role="status" class="muted small">Ready.</p></section>
<section class="card"><h2>3. Select reflections</h2><label for="threshold">Relative signal ≥ <span id="thresholdLabel">10⁻³</span></label><input id="threshold" type="range" min="-8" max="0" step="0.1" value="-3"><p class="small muted">Logarithmic filter on detected peaks. No recalculation; original results are retained.</p><button class="secondary" id="reset">Reset manual selection</button><button class="secondary" id="export" disabled>Export selected CSV</button><button class="secondary" id="exportJson" disabled>Export analysis JSON</button></section>
</aside><div>
<section class="card"><div class="plots"><div><h2>Input image</h2><canvas id="original" width="256" height="256"></canvas></div><div><h2>Reciprocal space <span class="muted small">(log contrast)</span></h2><canvas id="fft" width="256" height="256"></canvas></div></div><p id="summary" class="muted">Run an analysis to display the image and reflections.</p></section>
<section class="card"><h2>Detected reflections <span class="stat" id="count"></span></h2><p class="muted small">q = 1/d; reciprocal coordinates are in Å⁻¹ and distances are in Å. Uncheck a reflection to exclude it from the exported selection.</p><div class="scroll"><table><thead><tr><th>Use</th><th>qx</th><th>qy</th><th>q</th><th>d (Å)</th><th>Relative signal</th><th>Friedel</th></tr></thead><tbody id="peaks"></tbody></table></div></section>
</div></div></main>
<script>
'use strict';
const $=id=>document.getElementById(id);
const root=new URL(window.location.pathname.replace(/\/?$/, '/'),window.location.origin);
const apiBase=window.location.pathname.replace(/\/dashboards\/[^/]+\/?$/, '')+'/api/v1';
let blob=null, result=null, excluded=new Set(), sourceMeta=null;
const maxBytes=64*1024*1024;
function status(msg,bad=false){$('status').textContent=msg;$('status').className=bad?'error small':'muted small'}
async function request(url,options={}){const r=await fetch(url,{credentials:'same-origin',...options});if(!r.ok){let msg='HTTP '+r.status;try{const e=await r.json();if(typeof e.detail==='string')msg=e.detail}catch{}throw Error(msg)}return r}
function clearResult(){result=null;excluded.clear();$('peaks').replaceChildren();$('count').textContent='';$('export').disabled=true;$('exportJson').disabled=true;$('summary').textContent='Run an analysis to display the image and reflections.';for(const id of ['original','fft']){const c=$(id);c.getContext('2d').clearRect(0,0,c.width,c.height)}}
function mode(){const s=$('source').value;blob=null;sourceMeta=null;clearResult();$('local').hidden=s!=='local';$('nomad').hidden=s!=='nomad';$('load').hidden=s==='demo';$('datasetbox').hidden=true;$('kind').disabled=s==='demo';$('analyze').disabled=s!=='demo';if(s==='demo'){$('kind').value='TEM';$('sx').value=$('sy').value='0.2';$('sourceinfo').textContent='Known frequencies: 0.3125 and 0.46875 Å⁻¹.'}else{$('sx').value=$('sy').value='';$('sourceinfo').textContent='Load a file and select an internal numeric 2D dataset.'}kindChanged()}
function kindChanged(){$('unit').textContent=$('kind').value==='TEM'?'Sampling (Å/pixel)':'Sampling (Å⁻¹/pixel)';$('centerbox').hidden=$('kind').value!=='DP'}
$('source').onchange=mode;$('kind').onchange=()=>{kindChanged();clearResult()};
for(const id of ['file','upload','path'])$(id).onchange=()=>{blob=null;sourceMeta=null;$('datasetbox').hidden=true;$('analyze').disabled=true;clearResult();status('List datasets to load the new source.')};
for(const id of ['dataset','sx','sy','sensitivity','cx','cy'])$(id).onchange=clearResult;
$('load').onclick=async()=>{try{$('load').disabled=true;$('source').disabled=true;$('analyze').disabled=true;$('datasetbox').hidden=true;clearResult();blob=null;status('Reading file…');let s=$('source').value;if(s==='local'){blob=$('file').files[0];if(!blob)throw Error('Choose a file.');sourceMeta={source:'local',path:blob.name}}else{let u=$('upload').value.trim(),p=$('path').value.trim();if(!u||!p)throw Error('Enter upload ID and raw file path.');if(p.split('/').some(v=>!v||v==='.'||v==='..'))throw Error('Use a relative raw file path.');const response=await request(apiBase+'/uploads/'+encodeURIComponent(u)+'/raw/'+p.split('/').map(encodeURIComponent).join('/'));if(Number(response.headers.get('content-length'))>maxBytes)throw Error('File exceeds 64 MiB.');blob=await response.blob();sourceMeta={source:'nomad',upload_id:u,path:p}}
if(blob.size>maxBytes)throw Error('File exceeds 64 MiB.');const list=await (await request(new URL('datasets',root),{method:'POST',body:blob,headers:{'Content-Type':'application/octet-stream'}})).json();$('dataset').replaceChildren();for(const d of list){const o=document.createElement('option');o.value=d.path;o.textContent=d.path+' ('+d.shape.join(' × ')+')';$('dataset').append(o)}if(!list.length)throw Error('No supported 2D datasets found (maximum 2048 × 2048).');$('datasetbox').hidden=false;$('analyze').disabled=false;$('sourceinfo').textContent=list.length+' eligible dataset(s). Enter the sampling in the units shown below.';status('Dataset ready.')}catch(e){blob=null;status(e.message,true)}finally{$('load').disabled=false;$('source').disabled=false}};
function draw(id,preview){const canvas=$(id);canvas.width=preview.width;canvas.height=preview.height;const ctx=canvas.getContext('2d');const data=atob(preview.pixels);const im=ctx.createImageData(preview.width,preview.height);for(let i=0;i<data.length;i++){const v=data.charCodeAt(i);im.data.set([v,v,v,255],i*4)}ctx.putImageData(im,0,0);return ctx}
function selected(p,i){return p.relative>=Math.pow(10,Number($('threshold').value))&&!excluded.has(i)}
function render(){const threshold=Math.pow(10,Number($('threshold').value));$('thresholdLabel').textContent=threshold.toExponential(1);if(!result)return;draw('original',result.image);const ctx=draw('fft',result.reciprocal);const scale=result.reciprocal.step;ctx.strokeStyle='#ffcb54';ctx.lineWidth=1;const [cx,cy]=result.center;ctx.beginPath();ctx.moveTo(cx/scale-5,cy/scale);ctx.lineTo(cx/scale+5,cy/scale);ctx.moveTo(cx/scale,cy/scale-5);ctx.lineTo(cx/scale,cy/scale+5);ctx.stroke();const rows=$('peaks');rows.replaceChildren();let visible=0,used=0;result.peaks.forEach((p,i)=>{if(p.relative<threshold)return;visible++;const use=selected(p,i);if(use)used++;ctx.strokeStyle=use?'#31e3e1':'#aaa';ctx.beginPath();ctx.arc(p.x/scale,p.y/scale,4,0,2*Math.PI);ctx.stroke();const tr=document.createElement('tr');const td=document.createElement('td');const check=document.createElement('input');check.type='checkbox';check.checked=use;check.onchange=()=>{check.checked?excluded.delete(i):excluded.add(i);render()};td.append(check);tr.append(td);for(const v of [p.qx.toFixed(5),p.qy.toFixed(5),p.q.toFixed(5),p.q>0?(1/p.q).toFixed(4):'—',p.relative.toExponential(3),p.friedel]){const cell=document.createElement('td');cell.textContent=v;tr.append(cell)}rows.append(tr)});$('count').textContent=used+' selected / '+result.peaks.length+' detected';$('summary').textContent=result.shape.join(' × ')+' original pixels · '+visible+' above threshold · '+result.rejected_count+' rejected by detector · center: '+result.center_source;$('export').disabled=!used;$('exportJson').disabled=false}
$('threshold').oninput=render;$('reset').onclick=()=>{excluded.clear();render()};
$('analyze').onclick=async()=>{try{$('analyze').disabled=true;$('source').disabled=true;$('load').disabled=true;status('Analyzing…');const s=$('source').value;const sx=Number($('sx').value),sy=Number($('sy').value);if(!Number.isFinite(sx)||!Number.isFinite(sy)||sx<=0||sy<=0)throw Error('Enter positive X and Y sampling.');const q=new URLSearchParams({kind:$('kind').value,sx,sy,sensitivity:$('sensitivity').value});if($('kind').value==='DP'){if($('cx').value===''||$('cy').value==='')throw Error('Enter the diffraction center.');q.set('cx',$('cx').value);q.set('cy',$('cy').value)}let route='demo',meta={source:'synthetic'};if(s!=='demo'){if(!blob)throw Error('Load a file first.');route='analyze';const dataset=$('dataset').value;q.set('dataset',dataset);meta={...sourceMeta,dataset}}clearResult();const response=await request(new URL(route+'?'+q,root),{method:'POST',...(s==='demo'?{}:{body:blob,headers:{'Content-Type':'application/octet-stream'}})});result=await response.json();result.source=meta;excluded.clear();render();status('Analysis complete.')}catch(e){status(e.message,true)}finally{$('analyze').disabled=false;$('source').disabled=false;$('load').disabled=false}};
$('export').onclick=()=>{if(!result)return;const rows=[['qx_A^-1','qy_A^-1','q_A^-1','d_A','relative_signal','response','friedel']];result.peaks.forEach((p,i)=>{if(selected(p,i))rows.push([p.qx,p.qy,p.q,p.q>0?1/p.q:'',p.relative,p.response,p.friedel])});const download=new Blob([rows.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv'});const url=URL.createObjectURL(download);const a=document.createElement('a');a.href=url;a.download='selected_reflections.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('exportJson').onclick=()=>{if(!result)return;const {image,reciprocal,...record}=result;record.relative_threshold=Math.pow(10,Number($('threshold').value));record.peaks=record.peaks.map((p,i)=>({...p,selected:selected(p,i)}));const blob=new Blob([JSON.stringify(record,null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='crystallography_analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
mode();
</script></body></html>'''


class HelloDashboardEntryPoint(DashboardEntryPoint):
    def load(self):
        from nomad.app.v1.routers.auth import get_current_user

        login = get_current_user([], allow_anonymous=False)
        app = FastAPI()
        app.state.login_dependency = login

        @app.get('/', response_class=HTMLResponse)
        async def index():
            return _PAGE

        @app.post('/demo', dependencies=[Depends(login)])
        def demo(sx: float = 0.2, sy: float = 0.2, sensitivity: float = 5):
            try:
                return _analyze(_demo(), 'TEM', sx, sy, sensitivity)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc

        @app.post('/datasets', dependencies=[Depends(login)])
        async def datasets(request: Request):
            payload = await _payload(request)
            try:
                return await run_in_threadpool(_list_datasets, payload)
            except (OSError, ValueError, RuntimeError) as exc:
                raise HTTPException(400, 'Unable to read a supported HDF5/NeXus file.') from exc

        @app.post('/analyze', dependencies=[Depends(login)])
        async def analyze(request: Request, *, dataset: str, kind: str, sx: float, sy: float,
                          sensitivity: float = 5, cx: float | None = None, cy: float | None = None):
            payload = await _payload(request)
            try:
                image = await run_in_threadpool(_read_image, payload, dataset)
                return await run_in_threadpool(_analyze, image, kind, sx, sy, sensitivity, cx=cx, cy=cy)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise HTTPException(400, 'Invalid dataset or analysis parameters: ' + str(exc)) from exc

        @app.post('/analyze_nexus', dependencies=[Depends(login)])
        async def analyze_nexus(request: Request, dataset: str, sensitivity: float = 5):
            payload = await _payload(request)
            try:
                return await run_in_threadpool(_analyze_nexus, payload, dataset, sensitivity)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise HTTPException(400, 'Invalid NXdata calibration or analysis parameters: ' + str(exc)) from exc

        return app


# Preserve the existing entry-point name and URL for the deployment.
hello_dashboard_entry_point = HelloDashboardEntryPoint(
    name='TEM crystallography',
    id_url_safe='nomad_tem_crystallography-hello',
    description='Explore calibrated reciprocal-space peaks in TEM images and diffraction patterns.',
    launch_modes=['embedded', 'tab'],
)
