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

from .centering import detection_image, masked, prepare_dp
from .database import register_database_routes
from .database_ui import attach_database_ui
from .indexing import IndexInput, RingIndexInput, index_rings, index_selected
from .nxdata import calibration_for, is_nxdata_signal
from .powder import powder_profile

MAX_BYTES = 64 * 1024**2
MAX_SIDE = 2048
PREVIEW_SIDE = 512
_ANALYSIS_LOCK = threading.RLock()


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
                if is_nxdata_signal(obj):
                    try:
                        item['calibration'] = calibration_for(obj)
                    except (ValueError, TypeError, OverflowError) as exc:
                        item['calibration_error'] = str(exc)
                datasets.append(item)

        handle.visititems(visit)
    return datasets


def _read_dataset(payload, path, *, auto_calibration=False, allow_uncalibrated=False):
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
        calibration = None
        if auto_calibration:
            if not is_nxdata_signal(obj):
                raise ValueError('Not the declared NXdata signal.')
            try:
                calibration = calibration_for(obj)
            except (ValueError, TypeError, OverflowError):
                if not allow_uncalibrated:
                    raise
        image = np.asarray(obj[...], dtype=np.float64)
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError('The selected dataset contains no finite values.')
    image[~finite] = np.median(image[finite])
    return image, calibration


def _read_image(payload, path):
    return _read_dataset(payload, path)[0]


def _analyze_nexus(payload, dataset, sensitivity, rings=False, cx=None, cy=None,
                   unpaired=False, refine=False, beamstop=False, dark=None, pad=2, subtract=False):
    image, calibration = _read_dataset(payload, dataset, auto_calibration=True)
    sx, sy = calibration['pixel_size']
    center = calibration['center_xy']
    info, mask, source = {}, None, None
    manual = cx is not None or cy is not None
    if calibration['kind'] != 'DP' and (manual or rings or refine or beamstop or subtract):
        raise ValueError('Select a diffraction pattern.')
    if calibration['kind'] == 'DP':
        h, w = image.shape
        seed = [cx, cy] if manual else center or [(w - 1) / 2, (h - 1) / 2]
        if None in seed or not (0 <= seed[0] < w and 0 <= seed[1] < h and 3 <= sensitivity <= 30):
            raise ValueError('Check center coordinates and threshold (3 to 30).')
        if not _ANALYSIS_LOCK.acquire(blocking=False):
            raise HTTPException(503, 'Another analysis is running; retry shortly.')
        try:
            center, source, mask, info = prepare_dp(
                image, seed, (sx, sy), sensitivity, rings, refine, beamstop, dark, PREVIEW_SIDE, pad
            )
            if not refine:
                source = 'manual' if manual else (
                    'NXdata reciprocal axes (zero coordinate)' if calibration['center_xy']
                    else 'image midpoint'
                )
            if rings:
                radial = powder_profile(image, center, (sx, sy), sensitivity,
                                        mask=mask, subtract=subtract)
                return {**_image_views(image, 'DP'), **radial, **info,
                        'center': center, 'center_source': source,
                        'calibration': calibration, 'kind': 'DP', 'pixel_size': [sx, sy],
                        'source_sha256': hashlib.sha256(payload).hexdigest(),
                        'algorithm': {'name': 'Radial mean v2',
                                      'revision': 'e4012b8d0cbb61d8b1c9501467c9aa2617f74720'},
                        'sensitivity': sensitivity, 'peaks': []}
            result = _analyze(image, 'DP', sx, sy, sensitivity, cx=center[0], cy=center[1],
                              unpaired=unpaired, mask=mask)
            result.update(info, center_source=source)
        finally:
            _ANALYSIS_LOCK.release()
    else:
        result = _analyze(image, 'TEM', sx, sy, sensitivity)
    xsign, ysign = calibration['axis_sign']
    for peak in result['peaks']:
        peak['qx'] *= xsign
        peak['qy'] *= ysign
    result['calibration'] = calibration
    result['source_sha256'] = hashlib.sha256(payload).hexdigest()
    result['algorithm'] = {
        'name': 'Crystal Resolver',
        'revision': 'e4012b8d0cbb61d8b1c9501467c9aa2617f74720',
        'infer_beam_stop': False,
        'fft_window': 'Hann' if calibration['kind'] == 'TEM' else None,
    }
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


def _image_views(image, kind):
    """Prepare image and reciprocal-space previews independently of detection."""
    if kind == 'TEM':
        # Same transform as Crystal Resolver's pinned implementation.
        window = np.hanning(image.shape[0])[:, None] * np.hanning(image.shape[1])[None, :]
        reciprocal = np.abs(np.fft.fftshift(np.fft.fft2((image - image.mean()) * window)))
    elif kind == 'DP':
        reciprocal = image
    else:
        reciprocal = None
    return {
        'shape': list(image.shape),
        'image': _preview(image),
        'reciprocal': _preview(reciprocal, logarithmic=True) if reciprocal is not None else None,
    }


def _preview_nexus(payload, dataset):
    image, calibration = _read_dataset(
        payload, dataset, auto_calibration=True, allow_uncalibrated=True,
    )
    return _image_views(image, calibration['kind'] if calibration else None)


def _analyze(image, kind, sx, sy, sensitivity, *, cx=None, cy=None, auto_center=False, unpaired=False, mask=None):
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
            detection_image(image, mask), kind, pixel_size=(sx, sy), threshold_sigma=sensitivity,
            center_xy=center, beam_stop_mask=mask, infer_beam_stop=False,
        )
        unmatched = [p for p in result.rejected_peaks if p.friedel_status == 'unpaired' and not masked(mask, p)]
        recovered = unmatched if unpaired and kind == 'DP' else []
        candidates = result.peaks + recovered
        strongest = max((max(0., p.intensity) for p in candidates), default=0.)
        peaks = [
            {'x': p.x, 'y': p.y, 'qx': p.qx, 'qy': p.qy, 'q': p.q,
             'amplitude': p.intensity, 'relative': max(0., p.intensity) / strongest if strongest else 0.,
             'response': p.response, 'friedel': p.friedel_status,
             'partner': p.friedel_partner}
            for p in candidates
        ]
        return {
            **_image_views(image, kind),
            'center': list(result.center_xy), 'center_source': result.center_source,
            'peaks': peaks, 'rejected_count': len(result.rejected_peaks) - len(recovered),
            'unpaired_count': len(unmatched), 'include_unpaired': unpaired,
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
.source-card{padding:12px 14px}
.explorer summary{cursor:pointer;min-width:0;font-weight:600;overflow-wrap:anywhere;padding:3px 0}
#contextTitle,#cifTitle{font-size:14px} #contextMeta,#cifMeta{display:block;font-weight:400;font-size:12px;margin:3px 0 0 16px}
.project-row{display:flex;align-items:center;gap:6px;margin-top:12px}.project-row select{min-width:0;flex:1}
.explorer button{margin:0;padding:5px 8px;font-size:12px;white-space:nowrap}
.explorer button.secondary{border-color:var(--line)}
.breadcrumb{display:flex;align-items:center;flex-wrap:wrap;gap:2px;margin:8px 0;min-height:28px}
.breadcrumb button{border:0;background:transparent;color:var(--accent);white-space:normal;overflow-wrap:anywhere}
.breadcrumb button.up{border:1px solid var(--line);margin-right:4px;padding:4px 8px}
.file-list{height:180px;overflow:auto;border:1px solid var(--line);border-radius:5px;background:white;padding:3px}
.explorer .file-row{width:100%;display:flex;align-items:center;gap:8px;text-align:left;background:white;color:var(--ink);border:1px solid transparent;border-radius:3px;white-space:nowrap}
.file-row:hover,.file-row:focus-visible{background:#edf5f8;border-color:var(--line)}
.file-row[aria-pressed=true]{background:#e2f0f5;border-color:#a7cedc}
.file-row .filename{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis}
.file-row svg{width:16px;height:16px;flex-shrink:0;stroke:var(--accent)}
.file-list .empty{padding:10px 6px;font-size:12px;color:var(--muted)}
.explorer-footer{display:flex;gap:6px;align-items:center;margin-top:8px;flex-wrap:wrap}
.explorer-footer .demo{margin-left:auto}
#datasetbox label{font-size:12px;margin-top:8px}
#calibration{font-size:12px;margin:6px 0 0;overflow-wrap:anywhere}
.detection-tools{display:flex;gap:8px;align-items:flex-end;margin-top:0}
.detection-tools>div{flex:1;min-width:0}
.compact-card{padding:12px 14px}
.compact-card h2{margin-bottom:8px}
.compact-card label{margin-top:8px}
.compact-card .detection-tools label{margin-top:0}
.compact-card input[type=range]{width:100%;margin:4px 0}
.actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
.actions button{margin:0;padding:6px 9px;font-size:12px}
.cif-list{max-height:100px;overflow:auto;margin-top:8px}
.cif-item{display:flex;gap:6px;align-items:center;font-size:12px;padding:3px 0}
.cif-item span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cif-item button{margin:0;padding:2px 6px}
.candidate{cursor:pointer}.candidate:hover,.candidate.active{background:#e2f0f5}
#indexResults h2{margin-bottom:6px} #indexResults td:first-child,#indexResults th:first-child{text-align:left} .db-legend-inline{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin:6px 0} #phaseLegend span{display:inline-flex;align-items:center}
#cifpath button{padding:5px 8px} #saved{overflow-wrap:anywhere}
.detection-tools label{font-size:12px;margin:0 0 4px}
.detection-tools input{max-width:90px}
.detection-tools button{margin:0;align-self:flex-end}
.detection-hint{margin:6px 0 0;font-size:12px}
@media(max-width:850px){.grid,.plots{grid-template-columns:1fr} main{padding:12px}}
</style></head>
<body><main><h1>TEM crystallography</h1><p class="muted">Explore calibrated reciprocal-space peaks from TEM images and diffraction patterns. Powered by Crystal Resolver.</p>
<div class="grid"><aside>
<section class="card source-card">
<details id="explorer" class="explorer" open>
<summary id="context" title="Browse NOMAD files"><span id="contextTitle">1. NOMAD project / file</span><span id="contextMeta" class="muted" hidden></span></summary>
<div class="project-row"><select id="project" aria-label="NOMAD project"><option value="">Select a project</option></select><button class="secondary" id="refreshProjects" aria-label="Refresh projects" title="Refresh projects">↻</button></div>
<nav class="breadcrumb" aria-label="Folder path"><button class="secondary up" id="up" aria-label="Parent folder" title="Parent folder">↑</button><span id="folderpath"></span></nav>
<div id="fileList" class="file-list" aria-label="Project folders and NeXus files"><div class="empty">Select a project.</div></div>
<div class="explorer-footer"><button class="secondary" id="import">+ Import file</button><button class="secondary" id="refreshFolder" title="Refresh current folder" aria-label="Refresh current folder">↻</button><button class="secondary demo" id="demo">Demo</button></div>
<input id="file" type="file" accept=".nxs,.nx,.h5,.hdf5" hidden>
<p id="calibration" class="muted">Calibration is read from the NXdata signal and its physical axes.</p>
</details>
<div id="datasetbox" hidden><label for="dataset">NXdata signal</label><select id="dataset"></select></div>
</section>
<section class="card compact-card"><h2>2. Peak detection & selection</h2>
<div class="detection-tools"><div><label for="sensitivity" title="Threshold in robust standard deviations above the median detector response.">Peak threshold (σ)</label><input id="sensitivity" type="number" min="3" max="30" step="0.5" value="5"></div><button id="analyze">Detect peaks</button></div>
<div id="dpOptions" hidden>
<label id="pairOption"><input type="checkbox" id="unpaired"> Include unpaired spots (orange)</label>
<p class="small muted">Initial center (x, y) in original pixels. Click the left image or edit the guess.</p>
<div class="row"><input id="cx" type="number" step="any" placeholder="Center x" aria-label="Center x"><input id="cy" type="number" step="any" placeholder="Center y" aria-label="Center y"></div>
<div class="actions"><button id="autoOrigin" class="secondary">Reset guess</button><button id="runRefine">Refine center</button></div>
<label><input id="refine" type="checkbox" checked> Refine before detection</label>
<label><input id="beamstop" type="checkbox"> Mask beam stopper</label>
<div class="row" id="beamstopParams" hidden>
<div><label for="dark">Dark threshold (image units; auto = half median)</label><input id="dark" type="number" step="any" placeholder="Auto"></div>
<div><label for="pad">Padding (px, widens the mask)</label><input id="pad" type="number" min="0" max="50" step="1" value="2"></div>
</div>
<label id="bgOption" hidden><input type="checkbox" id="subtract"> Subtract radial background (SNIP)</label>
<p class="muted small" id="fitInfo" role="status"></p></div>
<div id="spotFilters"><label for="threshold">Relative signal ≥ <span id="thresholdLabel">10⁻³</span></label><input id="threshold" type="range" min="-8" max="0" step="0.1" value="-3"></div>
<div class="actions"><button class="secondary" id="reset">Reset selection</button></div>
</section>
<section class="card source-card">
<details id="cifExplorer" class="explorer">
<summary><span id="cifTitle">3. Candidate structures (CIF)</span><span id="cifMeta" class="muted">No CIF selected</span></summary>
<div class="project-row"><select id="cifProject" aria-label="CIF project"><option value="">Select a project</option></select><button class="secondary" id="refreshCif" title="Refresh folder" aria-label="Refresh CIF folder">↻</button></div>
<nav class="breadcrumb" aria-label="CIF folder path"><button class="secondary up" id="cifUp" aria-label="Parent CIF folder">↑</button><span id="cifpath"></span></nav>
<div id="cifFiles" class="file-list" aria-label="Project folders and CIF files"><div class="empty">Select a project.</div></div>
<div class="explorer-footer"><button class="secondary" id="importCif">+ Import CIF(s)</button><button class="secondary" id="clearCifs">Clear all</button></div>
<input id="cifInput" type="file" accept=".cif" multiple hidden>
<p class="muted small">Double-click to add a structure. Multiple CIFs can be used together.</p>
</details>
<div id="cifSelected" class="cif-list"></div>
<div class="actions"><button id="index" disabled>Index selected peaks</button></div>
</section>
<section class="card compact-card"><h2>4. Results</h2><div class="actions"><button class="secondary" id="export" disabled>CSV</button><button class="secondary" id="exportJson" disabled>JSON</button><button id="save" disabled>Save to NOMAD</button></div><p id="saved" class="small muted" hidden></p></section>
</aside><div>
<section class="card"><div class="plots"><div><h2>Input image</h2><canvas id="original" width="256" height="256"></canvas></div><div><button id="mode" hidden class="secondary" style="float:right;margin:0;padding:3px 7px;font-size:12px">Switch to rings</button><h2 id="plotTitle">Reciprocal space (log)</h2><canvas id="fft" width="256" height="256"></canvas></div></div><p id="summary" class="muted">Select an image to preview it.</p><p id="status" role="status" class="muted small">Ready.</p></section>
<section id="ringTable" class="card" hidden><h2>Powder rings</h2>
<p class="small muted">Gaussian fit with local linear background. Uncheck rings to hide them and omit them from CSV.</p>
<div class="scroll"><table><thead><tr><th>Use</th><th>#</th><th>q (Å⁻¹)</th><th>d (Å)</th><th>FWHM (Å⁻¹)</th><th>Height</th><th>RMS</th><th>hkl</th></tr></thead><tbody id="ringRows"></tbody></table></div></section>
<section class="card" id="ringIndexResults" hidden><h2>Ring indexing hypotheses</h2><p id="ringIndexSummary" class="muted small"></p><p class="muted small">Powder phase matching against candidate phases; XRD intensities are approximate priors for TEM. Click a hypothesis to label rings with hkl.</p><div class="scroll"><table><thead><tr><th>CIF / phase</th><th>Matched rings</th><th>RMS q (Å⁻¹)</th><th>Score</th><th>Intensity F1</th></tr></thead><tbody id="ringHypotheses"></tbody></table></div></section>
<section class="card" id="spotTable"><h2>Detected reflections <span class="stat" id="count"></span></h2><p class="muted small">q = 1/d; reciprocal coordinates are in Å⁻¹ and distances are in Å. Uncheck a reflection to exclude it from the exported selection.</p><div class="scroll"><table><thead><tr><th>Use</th><th>qx</th><th>qy</th><th>q</th><th>d (Å)</th><th>Relative signal</th><th>Friedel</th><th>hkl</th></tr></thead><tbody id="peaks"></tbody></table></div></section>
<section class="card" id="indexResults" hidden><h2>Indexing hypotheses</h2><p id="indexSummary" class="muted small"></p><p class="muted small">Geometric indexing only: no structure-factor or intensity validation. Click a candidate to label matched reflections. Equivalent orientations can remain ambiguous.</p><div class="db-actions"><button id="showAllHyp" class="secondary" type="button" hidden></button></div><div id="phaseLegend" class="db-legend-inline"></div><div class="scroll"><table><thead><tr><th>CIF / phase</th><th>Zone axis [uvw]</th><th>Matched groups</th><th>RMS (Å⁻¹)</th><th>Score</th></tr></thead><tbody id="hypotheses"></tbody></table></div></section>
</div></div></main>
<script>
'use strict';
const $=id=>document.getElementById(id);
const root=new URL(window.location.pathname.replace(/\/?$/, '/'),window.location.origin);
const apiBase=window.location.pathname.replace(/\/dashboards\/[^/]+\/?$/, '')+'/api/v1';
let blob=null, result=null, views=null, excluded=new Set(), sourceMeta=null;
let projects=[], folder='', datasets=[], busy=false, demoMode=false;
let cifFolder='', cifs=new Map(), indexing=null, activeHypothesis=null, cifProjectId='', showAllHypotheses=false;
const maxCifs=8,maxCifBytes=1024*1024,maxIndexPeaks=128;
const cifName=name=>/\.cif$/i.test(name);
const maxBytes=64*1024*1024;
const nexusName=name=>/\.(nxs|nx|h5|hdf5)$/i.test(name);
const encPath=path=>path.split('/').map(encodeURIComponent).join('/');
const selectedProject=() => projects.find(p=>p.upload_id===$('project').value);
const currentDataset=() => datasets.find(d=>d.path===$('dataset').value);
const selectedCifProject=()=>projects.find(p=>p.upload_id===$('cifProject').value);
const cifKey=(id,path)=>JSON.stringify([id,path]);
function status(msg,bad=false){$('status').textContent=msg;$('status').className=bad?'error small':'muted small'}
async function request(url,options={}){const r=await fetch(url,{credentials:'same-origin',...options});if(!r.ok){let msg='HTTP '+r.status;try{const e=await r.json();if(typeof e.detail==='string')msg=e.detail;else if(e.detail)msg=JSON.stringify(e.detail)}catch{}throw Error(msg)}return r}
async function json(url,options){return (await request(url,options)).json()}
async function paged(path,params,extract){
  const rows=[];const pageSize=100;
  for(let page=1;;page++){
    const q=new URLSearchParams(params);q.set('page_size',String(pageSize));q.set('page',String(page));
    const data=await json(apiBase+path+'?'+q);const items=extract(data);
    rows.push(...items);
    if(items.length<pageSize||rows.length>=Number(data.pagination?.total??Infinity))return rows;
  }
}
function optionList(id,placeholder,items,makeLabel,makeValue){
  const select=$(id);select.replaceChildren(new Option(placeholder,''));
  for(const item of items)select.add(new Option(makeLabel(item),makeValue(item)));
}
function updateContext(){
  const p=selectedProject(),d=currentDataset(),cal=d?.calibration;
  const title=$('contextTitle'),meta=$('contextMeta');
  if(demoMode){
    title.textContent='Synthetic TEM example';title.title='';
    meta.textContent='256 × 256 px · 0.2 Å/px · TEM';meta.hidden=false;
  }else if(sourceMeta){
    const path=sourceMeta.path;
    title.textContent=(p?.upload_name||p?.upload_id||'NOMAD')+' / '+path.split('/').pop();
    title.title=path;
    meta.textContent=d?d.shape.join(' × ')+' px'+(cal?' · '+cal.pixel_size.map(v=>v.toPrecision(4)).join(' × ')+' '+(cal.kind==='TEM'?'Å/px':'Å⁻¹/px')+' · '+cal.kind:' · Calibration unavailable'):'Select a signal';
    meta.hidden=false;
  }else{
    title.textContent=p?(p.upload_name||p.upload_id)+(p.writable?'':' (read only)'):'1. NOMAD project / file';
    title.title='';meta.hidden=true;
  }
}
const structuresDir='crystallography/structures';
function structureFolder(text,name){
  const field=text.match(/^\s*_chemical_formula_(?:sum|structural)[ \t]+(?:'([^']+)'|"([^"]+)"|([^\s#]+))/im);
  const formula=field?.slice(1).find(Boolean)?.replace(/\s/g,'');
  const label=(formula||name.replace(/\.cif$/i,'')).replace(/[^a-zA-Z0-9_-]+/g,'_').slice(0,90);
  return structuresDir+'/'+(label||'Structure')+'_'+crypto.randomUUID().replaceAll('-','').slice(0,12);
}
let ringMode=false;
function refreshMode(){
  const dp=!demoMode&&currentDataset()?.calibration?.kind==='DP';
  if(!dp)ringMode=false;
  $('dpOptions').hidden=!dp;
  $('mode').hidden=!dp;
  $('mode').textContent=ringMode?'Switch to spots':'Switch to rings';
  $('plotTitle').textContent=ringMode?'Radial profile':'Reciprocal space (log)';
  $('analyze').textContent=ringMode?'Fit rings':'Detect peaks';
  $('spotFilters').hidden=$('spotTable').hidden=ringMode;
  $('index').textContent=ringMode?'Index rings':'Index selected peaks';
  $('pairOption').hidden=!dp||ringMode;
  $('ringTable').hidden=!ringMode;
  $('bgOption').hidden=!ringMode;
  $('beamstopParams').hidden=!$('beamstop').checked;
  if(dp&&views&&$('cx').value===''&&$('cy').value==='')resetGuess();

  $('original').style.cursor=dp?'crosshair':'default';
}
$('mode').onclick=()=>{ringMode=!ringMode;clearResult();if(views)$('analyze').click()};
function manualCenter(){
  const values=[$('cx').value,$('cy').value];
  if(values.every(v=>v===''))return null;
  if(values.includes(''))throw Error('Enter both center coordinates.');
  return values.map(Number);
}
function resetGuess(){
  const [x,y]=currentDataset().calibration.center_xy||[(views.shape[1]-1)/2,(views.shape[0]-1)/2];
  $('cx').value=x;$('cy').value=y;
}
for(const id of ['cx','cy','unpaired','refine','beamstop','dark','pad','subtract'])$(id).onchange=()=>clearResult();
$('autoOrigin').onclick=()=>{resetGuess();clearResult()};
$('runRefine').onclick=()=>{$('refine').checked=true;$('analyze').click()};
function drawGeometry(){
  if(!result?.seed_xy)return;
  const canvas=$('original'),ctx=canvas.getContext('2d');
  if(result.mask_preview){
    const mask=atob(result.mask_preview),im=ctx.createImageData(canvas.width,canvas.height);
    for(let i=0;i<mask.length;i++)if(mask.charCodeAt(i))im.data.set([252,65,123,115],4*i);
    const overlay=document.createElement('canvas');overlay.width=canvas.width;overlay.height=canvas.height;
    overlay.getContext('2d').putImageData(im,0,0);ctx.drawImage(overlay,0,0);
  }
  const [x,y]=result.center.map(v=>(v+0.5)/result.image.step);
  ctx.strokeStyle='#ffcb54';ctx.beginPath();ctx.moveTo(x-9,y);ctx.lineTo(x+9,y);ctx.moveTo(x,y-9);ctx.lineTo(x,y+9);ctx.stroke();
  const coords=a=>a.map(v=>v.toFixed(2)).join(', ');
  $('fitInfo').textContent=coords(result.seed_xy)+' → '+coords(result.center)+' px · '+result.center_source+
    (result.beamstop?(result.masked_pixels?' · '+result.masked_pixels+' masked pixels (pink)':' · No beam stop found'):'');
}
$('original').onclick=e=>{
  if(busy||!views||$('dpOptions').hidden)return;
  const box=e.target.getBoundingClientRect();
  $('cx').value=((e.clientX-box.left)*views.shape[1]/box.width-0.5).toFixed(2);
  $('cy').value=((e.clientY-box.top)*views.shape[0]/box.height-0.5).toFixed(2);
  clearResult();status('Guess updated. Choose Refine center or run detection.');
};
function renderRings(){
  const {profile,rings,q_step:step,center,pixel_size:[sx,sy],reciprocal}=result;
  const labels=ringHklLabels();
  const left=draw('original',reciprocal),scale=reciprocal.step;
  const [x,y]=center.map(v=>(v+0.5)/scale);
  left.strokeStyle='#ffcb54';left.beginPath();
  left.moveTo(x-9,y);left.lineTo(x+9,y);left.moveTo(x,y-9);left.lineTo(x,y+9);left.stroke();
  const canvas=$('fft');canvas.width=640;canvas.height=538;
  const g=canvas.getContext('2d');
  g.fillStyle='#f6fafc';g.fillRect(0,0,640,538);
  const low=Math.min(...profile),values=profile.map(v=>Math.log10(1+v-low));
  const high=Math.max(...values,1e-10),qmax=step*(profile.length-1);
  const X=q=>65+550*q/qmax,Y=v=>466-420*v/high;
  g.font='16px system-ui';g.fillStyle='#395669';g.strokeStyle='#d5e0e6';
  g.fillText(result.background?'SNIP corrected · log₁₀ (1 + I − Imin)':'log₁₀ (1 + I − Imin)',14,24);g.fillText('q (Å⁻¹)',308,526);
  for(let i=0;i<=5;i++){
    const u=X(i*qmax/5),v=Y(i*high/5);
    g.beginPath();g.moveTo(65,v);g.lineTo(615,v);g.moveTo(u,46);g.lineTo(u,466);g.stroke();
    g.fillText((i*qmax/5).toPrecision(3),u-22,491);g.fillText((high*i/5).toFixed(2),10,v+5);
  }
  g.strokeStyle='#176b86';g.lineWidth=2;g.beginPath();
  values.forEach((v,i)=>{
    if(!result.valid_counts[i])return;
    if(!i||!result.valid_counts[i-1])g.moveTo(X(i*step),Y(v));else g.lineTo(X(i*step),Y(v));
  });g.stroke();
  const rows=$('ringRows');rows.replaceChildren();
  rings.forEach((r,i)=>{
    const row=rows.insertRow(),check=document.createElement('input');
    check.type='checkbox';check.checked=!excluded.has(i);row.insertCell().append(check);
    check.onchange=()=>{check.checked?excluded.delete(i):excluded.add(i);invalidateIndexing()};
    for(const n of [i+1,r.q.toFixed(5),r.d.toFixed(4),r.fwhm.toPrecision(4),r.amplitude.toPrecision(4),r.rms.toPrecision(3)])row.insertCell().textContent=n;
    row.insertCell().textContent=labels.get(i)||'—';
    if(!check.checked)return;
    left.strokeStyle='#36e4df';left.beginPath();left.ellipse(x,y,r.q/sx/scale,r.q/sy/scale,0,0,2*Math.PI);left.stroke();
    const u=X(r.q),v=Y(values[Math.round(r.q/step)]);
    g.fillStyle='#b14820';g.beginPath();g.arc(u,v,4,0,Math.PI*2);g.fill();const hkl=labels.get(i);g.fillText(hkl?(i+1)+' ('+hkl+')':String(i+1),u-4,v-9);
  });
  $('summary').textContent=(rings.length-excluded.size)+' / '+rings.length+' rings · center '+center.map(v=>v.toFixed(2)).join(', ')+' px ('+result.center_source+') · complete annuli only';
  setControls();
}

function setControls(){
  for(const id of ['mode','cx','cy','autoOrigin','unpaired','dark','pad','subtract','beamstop','refine','runRefine'])$(id).disabled=busy;
  for(const n of $('ringRows').querySelectorAll('input'))n.disabled=busy;

  const p=selectedProject(),d=currentDataset();
  for(const id of ['project','refreshProjects','file','demo','dataset','sensitivity','threshold','reset','cifProject','cifInput'])$(id).disabled=busy;
  $('up').disabled=busy||!folder||!p;
  $('import').disabled=busy||!p?.writable;
  $('refreshFolder').disabled=busy||!p;
  for(const node of document.querySelectorAll('#fileList button,#folderpath button,#cifFiles button,#cifpath button,#cifSelected button,#peaks input[type=checkbox]'))node.disabled=busy;
  const cp=selectedCifProject();
  $('cifUp').disabled=busy||!cp||!cifFolder;
  $('refreshCif').disabled=busy||!cp;
  $('importCif').disabled=busy||!cp?.writable||cifs.size>=maxCifs;
  $('clearCifs').disabled=busy||!cifs.size;
  const count=result?.peaks.filter(selected).length||0;
  const ringCount=result?.rings?result.rings.filter((r,i)=>!excluded.has(i)).length:0;
  if(ringMode){
    $('index').disabled=busy||!cifs.size||ringCount<2;
    $('index').title='Index the fitted rings against the loaded CIFs (at least 2 rings).';
  }else{
    $('index').disabled=busy||!cifs.size||count<3||count>maxIndexPeaks;
    $('index').title=count>maxIndexPeaks?'Select at most '+maxIndexPeaks+' reflections.':'Index the selected calibrated peaks against the loaded CIFs.';
  }
  $('cifMeta').textContent=cifs.size?cifs.size+' CIF(s) selected':'No CIF selected';
  $('analyze').disabled=busy||!views||(!demoMode&&(!blob||!d?.calibration));
  $('runRefine').disabled=$('autoOrigin').disabled=$('analyze').disabled;
  $('export').disabled=busy||!result||(result.rings?!result.rings.some((r,i)=>!excluded.has(i)):!result.peaks.some(selected));
  $('exportJson').disabled=busy||!result;
  $('save').disabled=busy||!result||!p?.writable||result.source?.upload_id!==p.upload_id;
  updateContext();
  if(typeof dbControl==='function')dbControl();
}
function drawViews(){
  for(const [id,preview] of [['original',views?.image],['fft',views?.reciprocal]]){
    const c=$(id);
    if(ringMode&&id==='fft'){c.width=640;c.height=538;continue}
    if(preview)draw(id,ringMode?views.reciprocal:preview);
    else c.getContext('2d').clearRect(0,0,c.width,c.height);
  }
}
function clearResult(){ $('fitInfo').textContent='';refreshMode();$('ringRows').replaceChildren();
  clearIndexing();result=null;excluded.clear();$('peaks').replaceChildren();$('count').textContent='';$('saved').textContent='';
  $('saved').hidden=true;
  $('summary').textContent=views?views.shape.join(' × ')+' original pixels · '+(views.reciprocal?'Ready for analysis.':'Calibration unavailable; image preview only.'):'Select an image to preview it.';
  drawViews();setControls();
}
function clearViews(){$('cx').value=$('cy').value='';views=null;clearResult()}
function clearSource(){
  blob=null;sourceMeta=null;datasets=[];demoMode=false;views=null;
  $('datasetbox').hidden=true;$('dataset').replaceChildren();
  $('calibration').textContent='Calibration is read from the NXdata signal and its physical axes.';clearResult();
}
async function guarded(fn){
  if(busy)return;busy=true;setControls();
  try{await fn()}catch(e){status(e.message,true)}finally{busy=false;setControls()}
}
async function refreshProjects(){
  const previous=$('project').value,previousFolder=folder;
  status('Loading NOMAD projects…');
  const common=[['order_by','upload_create_time'],['order','desc']];
  const all=await paged('/uploads',common,d=>d.data||[]);
  const writable=await paged('/uploads',[...common,['roles','main_author'],['roles','coauthor'],['is_published','false']],d=>d.data||[]);
  const ids=new Set(writable.filter(p=>!p.published).map(p=>p.upload_id));
  projects=all.map(p=>({...p,writable:ids.has(p.upload_id)&&!p.published}));
  optionList('project','Select a project',projects,p=>(p.upload_name||p.upload_id)+(p.writable?'':' (read only)'),p=>p.upload_id);
  syncCifProjects();
  if(projects.some(p=>p.upload_id===previous)){
    $('project').value=previous;await listFolder(previousFolder);
  }else{
    if(!demoMode)clearSource();
    await listFolder('');
  }
  if($('cifExplorer').open)await listCifFolder(cifFolder);
  if(typeof dbSyncProjects==='function')dbSyncProjects();
  status(projects.length?'Projects loaded.':'No accessible NOMAD projects.');
}
// Reusable explorer primitives. File filtering and opening are independent
// of the file-list renderer, so a later CIF selector can use the same UI.
async function projectDirectory(projectId,path,accept){
  const items=await paged('/uploads/'+encodeURIComponent(projectId)+'/rawdir/'+encPath(path),[],d=>d.directory_metadata?.content||[]);
  return items.filter(x=>!x.is_file||accept(x.name)).sort((a,b)=>Number(a.is_file)-Number(b.is_file)||a.name.localeCompare(b.name));
}
function browserBreadcrumb(target,path,onNavigate){
  target.replaceChildren();
  function add(label,destination){
    const button=document.createElement('button');button.type='button';button.textContent=label;
    button.title='/'+destination;button.onclick=()=>onNavigate(destination);target.append(button);
  }
  add('/', '');
  let current='';
  for(const part of path.split('/').filter(Boolean)){
    if(current){const separator=document.createElement('span');separator.textContent='/';separator.className='muted';target.append(separator)}
    current=current?current+'/'+part:part;add(part,current);
  }
}
function browserIcon(isFile){
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('fill','none');svg.setAttribute('stroke-width','1.6');svg.setAttribute('aria-hidden','true');
  const shape=document.createElementNS('http://www.w3.org/2000/svg','path');
  shape.setAttribute('d',isFile?'M6 3h8l4 4v14H6z M14 3v5h5':'M3 5h7l2 3h9v12H3z');
  svg.append(shape);return svg;
}
function browserRows(target,items,onSelect,onOpen,emptyText,activeName){
  target.replaceChildren();
  if(!items.length){const empty=document.createElement('div');empty.className='empty';empty.textContent=emptyText;target.append(empty);return}
  for(const item of items){
    const row=document.createElement('button');row.type='button';row.className='file-row';row.title=item.name;
    row.setAttribute('aria-pressed',String(item.is_file&&(typeof activeName==='function'?activeName(item):item.name===activeName)));
    const label=document.createElement('span');label.className='filename';label.textContent=item.name;
    row.append(browserIcon(item.is_file),label);
    row.onclick=()=>onSelect(row,item);
    row.ondblclick=()=>onOpen(item);
    row.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();onOpen(item)}};
    // Touch interfaces do not reliably generate a double-click.
    row.onpointerup=e=>{if(e.pointerType==='touch'){e.preventDefault();onOpen(item)}};
    target.append(row);
  }
}
async function listFolder(path){
  const p=selectedProject();
  folder=path;
  browserBreadcrumb($('folderpath'),path,destination=>guarded(()=>listFolder(destination)));
  $('fileList').replaceChildren();
  const message=document.createElement('div');message.className='empty';message.textContent=p?'Loading…':'Select a project.';$('fileList').append(message);
  let items;
  try{items=p?await projectDirectory(p.upload_id,path,nexusName):[]}
  catch(e){message.textContent='Cannot list this folder. Refresh or navigate to another folder.';throw e}
  const activeName=sourceMeta&&p&&sourceMeta.upload_id===p.upload_id&&sourceMeta.path.split('/').slice(0,-1).join('/')===path?sourceMeta.path.split('/').pop():null;
  browserRows($('fileList'),items,(row)=>{
    for(const node of $('fileList').querySelectorAll('button'))node.setAttribute('aria-pressed','false');
    row.setAttribute('aria-pressed','true');
  },item=>guarded(()=>item.is_file?openFile(item):listFolder(path?path+'/'+item.name:item.name)),
  p?'No folders or NeXus files.':'Select a project.',activeName);
  status(p?'Double-click a folder or file.':'Select a project.');
  setControls();
}
async function useDemo(){
  clearSource();demoMode=true;
  $('calibration').textContent='Synthetic TEM: 0.2 Å/pixel on both axes.';
  $('explorer').open=false;
  await loadViews();
}
function showCalibration(){
  clearViews();
  const d=currentDataset(),cal=d?.calibration;
  if(!cal){
    $('calibration').textContent=d?.calibration_error||'No calibrated NXdata signal selected.';
  }else{
    const unit=cal.kind==='TEM'?'Å/pixel':'Å⁻¹/pixel';
    $('calibration').textContent=(cal.kind==='TEM'?'TEM → FFT':'Diffraction pattern')+' · X: '+cal.pixel_size[0].toPrecision(6)+' · Y: '+cal.pixel_size[1].toPrecision(6)+' '+unit+
      ' · NXdata axes: '+cal.axes.map(a=>a.path.split('/').pop()).join(', ')+
      (cal.kind==='DP'?(cal.center_xy?' · Center guess from reciprocal axes.':' · Initial guess at image midpoint.'):'');
  }
  $('datasetbox').hidden=datasets.length<=1;
  setControls();
}
async function loadViews(){
  clearViews();
  if(!demoMode&&(!blob||!currentDataset()))return;
  status('Preparing image preview…');
  const q=new URLSearchParams();
  if(!demoMode)q.set('dataset',$('dataset').value);
  views=await json(new URL((demoMode?'preview_demo':'preview_nexus')+'?'+q,root),{
    method:'POST',...(demoMode?{}:{body:blob,headers:{'Content-Type':'application/octet-stream'}})
  });
  clearResult();
  status(demoMode||currentDataset()?.calibration?'Image loaded.':'Image loaded; '+(currentDataset()?.calibration_error||'calibration unavailable.'),!demoMode&&!currentDataset()?.calibration);
}
$('dataset').onchange=()=>guarded(async()=>{showCalibration();await loadViews()});
async function putFile(projectId,dir,name,data){
  const q=new URLSearchParams({file_name:name,overwrite_if_exists:'false',auto_decompress:'false'});
  await request(apiBase+'/uploads/'+encodeURIComponent(projectId)+'/raw/'+encPath(dir)+'?'+q,{method:'PUT',body:data,headers:{'Content-Type':'application/octet-stream'}});
  return dir+'/'+name;
}
$('refreshProjects').onclick=()=>guarded(refreshProjects);
$('project').onchange=()=>guarded(async()=>{clearSource();await listFolder('');if(!selectedCifProject()||!cifs.size){cifProjectId=$('project').value;cifFolder='';syncCifProjects();if($('cifExplorer').open)await listCifFolder('')}});
$('up').onclick=()=>guarded(()=>listFolder(folder.split('/').slice(0,-1).join('/')));
$('refreshFolder').onclick=()=>guarded(()=>listFolder(folder));
$('import').onclick=()=>{$('file').value='';$('file').click()};
$('file').onchange=()=>{const file=$('file').files[0];if(file)guarded(()=>openFile(null,file))};
$('demo').onclick=()=>guarded(useDemo);
$('sensitivity').onchange=()=>{if(result){clearResult();status('Threshold changed. Run detection again.')}};
async function openFile(info,localFile=null){
  const p=selectedProject();
  if(!p)throw Error('Choose a project.');
  status('Reading file…');
  let file,meta;
  if(localFile){
    if(!p.writable)throw Error('Choose a writable project.');
    file=localFile;
    if(!nexusName(file.name))throw Error('Choose a NeXus/HDF5 file.');
  }else{
    if(!info?.is_file||!nexusName(info.name))throw Error('Select a NeXus file.');
    if(info.size>maxBytes)throw Error('File exceeds the current 64 MiB analysis limit.');
    const path=folder?folder+'/'+info.name:info.name;
    const r=await request(apiBase+'/uploads/'+encodeURIComponent(p.upload_id)+'/raw/'+encPath(path));
    if(Number(r.headers.get('content-length'))>maxBytes)throw Error('File exceeds the current 64 MiB analysis limit.');
    file=await r.blob();meta={source:'nomad',upload_id:p.upload_id,path};
  }
  if(file.size>maxBytes)throw Error('File exceeds the current 64 MiB analysis limit.');
  const list=await json(new URL('datasets',root),{method:'POST',body:file,headers:{'Content-Type':'application/octet-stream'}});
  const signals=list.filter(d=>d.calibration||d.calibration_error);
  if(!signals.length)throw Error('No supported 2D NXdata signal found (maximum 2048 × 2048).');
  if(localFile){
    status('Importing original file into NOMAD…');
    const name=file.name.replace(/[^A-Za-z0-9._-]/g,'_');
    const path=await putFile(p.upload_id,'crystallography/input/'+crypto.randomUUID(),name,file);
    meta={source:'nomad',upload_id:p.upload_id,path,original_name:file.name};
  }
  clearSource();
  blob=file;sourceMeta=meta;datasets=signals;
  optionList('dataset','Select a signal',signals,d=>d.path+' ('+d.shape.join(' × ')+')'+(d.calibration?'':' — unsupported calibration'),d=>d.path);
  const first=signals.find(d=>d.calibration);
  if(first)$('dataset').value=first.path;
  else if(signals.length===1)$('dataset').value=signals[0].path;
  showCalibration();
  if(currentDataset()){
    await loadViews();
    $('explorer').open=false;
  }else status('Select an NXdata signal to display it.');
}
function syncCifProjects(){
  const previous=cifProjectId||$('cifProject').value||$('project').value;
  optionList('cifProject','Select a project',projects,p=>(p.upload_name||p.upload_id)+(p.writable?'':' (read only)'),p=>p.upload_id);
  const next=projects.some(p=>p.upload_id===previous)?previous:$('project').value;
  $('cifProject').value=next;
  if(cifProjectId!==next)cifFolder='';
  cifProjectId=next;
}
function clearIndexing(){
  indexing=null;activeHypothesis=null;showAllHypotheses=false;$('indexResults').hidden=true;$('hypotheses').replaceChildren();$('indexSummary').textContent='';$('phaseLegend').replaceChildren();
  $('ringIndexResults').hidden=true;$('ringHypotheses').replaceChildren();$('ringIndexSummary').textContent='';
}
function invalidateIndexing(){
  clearIndexing();$('saved').hidden=true;$('saved').textContent='';render();setControls();
}
function renderCifs(){
  const target=$('cifSelected');target.replaceChildren();
  for(const [key,cif] of cifs){
    const row=document.createElement('div');row.className='cif-item';
    const name=document.createElement('span');name.textContent=cif.name;name.title=cif.path;
    const remove=document.createElement('button');remove.className='secondary';remove.textContent='×';remove.title='Remove '+cif.name;remove.setAttribute('aria-label',remove.title);
    remove.onclick=()=>guarded(async()=>{cifs.delete(key);renderCifs();invalidateIndexing();if($('cifExplorer').open)await listCifFolder(cifFolder)});
    row.append(name,remove);target.append(row);
  }
  setControls();
}
async function listCifFolder(path){
  const p=selectedCifProject();cifFolder=path;cifProjectId=p?.upload_id||'';
  browserBreadcrumb($('cifpath'),path,destination=>guarded(()=>listCifFolder(destination)));
  const target=$('cifFiles');target.replaceChildren();
  const msg=document.createElement('div');msg.className='empty';msg.textContent=p?'Loading…':'Select a project.';target.append(msg);
  let items;
  try{items=p?await projectDirectory(p.upload_id,path,cifName):[]}
  catch(e){msg.textContent='Cannot list this folder.';throw e}
  const join=name=>path?path+'/'+name:name;
  browserRows(target,items,()=>{},item=>guarded(async()=>{
    if(!item.is_file){await listCifFolder(join(item.name));return}
    const key=cifKey(p.upload_id,join(item.name));
    if(cifs.has(key)){status('CIF already selected.');return}
    if(cifs.size>=maxCifs)throw Error('At most '+maxCifs+' CIFs are supported in this prototype.');
    if(item.size>maxCifBytes)throw Error('CIF exceeds 1 MiB.');
    const r=await request(apiBase+'/uploads/'+encodeURIComponent(p.upload_id)+'/raw/'+encPath(join(item.name)));
    const file=await r.blob();await addCif(p,join(item.name),item.name,file);
    await listCifFolder(path);status('CIF added.');
  }),p?'No folders or CIF files.':'Select a project.',item=>p&&cifs.has(cifKey(p.upload_id,join(item.name))));
  setControls();
}
async function addCif(p,path,name,file,importLocal=false){
  if(cifs.size>=maxCifs)throw Error('At most '+maxCifs+' CIFs are supported.');
  if(!cifName(name)||file.size>maxCifBytes||!file.size)throw Error('Choose a nonempty CIF up to 1 MiB.');
  const bytes=await file.arrayBuffer();
  const text=new TextDecoder('utf-8',{fatal:true}).decode(bytes);
  const source_sha256=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),b=>b.toString(16).padStart(2,'0')).join('');
  if(importLocal){
    const safe=name.replace(/[^A-Za-z0-9._-]/g,'_');
    path=await putFile(p.upload_id,structureFolder(text,name),safe,file);
  }
  const key=cifKey(p.upload_id,path);
  cifs.set(key,{name,path,upload_id:p.upload_id,text,source_sha256});
  renderCifs();invalidateIndexing();
}
$('cifExplorer').ontoggle=()=>{
  if($('cifExplorer').open&&!busy)guarded(async()=>{syncCifProjects();await listCifFolder(cifFolder)});
};
$('cifProject').onchange=()=>guarded(()=>listCifFolder(''));
$('cifUp').onclick=()=>guarded(()=>listCifFolder(cifFolder.split('/').slice(0,-1).join('/')));
$('refreshCif').onclick=()=>guarded(()=>listCifFolder(cifFolder));
$('clearCifs').onclick=()=>guarded(async()=>{cifs.clear();renderCifs();invalidateIndexing();await listCifFolder(cifFolder)});
$('importCif').onclick=()=>{$('cifInput').value='';$('cifInput').click()};
$('cifInput').onchange=()=>guarded(async()=>{
  const p=selectedCifProject(),files=[...$('cifInput').files];
  if(!p?.writable)throw Error('Choose a writable project for CIF import.');
  if(cifs.size+files.length>maxCifs)throw Error('At most '+maxCifs+' CIFs are supported.');
  for(const file of files)await addCif(p,'',file.name,file,true);
  await listCifFolder(cifFolder);status('CIF files imported and selected.');
});
function ringHklLabels(){
  const labels=new Map();
  if(!activeHypothesis||!result?.rings)return labels;
  for(const match of activeHypothesis.matches){
    const hkl=match.hkls?.[0];
    if(match.ring_index!==undefined&&hkl)labels.set(match.ring_index,hkl.join(' '));
  }
  return labels;
}
function hklLabels(){
  const labels=new Map();
  if(!activeHypothesis||!result)return labels;
  for(const match of activeHypothesis.matches){
    for(const i of match.peak_indices){
      const p=result.peaks[i];if(!p)continue;
      const sign=p.qx*match.observed_qxy[0]+p.qy*match.observed_qxy[1]>=0?1:-1;
      labels.set(i,match.hkl.map(v=>v*sign).join(' '));
    }
  }
  return labels;
}
const PHASE_PALETTE=['#ffcb54','#31e3e1','#b48cff','#7ddb6a','#ff9866','#ff7daa','#8ecbff','#e3c31f'];
function phaseColorMap(){const map=new Map();if(!indexing)return map;const labels=indexing.solutions&&indexing.solutions.length?indexing.solutions.map(s=>s.phase_label):[...new Set(indexing.hypotheses.map(h=>h.phase_label))];let i=0;for(const l of labels){if(!map.has(l))map.set(l,PHASE_PALETTE[i++%PHASE_PALETTE.length])}return map}
function peakPhaseColor(i){if(!indexing)return null;const cm=phaseColorMap();const sols=indexing.solutions&&indexing.solutions.length?indexing.solutions:indexing.hypotheses;for(const h of sols){for(const m of h.matches){if(m.peak_indices.includes(i))return cm.get(h.phase_label)}}}return null}
function renderPhaseLegend(){const el=$('phaseLegend');el.replaceChildren();if(!indexing)return;const cm=phaseColorMap();for(const [label,color] of cm){const s=document.createElement('span');const sw=document.createElement('i');sw.style.cssText='display:inline-block;width:10px;height:10px;border-radius:2px;background:'+color+';border:1px solid #999;margin-right:5px';s.append(sw,document.createTextNode(label));el.append(s)}}
function hypRow(target,candidate){
  const row=target.insertRow();row.className='candidate'+(candidate===activeHypothesis?' active':'');row.tabIndex=0;
  const activate=()=>{if(busy)return;activeHypothesis=candidate;showIndexing();render()};
  row.onclick=activate;row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate()}};
  const values=[candidate.phase_label+' · '+candidate.formula,'['+candidate.zone_axis.join(' ')+']',candidate.support_families+' unique families · '+candidate.support_groups+'/'+indexing.reflection_group_count+' groups · '+candidate.matched_peak_count+' peaks',candidate.rms_q_error.toFixed(5),candidate.score.toFixed(2)];
  for(const value of values)row.insertCell().textContent=value;
}
function sectionHead(target,text,bg){const r=target.insertRow();const c=r.insertCell();c.colSpan=5;c.textContent=text;c.style.fontWeight='600';c.style.background=bg}
function showIndexing(){
  const target=$('hypotheses');target.replaceChildren();
  $('indexResults').hidden=!indexing;
  renderPhaseLegend();
  if(!indexing)return;
  $('indexSummary').textContent=indexing.reflection_group_count+' independent observed groups · '+indexing.hypotheses.length+' hypotheses · '+indexing.solutions.length+' proposed component(s) · '+indexing.unassigned_peak_indices.length+' unassigned selected peaks (mixture interpretation).';
  const best=new Map();
  for(const h of indexing.hypotheses){const k=h.phase_label+'|'+(h.formula||'');const cur=best.get(k);if(!cur||h.score>cur.score||(h.score===cur.score&&h.support_families>cur.support_families))best.set(k,h)}
  const ranked=[...best.values()].sort((a,b)=>b.score-a.score||b.support_families-a.support_families);
  $('showAllHyp').hidden=indexing.hypotheses.length<=best.size;
  $('showAllHyp').textContent=showAllHypotheses?'Hide equivalent orientations':'Show all '+indexing.hypotheses.length+' hypotheses (incl. equivalent zone axes)';
  if(ranked.length){sectionHead(target,'Best match per candidate CIF:','#e2f0f5');for(const c of ranked)hypRow(target,c)}
  const multi=indexing.structures.length>1;
  if(multi&&indexing.solutions.length){sectionHead(target,'Proposed mixture components — click to label its peaks:','#e2f0f5');for(const c of indexing.solutions)hypRow(target,c)}
  if(!ranked.length&&!(multi&&indexing.solutions.length)){
    const row=target.insertRow();const cell=row.insertCell();cell.colSpan=5;cell.textContent='No supported zone-axis hypothesis. Check calibration, candidate CIFs and selected reflections (at least three independent groups).';return;
  }
  if(showAllHypotheses){sectionHead(target,'All ranked hypotheses:','#f0f4f7');for(const c of indexing.hypotheses)hypRow(target,c)}
}
$('showAllHyp').onclick=()=>{showAllHypotheses=!showAllHypotheses;showIndexing()};
function showRingIndexing(){
  const target=$('ringHypotheses');target.replaceChildren();
  $('ringIndexResults').hidden=!indexing||!result?.rings;
  if(!indexing||!result?.rings)return;
  const failed=Object.keys(indexing.provider_errors||{}).length;
  $('ringIndexSummary').textContent=indexing.structures.length+' candidate phase(s) · '+indexing.hypotheses.length+' hypotheses · '+indexing.solutions.length+' proposed component(s) · '+indexing.unassigned_ring_indices.length+' unassigned rings'
    +(indexing.filter?' · filter: '+indexing.filter:'')
    +(failed?' · '+failed+' provider(s) failed, results may be partial':'');
  const display=indexing.hypotheses.slice(0,20);
  if(!display.length){
    const row=target.insertRow();const cell=row.insertCell();cell.colSpan=5;cell.textContent='No candidate phase matched the fitted rings. Check calibration, elements or CIFs.';return;
  }
  for(const candidate of display){
    const row=target.insertRow();row.className='candidate'+(candidate===activeHypothesis?' active':'');row.tabIndex=0;
    const activate=()=>{if(busy)return;activeHypothesis=candidate;showRingIndexing();render()};
    row.onclick=activate;row.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();activate()}};
    const values=[candidate.phase_label+' · '+(candidate.formula||''),candidate.matches.length+' / '+result.rings.length,candidate.rms_q_error.toFixed(5),candidate.score.toFixed(2),candidate.intensity_f1.toFixed(2)];
    for(const value of values)row.insertCell().textContent=value;
  }
}
$('index').onclick=()=>guarded(async()=>{
  if(ringMode){
    if(!result?.rings)throw Error('Fit rings first.');
    if(!cifs.size)throw Error('Select or import at least one CIF.');
    const rings=result.rings.flatMap((r,i)=>excluded.has(i)?[]:[{...r,index:i}]);
    if(rings.length<2)throw Error('Keep at least 2 rings for indexing.');
    const structures=[...cifs.values()];
    clearIndexing();render();status('Indexing rings against selected CIFs…');
    const payload={rings,cifs:structures.map(c=>({name:c.name,text:c.text})),center:result.center,center_source:result.center_source,pixel_size:result.pixel_size,q_step:result.q_step};
    indexing=await json(new URL('index_rings',root),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    indexing.structures.forEach((s,i)=>{s.source={upload_id:structures[i].upload_id,path:structures[i].path,sha256:structures[i].source_sha256}});
    activeHypothesis=indexing.hypotheses[0]||null;
    showRingIndexing();render();status(activeHypothesis?'Ring indexing complete. Review the phase hypotheses.':'No candidate phase matched the fitted rings.');
    return;
  }
  if(!result||!cifs.size)throw Error('Detect and select peaks and load CIFs first.');
  const peaks=result.peaks.flatMap((p,index)=>selected(p,index)?[{...p,index}]:[]);
  if(peaks.length<3||peaks.length>maxIndexPeaks)throw Error('Select between 3 and '+maxIndexPeaks+' peaks.');
  const structures=[...cifs.values()];
  clearIndexing();render();status('Indexing selected reflections…');
  const payload={peaks,cifs:structures.map(c=>({name:c.name,text:c.text})),kind:result.kind,center:result.center,center_source:result.center_source,pixel_size:result.pixel_size};
  indexing=await json(new URL('index',root),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  indexing.structures.forEach((s,i)=>{s.source={upload_id:structures[i].upload_id,path:structures[i].path,sha256:structures[i].source_sha256,...(structures[i].database_provenance?{database_provenance:structures[i].database_provenance}:{})}});
  activeHypothesis=indexing.hypotheses[0]||null;
  $('cifExplorer').open=false;showIndexing();render();status(activeHypothesis?'Indexing complete. Review the geometric hypotheses.':'No supported indexing hypothesis.');
});
function draw(id,preview){const canvas=$(id);canvas.width=preview.width;canvas.height=preview.height;const ctx=canvas.getContext('2d');const data=atob(preview.pixels);const im=ctx.createImageData(preview.width,preview.height);for(let i=0;i<data.length;i++){const v=data.charCodeAt(i);im.data.set([v,v,v,255],i*4)}ctx.putImageData(im,0,0);return ctx}
function selected(p,i){return p.relative>=Math.pow(10,Number($('threshold').value))&&!excluded.has(i)}
function render(){if(result?.rings){renderRings();drawGeometry();return}const threshold=Math.pow(10,Number($('threshold').value));$('thresholdLabel').textContent=threshold.toExponential(1);if(!result)return;const labels=hklLabels();draw('original',result.image);drawGeometry();const ctx=draw('fft',result.reciprocal);const scale=result.reciprocal.step;ctx.strokeStyle='#ffcb54';ctx.lineWidth=1;const [cx,cy]=result.center;ctx.beginPath();ctx.moveTo(cx/scale-5,cy/scale);ctx.lineTo(cx/scale+5,cy/scale);ctx.moveTo(cx/scale,cy/scale-5);ctx.lineTo(cx/scale,cy/scale+5);ctx.stroke();const rows=$('peaks');rows.replaceChildren();let visible=0,used=0;result.peaks.forEach((p,i)=>{if(p.relative<threshold)return;visible++;const use=selected(p,i);if(use)used++;const ph=peakPhaseColor(i);ctx.strokeStyle=ph||(labels.has(i)?'#ffcb54':use?(p.friedel==='unpaired'?'#ff9866':'#31e3e1'):'#aaa');ctx.beginPath();ctx.arc(p.x/scale,p.y/scale,4,0,2*Math.PI);ctx.stroke();if(labels.has(i)){ctx.fillStyle=ph||'#ffcb54';ctx.font='11px sans-serif';ctx.fillText('('+labels.get(i)+')',p.x/scale+6,p.y/scale-5)}const tr=document.createElement('tr');const td=document.createElement('td');const check=document.createElement('input');check.type='checkbox';check.checked=use;check.onchange=()=>{check.checked?excluded.delete(i):excluded.add(i);invalidateIndexing()};td.append(check);tr.append(td);for(const v of [p.qx.toFixed(5),p.qy.toFixed(5),p.q.toFixed(5),p.q>0?(1/p.q).toFixed(4):'—',p.relative.toExponential(3),p.friedel,labels.get(i)||'—']){const cell=document.createElement('td');cell.textContent=v;tr.append(cell)}rows.append(tr)});$('count').textContent=used+' selected / '+result.peaks.length+' detected';$('summary').textContent=result.shape.join(' × ')+' original pixels · '+visible+' above relative threshold / '+result.peaks.length+' retained · '+result.unpaired_count+' unpaired · '+result.rejected_count+' rejected · center: '+result.center_source+' ('+result.center.map(v=>v.toFixed(2)).join(', ')+')';setControls()}
$('threshold').oninput=invalidateIndexing;$('reset').onclick=()=>{excluded.clear();invalidateIndexing()};
$('analyze').onclick=()=>guarded(async()=>{
  const demo=demoMode,sensitivity=$('sensitivity').value;
  if(!demo&&(!blob||!currentDataset()?.calibration))throw Error('Select a calibrated NXdata signal.');
  const dataset=$('dataset').value;
  const meta=demo?{source:'synthetic'}:{...sourceMeta,dataset};
  const query=new URLSearchParams({sensitivity});if(!demo)query.set('dataset',dataset);
  if(!$('dpOptions').hidden){
    const center=manualCenter();
    if(center){query.set('cx',center[0]);query.set('cy',center[1])}
    query.set('refine',$('refine').checked);
    query.set('beamstop',$('beamstop').checked);
    if($('beamstop').checked){
      if($('dark').value!=='')query.set('dark',$('dark').value);
      query.set('pad',$('pad').value||'2');
    }
    query.set('subtract',ringMode&&$('subtract').checked);
    query.set('rings',ringMode);query.set('unpaired',$('unpaired').checked);
  }
  clearResult();status('Analyzing…');
  result=await json(new URL((demo?'demo':'analyze_nexus')+'?'+query,root),{method:'POST',...(demo?{}:{body:blob,headers:{'Content-Type':'application/octet-stream'}})});
  result.source=meta;excluded.clear();render();status('Analysis complete.');
});
$('export').onclick=()=>{if(!result)return;const rows=[['qx_A^-1','qy_A^-1','q_A^-1','d_A','relative_signal','response','friedel']];result.peaks.forEach((p,i)=>{if(selected(p,i))rows.push([p.qx,p.qy,p.q,p.q>0?1/p.q:'',p.relative,p.response,p.friedel])});if(result.rings){
  rows.length=0;rows.push(['q_A^-1','d_A','fwhm_A^-1','height','rms']);
  result.rings.forEach((r,i)=>{if(!excluded.has(i))rows.push([r.q,r.d,r.fwhm,r.amplitude,r.rms])});
}const download=new Blob([rows.map(r=>r.join(',')).join('\n')+'\n'],{type:'text/csv'});const url=URL.createObjectURL(download);const a=document.createElement('a');a.href=url;a.download=result.rings?'powder_rings.csv':'selected_reflections.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
function analysisRecord(){
  const {image,reciprocal,mask_preview,...record}=result;
  record.format='speqtem-crystallography-analysis-v1';
  if(result.rings)record.rings=result.rings.map((r,i)=>({...r,selected:!excluded.has(i)}));
  else record.relative_threshold=Math.pow(10,Number($('threshold').value));
  record.peaks=record.peaks.map((p,i)=>({...p,selected:selected(p,i)}));
  if(indexing)record.indexing={...indexing,displayed_hypothesis:activeHypothesis};
  record.exported_at=new Date().toISOString();
  return record;
}
$('exportJson').onclick=()=>{if(!result)return;const blob=new Blob([JSON.stringify(analysisRecord(),null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='crystallography_analysis.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
$('save').onclick=()=>guarded(async()=>{
  const p=selectedProject();if(!result||!p?.writable||result.source.upload_id!==p.upload_id)throw Error('Select the writable source project.');
  const record=analysisRecord();status('Saving analysis in NOMAD…');
  const data=new Blob([JSON.stringify(record,null,2)],{type:'application/json'});
  const path=await putFile(p.upload_id,'crystallography/results/'+crypto.randomUUID(),'analysis.json',data);
  $('saved').hidden=false;$('saved').textContent='Saved: '+path;status('Analysis saved. NOMAD may still be processing the upload.');
});
setControls();guarded(refreshProjects);
</script></body></html>'''


class HelloDashboardEntryPoint(DashboardEntryPoint):
    def load(self):
        from nomad.app.v1.routers.auth import get_current_user

        login = get_current_user([], allow_anonymous=False)
        app = FastAPI()
        app.state.login_dependency = login

        @app.get('/', response_class=HTMLResponse)
        async def index():
            return attach_database_ui(_PAGE)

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

        @app.post('/preview_demo', dependencies=[Depends(login)])
        def preview_demo():
            return _image_views(_demo(), 'TEM')

        @app.post('/preview_nexus', dependencies=[Depends(login)])
        async def preview_nexus(request: Request, dataset: str):
            payload = await _payload(request)
            try:
                return await run_in_threadpool(_preview_nexus, payload, dataset)
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise HTTPException(400, 'Cannot preview NXdata signal: ' + str(exc)) from exc

        @app.post('/analyze_nexus', dependencies=[Depends(login)])
        async def analyze_nexus(request: Request, dataset: str, sensitivity: float = 5,
                                rings: bool = False, cx: float | None = None,
                                cy: float | None = None, unpaired: bool = False,
                                refine: bool = False, beamstop: bool = False,
                                dark: float | None = None, pad: int = 2, subtract: bool = False):
            payload = await _payload(request)
            try:
                return await run_in_threadpool(
                    _analyze_nexus, payload, dataset, sensitivity, rings, cx, cy, unpaired,
                    refine, beamstop, dark, pad, subtract
                )
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise HTTPException(400, 'Invalid NXdata calibration or analysis parameters: ' + str(exc)) from exc

        @app.post('/index', dependencies=[Depends(login)])
        async def index_peaks(request: Request):
            payload = await _payload(request)
            try:
                data = IndexInput.model_validate_json(payload)
                return await run_in_threadpool(index_selected, data)
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(400, str(exc)) from exc

        @app.post('/index_rings', dependencies=[Depends(login)])
        async def index_rings_route(request: Request):
            payload = await _payload(request)
            try:
                data = RingIndexInput.model_validate_json(payload)
                return await run_in_threadpool(index_rings, data)
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(400, str(exc)) from exc

        register_database_routes(app, login)
        return app


# Preserve the existing entry-point name and URL for the deployment.
hello_dashboard_entry_point = HelloDashboardEntryPoint(
    name='TEM crystallography',
    id_url_safe='nomad_tem_crystallography-hello',
    description='Explore calibrated reciprocal-space peaks in TEM images and diffraction patterns.',
    launch_modes=['embedded', 'tab'],
)
