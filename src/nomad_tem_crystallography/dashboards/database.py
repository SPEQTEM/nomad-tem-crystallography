"""NOMAD transport for Crystal Resolver's catalogue API.

The worker and SQLite store are a bounded single-OASIS prototype, shared by
the app's web workers. Scientific decisions remain in crystal_resolver.
"""

# ruff: noqa: PLR2004, PLR0913

import base64
import io
import json
import logging
import os
import re
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from pathlib import Path
from uuid import UUID, uuid4

from crystal_resolver.catalog import export_record, filter_catalog
from crystal_resolver.models import CandidateRecord, CanonicalCandidate
from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

_LOG = logging.getLogger(__name__)
_POOL = ThreadPoolExecutor(max_workers=2)
_TTL = 6 * 3600
_REGISTRY_TTL = 3600
_MAX_ACTIVE = 2
_MAX_JOBS = 20
_MAX_RECORD_BUDGET = 15000


class SearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=128)
    mode: str = 'formula'
    database_ids: list[str] = Field(min_length=1, max_length=200)
    limit: int = Field(default=250, ge=1, le=1000)


class FamilyQuery(BaseModel):
    formula: str = Field(default='', max_length=128)
    origins: list[str] = Field(default_factory=list)
    providers: list[str] = Field(default_factory=list)
    crystal_system: str = ''
    no_warnings: bool = False
    has_doi: bool = False
    min_publications: int = Field(default=0, ge=0)
    max_robs: float | None = Field(default=None, ge=0, le=1)
    include_missing_robs: bool = False
    sort: str = 'formula'
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=25, ge=1, le=100)
    family_id: str | None = None


class ExportInput(BaseModel):
    project_layout: bool = False
    keys: list[str] = Field(min_length=1, max_length=50)


class InspectInput(BaseModel):
    key: str = Field(min_length=1, max_length=200)
    q_max: float = Field(default=4.0, gt=0, le=20)
    supercell: list[int] | None = Field(default=None, min_length=3, max_length=3)
    zone_axis: list[int] | None = Field(default=None, min_length=3, max_length=3)
    voltage: float = Field(default=300.0, gt=0, le=3000)
    camera_length_mm: float = Field(default=730.0, gt=0, le=100000)


def _owner(user):
    if not getattr(user, 'user_id', None):
        raise HTTPException(401, 'NOMAD login required.')
    return str(user.user_id)


def _connect():
    root = Path(os.environ.get('TEM_CATALOG_CACHE_DIR', '/tmp/speqtem-tem-catalog-v1'))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    conn = sqlite3.connect(root / 'catalog.sqlite', timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
          id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL,
          state TEXT NOT NULL, created REAL NOT NULL, summary TEXT, error TEXT
        );
        CREATE TABLE IF NOT EXISTS leases (
          job TEXT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE, heartbeat REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS candidates (
          job TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
          key TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(job,key)
        );
        CREATE TABLE IF NOT EXISTS registry (
          id INTEGER PRIMARY KEY CHECK(id=1), created REAL NOT NULL, payload TEXT NOT NULL
        );
    """)
    return conn


def _dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _registry():
    with closing(_connect()) as conn:
        row = conn.execute('SELECT * FROM registry WHERE id=1').fetchone()
        if row and time.time() - row['created'] < _REGISTRY_TTL:
            return json.loads(row['payload'])
    return None


def _job(owner, job_id):
    with closing(_connect()) as conn:
        row = conn.execute('SELECT * FROM jobs WHERE id=? AND owner=?',
                           (str(job_id), owner)).fetchone()
    if not row:
        raise HTTPException(404, 'Search session not found or expired.')
    return dict(row)


def _reap(conn):
    # Pre-upgrade jobs have no lease. A stopped supervisor ceases to renew it.
    conn.execute("""UPDATE jobs SET state='failed',error='Database worker interrupted'
                    WHERE state IN ('running','cancelling') AND NOT EXISTS
                    (SELECT 1 FROM leases WHERE job=jobs.id AND heartbeat>?)""",
                 (time.time() - 15,))


def _active(owner):
    with closing(_connect()) as conn, conn:
        _reap(conn)
        row = conn.execute("""SELECT id, state, kind FROM jobs WHERE owner=?
                              AND state IN ('running','cancelling')""", (owner,)).fetchone()
        return dict(job_id=row['id'], state=row['state'], kind=row['kind']) if row else {}


def _cancel(owner, job_id):
    with closing(_connect()) as conn, conn:
        conn.execute("""UPDATE jobs SET state='cancelling'
                        WHERE id=? AND owner=? AND state='running'""", (str(job_id), owner))
    return _status(owner, job_id)


def _heartbeat(job_id, progress):
    with closing(_connect()) as conn, conn:
        conn.execute('UPDATE leases SET heartbeat=? WHERE job=?', (time.time(), job_id))
        return conn.execute("""UPDATE jobs SET summary=? WHERE id=? AND state='running'""",
                            (progress, job_id)).rowcount == 1


def _run(job_id, request):
    with tempfile.TemporaryDirectory(prefix='tem-search-') as name:
        root = Path(name)
        (root / 'input').write_text(_dump(request))
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        proc = subprocess.Popen(
            [sys.executable, '-m', 'crystal_resolver.catalog_worker', name, str(os.getpid())],
            start_new_session=True, env=env, stdin=subprocess.DEVNULL,
        )
        end = time.monotonic() + (90 if request['kind'] == 'discovery' else 600)
        try:
            while proc.poll() is None:
                progress = root / 'progress'
                if not _heartbeat(job_id, progress.read_text() if progress.exists() else None):
                    return None
                if time.monotonic() >= end:
                    raise TimeoutError('Database task exceeded its time limit.')
                time.sleep(.2)
        finally:
            # Descendant provider processes share this session, even on worker failure.
            if proc.poll() is None:
                # Let the worker reap its children before forcing a group shutdown.
                with suppress(ProcessLookupError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(timeout=.5)
            if proc.returncode != 0:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        if (root / 'error').exists():
            raise RuntimeError(json.loads((root / 'error').read_text()))
        if proc.returncode:
            raise RuntimeError(f'Database worker exited with code {proc.returncode}')
        if not _heartbeat(job_id, _dump({'phase': 'Saving results'})):
            return None
        return json.loads((root / 'result').read_text())


def _submit(owner, kind, request):
    job_id = str(uuid4())
    now = time.time()
    with closing(_connect()) as conn, conn:
        conn.execute('BEGIN IMMEDIATE')
        _reap(conn)
        conn.execute('DELETE FROM jobs WHERE created < ?', (now - _TTL,))
        active = conn.execute("SELECT owner FROM jobs WHERE state IN ('running','cancelling')").fetchall()
        if any(row['owner'] == owner for row in active):
            raise HTTPException(409, 'You already have an active database task.')
        if len(active) >= _MAX_ACTIVE:
            raise HTTPException(429, 'Search capacity reached. Try again after an active search finishes.')
        if conn.execute('SELECT COUNT(*) FROM jobs').fetchone()[0] >= _MAX_JOBS:
            conn.execute("""DELETE FROM jobs WHERE id IN
                         (SELECT id FROM jobs WHERE state NOT IN ('running','cancelling')
                          ORDER BY created LIMIT 1)""")
        conn.execute('INSERT INTO jobs(id,owner,kind,state,created) VALUES(?,?,?,?,?)',
                     (job_id, owner, kind, 'running', now))
        conn.execute('INSERT INTO leases VALUES(?,?)', (job_id, now))

    def execute():
        error = None
        try:
            output = _run(job_id, dict(request, kind=kind))
            if output is not None:
                summary, records = output
                with closing(_connect()) as conn, conn:
                    conn.execute('BEGIN IMMEDIATE')
                    if conn.execute("SELECT 1 FROM jobs WHERE id=? AND state='running'",
                                    (job_id,)).fetchone():
                        if kind == 'discovery':
                            conn.execute('INSERT OR REPLACE INTO registry VALUES(1,?,?)',
                                         (time.time(), _dump(summary)))
                        conn.executemany('INSERT INTO candidates(job,key,payload) VALUES(?,?,?)',
                                         ((job_id, c['record']['provider'] + ':' +
                                           c['record']['structure_id'], _dump(c)) for c in records))
                        conn.execute("UPDATE jobs SET state='done',summary=? WHERE id=?",
                                     (_dump(summary), job_id))
                        return
        except (Exception, SystemExit) as exc:
            _LOG.exception('Structure database task failed')
            error = str(exc)[:1000]
        with closing(_connect()) as conn, conn:
            conn.execute("""UPDATE jobs SET state=CASE WHEN state='cancelling' THEN 'cancelled'
                            ELSE 'failed' END,error=? WHERE id=? AND state IN ('running','cancelling')""",
                         (error, job_id))

    _POOL.submit(execute)
    return {'job_id': job_id, 'kind': kind, 'state': 'running'}


def _status(owner, job_id):
    with closing(_connect()) as conn, conn:
        _reap(conn)
    row = _job(owner, job_id)
    response = {'job_id': row['id'], 'state': row['state'], 'kind': row['kind']}
    if row['state'] in ('running', 'cancelling') and row['summary']:
        response['progress'] = json.loads(row['summary'])
    if row['error']:
        response['error'] = row['error']
    if row['state'] == 'done':
        summary = json.loads(row['summary'])
        if row['kind'] == 'discovery':
            response['registry'] = summary
        else:
            response['summary'] = {k: v for k, v in summary.items() if k != 'families'}
    return response


def _summary(owner, job_id):
    row = _job(owner, job_id)
    if row['state'] != 'done' or row['kind'] != 'search':
        raise HTTPException(409, 'Search results are not ready.')
    return json.loads(row['summary'])


def _families(owner, job_id, query):
    summary = _summary(owner, job_id)
    filters = query.model_dump(exclude={'page', 'page_size', 'family_id'})
    families = filter_catalog(summary, **filters)
    start = (query.page - 1) * query.page_size
    stop = start + query.page_size
    if query.family_id is not None:
        family = next((f for f in families if f['id'] == query.family_id), None)
        if family is None:
            raise HTTPException(404, 'Family does not match the current filters.')
        return {
            'family': {k: v for k, v in family.items() if k != 'members'},
            'items': family['members'][start:stop],
            'total': len(family['members']),
        }
    return {
        'items': [{k: v for k, v in f.items() if k != 'members'} for f in families[start:stop]],
        'total': len(families),
        'matching_records': sum(f['matching_count'] for f in families),
    }


def _candidate(owner, job_id, key):
    summary = _summary(owner, job_id)
    with closing(_connect()) as conn:
        row = conn.execute('SELECT payload FROM candidates WHERE job=? AND key=?',
                           (str(job_id), key)).fetchone()
    if not row:
        raise HTTPException(404, 'Candidate not found.')
    saved = json.loads(row['payload'])
    candidate = CanonicalCandidate(
        record=CandidateRecord(**saved['record']),
        collapsed_records=[CandidateRecord(**r) for r in saved['collapsed_records']],
        canonicalization_reasons=saved['canonicalization_reasons'],
    )
    return export_record(candidate, query=summary['query'], filter_string=summary['filter'])


def _inspect(owner, job_id, key, q_max, supercell=None, zone_axis=None, voltage=300.0, camera_length_mm=730.0):
    exported = _candidate(owner, job_id, key)
    from pymatgen.core import Structure
    from crystal_resolver.tools.powder import predict_reflections
    structure = Structure.from_str(exported['cif'], fmt='cif', primitive=False)
    reflections = predict_reflections(structure, q_max)
    view_cif = exported['cif']
    if supercell and any(n != 1 for n in supercell) and all(1 <= n <= 4 for n in supercell):
        view_cif = structure.make_supercell(supercell).to(fmt='cif')
    saed = None
    saed_error = None
    if zone_axis and any(int(n) != 0 for n in zone_axis):
        try:
            from crystal_resolver.tools.saed import zone_axis_pattern
            saed = zone_axis_pattern(structure, tuple(int(n) for n in zone_axis), voltage=voltage,
                                    camera_length=camera_length_mm / 10.0)  # pymatgen wants cm
        except Exception as exc:
            _LOG.exception('SAED zone-axis pattern failed')
            saed_error = f'{type(exc).__name__}: {exc}'
    return {
        'key': key,
        'cif': view_cif,
        'cif_supercell': supercell if view_cif != exported['cif'] else None,
        'saed': saed,
        'saed_error': saed_error,
        'record': exported['record'],
        'geometry': exported['geometry'],
        'reflections': [
            {'q': r.q, 'hkls': [list(h) for h in r.hkls], 'intensity': r.intensity}
            for r in reflections
        ],
    }


def _export(owner, job_id, keys, project_layout=False):
    summary = _summary(owner, job_id)
    files = []
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for i, key in enumerate(dict.fromkeys(keys), 1):
            exported = _candidate(owner, job_id, key)
            # Restrict project path components to ASCII letters, digits, underscores and hyphens.
            name = f'structure_{i:03d}.cif'
            if project_layout:
                formula = exported['record']['formula'] or 'Structure'
                label = re.sub(r'[^A-Za-z0-9_-]+', '_', f'{formula}_{key}')[:90]
                name = f'{label}_{uuid4().hex[:12]}/{label}.cif'
            provenance = {k: v for k, v in exported.items() if k != 'cif'}
            provenance['database_reports'] = summary['database_reports']
            provenance['matcher'] = summary['matcher']
            provenance['search_partial'] = summary['partial']
            archive.writestr(name, exported['cif'])
            archive.writestr(name + '.json', _dump(provenance))
            files.append({'name': name, 'cif': exported['cif'], 'key': key,
                          'formula': exported['record']['formula']})
    return {'files': files, 'zip_base64': base64.b64encode(output.getvalue()).decode('ascii')}


def register_database_routes(app, login):
    @app.post('/database/discover')
    async def discover(user=Depends(login)):
        owner = _owner(user)
        cached = await run_in_threadpool(_registry)
        if cached is not None:
            return {'state': 'done', 'registry': cached}
        return await run_in_threadpool(
            _submit, owner, 'discovery', {}
        )

    @app.post('/database/search')
    async def search(query: SearchInput, user=Depends(login)):
        owner = _owner(user)
        cached = await run_in_threadpool(_registry)
        if cached is None:
            raise HTTPException(409, 'Refresh the database catalogue first.')
        available = {d['id']: d for d in cached['databases']}
        ids = list(dict.fromkeys(query.database_ids))
        if any(key not in available for key in ids):
            raise HTTPException(400, 'Unknown or expired database selection.')
        if len(ids) * query.limit > _MAX_RECORD_BUDGET:
            raise HTTPException(400, 'Reduce the per-database limit or select fewer databases.')
        request = dict(query=query.query, mode=query.mode, limit=query.limit,
                       databases=[available[key] for key in ids])
        return await run_in_threadpool(_submit, owner, 'search', request)

    @app.get('/database/active')
    async def active(user=Depends(login)):
        return await run_in_threadpool(_active, _owner(user))

    @app.post('/database/jobs/{job_id}/cancel')
    async def cancel(job_id: UUID, user=Depends(login)):
        return await run_in_threadpool(_cancel, _owner(user), job_id)

    @app.get('/database/jobs/{job_id}')
    async def status(job_id: UUID, user=Depends(login)):
        return await run_in_threadpool(_status, _owner(user), job_id)

    @app.post('/database/jobs/{job_id}/families')
    async def families(job_id: UUID, query: FamilyQuery, user=Depends(login)):
        return await run_in_threadpool(_families, _owner(user), job_id, query)

    @app.post('/database/jobs/{job_id}/export')
    async def export(job_id: UUID, query: ExportInput, user=Depends(login)):
        return await run_in_threadpool(_export, _owner(user), job_id, query.keys, query.project_layout)

    @app.post('/database/jobs/{job_id}/inspect')
    async def inspect(job_id: UUID, query: InspectInput, user=Depends(login)):
        return await run_in_threadpool(_inspect, _owner(user), job_id, query.key, query.q_max,
                                      query.supercell, query.zone_axis, query.voltage, query.camera_length_mm)
