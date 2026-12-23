"""Catalogue transport integration, using actual resolver metadata with no remote network."""

# ruff: noqa: PLR2004

import base64
import io
import time
import zipfile
from dataclasses import asdict
from types import SimpleNamespace

from crystal_resolver.catalog import catalog_summary
from crystal_resolver.models import (
    CandidateRecord,
    CanonicalCandidate,
    ResolutionResult,
    StructureFamily,
)
from fastapi.testclient import TestClient

from nomad_tem_crystallography.dashboards import database
from nomad_tem_crystallography.dashboards.hello import hello_dashboard_entry_point


def _fixture():
    attrs = {
        'chemical_formula_reduced': 'ClNa',
        'last_modified': '2020-01-01T00:00:00Z',
        'elements': ['Cl', 'Na'], 'nelements': 2, 'nsites': 2,
        'lattice_vectors': [[4, 0, 0], [0, 4, 0], [0, 0, 4]],
        'cartesian_site_positions': [[0, 0, 0], [2, 2, 2]],
        'species': [
            {'name': 'Na', 'chemical_symbols': ['Na'], 'concentration': [1.0]},
            {'name': 'Cl', 'chemical_symbols': ['Cl'], 'concentration': [1.0]},
        ],
        'species_at_sites': ['Na', 'Cl'], 'dimension_types': [1, 1, 1],
        'nperiodic_dimensions': 3, 'structure_features': [],
        '_cod_doi': '10.1234/abc', '_cod_robs': 0.02,
    }
    resource = {'id': '123', 'type': 'structures', 'attributes': attrs}
    record = CandidateRecord('cod', 'https://www.crystallography.net/cod/optimade',
                             '123', attrs, resource)
    candidate = CanonicalCandidate(record)
    result = ResolutionResult('NaCl', 'ClNa', [record], [candidate],
                              [StructureFamily(candidate, [candidate])])
    summary = catalog_summary(result)
    summary.update(database_reports=[], matcher={}, partial=False)
    return result, summary


def _wait(client, task):
    for _ in range(200):
        if task['state'] != 'running':
            break
        time.sleep(0.025)
        response = client.get('/database/jobs/' + task['job_id'])
        assert response.status_code == 200
        task = response.json()
    assert task['state'] == 'done', task
    return task


def test_catalogue_search_filter_export_and_owner(tmp_path, monkeypatch):
    monkeypatch.setenv('TEM_CATALOG_CACHE_DIR', str(tmp_path))
    registry = {'databases': [{'id': 'cod', 'name': 'COD', 'provider': 'cod',
                               'url': 'https://www.crystallography.net/cod/optimade'}],
                'discovery_errors': {}}

    def run(job_id, request):
        if request['kind'] == 'discovery':
            return registry, []
        result, summary = _fixture()
        return summary, [asdict(c) for c in result.canonical_candidates]

    monkeypatch.setattr(database, '_run', run)
    user = SimpleNamespace(user_id='alice')
    app = hello_dashboard_entry_point.load()
    app.dependency_overrides[app.state.login_dependency] = lambda: user
    with TestClient(app) as client:
        page = client.get('/')
        assert 'id="databasePanel"' in page.text
        assert 'id="crystallographyPanel"' in page.text
        task = _wait(client, client.post('/database/discover').json())
        assert task['registry'] == registry
        response = client.post('/database/search', json={
            'query': 'NaCl', 'database_ids': ['https://unregistered.invalid'],
        })
        assert response.status_code == 400
        task = _wait(client, client.post('/database/search', json={
            'query': 'NaCl', 'database_ids': ['cod'],
        }).json())
        job = '/database/jobs/' + task['job_id']
        assert task['summary']['family_count'] == 1
        assert 'families' not in task['summary']
        families = client.post(job + '/families', json={'has_doi': True}).json()
        assert families['total'] == 1
        assert 'members' not in families['items'][0]
        family = client.post(job + '/families', json={'family_id': 'cod:123'}).json()
        assert family['items'][0]['origin'] == 'experimental'
        assert client.post(job + '/families', json={'max_robs': 0.01}).json()['total'] == 0
        exported = client.post(job + '/export', json={'keys': ['cod:123']}).json()
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(exported['zip_base64']))) as archive:
            assert set(archive.namelist()) == {'structure_001.cif', 'structure_001.cif.json'}
            assert b'cod:123' in archive.read('structure_001.cif.json')
        user.user_id = 'bob'
        assert client.get(job).status_code == 404
        assert client.post(job + '/export', json={'keys': ['cod:123']}).status_code == 404
