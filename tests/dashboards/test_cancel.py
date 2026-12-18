"""Exercise real subprocess cancellation and SQLite ownership without a network."""

# ruff: noqa: PLR2004
import sys
import time
from contextlib import closing

from fastapi import HTTPException

from nomad_tem_crystallography.dashboards import database as db


def _until(check):
    for _ in range(150):
        if check():
            return
        time.sleep(.04)
    raise AssertionError('Job did not reach expected state')


def test_cancel_and_restart(tmp_path, monkeypatch):
    monkeypatch.setenv('TEM_CATALOG_CACHE_DIR', str(tmp_path))
    real = db.subprocess.Popen
    processes = []

    def launch(args, **kwargs):
        proc = real([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(db.subprocess, 'Popen', launch)
    with closing(db._connect()) as conn, conn:
        conn.execute("INSERT INTO jobs VALUES('old','alice','search','running',?,NULL,NULL)",
                     (time.time(),))
    assert not db._active('alice')
    for count in (1, 2):
        job = db._submit('alice', 'search', {})['job_id']
        _until(lambda: len(processes) == count)
        assert db._active('alice')['job_id'] == job
        try:
            db._cancel('bob', job)
        except HTTPException as error:
            assert error.status_code == 404
        else:
            raise AssertionError('Cross-owner cancellation allowed')
        assert db._status('alice', job)['state'] == 'running'
        db._cancel('alice', job)
        _until(lambda: db._status('alice', job)['state'] == 'cancelled')
        assert processes[-1].poll() is not None
        assert not db._active('alice')
