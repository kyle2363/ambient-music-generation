import csv
import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from src.listening_gui import ListeningPanel, make_server


def fixture_panel(tmp_path):
    directory = tmp_path/'blind'
    directory.mkdir()
    (directory/'scores.csv').write_text('pair,clip,seed,preferred_A_B_tie,A_musical_0_4,B_musical_0_4,notes\n01,0,42,,,,\n')
    for suffix in ('A_full', 'B_full', 'A_tail', 'B_tail', 'pair'):
        (directory/f'01_{suffix}.wav').write_bytes(b'fixture audio')
    (tmp_path/'answer_key.json').write_text('SECRET IDENTITY')
    return ListeningPanel(tmp_path)


def test_save_resume_preserves_descriptors_and_csv_notes(tmp_path, monkeypatch):
    panel = fixture_panel(tmp_path)
    panel.save('01', {'preferred_A_B_tie': 'B', 'A_musical_0_4': '1', 'B_musical_0_4': '3', 'notes': 'pulse, then\na swell'})
    loaded = ListeningPanel(tmp_path)
    assert loaded.rows[0]['notes'] == 'pulse, then\na swell'
    assert loaded.rows[0]['seed'] == '42'
    before = panel.path.read_bytes()
    def fail(*args):
        raise PermissionError('fixture locked destination')
    monkeypatch.setattr(Path, 'replace', fail)
    with pytest.raises(PermissionError):
        panel.save('01', {'preferred_A_B_tie': 'A'})
    assert panel.path.read_bytes() == before
    assert panel.rows[0]['preferred_A_B_tie'] == 'B'


def test_panel_rejects_malformed_ratings_and_identity_edits(tmp_path):
    panel = fixture_panel(tmp_path)
    for values in ({'clip': '9'}, {'preferred_A_B_tie': 'candidate'}, {'A_musical_0_4': '5'}):
        with pytest.raises(ValueError):
            panel.save('01', values)
    with pytest.raises(ValueError):
        panel.save('99', {'notes': 'wrong pair'})


def test_http_serves_only_blind_audio_and_saves_authenticated_scores(tmp_path):
    panel = fixture_panel(tmp_path)
    server = make_server(panel, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f'http://127.0.0.1:{server.server_port}'
    try:
        snapshot = json.load(urlopen(url+'/api/panel'))
        assert 'SECRET' not in json.dumps(snapshot)
        assert urlopen(url+'/audio/01_A_full.wav').read() == b'fixture audio'
        for path in ('/answer_key.json', '/audio/../answer_key.json', '/audio/99_A_full.wav'):
            with pytest.raises(HTTPError) as error:
                urlopen(url+path)
            assert error.value.code == 404
        payload = {'pair': '01', 'values': {'preferred_A_B_tie': 'A'}, 'token': 'wrong'}
        with pytest.raises(HTTPError) as error:
            urlopen(Request(url+'/api/score', data=json.dumps(payload).encode(), method='POST'))
        assert error.value.code == 403
        payload['token'] = snapshot['token']
        assert json.load(urlopen(Request(url+'/api/score', data=json.dumps(payload).encode(), method='POST')))['saved']
        assert ListeningPanel(tmp_path).rows[0]['preferred_A_B_tie'] == 'A'
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
