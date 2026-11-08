"""Local blind listening desk; no model imports, GPU work, or answer-key access."""
from __future__ import annotations

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import secrets
import threading
from urllib.parse import urlsplit
import webbrowser


class ListeningPanel:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        if self.directory.name != 'blind':
            self.directory /= 'blind'
        self.path = self.directory / 'scores.csv'
        with self.path.open(newline='', encoding='utf-8') as handle:
            reader = csv.DictReader(handle)
            self.fields = reader.fieldnames
            self.rows = list(reader)
        required = {'pair', 'clip', 'seed', 'preferred_A_B_tie', 'A_musical_0_4', 'B_musical_0_4'}
        if not self.fields or not required.issubset(self.fields) or not self.rows:
            raise ValueError('Choose a paired blind comparison with scores.csv')
        if len({r['pair'] for r in self.rows}) != len(self.rows):
            raise ValueError('Duplicate pair identifiers')
        for row in self.rows:
            if not re.fullmatch(r'\d+', row['pair']):
                raise ValueError('Invalid pair identifier')
            for suffix in ('A_full', 'B_full', 'A_tail', 'B_tail', 'pair'):
                if not (self.directory / f"{row['pair']}_{suffix}.wav").is_file():
                    raise ValueError(f"Missing audio for pair {row['pair']}")
        info_path = self.directory / 'panel.json'
        self.info = json.loads(info_path.read_text(encoding='utf-8')) if info_path.exists() else {}
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(32)

    def snapshot(self):
        with self.lock:
            return {'rows': [dict(r) for r in self.rows], 'token': self.token, 'info': self.info}

    def save(self, pair, values):
        editable = set(self.fields) - {'pair', 'clip', 'seed'}
        if set(values) - editable:
            raise ValueError('Unknown score field')
        clean = {}
        for key, value in values.items():
            if not isinstance(value, str) or len(value) > 10000:
                raise ValueError('Invalid score value')
            allowed = None
            if key.endswith('_0_4'):
                allowed = {'', '0', '1', '2', '3', '4'}
            elif key == 'preferred_A_B_tie':
                allowed = {'', 'A', 'B', 'tie'}
            elif key == 'boundary_event_A_B_both_neither':
                allowed = {'', 'A', 'B', 'both', 'neither'}
            if allowed is not None and value not in allowed:
                raise ValueError('Score outside permitted range')
            clean[key] = value
        with self.lock:
            updated = [dict(r) for r in self.rows]
            row = next((r for r in updated if r['pair'] == pair), None)
            if row is None:
                raise ValueError('Unknown pair')
            row.update(clean)
            output = io.StringIO(newline='')
            writer = csv.DictWriter(output, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(updated)
            temporary = self.path.with_suffix('.csv.tmp')
            temporary.write_text(output.getvalue(), encoding='utf-8', newline='')
            temporary.replace(self.path)
            self.rows = updated


def make_server(panel, port=7861):
    html = Path(__file__).with_name('listening_ui.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, kind):
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/':
                return self.reply(200, html, 'text/html; charset=utf-8')
            if path == '/api/panel':
                return self.reply(200, json.dumps(panel.snapshot()).encode(), 'application/json')
            if path == '/scores.csv':
                with panel.lock:
                    data = panel.path.read_bytes()
                return self.reply(200, data, 'text/csv; charset=utf-8')
            match = re.fullmatch(r'/audio/(\d+)_(A_full|B_full|A_tail|B_tail|pair)\.wav', path)
            if match and any(r['pair'] == match[1] for r in panel.rows):
                return self.reply(200, (panel.directory / Path(path).name).read_bytes(), 'audio/wav')
            self.reply(404, b'Not found', 'text/plain')

        def do_POST(self):
            if self.path != '/api/score':
                return self.reply(404, b'Not found', 'text/plain')
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 50000:
                    raise ValueError('Invalid request size')
                payload = json.loads(self.rfile.read(length))
                if payload.get('token') != panel.token:
                    return self.reply(403, b'Forbidden', 'text/plain')
                panel.save(payload['pair'], payload['values'])
                self.reply(200, b'{"saved":true}', 'application/json')
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, str(exc).encode(), 'text/plain')
            except OSError:
                self.reply(500, b'Could not save scores. Check file permissions and retry.', 'text/plain')

        def log_message(self, *args):
            pass
    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', default='runs/ar_guided_phase1_pairs_5000')
    parser.add_argument('--port', type=int, default=7861)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    panel = ListeningPanel(args.panel)
    server = make_server(panel, args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'Listening desk: {url}\nScores: {panel.path}\nCtrl+C to close. No GPU or model is loaded.', flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
