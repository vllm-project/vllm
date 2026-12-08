import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import portable_quality_bench as bench


class Handler(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.requests.append((self.path, dict(self.headers), payload))
        body = json.dumps({'choices': [{'message': {'content': '42'}, 'finish_reason': 'stop'}],
                           'usage': {'completion_tokens': 1}}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class RunnerTests(unittest.TestCase):
    def test_mock_endpoint_and_probe(self):
        server = HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tasks = [{'cat': 'arith', 'prompt': '6*7?', 'oracle': '42'}]
            result = bench.run(f'http://127.0.0.1:{server.server_port}', 'test', tasks,
                               'secret', 32, 5, 'off', True)
            self.assertTrue(result[0]['ok'])
            path, headers, payload = Handler.requests[-1]
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual(headers['X-Voltron-Probe'], '1')
            self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})
            self.assertNotIn('secret', json.dumps(result))
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_hash_is_stable_and_sensitive(self):
        tasks = bench.corpus.build_tasks()
        self.assertEqual(len(tasks), 120)
        self.assertEqual(bench.corpus_hash(tasks), bench.corpus_hash(bench.corpus.build_tasks()))
        self.assertNotEqual(bench.corpus_hash(tasks), bench.corpus_hash(tasks[:1]))

    def test_transport_error_is_recorded(self):
        with patch('portable_quality_bench.urllib.request.urlopen', side_effect=TimeoutError()):
            result = bench.run('http://localhost:1', 'm', [{'cat': 'arith', 'prompt': '', 'oracle': '1'}],
                               None, 10, 1, 'default', False)
        self.assertEqual(result[0]['error'], 'TimeoutError')
        self.assertFalse(result[0]['ok'])


if __name__ == '__main__':
    unittest.main()
