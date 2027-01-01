"""OmniVoice engine (vibetome/tts_omnivoice.py) against a fake omnivoice-server on localhost.
Qwen3-TTS VoiceDesign and the aligner are faked. Run from test/: python -m unittest test_omnivoice"""
import email.parser
import email.policy
import io
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile

from vibetome import tts_omnivoice, tts_qwen
from test_qwen import FIXTURES, SR, FakeAligner, FakeQwen, build  # noqa: E402
from test_emotion import FakeEngine  # noqa: E402


class FakeServer:
    """omnivoice-server's /health and /v1/audio/speech/clone. A cloned line is 40 ms per character;
    text containing "drone" comes back flagged as no speech unless the seed was bumped."""

    def __init__(self, ready=True, key=None, delay=0.0):
        self.calls, self.active, self.peak, self.ready, self.key, self.delay = [], 0, 0, ready, key, delay
        lock, outer = threading.Lock(), self

        class H(BaseHTTPRequestHandler):
            log_message = lambda *a: None

            def reply(self, status, body, ctype='application/json', headers=None):
                self.send_response(status)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def authorized(self):
                return not outer.key or self.headers.get('Authorization') == f'Bearer {outer.key}'

            def do_GET(self):
                if not self.authorized():
                    return self.reply(401, b'{"detail":"bad key"}')
                if self.path == '/health':
                    if not outer.ready:
                        return self.reply(503, json.dumps({'status': 'starting', 'ready': False}).encode())
                    return self.reply(200, json.dumps({'status': 'healthy', 'ready': True,
                                                       'model_id': 'k2-fsa/OmniVoice'}).encode())
                self.reply(404, b'{}')

            def do_POST(self):
                if not self.authorized():
                    return self.reply(401, b'{"detail":"bad key"}')
                raw = self.rfile.read(int(self.headers['Content-Length']))
                msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                    f'Content-Type: {self.headers["Content-Type"]}\r\n\r\n'.encode() + raw)
                form = {p.get_param('name', header='content-disposition'): p.get_content() for p in msg.iter_parts()}
                with lock:
                    outer.active += 1
                    outer.peak = max(outer.peak, outer.active)
                    outer.calls.append(form)
                time.sleep(outer.delay)
                with lock:
                    outer.active -= 1
                text = form['text']
                buf = io.BytesIO()
                soundfile.write(buf, np.full(int(SR * 0.04 * len(text)), 0.1, dtype=np.float32), SR, format='WAV')
                if 'glitch' in text and int(form.get('seed', 0)) < 1234 + text.count('glitch'):
                    return self.reply(500, b'Internal Server Error', 'text/plain')  # fails n times
                drone = 'drone' in text and form.get('seed') == '1234'
                self.reply(200, buf.getvalue(), 'audio/wav', {'X-No-Speech-Detected': 'true'} if drone else None)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), H)
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.srv = FakeServer(delay=0.05)
        self.addCleanup(self.srv.close)

    def test_lines_are_cloned_in_parallel_in_order(self):
        client = tts_omnivoice.OmniVoice(self.srv.url, parallel=3, language='en-US')
        self.assertEqual(client.health()['model_id'], 'k2-fsa/OmniVoice')
        prompt = client.clone_prompt(np.zeros(SR, dtype=np.float32), SR, 'The reference line.')
        texts = ['a' * n for n in (10, 30, 5, 20, 15, 25)]
        done = []
        audio = client.clone([(t, prompt) for t in texts], on_batch=done.append)
        self.assertEqual([len(a) for a in audio], [int(SR * 0.04 * len(t)) for t in texts])  # order kept
        self.assertEqual(sorted(done), sorted(len(t) for t in texts))
        self.assertEqual(self.srv.peak, 3)
        form = self.srv.calls[0]
        self.assertEqual((form['ref_text'], form['language'], form['seed'], form['response_format']),
                         ('The reference line.', 'en', '1234', 'wav'))
        self.assertTrue(form['ref_audio'].startswith(b'RIFF'))  # the clip goes along as WAV

    def test_no_speech_is_retried_with_another_seed(self):
        client = tts_omnivoice.OmniVoice(self.srv.url)
        prompt = client.clone_prompt(np.zeros(SR, dtype=np.float32), SR, 'Ref.')
        client.clone_line('a drone line', prompt)
        self.assertEqual([c['seed'] for c in self.srv.calls], ['1234', '1235'])

    def test_speed_is_sent_only_when_not_1(self):
        client = tts_omnivoice.OmniVoice(self.srv.url)
        self.assertTrue(client.native_speed)
        prompt = client.clone_prompt(np.zeros(SR, dtype=np.float32), SR, 'Ref.')
        client.clone([('plain line', prompt), ('slow line', prompt, 0.85), ('as is', prompt, 1.0)])
        speeds = {c['text']: c.get('speed') for c in self.srv.calls}
        self.assertEqual(speeds, {'plain line': None, 'slow line': '0.85', 'as is': None})

    def test_server_errors_are_retried_with_another_seed(self):
        client = tts_omnivoice.OmniVoice(self.srv.url)
        prompt = client.clone_prompt(np.zeros(SR, dtype=np.float32), SR, 'Ref.')
        audio = client.clone_line('one glitch', prompt)  # a 500 once, then fine
        self.assertEqual(len(audio), int(SR * 0.04 * len('one glitch')))
        self.assertEqual([c['seed'] for c in self.srv.calls], ['1234', '1235'])
        self.srv.calls.clear()
        with self.assertRaisesRegex(tts_omnivoice.OmniVoiceError, '500'):  # keeps failing: the run stops
            client.clone_line('glitch glitch glitch glitch glitch', prompt)
        self.assertEqual(len(self.srv.calls), 1 + client.ERROR_RETRIES)

    def test_addresses_keys_and_unreachable_servers(self):
        self.assertEqual(tts_omnivoice.OmniVoice('192.168.1.236:8880').url, 'http://192.168.1.236:8880')
        with self.assertRaisesRegex(tts_omnivoice.OmniVoiceError, 'Could not reach'):
            tts_omnivoice.OmniVoice('http://127.0.0.1:9').health()
        keyed = FakeServer(key='s3cret')
        self.addCleanup(keyed.close)
        with self.assertRaisesRegex(tts_omnivoice.OmniVoiceError, 'refused the API key'):
            tts_omnivoice.OmniVoice(keyed.url).health()
        self.assertTrue(tts_omnivoice.OmniVoice(keyed.url, api_key='s3cret').health()['ready'])
        loading = FakeServer(ready=False)
        self.addCleanup(loading.close)
        with self.assertRaisesRegex(tts_omnivoice.OmniVoiceError, 'still loading'):
            tts_omnivoice.OmniVoice(loading.url).health()


class SettingsTest(unittest.TestCase):
    def test_omnivoice_connection_settings(self):
        from vibetome.web import settings as cfg
        tmp = Path(tempfile.mkdtemp())
        with mock.patch.dict('os.environ', {'OMNIVOICE_URL': 'http://192.168.1.149:8880'}):
            self.assertEqual(cfg.omnivoice(tmp), {'url': 'http://192.168.1.149:8880', 'api_key': None, 'parallel': None})
            cfg.update(tmp, {'omnivoice': {'url': 'http://192.168.1.236:8880/', 'api_key': 'k', 'parallel': '4'}})
            self.assertEqual(cfg.omnivoice(tmp), {'url': 'http://192.168.1.236:8880', 'api_key': 'k', 'parallel': 4})
        pub = cfg.public(cfg.load(tmp))['omnivoice']
        self.assertEqual(pub, {'url': 'http://192.168.1.236:8880', 'parallel': 4, 'api_key_set': True})
        with self.assertRaises(ValueError):
            cfg.update(tmp, {'omnivoice': {'parallel': 'lots'}})


class CoreOmniVoiceTest(unittest.TestCase):
    def test_end_to_end_with_readalong(self):
        from vibetome import core
        srv = FakeServer()
        self.addCleanup(srv.close)
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        out = tmp / 'out'
        fake, kinds = FakeQwen(), []

        def shared(device, kind, language):
            kinds.append(kind)
            return fake
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared), \
                mock.patch.object(tts_qwen, 'release'), \
                mock.patch.object(core, 'load_aligner', return_value=FakeAligner()):
            run = lambda engine, url=srv.url: core.main(
                str(book), 'af_heart', False, 1.0, str(out), annotate=True, llm_engine=FakeEngine(), readalong='word',
                engine=engine, chapter_numbers=[2], omnivoice={'url': url, 'parallel': 2})
            run('omnivoice')
            self.assertEqual(kinds, ['design'])  # clips designed here; Qwen3-TTS Base never loads
            self.assertTrue(srv.calls and not fake.clones)
            self.assertTrue((out / 'story.m4b').exists() and (out / 'story_readalong.epub').exists())
            omni = list(out.glob('*.omni.wav'))
            self.assertEqual(len(omni), 1)
            self.assertTrue(omni[0].with_suffix('.fingerprint').read_text().startswith('qwen2:'))
            # the reference clip's transcript goes with it
            self.assertTrue(all(c['ref_text'] in tts_qwen.REFERENCE_LINES.values() for c in srv.calls))
            n = len(srv.calls)
            run('omnivoice', url=srv.url + '/')  # nothing changed, even the address spelling: no new lines
            self.assertEqual(len(srv.calls), n)
            run('qwen')  # the other engine keeps its own files: both versions stay
            self.assertEqual((len(list(out.glob('*.omni.wav'))), len(list(out.glob('*.qwen.wav')))), (1, 1))
            self.assertTrue(fake.clones)

    def test_unreachable_server_fails_before_any_design(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        fake = FakeQwen()
        with mock.patch.object(tts_qwen, 'shared_model', return_value=fake):
            with self.assertRaisesRegex(tts_omnivoice.OmniVoiceError, 'Could not reach OmniVoice'):
                core.main(str(book), 'af_heart', False, 1.0, str(tmp / 'out'), engine='omnivoice', chapter_numbers=[2],
                          omnivoice={'url': 'http://127.0.0.1:9'})
        self.assertEqual(fake.designs, [])


if __name__ == '__main__':
    unittest.main()
