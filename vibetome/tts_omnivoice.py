"""OmniVoice (k2-fsa/OmniVoice behind omnivoice-server) as the cloning half of the cast pipeline.

The engine works like Qwen3-TTS (see tts_qwen.py): the book's cast, the reference clips designed
locally by Qwen3-TTS VoiceDesign (one per voice and emotion), the line plan and the word aligner are
all the same. Only the cloning moves to an OmniVoice server, which may run on another machine: each
line is sent to POST /v1/audio/speech/clone with its reference clip and that clip's transcript, and
comes back as 24 kHz WAV. Several lines are in flight at once (`parallel`, match the server's
--max-concurrent). Standard library only.
"""
import http.client
import io
import json
import os
import secrets
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DEFAULT_URL = 'http://localhost:8880'
DEFAULT_PARALLEL = 2
MODEL_KEY = 'omnivoice'  # in chapter fingerprints: moving the server elsewhere re-voices nothing
SAMPLE_RATE = 24000


class OmniVoiceError(RuntimeError):
    pass


def default_url():
    return (os.environ.get('OMNIVOICE_URL') or DEFAULT_URL).rstrip('/')


def _language(language):
    """'en-US' / 'English' -> 'en'."""
    lang = (language or 'en').strip().lower()
    return {'english': 'en', 'chinese': 'zh', 'french': 'fr', 'german': 'de', 'spanish': 'es',
            'italian': 'it', 'japanese': 'ja', 'korean': 'ko', 'portuguese': 'pt',
            'russian': 'ru'}.get(lang, lang.split('-')[0].split('_')[0][:3] or 'en')


class OmniVoice:
    """A client with the cloner interface synthesize_chapter uses: clone_prompt(), clone(),
    sample_rate. seed fixes OmniVoice's sampling so a re-run of a line sounds the same."""

    native_speed = True  # clone() items may carry a speed: OmniVoice changes the pace itself
    ERROR_RETRIES = 3  # a line the server fails on (HTTP 5xx other than 503) is tried this many more times

    def __init__(self, url=None, api_key=None, parallel=None, language='en', timeout=600, seed=1234,
                 num_step=None):
        url = (url or default_url()).strip()
        if '://' not in url:
            url = 'http://' + url  # "192.168.1.236:8880" is fine too
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ('http', 'https') or not parts.netloc:
            raise OmniVoiceError(f'Not an http(s) URL: {url}')
        self.scheme, self.netloc, self.base = parts.scheme, parts.netloc, parts.path.rstrip('/')
        self.url = f'{self.scheme}://{self.netloc}{self.base}'
        self.api_key = (api_key or '').strip() or None
        self.parallel = max(1, min(16, int(parallel or DEFAULT_PARALLEL)))
        self.language = _language(language)
        self.timeout, self.seed, self.num_step = timeout, seed, num_step
        self.sample_rate = SAMPLE_RATE
        self.device = self.url  # shown in logs where a GPU name would be

    # ---------- HTTP ----------

    def _conn(self, timeout):
        cls = http.client.HTTPSConnection if self.scheme == 'https' else http.client.HTTPConnection
        return cls(self.netloc, timeout=timeout)

    def _send(self, method, path, body=None, headers=None, timeout=None):
        conn = self._conn(timeout or self.timeout)
        h = dict(headers or {})
        if self.api_key:
            h['Authorization'] = f'Bearer {self.api_key}'
        try:
            conn.request(method, self.base + path, body=body, headers=h)
            resp = conn.getresponse()
            return resp.status, dict(resp.getheaders()), resp.read()
        except OSError as e:  # refused, unreachable, timed out
            raise OmniVoiceError(f'Could not reach OmniVoice at {self.url}: {e}') from e
        finally:
            conn.close()

    def health(self):
        """The server's /health answer; raises OmniVoiceError when it can't be used yet."""
        status, _, data = self._send('GET', '/health', timeout=10)
        try:
            info = json.loads(data or b'{}')
        except ValueError:
            raise OmniVoiceError(f'{self.url} answered something that is not OmniVoice (HTTP {status})')
        if status == 503:
            raise OmniVoiceError(f'OmniVoice at {self.url} is still loading its model; try again shortly')
        if status in (401, 403):
            raise OmniVoiceError(f'OmniVoice at {self.url} refused the API key')
        if status != 200 or not info.get('ready', True):
            raise OmniVoiceError(f'OmniVoice at {self.url} is not ready (HTTP {status})')
        return info

    # ---------- cloning ----------

    def clone_prompt(self, audio, sr, text):
        """A reference clip packed once as WAV bytes, sent with every line cloned from it."""
        import soundfile
        buf = io.BytesIO()
        soundfile.write(buf, np.asarray(audio, dtype=np.float32), sr, format='WAV', subtype='PCM_16')
        return {'wav': buf.getvalue(), 'text': text}

    def _form(self, text, prompt, seed, speed=1.0):
        boundary = 'vibetome' + secrets.token_hex(12)
        fields = {'text': text, 'response_format': 'wav', 'language': self.language}
        if speed != 1.0:
            fields['speed'] = str(speed)
        if prompt.get('text'):  # a recording without a transcript: OmniVoice works from the audio alone
            fields['ref_text'] = prompt['text']
        if seed is not None:
            fields['seed'] = str(seed)
        if self.num_step:
            fields['num_step'] = str(self.num_step)
        body = b''.join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'.encode()
                        + v.encode('utf-8') + b'\r\n' for k, v in fields.items())
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="ref_audio"; filename="ref.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n').encode() + prompt['wav'] + f'\r\n--{boundary}--\r\n'.encode()
        return body, f'multipart/form-data; boundary={boundary}'

    def clone_line(self, text, prompt, seed=None, speed=1.0):
        """One line as float32 audio at sample_rate. A line that comes back without speech (the
        server flags it) is tried once more with another seed. A server error (OmniVoice sometimes
        fails with a 500 "tensor is empty" on a short line that works on the next try) is tried
        with another seed up to ERROR_RETRIES times before the run stops."""
        import soundfile
        seed = self.seed if seed is None else seed
        attempt = errors = 0
        while True:
            body, ctype = self._form(text, prompt, None if seed is None else seed + attempt, speed)
            for retry in range(3):  # the server answers 503 while it loads or is overloaded
                status, headers, data = self._send('POST', '/v1/audio/speech/clone', body, {'Content-Type': ctype})
                if status != 503:
                    break
                time.sleep(5 * (retry + 1))
            if status in (401, 403):
                raise OmniVoiceError(f'OmniVoice at {self.url} refused the API key')
            if status != 200:
                detail = data[:300].decode('utf-8', 'replace')
                if status >= 500 and errors < self.ERROR_RETRIES:
                    errors += 1
                    attempt += 1
                    print(f'OmniVoice answered {status} for "{text[:60]}…"; trying again with another seed')
                    time.sleep(1)
                    continue
                raise OmniVoiceError(f'OmniVoice answered {status} for the line "{text[:60]}…": {detail}')
            audio, sr = soundfile.read(io.BytesIO(data), dtype='float32')
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != self.sample_rate:
                audio = _resample(audio, sr, self.sample_rate)
            no_speech = {k.lower(): v for k, v in headers.items()}.get('x-no-speech-detected') == 'true'
            if not no_speech or attempt:
                if no_speech:
                    print(f'Warning: OmniVoice found no speech in its audio for "{text[:60]}…"; keeping it')
                return audio.astype(np.float32)
            attempt += 1

    def clone(self, items, on_batch=None, seed=None):
        """items: [(text, clone prompt)] or [(text, clone prompt, speed)]. Returns float32 arrays in
        the same order, `parallel` lines at a time. on_batch(chars) after each line."""
        lock = threading.Lock()

        def one(item):
            text, prompt, speed = (tuple(item) + (1.0,))[:3]
            audio = self.clone_line(text, prompt, seed, speed)
            if on_batch:
                with lock:
                    on_batch(len(text))
            return audio
        if not items:
            return []
        with ThreadPoolExecutor(max_workers=min(self.parallel, len(items))) as pool:
            return list(pool.map(one, items))


def _resample(audio, sr, target):
    n = int(round(len(audio) * target / sr))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
