"""Voices cloned from the user's own recordings (tts_qwen.Cast / VoiceBank, web/cast_edits.py).
Qwen and OmniVoice are faked. Run from test/: python -m unittest test_recordings"""
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile

from vibetome import tts_omnivoice, tts_qwen
from vibetome.web import cast_edits
from test_qwen import FIXTURES, SR, FakeQwen, build  # noqa: E402
from test_emotion import FakeEngine  # noqa: E402
from test_omnivoice import FakeServer  # noqa: E402

N, O = tts_qwen.NARRATOR, tts_qwen.OTHER


def tone(seconds, sr=44100, channels=2):
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    a = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.stack([a] * channels, axis=1) if channels > 1 else a, sr


def wav_bytes(seconds, sr=44100, channels=2, fmt='WAV'):
    a, sr = tone(seconds, sr, channels)
    buf = io.BytesIO()
    soundfile.write(buf, a, sr, format=fmt)
    return buf.getvalue()


REC = {'file': '0123456789abcdef.wav', 'label': 'me.wav', 'seconds': 8.0, 'text': 'Hello there, this is me.'}


class CastRecordingTest(unittest.TestCase):
    def test_recording_replaces_the_designed_voice(self):
        cast = tts_qwen.Cast({'version': 2, 'characters': {'Mara': {'description': 'A girl.', 'seed': 3}}})
        designed = cast.voice_id('Mara')
        rec = cast.set_recording('Mara', REC)
        self.assertTrue(rec.voice_id('Mara').startswith('rec-'))
        self.assertNotEqual(rec.set_recording_text('Mara', 'Other words.').voice_id('Mara'), rec.voice_id('Mara'))
        self.assertEqual(rec.voice('Mara')['description'], 'A girl.')  # kept for going back
        self.assertEqual(rec.set_recording('Mara', None).voice_id('Mara'), designed)
        narr = cast.set_recording(N, REC)
        again = tts_qwen.Cast(json.loads(json.dumps(narr.to_json())))  # saved and loaded
        self.assertEqual(again.recording(N)['text'], 'Hello there, this is me.')
        self.assertEqual(again.voice_id(N), narr.voice_id(N))
        bad = tts_qwen.Cast({'version': 2, 'narrator': {'description': 'X.', 'seed': 1,
                                                        'recording': {'file': '../../etc/passwd'}}})
        self.assertIsNone(bad.recording(N))  # only content-hash file names are accepted
        with self.assertRaises(ValueError):
            cast.set_recording('Mara', {'file': 'x/y.wav'})

    def test_bank_uses_the_recording_for_every_emotion(self):
        tmp = Path(tempfile.mkdtemp())
        cast = tts_qwen.Cast({'version': 2}).set_recording(N, REC)
        bank = tts_qwen.VoiceBank(tmp, cast, {})
        bank.recordings.mkdir(parents=True)
        soundfile.write(bank.path(N, 'neutral'), np.zeros(SR, dtype=np.float32), SR)
        self.assertEqual(bank.path(N, 'angry'), bank.path(N, 'neutral'))
        self.assertEqual(bank.missing({(N, 'neutral'), (N, 'angry'), (O, 'neutral')}), [(O, 'neutral')])
        fake = FakeQwen()
        bank.prompt(fake, N, 'angry')
        self.assertEqual(fake.prompts, ['Hello there, this is me.'])  # the transcript, not a reference line
        no_text = tts_qwen.VoiceBank(tmp, cast.set_recording_text(N, ''), {})
        no_text.prompt(fake, N, 'neutral')
        self.assertEqual(fake.prompts[-1], '')
        (bank.recordings / REC['file']).unlink()
        with self.assertRaisesRegex(ValueError, 'upload it again'):
            bank.make(fake, N, 'neutral')  # never designed over a missing recording


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.job = Path(tempfile.mkdtemp())
        (self.job / 'out').mkdir()
        tts_qwen.save_cast(cast_edits.cast_file(self.job),
                           tts_qwen.Cast({'version': 2, 'characters': {'Mara': {'description': 'A girl.', 'seed': 3}}}))

    def test_upload_convert_transcribe_and_remove(self):
        view = cast_edits.set_recording(self.job, 'Mara', wav_bytes(6.5), 'take 1.wav')
        row = next(r for r in view['speakers'] if r['name'] == 'Mara')
        self.assertEqual((row['recording']['label'], row['recording']['seconds'], row['recording']['text'],
                          row['recording']['present']), ('take 1.wav', 6.5, '', True))
        cast = tts_qwen.load_cast(cast_edits.cast_file(self.job))
        path = cast_edits.voices_dir(self.job) / 'recordings' / cast.recording('Mara')['file']
        info = soundfile.info(str(path))
        self.assertEqual((info.samplerate, info.channels), (SR, 1))  # converted to the engines' format
        cast_edits.save(self.job, speakers={'Mara': {'recording_text': '  It was  me. '}})
        self.assertEqual(tts_qwen.load_cast(cast_edits.cast_file(self.job)).recording('Mara')['text'], 'It was me.')
        clip = cast_edits.preview_clip(self.job, 'Mara', 'angry', designer_factory=lambda: self.fail('designed'))
        self.assertEqual(clip, path)  # ▶ plays the recording; nothing is designed
        cast_edits.set_recording(self.job, N, wav_bytes(4, sr=22050, channels=1, fmt='FLAC'), 'n.flac', text='Narrating.')
        self.assertEqual(tts_qwen.load_cast(cast_edits.cast_file(self.job)).recording(N)['text'], 'Narrating.')
        view = cast_edits.remove_recording(self.job, 'Mara')
        self.assertIsNone(next(r for r in view['speakers'] if r['name'] == 'Mara')['recording'])
        self.assertFalse(path.exists())  # no longer used: deleted
        self.assertIsNotNone(view['narrator']['recording'])

    def test_rejected_recordings(self):
        with self.assertRaisesRegex(ValueError, 'only 1.0 s'):
            cast_edits.set_recording(self.job, 'Mara', wav_bytes(1.0), 'short.wav')
        with self.assertRaisesRegex(ValueError, 'cut it'):
            cast_edits.set_recording(self.job, 'Mara', wav_bytes(31, sr=8000, channels=1), 'long.wav')
        with self.assertRaisesRegex(ValueError, 'could not be read'):
            cast_edits.set_recording(self.job, 'Mara', b'not audio at all', 'x.mp3')
        with self.assertRaisesRegex(ValueError, 'no voice of its own'):
            cast_edits.set_recording(self.job, 'Nobody', wav_bytes(5), 'x.wav')


class CoreRecordingTest(unittest.TestCase):
    def test_recorded_narrator_on_qwen_and_omnivoice(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        out = tmp / 'out'
        out.mkdir()
        job = tmp / 'job'
        (job / 'out').mkdir(parents=True)
        # the narrator and the other-characters voice both recorded: nothing to design without annotation
        cast_edits.set_recording(job, N, wav_bytes(5), 'n.wav', text='This is the narrator speaking.')
        cast_edits.set_recording(job, O, wav_bytes(5, sr=48000), 'o.wav', text='')
        cast_path = cast_edits.cast_file(job)
        fake, kinds = FakeQwen(), []

        def shared(device, kind, language):
            kinds.append(kind)
            return fake
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared), mock.patch.object(tts_qwen, 'release'):
            core.main(str(book), 'af_heart', False, 1.0, str(out), engine='qwen', chapter_numbers=[2],
                      cast_path=cast_path)
        self.assertEqual(kinds, ['base'])  # VoiceDesign never loaded
        self.assertIn('This is the narrator speaking.', fake.prompts)
        srv = FakeServer()
        self.addCleanup(srv.close)
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared):
            core.main(str(book), 'af_heart', False, 1.0, str(out), engine='omnivoice', chapter_numbers=[2],
                      cast_path=cast_path, omnivoice={'url': srv.url})
        self.assertTrue(srv.calls)
        # dialogue uses the other-characters recording, which has no transcript: sent without one
        self.assertEqual({c.get('ref_text') for c in srv.calls}, {'This is the narrator speaking.', None})


if __name__ == '__main__':
    unittest.main()
