"""The per-book Qwen3-TTS cast in the web UI: who speaks with which designed voice.

The cast lives in <job>/out/book.cast.json (see tts_qwen.Cast) and the reference clips in
<job>/out/book.voices/. The UI lists every speaker name found in the annotations; each one either
has its own voice (a description + seed), speaks with an existing character's voice (merging
duplicates such as "Lord Roquat" into "Roquat"), uses the narrator or the "other characters" voice
(for names that aren't real characters), or is undecided (the next run decides). Previews play the
same neutral reference clip the run clones from, creating it with VoiceDesign if needed.

Any voice can instead come from a recording the user uploads (set_recording): converted to 24 kHz
mono WAV in <book>.voices/recordings/<content hash>.wav, with its transcript. It is then the
reference clip for every emotion, and no voice is designed for it.
"""
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

from vibetome import emotion, tts_qwen
from vibetome.web import annotation_edits as ae


def cast_file(job_dir):
    return Path(job_dir) / 'out' / 'book.cast.json'


def voices_dir(job_dir):
    return Path(job_dir) / 'out' / 'book.voices'


def _speakers(job_dir):
    store = ae.open_store(job_dir)
    return tts_qwen.book_speakers(store) if store else []


def _bank(job_dir, cast, emotion_map=None):
    emap = emotion.EmotionMap.load(emotion_map if emotion_map and Path(emotion_map).exists() else None)
    return tts_qwen.VoiceBank(voices_dir(job_dir), cast, tts_qwen.qwen_settings(emap))


def _voice_view(cast, bank, role):
    v = cast.voice(role)
    rec = v.get('recording')
    return {'description': v['description'], 'seed': v['seed'], 'speed': cast.speed(role),
            'has_clip': bank.path(role, 'neutral').exists(),
            'recording': {'label': rec.get('label'), 'seconds': rec.get('seconds'), 'text': rec.get('text') or '',
                          'present': bank.path(role, 'neutral').exists()} if rec else None}


def view(job_dir, emotion_map=None):
    cast = tts_qwen.load_cast(cast_file(job_dir))
    bank = _bank(job_dir, cast, emotion_map)
    speakers = _speakers(job_dir)
    listed = {n.lower() for n, _, _ in speakers}
    rows = []
    for name, lines, sample in speakers + [(n, 0, '') for n in cast.characters if n.lower() not in listed]:
        own = next((c for c in cast.characters if c.lower() == name.lower()), None)
        row = {'name': name, 'lines': lines, 'sample': sample}
        if own:
            c = cast.characters[own]
            row.update({'as': 'own', 'source': c.get('source'), 'gender': c.get('gender'), 'age': c.get('age'),
                        'described_from': c.get('described_from'),
                        **_voice_view(cast, bank, own)})
        else:
            row['as'] = cast.map.get(next((n for n in cast.map if n.lower() == name.lower()), None))
        rows.append(row)
    merged = {}
    for name, target in cast.map.items():
        if target in cast.characters:
            merged.setdefault(target, []).append(name)
    for row in rows:
        if row['as'] == 'own':
            row['merged'] = merged.get(row['name'], [])
    return {'accent': cast.accent, 'narrator': _voice_view(cast, bank, tts_qwen.NARRATOR),
            'other': _voice_view(cast, bank, tts_qwen.OTHER), 'characters': sorted(cast.characters),
            'speakers': rows, 'saved': cast_file(job_dir).exists(), 'annotated': ae.sidecar_path(job_dir).exists()}


def save(job_dir, accent=None, narrator=None, other=None, speakers=None, emotion_map=None):
    """narrator / other: {'description'?, 'reseed'?, 'speed'?, 'recording_text'?}. speakers: {name: {'as'?,
    'description'?, 'reseed'?, 'speed'?, 'recording_text'?}} where 'as' is 'own', a character name,
    '@narrator', '@other' or None (undecided). A speed re-voices the voice's lines, not its clips."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    if accent is not None:
        data = cast.to_json()
        data['accent'] = ' '.join(str(accent).split())[:120] or tts_qwen.DEFAULT_ACCENT
        cast = tts_qwen.Cast(data)
    for role, op in ((tts_qwen.NARRATOR, narrator), (tts_qwen.OTHER, other)):
        if op:
            if op.get('description') is not None or op.get('reseed') or op.get('speed') is not None:
                cast = cast.update_voice(role, op.get('description'), bool(op.get('reseed')), op.get('speed'))
            if op.get('recording_text') is not None:
                cast = cast.set_recording_text(role, op['recording_text'])
    for name, op in (speakers or {}).items():
        name = str(name).strip()
        if not name or not isinstance(op, dict):
            continue
        if 'as' in op:
            cast = cast.set_role(name, op['as'], op.get('description'))
        own = next((c for c in cast.characters if c.lower() == name.lower()), None)
        changes = op.get('description') is not None or op.get('reseed') or op.get('speed') is not None
        if own and changes:
            cast = cast.update_voice(own, op.get('description'), bool(op.get('reseed')), op.get('speed'))
        elif changes:
            raise ValueError(f'{name} has no voice of its own to change')
        if op.get('recording_text') is not None:
            if not own:
                raise ValueError(f'{name} has no voice of its own')
            cast = cast.set_recording_text(own, op['recording_text'])
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def suggest(job_dir, llm, emotion_map=None):
    """Decide undecided speakers with the LLM: merge names of one character, send non-characters to
    the "other characters" voice, and describe each new character's voice."""
    path = cast_file(job_dir)
    llm.check()
    store = ae.open_store(job_dir)
    cast = tts_qwen.suggest_cast(tts_qwen.load_cast(path), _speakers(job_dir), llm, store=store)
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def describe(job_dir, name, llm, emotion_map=None):
    """Rewrite one character's voice description from what the book says about them (and their
    lines). Its voice changes, so its clips are made again and its chapters re-voiced next run."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    own = next((c for c in cast.characters if c.lower() == str(name).strip().lower()), None)
    if not own:
        raise ValueError(f'{name} has no voice of its own to describe')
    store = ae.open_store(job_dir)
    if store is None:
        raise ValueError('This book has no annotations to describe characters from')
    llm.check()
    before = cast.characters[own]['description']
    cast = tts_qwen.describe_characters(cast, [own], store, llm)
    if cast.characters[own]['description'] == before:
        raise ValueError('The LLM did not return a new description; try again')
    cast.characters[own]['source'] = 'auto'
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def preview_clip(job_dir, name, emotion_name, designer_factory, emotion_map=None):
    """The reference clip for a speaker (or '@narrator' / '@other') and emotion, creating it if
    needed, at the voice's speed. Returns its path. Undecided names preview the "other characters"
    voice. A clip at another speed is a copy in the voices folder's previews/ (the real run changes
    the pace per line: OmniVoice itself, Qwen the same way as this)."""
    cast = tts_qwen.load_cast(cast_file(job_dir))
    role = name if name in (tts_qwen.NARRATOR, tts_qwen.OTHER) else cast.resolve(name)
    emo = emotion_name if emotion_name in tts_qwen.REFERENCE_LINES else 'neutral'
    bank = _bank(job_dir, cast, emotion_map)
    path = bank.path(role, emo)
    if not path.exists():
        bank.make(designer_factory(), role, emo)
    speed = cast.speed(role)
    if speed == 1.0:
        return path
    faster = voices_dir(job_dir) / 'previews' / f'{cast.voice_id(role)}-{emo}-{speed:.2f}.wav'
    if not faster.exists():
        import soundfile
        audio, sr = soundfile.read(str(path), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        faster.parent.mkdir(parents=True, exist_ok=True)
        tmp = faster.with_suffix('.tmp.wav')
        soundfile.write(str(tmp), tts_qwen.change_speed(audio, sr, speed), sr)
        tmp.replace(faster)
    return faster


MIN_RECORDING_SECONDS, MAX_RECORDING_SECONDS = 2.0, 30.0


def _role(cast, name):
    """'@narrator' / '@other', or the character with its own voice called `name`."""
    if name in (tts_qwen.NARRATOR, tts_qwen.OTHER):
        return name
    own = next((c for c in cast.characters if c.lower() == str(name).strip().lower()), None)
    if not own:
        raise ValueError(f'{name} has no voice of its own: choose "Own voice" first')
    return own


def convert_recording(data, suffix=''):
    """Any audio file ffmpeg reads -> (24 kHz mono 16-bit WAV bytes, seconds)."""
    import soundfile
    if not shutil.which('ffmpeg'):
        raise ValueError('ffmpeg is needed to read recordings')
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / f'in{suffix[-8:]}', Path(tmp) / 'out.wav'
        src.write_bytes(data)
        proc = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-ac', '1', '-ar', str(tts_qwen.SAMPLE_RATE),
                               '-c:a', 'pcm_s16le', str(dst)], capture_output=True, text=True)
        if proc.returncode != 0 or not dst.exists():
            raise ValueError('That file could not be read as audio')
        info = soundfile.info(str(dst))
        return dst.read_bytes(), info.frames / info.samplerate


def set_recording(job_dir, name, data, filename='', text=None, emotion_map=None):
    """Make a voice ('@narrator', '@other' or a character with its own voice) come from a recording."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    role = _role(cast, name)
    wav, seconds = convert_recording(data, Path(filename or '').suffix)
    if seconds < MIN_RECORDING_SECONDS:
        raise ValueError(f'The recording is only {seconds:.1f} s; use 5 to 20 seconds of clear speech')
    if seconds > MAX_RECORDING_SECONDS:
        raise ValueError(f'The recording is {seconds:.0f} s; cut it to 5-20 seconds of clear speech '
                         f'(at most {MAX_RECORDING_SECONDS:.0f}), so the transcript can match it exactly')
    file = hashlib.sha1(wav).hexdigest()[:16] + '.wav'
    bank = _bank(job_dir, cast, emotion_map)
    bank.recordings.mkdir(parents=True, exist_ok=True)
    (bank.recordings / file).write_bytes(wav)
    old = cast.recording(role)
    keep_text = old.get('text') if old and text is None and old.get('file') == file else None
    rec = {'file': file, 'label': Path(filename or 'recording').name[:120], 'seconds': round(seconds, 1),
           'text': ' '.join(str(text if text is not None else keep_text or '').split())[:tts_qwen.MAX_RECORDING_TEXT]}
    cast = cast.set_recording(role, rec)
    tts_qwen.save_cast(path, cast)
    _drop_unused_recordings(job_dir, cast)
    return view(job_dir, emotion_map)


def remove_recording(job_dir, name, emotion_map=None):
    """Back to the voice's description."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    role = _role(cast, name)
    cast = cast.set_recording(role, None)
    tts_qwen.save_cast(path, cast)
    _drop_unused_recordings(job_dir, cast)
    return view(job_dir, emotion_map)


def _drop_unused_recordings(job_dir, cast):
    used = {(cast.recording(r) or {}).get('file') for r in [tts_qwen.NARRATOR, tts_qwen.OTHER, *cast.characters]}
    folder = voices_dir(job_dir) / 'recordings'
    for f in folder.glob('*.wav') if folder.exists() else []:
        if f.name not in used:
            f.unlink()
