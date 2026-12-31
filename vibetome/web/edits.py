"""User edits to a book's text: changed paragraphs, paragraphs added to a section, and whole
sections (chapters) the user inserts.

The uploaded book.epub is never modified. Edits live in <job>/edits.json:

    {"chapters": {"<chapter index>": {"name": "<file name>",
                                      "blocks": {"<block index>": "<new text>"},
                                      "added": ["<new paragraph>", ...]}},
     "inserted": [{"id", "index", "title", "before": <chapter index> | null, "deleted": bool}]}

A paragraph is a block element as found by readalong.find_block_elements (the units read-along and
emotion annotation speak). Before a run, build_edited_epub() writes a copy with those blocks'
contents replaced, the added paragraphs appended to their section (so the existing paragraphs keep
their numbers; a section with no text at all can get some this way), and each inserted section added
as a new XHTML file: at the end of the manifest (so every existing section keeps its chapter index),
in the spine before the section it was inserted before, and in the table of contents under its
title (so it becomes an m4b chapter of its own). An inserted section's text is its "added"
paragraphs. Every pipeline (plain, read-along, emotion, Qwen) runs from that copy unchanged. An empty
override removes the paragraph from the narration. Edited paragraphs become plain text, losing
inline formatting such as italics or links.
"""
import html
import json
import os
import posixpath
import secrets
import zipfile
from pathlib import Path
from urllib.parse import quote, unquote

from vibetome import readalong as ra, segmenter as seg, toc

MAX_PARAGRAPH_CHARS = 20000
MAX_ADDED = 200
MAX_TITLE = 200


def edits_path(job_dir):
    return Path(job_dir) / 'edits.json'


def load_edits(job_dir):
    path = edits_path(job_dir)
    if not path.exists():
        return {'chapters': {}, 'inserted': []}
    data = json.loads(path.read_text(encoding='utf-8'))
    data.setdefault('chapters', {})
    data.setdefault('inserted', [])
    return data


def save_edits(job_dir, data):
    data['chapters'] = {k: v for k, v in data['chapters'].items() if v.get('blocks') or v.get('added')}
    path = edits_path(job_dir)
    if not data['chapters'] and not data.get('inserted'):
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def chapter_edits(job_dir, chapter_index):
    return load_edits(job_dir)['chapters'].get(str(chapter_index), {}).get('blocks', {})


def chapter_added(job_dir, chapter_index):
    return list(load_edits(job_dir)['chapters'].get(str(chapter_index), {}).get('added', []))


def inserted_name(insert_id):
    return f'{toc.INSERTED_PREFIX}{insert_id}.xhtml'


def new_insert_id():
    return secrets.token_hex(4)


def inserted_record(data, chapter_index):
    return next((r for r in data.get('inserted', []) if r['index'] == chapter_index and not r.get('deleted')), None)


def original_paragraphs(epub_path, file_name):
    """The section's paragraphs in the original book, as display text (whitespace collapsed).
    An inserted section has none: all its text is added."""
    if toc.is_inserted(file_name):
        return []
    zip_path = ra.chapter_zip_path(epub_path, file_name)
    _, blocks = ra.extract_blocks(ra.read_zip_member(epub_path, zip_path))
    return [seg.clean(b.text) for b in blocks]


def normalize_override(text):
    """What gets stored for an edited paragraph: whitespace collapsed, like the display text."""
    return seg.clean(text or '')


def split_paragraphs(text):
    """Text typed into a box -> paragraphs (blank lines separate them)."""
    out, cur = [], []
    for line in (text or '').splitlines():
        if line.strip():
            cur.append(line)
        elif cur:
            out.append(seg.clean(' '.join(cur)))
            cur = []
    if cur:
        out.append(seg.clean(' '.join(cur)))
    return [p for p in out if p]


def inserted_xhtml(title, paragraphs):
    """A whole inserted section."""
    body = ''.join(f'<p>{html.escape(p)}</p>' for p in paragraphs)
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            f'<html xmlns="{ra.XHTML_NS}" xmlns:epub="{ra.OPS_NS}"><head><title>{html.escape(title or "")}</title>'
            f'</head><body><section epub:type="chapter">{body}</section></body></html>').encode('utf-8')


def chapter_xhtml(epub_path, file_name, overrides, added=None, title=None):
    """One section's XHTML with the overrides ({block index: text}) applied and the added paragraphs
    appended, as bytes. An inserted section is made from its title and added paragraphs."""
    if toc.is_inserted(file_name):
        return inserted_xhtml(title, added or [])
    zip_path = ra.chapter_zip_path(epub_path, file_name)
    raw = ra.read_zip_member(epub_path, zip_path)
    if not overrides and not added:
        return raw
    root, blocks = ra.extract_blocks(raw)
    for b, text in (overrides or {}).items():
        b = int(b)
        if not 0 <= b < len(blocks):
            continue
        el = blocks[b].element
        for child in list(el):
            el.remove(child)
        el.text = text
    if added:
        body = next(root.iter('{*}body', 'body'), None)
        ns = body.tag[:-len('body')] if body.tag.endswith('body') else ''
        for text in added:
            p = ra.etree.SubElement(body, f'{ns}p')
            p.text = text
    return ra.etree.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)


def section_xhtml(job_dir, chapter_index, file_name, epub_path=None):
    """A section's current XHTML (edits, added paragraphs, or an inserted section)."""
    data = load_edits(job_dir)
    entry = data['chapters'].get(str(chapter_index), {})
    rec = inserted_record(data, chapter_index)
    return chapter_xhtml(epub_path or Path(job_dir) / 'book.epub', file_name, entry.get('blocks', {}),
                         entry.get('added', []), rec['title'] if rec else None)


def build_edited_epub(src, dst, edits):
    """Write src with the edits applied to dst. Returns dst, or src when there are no edits."""
    edits = edits or {}
    inserted = edits.get('inserted') or []
    chapters = {k: v for k, v in edits.get('chapters', {}).items() if v.get('blocks') or v.get('added')}
    if not chapters and not inserted:
        return Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    replaced, new_files = {}, []
    with zipfile.ZipFile(src) as z:
        opf = ra.opf_path(z)
        opf_dir = posixpath.dirname(opf)
    for key, ch in chapters.items():
        if toc.is_inserted(ch['name']):
            continue
        replaced[ra.chapter_zip_path(src, ch['name'])] = chapter_xhtml(src, ch['name'], ch.get('blocks'), ch.get('added'))
    for rec in inserted:
        name = inserted_name(rec['id'])
        paras = [] if rec.get('deleted') else chapters.get(str(rec['index']), {}).get('added', [])
        new_files.append((posixpath.join(opf_dir, name), inserted_xhtml(rec.get('title'), paras)))
    with zipfile.ZipFile(src) as zin:
        replaced.update(_insert_sections(zin, opf, inserted, _document_ids(src)))
    tmp = dst.with_suffix('.tmp')
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, 'w') as zout:
        zout.writestr(zipfile.ZipInfo('mimetype'), b'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        for info in zin.infolist():
            if info.filename == 'mimetype':
                continue
            zout.writestr(info, replaced.get(info.filename, zin.read(info.filename)), compress_type=info.compress_type)
        for path, data in new_files:
            zout.writestr(path, data, compress_type=zipfile.ZIP_DEFLATED)
    os.replace(tmp, dst)
    return dst


def _document_ids(epub_path):
    """Manifest ids of the documents in chapter-index order (as core.find_document_chapters_and_extract_texts
    counts them)."""
    import ebooklib
    from ebooklib import epub
    book = epub.read_epub(str(epub_path))
    return [item.id for item in book.get_items() if item.get_type() == ebooklib.ITEM_DOCUMENT]


def _insert_sections(zin, opf, inserted, doc_ids):
    """OPF (manifest + spine), EPUB 3 nav and NCX changes for the inserted sections. Returns
    {zip path: new bytes}."""
    if not inserted:
        return {}
    E = ra.etree
    opf_root = E.fromstring(zin.read(opf))
    manifest = opf_root.find(f'{{{ra.OPF_NS}}}manifest')
    spine = opf_root.find(f'{{{ra.OPF_NS}}}spine')
    index_to_id = dict(enumerate(doc_ids))  # chapter index -> manifest id, for "before"
    for rec in inserted:  # appended in index order, deleted ones too (empty, out of the spine)
        item = E.SubElement(manifest, f'{{{ra.OPF_NS}}}item')
        item.set('id', f'vibetome-ins-{rec["id"]}')
        item.set('href', quote(inserted_name(rec['id'])))
        item.set('media-type', 'application/xhtml+xml')
        index_to_id[rec['index']] = item.get('id')
    spine_ids = [r.get('idref') for r in spine]
    live = [r for r in inserted if not r.get('deleted')]
    for rec in live:
        ref = E.Element(f'{{{ra.OPF_NS}}}itemref')
        ref.set('idref', f'vibetome-ins-{rec["id"]}')
        target = index_to_id.get(rec.get('before')) if rec.get('before') is not None else None
        if target in spine_ids:
            pos = spine_ids.index(target)
            spine.insert(pos, ref)
            spine_ids.insert(pos, ref.get('idref'))
        else:
            spine.append(ref)
            spine_ids.append(ref.get('idref'))
    out = {opf: E.tostring(opf_root.getroottree(), encoding='utf-8', xml_declaration=True)}

    id_to_path = {i.get('id'): ra.zip_path_for(opf, i.get('href')) for i in manifest}
    spine_pos = {id_to_path.get(i): n for n, i in enumerate(spine_ids)}
    for item in manifest:
        path = id_to_path[item.get('id')]
        if 'nav' in (item.get('properties') or '').split():
            out[path] = _patch_nav(zin.read(path), path, opf, live, spine_pos)
        elif item.get('media-type') == 'application/x-dtbncx+xml':
            out[path] = _patch_ncx(zin.read(path), path, opf, live, spine_pos)
    return out


def _entry_for(rec, opf):
    return rec.get('title') or 'Untitled', posixpath.join(posixpath.dirname(opf), inserted_name(rec['id']))


def _target(base, href):
    return posixpath.normpath(posixpath.join(posixpath.dirname(base), unquote((href or '').split('#')[0])))


def _patch_nav(data, nav_path, opf, live, spine_pos):
    E = ra.etree
    root = E.fromstring(data)
    ns = {'x': ra.XHTML_NS, 'e': ra.OPS_NS}
    nav = next(iter(root.xpath('//x:nav[@e:type="toc"]', namespaces=ns) or root.xpath('//x:nav', namespaces=ns)), None)
    if nav is None:
        return data
    top = nav.find(f'{{{ra.XHTML_NS}}}ol')
    if top is None:
        top = E.SubElement(nav, f'{{{ra.XHTML_NS}}}ol')
    for rec in live:
        title, path = _entry_for(rec, opf)
        li = E.Element(f'{{{ra.XHTML_NS}}}li')
        a = E.SubElement(li, f'{{{ra.XHTML_NS}}}a')
        a.set('href', quote(ra._rel(nav_path, path)))
        a.text = title
        mine = spine_pos.get(path, 1 << 30)
        later = next((x for x in nav.iter(f'{{{ra.XHTML_NS}}}a')
                      if x is not a and spine_pos.get(_target(nav_path, x.get('href')), -1) > mine), None)
        if later is not None and later.getparent() is not None and later.getparent().tag == f'{{{ra.XHTML_NS}}}li':
            later.getparent().addprevious(li)
        else:
            top.append(li)
    return E.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)


def _patch_ncx(data, ncx_path, opf, live, spine_pos):
    E = ra.etree
    N = ra.NCX_NS
    root = E.fromstring(data)
    nav_map = root.find(f'{{{N}}}navMap')
    if nav_map is None:
        return data
    for rec in live:
        title, path = _entry_for(rec, opf)
        point = E.Element(f'{{{N}}}navPoint')
        point.set('id', f'vibetome-ins-{rec["id"]}')
        label = E.SubElement(point, f'{{{N}}}navLabel')
        E.SubElement(label, f'{{{N}}}text').text = title
        E.SubElement(point, f'{{{N}}}content').set('src', quote(ra._rel(ncx_path, path)))
        mine = spine_pos.get(path, 1 << 30)

        def src_of(p):
            c = p.find(f'{{{N}}}content')
            return c.get('src') if c is not None else ''
        later = next((p for p in nav_map.iter(f'{{{N}}}navPoint')
                      if p is not point and spine_pos.get(_target(ncx_path, src_of(p)), -1) > mine), None)
        if later is not None:
            later.addprevious(point)
        else:
            nav_map.append(point)
    for n, p in enumerate(nav_map.iter(f'{{{N}}}navPoint'), 1):  # keep playOrder in reading order
        p.set('playOrder', str(n))
    return E.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)


def stale_outputs(out_dir, file_name):
    """Generated per-chapter files for a section (wav, timing, fingerprint) that edits make stale."""
    safe = file_name.replace(' ', '_').replace('/', '_').replace('\\', '_')
    return [p for p in Path(out_dir).glob(f'*_chapter_*_{safe}.*') if p.is_file()]
