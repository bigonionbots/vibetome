"""Chapters the user inserts, paragraphs added to a section (vibetome/web/edits.py, JobStore), and
chapter audio named by section. No TTS model needed (Qwen is faked). Run from test/:
python -m unittest test_inserted"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ebooklib import epub

from vibetome import core, readalong as ra, segmenter as seg, toc, tts_qwen
from vibetome.web import edits
from vibetome.web.jobs import JobStore

FIXTURES = Path(__file__).parent / 'fixtures'
sys.path.insert(0, str(FIXTURES))
from build_fixture_epub import build  # noqa: E402
from test_qwen import FakeQwen  # noqa: E402

CH1 = 'chapter_1.xhtml'


def book_with_empty_section(path):
    """A small EPUB whose second section has no text (just an image, like a title page)."""
    book = epub.EpubBook()
    book.set_identifier('x'); book.set_title('Silent Pages'); book.set_language('en'); book.add_author('A. Writer')
    a = epub.EpubHtml(title='One', file_name='one.xhtml', content='<html><body><h1>One</h1><p>Some words here to read.</p></body></html>')
    b = epub.EpubHtml(title='Blank', file_name='blank.xhtml', content='<html><body><div><img src="x.png" alt=""/></div></body></html>')
    for item in (a, b):
        book.add_item(item)
    book.toc = [epub.Link('one.xhtml', 'One', 'one'), epub.Link('blank.xhtml', 'Blank', 'blank')]
    book.add_item(epub.EpubNcx()); book.add_item(epub.EpubNav())
    book.spine = ['nav', a, b]
    epub.write_epub(str(path), book)
    return path


class InsertChapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = build(FIXTURES / 'emotion_story', self.tmp / 'story.epub')
        self.store = JobStore(self.tmp / 'data', ['cpu'], 'cpu')
        self.job = self.store.create_from_upload('story.epub', src.read_bytes())
        self.jid = self.job['id']
        self.ch1 = next(c for c in self.job['chapters'] if c['name'] == CH1)

    def test_insert_edit_and_delete(self):
        n = len(self.job['chapters'])
        job = self.store.insert_chapter(self.jid, '  The Lighthouse  ', 'The Lighthouse Keeper’s Daughter.\n\nRead by VibeTome.',
                                        before=self.ch1['index'])
        rows = job['chapters']
        new = rows[[c['index'] for c in rows].index(self.ch1['index']) - 1]  # right before chapter 1
        self.assertEqual((new['index'], new['name_title'], new['toc'], new['inserted'], new['selected']),
                         (n, 'The Lighthouse', ['The Lighthouse'], True, True))
        self.assertTrue(toc.is_inserted(new['name']))
        text = self.store.chapter_text(self.jid, new['index'])
        self.assertEqual((text['inserted'], text['title'], text['paragraphs'], text['added']),
                         (True, 'The Lighthouse', [], ['The Lighthouse Keeper’s Daughter.', 'Read by VibeTome.']))
        self.assertEqual(new['chars'], len('The Lighthouse Keeper’s Daughter.\nRead by VibeTome.'))

        job = self.store.set_chapter_edits(self.jid, new['index'], {}, ['A new opening line.'], title='Opening')
        row = next(c for c in job['chapters'] if c['index'] == new['index'])
        self.assertEqual((row['name_title'], row['toc'], row['preview']), ('Opening', ['Opening'], 'A new opening line.'))
        with self.assertRaises(ValueError):
            self.store.set_chapter_edits(self.jid, new['index'], {}, [])  # no text: delete it instead

        job = self.store.delete_inserted(self.jid, new['index'])
        self.assertFalse(any(c['index'] == new['index'] for c in job['chapters']))
        job = self.store.insert_chapter(self.jid, 'Credits', 'Thanks for listening.')
        self.assertEqual(job['chapters'][-1]['index'], n + 1)  # the deleted one's index is not reused
        with self.assertRaises(KeyError):
            self.store.delete_inserted(self.jid, self.ch1['index'])  # only inserted chapters can be deleted
        with self.assertRaises(ValueError):
            self.store.insert_chapter(self.jid, 'No text', '   ')

    def test_edited_epub_has_the_chapter_in_place_with_stable_indexes(self):
        originals = [c['name'] for c in self.job['chapters']]  # before inserting (the table changes)
        self.store.insert_chapter(self.jid, 'The Lighthouse', 'The Lighthouse, a story.', before=self.ch1['index'])
        self.store.insert_chapter(self.jid, 'Gone', 'Deleted later.')
        gone = self.store.get(self.jid)['chapters'][-1]['index']
        self.store.delete_inserted(self.jid, gone)
        job_dir = self.store.dir(self.jid)
        out = edits.build_edited_epub(job_dir / 'book.epub', job_dir / 'edited' / 'book.epub', edits.load_edits(job_dir))
        book = epub.read_epub(str(out))
        docs = core.find_document_chapters_and_extract_texts(book)
        self.assertEqual([d.get_name() for d in docs][:len(originals)], originals)  # nobody's index moved
        spine = [book.get_item_with_id(i).get_name() for i, _ in book.spine]
        self.assertTrue(toc.is_inserted(spine[spine.index(CH1) - 1]))
        self.assertEqual(sum(toc.is_inserted(n) for n in spine), 1)  # the deleted one isn't read
        self.assertEqual(toc.toc_entries(book)[0][0], 'The Lighthouse')
        ins = next(d for d in docs if toc.is_inserted(d.get_name()) and d.extracted_text.strip())
        self.assertEqual(ins.extracted_text.strip(), 'The Lighthouse, a story.')


class AddedParagraphsTest(unittest.TestCase):
    def test_text_added_to_a_section_without_any(self):
        tmp = Path(tempfile.mkdtemp())
        src = book_with_empty_section(tmp / 'silent.epub')
        store = JobStore(tmp / 'data', ['cpu'], 'cpu')
        job = store.create_from_upload('silent.epub', src.read_bytes())
        blank = next(c for c in job['chapters'] if c['name'] == 'blank.xhtml')
        self.assertEqual(blank['chars'], 0)
        self.assertEqual(store.chapter_text(job['id'], blank['index'])['paragraphs'], [])
        job = store.set_chapter_edits(job['id'], blank['index'], {}, ['Silent Pages, by A. Writer.', '  '])
        row = next(c for c in job['chapters'] if c['index'] == blank['index'])
        self.assertEqual((row['chars'], row['edited']), (len('Silent Pages, by A. Writer.'), 1))
        self.assertEqual(store.chapter_text(job['id'], blank['index'])['added'], ['Silent Pages, by A. Writer.'])
        job_dir = store.dir(job['id'])
        xhtml = edits.section_xhtml(job_dir, blank['index'], 'blank.xhtml')
        self.assertEqual([p.text for p in seg.paragraphs_from_xhtml(xhtml)], ['Silent Pages, by A. Writer.'])
        # appended after the section's own paragraphs, so those keep their numbers
        one = next(c for c in job['chapters'] if c['name'] == 'one.xhtml')
        store.set_chapter_edits(job['id'], one['index'], {}, ['The end.'])
        _, blocks = ra.extract_blocks(edits.section_xhtml(job_dir, one['index'], 'one.xhtml'))
        self.assertEqual([b.text for b in blocks], ['One', 'Some words here to read.', 'The end.'])
        out = edits.build_edited_epub(job_dir / 'book.epub', job_dir / 'edited' / 'book.epub', edits.load_edits(job_dir))
        docs = core.find_document_chapters_and_extract_texts(epub.read_epub(str(out)))
        self.assertIn('Silent Pages, by A. Writer.', next(d for d in docs if d.get_name() == 'blank.xhtml').extracted_text)
        # reverting the section removes added paragraphs too
        store.set_chapter_edits(job['id'], blank['index'], {}, [])
        self.assertEqual(store.chapter_text(job['id'], blank['index'])['added'], [])


class AudioNamesTest(unittest.TestCase):
    def test_named_by_section_and_old_files_adopted(self):
        out = Path(tempfile.mkdtemp())
        ch = SimpleNamespace(chapter_index=6, get_name=lambda: 'Text/c 7.xhtml')
        old = out / 'book_chapter_2_qwen_Text_c_7.xhtml.qwen.wav'  # numbered by position, before
        old.write_text('audio')
        old.with_suffix('.fingerprint').write_text('fp')
        (out / 'book_chapter_3_qwen_Text_c_8.xhtml.qwen.wav').write_text('another section')
        path = core.chapter_audio_path(out, 'book.epub', '.epub', ch, 'qwen', '.qwen.wav')
        self.assertEqual(path.name, 'book_chapter_7_qwen_Text_c_7.xhtml.qwen.wav')
        self.assertEqual((path.read_text(), path.with_suffix('.fingerprint').read_text()), ('audio', 'fp'))
        self.assertFalse(old.exists())
        self.assertTrue((out / 'book_chapter_3_qwen_Text_c_8.xhtml.qwen.wav').exists())

    def test_intro_line_unless_an_inserted_chapter_opens_the_book(self):
        plain = SimpleNamespace(get_name=lambda: 'a.xhtml')
        ins = SimpleNamespace(get_name=lambda: edits.inserted_name('x'))
        self.assertEqual(core.book_intro('T', 'A', 1, [plain]), 'T – A.\n\n')
        self.assertEqual(core.book_intro('T', 'A', 2, [plain]), '')
        self.assertEqual(core.book_intro('T', 'A', 1, [ins, plain]), '')


class CoreInsertedTest(unittest.TestCase):
    def test_inserted_title_chapter_is_read_and_listed_on_its_own(self):
        tmp = Path(tempfile.mkdtemp())
        src = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        store = JobStore(tmp / 'data', ['cpu'], 'cpu')
        job = store.create_from_upload('story.epub', src.read_bytes())
        ch1 = next(c for c in job['chapters'] if c['name'] == CH1)
        store.insert_chapter(job['id'], 'The Lighthouse', 'The Lighthouse Keeper’s Daughter.', before=ch1['index'])
        job_dir = store.dir(job['id'])
        run = edits.build_edited_epub(job_dir / 'book.epub', job_dir / 'edited' / 'book.epub', edits.load_edits(job_dir))
        docs = {d.chapter_index: d for d in core.find_document_chapters_and_extract_texts(epub.read_epub(str(run)))}
        rows = store.get(job['id'])['chapters']
        order = [r['index'] for r in rows if r['index'] in (ch1['index'],) or r.get('inserted')]
        fake = FakeQwen()
        with mock.patch.object(tts_qwen, 'shared_model', return_value=fake), mock.patch.object(tts_qwen, 'release'):
            core.main(str(run), 'af_heart', False, 1.0, str(tmp / 'out'), engine='qwen',
                      selected_chapters=[docs[i] for i in order])
        spoken = [t for items in fake.clones for t, _ in items]
        self.assertIn('The Lighthouse Keeper’s Daughter.', spoken)
        self.assertFalse(any('–' in t and 'VibeTome Test Fixture' in t for t in spoken))  # no automatic intro
        chapters = (tmp / 'out' / 'book.chapters.txt' if (tmp / 'out' / 'book.chapters.txt').exists()
                    else tmp / 'out' / 'chapters.txt').read_text()
        titles = [ln[6:] for ln in chapters.splitlines() if ln.startswith('title=')][1:]
        self.assertEqual(titles, ['The Lighthouse', 'Chapter 1'])  # a 2 s chapter, kept on its own


if __name__ == '__main__':
    unittest.main()
