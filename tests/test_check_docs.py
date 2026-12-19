"""Regression checks for the documentation audit, without using the real Git index."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.check_docs import Check, links


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / 'repo'
        self.docs = self.root / 'docs'
        self.experiments = self.docs / 'experiments'
        self.experiments.mkdir(parents=True)
        self.index = self.experiments / 'README.md'
        self.index.write_text('', encoding='utf-8')

    def checker(self, *tracked):
        names = [str(p.relative_to(self.root)) for p in (self.index, *tracked)]
        with patch('subprocess.check_output', return_value='\0'.join(names).encode()):
            return Check(self.root)

    def test_file_links(self):
        text = ('[A](<자료 파일.md#section>) ![B](images/x%20y.png)\n'
                '[C]: data.csv\n<img src="z.svg">\n'
                '[web](https://example.org/) [here](#top)\n~~~\n[skip](missing)\n~~~')
        self.assertEqual(list(links(text)), [
            (1, '자료 파일.md'), (1, 'images/x y.png'), (2, 'data.csv'), (3, 'z.svg')])

    def test_untracked_and_private_references(self):
        (self.experiments / 'draft.md').write_text('')
        self.index.write_text('[draft](draft.md)\n![image](missing.png)\n'
                              '[escape](../../../other.md)\n`/home/user/private/file`')
        check = self.checker()
        check.check_page(self.index, True)
        self.assertEqual(len(check.errors), 4, check.errors)

    def test_experiment_visibility(self):
        published = self.experiments / 'past.md'
        published.touch()
        draft = self.experiments / 'trial'
        draft.mkdir()
        (draft / 'README.md').touch()
        check = self.checker(published)
        check.check_page(self.index, True)
        check.check_index(self.experiments, {'.md'}, public=True)
        self.assertEqual(len(check.errors), 1)
        self.assertIn('past.md', check.errors[0])
        self.assertEqual(sum(check.warnings.values()), 1)
        self.index.write_text('[past](past.md) [trial](trial/)')
        check = self.checker(published, draft / 'README.md')
        check.check_page(self.index, True)
        check.check_index(self.experiments, {'.md'}, public=True)
        self.assertFalse(check.errors or check.warnings)

    def test_original_location_requires_intact_snapshot(self):
        folder = self.docs / 'archive/guides_old'
        folder.mkdir(parents=True)
        saved = folder / 'old.md'
        saved.write_text('[old](../experiments/README.md)')
        receipt = {'files': {'docs/guides/old.md': {
            'preserved': saved.relative_to(self.root).as_posix(),
            'sha256': hashlib.sha256(saved.read_bytes()).hexdigest()}}}
        (folder / 'manifest.json').write_text(json.dumps(receipt))
        check = self.checker(saved)
        check.verify_history()
        check.check_page(saved, True)
        self.assertFalse(check.errors)
        self.assertEqual(sum(check.warnings.values()), 1)
        saved.write_text('[missing](../experiments/oops.md)')
        check = self.checker(saved)
        check.verify_history()
        check.check_page(saved, True)
        self.assertEqual(len(check.errors), 2)

    def test_local_history_requires_drafts(self):
        base = self.root.parent
        history = base / 'docs/research/analysis'
        history.mkdir(parents=True)
        (base / 'docs/records/assets').mkdir(parents=True)
        for p in ('AGENTS.md', 'README.md', 'docs/README.md', 'docs/records/assets/README.md'):
            (base / p).touch()
        (history / 'README.md').touch()
        (self.experiments / 'draft.md').touch()
        check = self.checker()
        check.workspace()
        self.assertEqual(len(check.errors), 1)
        self.assertIn('draft.md', check.errors[0])
        (history / 'README.md').write_text('[draft](../../../repo/docs/experiments/draft.md)')
        check = self.checker()
        check.workspace()
        self.assertFalse(check.errors)


if __name__ == '__main__':
    unittest.main()
