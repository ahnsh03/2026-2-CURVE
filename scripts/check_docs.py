#!/usr/bin/env python3
"""Read-only CURVE Markdown, index and archived-guide checks. Requires Git and Python 3.9+."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote


# Inline links (including images), reference definitions and HTML media paths.
LINK = re.compile(
    r'\]\(\s*(<[^>]+>|(?:[^()\s]|\([^()]*\))+)(?:\s+["\'][^"\']*["\'])?\s*\)'
    r'|^ {0,3}\[[^\]]+\]:\s*(<[^>]+>|\S+)'
    r'|<(?:img|a|video|source)\b[^>]*?\b(?:href|src|poster)=["\']([^"\']+)["\']',
    re.I,
)
PRIVATE = re.compile(
    r'(?<![\w/])(?:/(?:home|Users)/[^/\s]+/|/mnt/[a-z]/|[a-z]:[\\/]|'
    r'file://|2026-2-(?:ML\b|Machine Learning|Capstone Design))', re.I
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def links(text):
    """Yield file references only. Headings and web URLs are outside the filesystem."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        marker = re.match(r'^\s*(`{3,}|~{3,})', line)
        if marker:
            if fence is None:
                fence = marker[1][0]
            elif fence == marker[1][0]:
                fence = None
            continue
        if fence:
            continue
        for match in LINK.finditer(line):
            raw = next(x for x in match.groups() if x).strip('<>')
            path = unquote(re.split('[?#]', raw, maxsplit=1)[0])
            if path and not re.match(r'^(?:https?://|mailto:|data:|tel:)', path, re.I):
                yield number, path


def archive_entries(docs):
    """Normalize the different historical receipt formats. Use post-move hashes."""
    archive = docs / 'archive'
    for folder in sorted(archive.glob('guides_*')):
        receipts = sorted(folder.glob('*manifest.json')) + sorted(folder.glob('*receipt.json'))
        if not receipts:
            raise ValueError(f'보존 목록 누락 · {folder}')
        for receipt in receipts:
            data = read_json(receipt)
            entries = data.get('files', data)
            items = entries.items() if isinstance(entries, dict) else enumerate(entries)
            for key, row in items:
                path = row.get('archive') or row.get('preserved') or row.get('archived') or key
                sha = next(row[k] for k in ('archive_sha256', 'preserved_sha256',
                                             'archived_sha256', 'sha256') if k in row)
                saved = (docs.parent if path.startswith('docs/') else folder) / path
                # Only byte-identical snapshots with the original paths retain old links.
                source = None
                if 'sha256' in row:
                    source = docs.parent / row.get('source', key)
                yield saved, sha, source
    receipts = list(archive.glob('*.receipt.json'))
    receipts.extend(docs.glob('baselines/*/reports/guide_preservation.json'))
    for receipt in receipts:
        row = read_json(receipt)
        yield docs.parent / row['preserved'], row.get('preserved_sha256') or row['sha256'], None


class Check:
    def __init__(self, repo):
        self.repo = repo.resolve()
        self.docs = self.repo / 'docs'
        files = subprocess.check_output(
            ['git', '--no-optional-locks', '-C', str(self.repo), 'ls-files', '-z'])
        self.tracked = {self.repo / os.fsdecode(f) for f in files.split(b'\0') if f}
        self.published = set(self.tracked)
        for p in self.tracked:
            self.published.update(parent for parent in p.parents if parent.is_relative_to(self.repo))
        self.errors = []
        self.warnings = Counter()
        self.targets = {}
        self.preserved = {}
        self.known = set()
        self.num_links = 0
        self.num_hashes = 0

    def verify_root_snapshot(self, index, expected):
        # In this receipt README.md names both the archive index and the old
        # repository README. Rebuild the latter in memory, without rewriting either.
        revision = 'a9a1ae9f85f3721772a2c14e6f3e54027bafabd5'
        result = subprocess.run(
            ['git', '--no-optional-locks', '-C', str(self.repo), 'show', revision + ':README.md'],
            capture_output=True,
        )
        if result.returncode:
            self.warnings['과거 Git 원문 미확인 · ' + revision[:7]] += 1
            return

        def rebase(match):
            path = self.repo / match[1]
            return '](' + os.path.relpath(path, index.parent).replace(os.sep, '/') + ')'

        original = result.stdout.decode('utf-8')
        snapshot = re.sub(r'\]\(([^)]+)\)', rebase, original)
        if hashlib.sha256(snapshot.encode('utf-8')).hexdigest() != expected:
            self.errors.append('11월 30일 루트 README 보존 해시 불일치')
        else:
            self.num_hashes += 1
            self.warnings['Git 원문에서 복원해 검증한 보존 해시'] += 1

    def verify_history(self):
        for path, sha, source in archive_entries(self.docs):
            if path == self.docs / 'archive/guides_20261130_before_GP/README.md':
                self.verify_root_snapshot(path, sha)
                continue
            if (path not in self.tracked or not path.is_file()
                    or hashlib.sha256(path.read_bytes()).hexdigest() != sha):
                self.errors.append(f'보존본 해시 불일치 또는 누락 · {path}')
                continue
            self.num_hashes += 1
            if source:
                self.preserved[path] = source

    def check_page(self, page, public):
        targets = self.targets[page] = set()
        if not page.is_file():
            self.errors.append(f'문서 누락 · {page}')
            return
        text = page.read_text(encoding='utf-8')
        name = page.relative_to(self.repo if public else self.repo.parent)
        if public:
            for number, line in enumerate(text.splitlines(), 1):
                if PRIVATE.search(line):
                    self.errors.append(f'{name}:{number} · 개인 경로 또는 이전 작업 경로')
        elif page.is_relative_to(self.docs) and PRIVATE.search(text):
            self.warnings['공개 전 경로 확인이 필요한 미추적 문서'] += 1
            print(f'  경로 검토 · {name}')
        for number, path in links(text):
            self.num_links += 1
            target = Path(os.path.normpath(page.parent / path))
            targets.add(target)
            where = f'{name}:{number}'
            if public and (not target.resolve().is_relative_to(self.repo) or os.path.isabs(path)):
                self.errors.append(f'{where} · 저장소 밖의 파일 참조')
            elif not target.exists():
                if page in self.preserved:
                    original = Path(os.path.normpath(self.preserved[page].parent / path))
                    if original in self.published and original.exists():
                        self.warnings['보존본의 원래 위치에서 확인한 링크'] += 1
                        continue
                if not public and ((page, path) in self.known or path.startswith('/mnt/')):
                    self.warnings['기존 외부 자료 또는 미연결 볼륨'] += 1
                else:
                    self.errors.append(f'{where} · 대상 누락 · {path}')
            elif public and target not in self.published:
                self.errors.append(f'{where} · Git 미추적 대상 · {path}')

    def check_index(self, folder, suffixes, public=False):
        index = folder / 'README.md'
        direct = self.targets.get(index, set())
        for item in sorted(folder.iterdir()):
            if item == index or item.name.startswith(('.', '__')):
                continue
            if item.is_dir():
                entry = item / 'README.md'
            elif item.suffix in suffixes:
                entry = item
            else:
                continue
            if public and entry not in self.tracked and item not in self.published:
                self.warnings['미공개 실험'] += 1
                continue
            if not entry.is_file() or (public and entry not in self.tracked):
                self.errors.append(f'기록 파일 누락 · {entry}')
            elif entry not in direct and item not in direct:
                self.errors.append(f'목차 누락 · {index} → {item.name}')

    def repository(self):
        self.verify_history()
        pages = {p for p in self.tracked if p.suffix == '.md' and p.is_relative_to(self.docs)}
        for page in sorted(pages | {self.repo / 'README.md'}):
            self.check_page(page, True)
        self.check_index(self.docs / 'experiments', {'.md'}, public=True)
        current = self.repo / 'models/online/current.json'
        start = self.docs / 'README.md'
        manifest = read_json(current)
        if (current not in self.targets.get(start, set())
                or manifest['runtime_version'] not in start.read_text(encoding='utf-8')):
            self.errors.append('기술 문서와 온라인 실행 명세의 버전을 확인하세요.')
        for field in ('perception_release', 'review_root', 'event_policy', 'exploration_policy'):
            target = self.repo / manifest[field]
            if target not in self.published or not target.exists():
                self.errors.append(f'온라인 실행 명세의 참조 누락 · {field}')

    def workspace(self):
        base = self.repo.parent
        docs = base / 'docs'
        migrations = docs / 'records/migrations'
        prior = migrations / '20261219_workspace/validation.json'
        if prior.exists():
            self.known = {(base.joinpath(*Path(name).parts[1:]), link)
                          for name, link in read_json(prior)['historical_unavailable_links']}
        # Do not scan copies of old workspaces kept for recovery.
        pages = {base / 'README.md', base / 'AGENTS.md', docs / 'README.md'}
        for folder in ('research', 'paper', 'records/assets', 'records/planning'):
            pages.update((docs / folder).rglob('*.md'))
        pages.update(migrations.glob('README.md'))
        # Working drafts belong to the local audit until they enter Git.
        pages.update(p for p in self.docs.rglob('*.md') if p not in self.tracked)
        for page in sorted(pages):
            self.check_page(page, False)
        self.check_index(docs / 'research/analysis', {'.md'})
        self.check_index(docs / 'records/assets', {'.json', '.csv'})
        history = self.targets[docs / 'research/analysis/README.md']
        for exp in sorted((self.docs / 'experiments').iterdir()):
            if exp in self.published or exp.name.startswith(('.', '__')):
                continue
            entry = exp / 'README.md' if exp.is_dir() else exp
            if entry.suffix == '.md' and entry not in history and exp not in history:
                self.errors.append(f'로컬 이력 누락 · {exp.name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', action='store_true', help='상위 CURVE 연구 기록도 확인')
    args = parser.parse_args()
    try:
        check = Check(Path(__file__).resolve().parents[1])
        check.repository()
        if args.workspace:
            check.workspace()
    except (OSError, ValueError, KeyError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f'검사 중단 · {exc}', file=sys.stderr)
        return 2
    for label, count in check.warnings.items():
        print(f'참고 · {label} {count}건')
    for error in check.errors:
        print(error, file=sys.stderr)
    print(f'문서 {len(check.targets)}개 · 링크 {check.num_links}개 · '
          f'보존 해시 {check.num_hashes}개 · 오류 {len(check.errors)}건')
    return int(bool(check.errors))


if __name__ == '__main__':
    sys.exit(main())
