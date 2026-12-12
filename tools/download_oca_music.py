#!/usr/bin/env python3
"""Polite, resumable catalog builder and downloader for OCA Liturgical Music PDFs (oca.org).

Respects oca.org's robots.txt (only accesses /liturgics/music-downloads* and /files/PDF/Music/*,
never disallowed paths, and supports polite rate limiting via --delay).
Normalizes /PDF/Music/... URLs directly to /files/PDF/Music/... to deduplicate and avoid 301 redirects.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = 'https://www.oca.org'
INDEX_URL = f'{BASE}/liturgics/music-downloads'
UA = 'ScoreReader-Research/1.0 (+https://github.com/sweet-cicero/ScoreReader)'
_DISALLOWED_PREFIXES = (
    '/files/pdf/sexual-misconduct',
    '/pdf/sexual-misconduct',
)


def _fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_pdf_basename(basename: str) -> tuple[str, str | None]:
    """Fixes upstream oca.org filename typos (.pdff / .pdfpdf -> .pdf and glued href tails).

    Returns (primary_pdf_basename, optional_glued_second_pdf_basename).
    """
    cleaned = re.sub(r'(?:\.pdf)+(?:f+|[.,;)\]\s]+)?$', '.pdf', basename.strip(), flags=re.I)
    m = re.match(r'^(.+?\.pdf)([A-Za-z0-9][^/]*)$', cleaned, flags=re.I)
    if not m:
        return cleaned, None
    primary = m.group(1)
    if primary[-4:] != '.PDF':
        primary = primary[:-4] + '.pdf'
    tail = re.sub(r'(?:\.pdf)+(?:f+|[.,;)\]\s]+)?$', '.pdf', m.group(2).strip(), flags=re.I)
    glued: str | None = None
    # Recover a second filename accidentally pasted after .pdf (e.g. 09-03-StTheoctistus-...-tt)
    if len(tail) >= 5 and re.match(r'^[0-9A-Za-z][0-9A-Za-z._ -]*$', tail):
        if not tail.lower().endswith('.pdf'):
            tail = tail + '.pdf'
        elif tail[-4:] != '.PDF':
            tail = tail[:-4] + '.pdf'
        glued = tail
    return primary, glued


def _normalize_pdf_paths(raw_path: str) -> list[str]:
    """Normalizes an unquoted URL path and returns 1 (or 2 if glued) canonical paths."""
    path = re.sub(r'/+', '/', raw_path.strip())
    if not path.startswith('/'):
        path = '/' + path
    low = path.lower()
    if any(low.startswith(prefix) for prefix in _DISALLOWED_PREFIXES):
        return []
    # Normalize /PDF/... -> /files/PDF/... to avoid 301 redirects and duplicates
    if path.startswith('/PDF/'):
        path = '/files' + path
    elif path.startswith('/pdf/'):
        path = '/files/PDF/' + path[5:]
    parent, _, basename = path.rpartition('/')
    if not basename or '.pdf' not in basename.lower():
        return []
    primary, glued = _clean_pdf_basename(basename)
    if not primary.lower().endswith('.pdf'):
        return []
    out = [f'{parent}/{primary}']
    if glued and glued.lower().endswith('.pdf'):
        second = f'{parent}/{glued}'
        if second not in out:
            out.append(second)
    return out


def _encode_canonical_url(path: str) -> str:
    encoded = urllib.parse.quote(path, safe="/:@!$&'()*+,;=-._~")
    return f'{BASE}{encoded}'


def _expand_pdf_href(href: str) -> list[str]:
    """Normalizes an HTML href into 0, 1, or 2 (when glued) canonical oca.org PDF URLs."""
    cleaned = re.sub(r'[\r\n\t]+', '', html_lib.unescape(href or '')).strip()
    if not cleaned or '.pdf' not in cleaned.lower():
        return []
    full = urllib.parse.urljoin(BASE, cleaned)
    p = urllib.parse.urlsplit(full)
    if p.scheme.lower() not in ('http', 'https', ''):
        return []
    if p.netloc.lower() not in ('www.oca.org', 'oca.org'):
        return []
    raw_path = urllib.parse.unquote(p.path)
    return [_encode_canonical_url(norm) for norm in _normalize_pdf_paths(raw_path)]


def normalize_pdf_hrefs(href: str) -> list[str]:
    """Alias for `_expand_pdf_href`: returns 0, 1, or 2 canonical oca.org PDF URLs for `href`."""
    return _expand_pdf_href(href)


def _canonical_pdf_url(href: str) -> str | None:
    """Returns the primary canonical oca.org .pdf URL for `href`, or None if invalid/disallowed."""
    urls = _expand_pdf_href(href)
    return urls[0] if urls else None


_MONTH_DIRS: dict[str, str] = {
    '01': 'January', '02': 'February', '03': 'March', '04': 'April',
    '05': 'May', '06': 'June', '07': 'July', '08': 'August',
    '09': 'September', '10': 'October', '11': 'November', '12': 'December',
}


def _fallback_404_urls(url: str) -> list[str]:
    """Generates deterministic upstream typo-repair candidate URLs when an oca.org link returns HTTP 404."""
    rel = _rel_path_from_url(url)
    if '/' not in rel:
        return []
    folder, basename = rel.split('/', 1)
    cands: list[str] = []

    def _add(cand_rel: str) -> None:
        cu = _canonical_pdf_url(f'/files/PDF/Music/{cand_rel}')
        if cu and cu != url and cu not in cands:
            cands.append(cu)

    # 1. Tone folder mismatch (e.g. Tone5/GNE.T4.serb.pdf or Supplemental/God.is.the.Lord.T3.serb.pdf)
    tm = re.search(r'(?:^|[._-])T([1-8])(?:[._-]|$)', basename)
    if tm:
        tone_dir = f'Tone{tm.group(1)}'
        if folder != tone_dir and (folder.startswith('Tone') or folder == 'Supplemental'):
            _add(f'{tone_dir}/{basename}')

    # 2. Month prefix mismatch (e.g. August/07.31 PreProcCross... -> July/07.31 PreProcCross...)
    mm = re.match(r'^(\d{2})[.-]\d{2}\b', basename)
    if mm and mm.group(1) in _MONTH_DIRS:
        mdir = _MONTH_DIRS[mm.group(1)]
        if folder in _MONTH_DIRS.values() and folder != mdir:
            _add(f'{mdir}/{basename}')

    # 3. Extra leading zero on 2-digit index (e.g. Lent/004 Sun... -> Lent/04 Sun...)
    zm = re.match(r'^0(0\d\b.*)$', basename)
    if zm:
        _add(f'{folder}/{zm.group(1)}')

    # 4. Omitted .tt / -tt voice-arrangement suffix on .serb.pdf
    if basename.lower().endswith('.serb.pdf'):
        _add(f'{folder}/{basename[:-4]}.tt.pdf')

    return cands


def _rel_path_from_url(url: str) -> str:
    path = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
    for prefix in ('/files/PDF/Music/', '/files/PDF/', '/PDF/Music/', '/PDF/'):
        if path.startswith(prefix):
            rel = path[len(prefix):]
            break
    else:
        rel = path.lstrip('/')
    # Sanitize against traversal while keeping folder structure
    parts = [seg.strip() for seg in rel.split('/') if seg.strip() and seg.strip() not in ('.', '..')]
    return '/'.join(parts)


def parse_categories(index_html: str) -> list[tuple[str, str]]:
    m = re.search(r'<section class="categories">(.*?)</section>', index_html, re.S)
    body = m.group(1) if m else index_html
    links = re.findall(r'<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', body, re.S)
    seen: set[str] = set()
    cats: list[tuple[str, str]] = []
    for href, txt in links:
        if '/liturgics/music-downloads/' not in href:
            continue
        url = urllib.parse.urljoin(BASE, href.split('#')[0])
        if url not in seen:
            seen.add(url)
            title = re.sub(r'<[^>]+>', '', txt).strip()
            cats.append((url, title))
    return cats


def parse_pdfs_from_html(html: str) -> list[str]:
    m = re.search(r'<div id="main-col-contents">(.*?)</div>\s*</div>\s*<div id="sidebar"', html, re.S)
    body = m.group(1) if m else html
    urls: list[str] = []
    seen: set[str] = set()
    for href in re.findall(r'href=["\']([^"\']*\.pdf[^"\']*)["\']', body, re.I):
        for cu in _expand_pdf_href(href):
            if cu not in seen:
                seen.add(cu)
                urls.append(cu)
    return urls


def build_catalog(out_dir: Path, delay: float, max_categories: int | None = None,
                  only_categories: list[str] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_cache = out_dir / 'catalog.json'
    existing = json.loads(cat_cache.read_text()) if cat_cache.is_file() else {}
    crawled_cats: dict[str, dict] = existing.get('categories', {})

    index_html = _fetch_bytes(INDEX_URL).decode('utf-8', errors='ignore')
    cats = parse_categories(index_html)
    if only_categories:
        wanted = {c.lower() for c in only_categories}
        cats = [(u, t) for u, t in cats if u.rstrip('/').split('/')[-1].lower() in wanted or t.lower() in wanted]
    if max_categories is not None:
        cats = cats[:max_categories]

    print(f'Index has {len(cats)} target categories ({len(crawled_cats)} already cached).')
    for i, (url, title) in enumerate(cats, 1):
        slug = url.rstrip('/').split('/')[-1]
        if slug in crawled_cats:
            continue
        if delay > 0 and i > 1:
            time.sleep(delay)
        try:
            html = _fetch_bytes(url).decode('utf-8', errors='ignore')
            pdfs = parse_pdfs_from_html(html)
            crawled_cats[slug] = {'title': title, 'url': url, 'pdfs': pdfs}
            print(f'  [{i:2d}/{len(cats)}] {slug:38s} -> {len(pdfs):4d} PDFs')
        except Exception as exc:
            print(f'  [{i:2d}/{len(cats)}] {slug:38s} -> ERR: {exc}')
        # Save progress incrementally so Ctrl+C / resume never loses work
        _save_catalog(cat_cache, crawled_cats)

    return _save_catalog(cat_cache, crawled_cats)


def _atomic_write_bytes(dest: Path, blob: bytes) -> None:
    tmp = dest.with_name(dest.name + '.part')
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _is_complete_pdf(path: Path) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= 1000:
        return False
    try:
        with path.open('rb') as fh:
            head = fh.read(8)
            if not head.startswith(b'%PDF'):
                return False
            fh.seek(max(0, size - 2048))
            tail = fh.read(2048)
            return b'%%EOF' in tail
    except OSError:
        return False


def _normalize_category_urls(urls: list[str]) -> list[str]:
    norm_urls: list[str] = []
    seen: set[str] = set()
    for raw_u in urls:
        for cu in _expand_pdf_href(raw_u):
            if cu not in seen:
                seen.add(cu)
                norm_urls.append(cu)
    return norm_urls


def _save_catalog(cat_cache: Path, crawled_cats: dict[str, dict]) -> dict:
    unique: dict[str, dict] = {}
    normalized_cats: dict[str, dict] = {}
    for slug, info in sorted(crawled_cats.items()):
        clean_pdfs = _normalize_category_urls(info.get('pdfs', []))
        normalized_cats[slug] = dict(info, pdfs=clean_pdfs)
        for u in clean_pdfs:
            rel = _rel_path_from_url(u)
            if rel not in unique:
                unique[rel] = {'url': u, 'rel_path': rel, 'categories': [slug]}
            elif slug not in unique[rel]['categories']:
                unique[rel]['categories'].append(slug)
    data = {
        'source': INDEX_URL,
        'n_categories': len(normalized_cats),
        'n_unique_pdfs': len(unique),
        'categories': normalized_cats,
        'files': sorted(unique.values(), key=lambda r: r['rel_path']),
    }
    _atomic_write_bytes(cat_cache, json.dumps(data, indent=2).encode('utf-8'))
    return data


def download_files(catalog: dict, out_dir: Path, delay: float, limit: int | None = None,
                   stratified: bool = False, only_categories: list[str] | None = None) -> None:
    # Clean up any leftover .part temp files from an interrupted run so restarts are always clean.
    if out_dir.is_dir():
        for stray in out_dir.rglob('*.part'):
            stray.unlink(missing_ok=True)

    files = list(catalog.get('files', []))
    if only_categories:
        wanted = {c.lower() for c in only_categories}
        # Also match by category title if the caller passed display names
        title_slugs = {
            slug.lower() for slug, info in catalog.get('categories', {}).items()
            if info.get('title', '').lower() in wanted
        }
        wanted |= title_slugs
        files = [f for f in files if any(c.lower() in wanted for c in f.get('categories', []))]
    if stratified and limit is not None and len(files) > limit:
        # Spread evenly across all folders/styles so a sample covers every OCA engraver & layout!
        step = len(files) / limit
        files = [files[int(i * step)] for i in range(limit)]
    elif limit is not None:
        files = files[:limit]

    ok = skipped = err = 0
    for i, rec in enumerate(files, 1):
        dest = out_dir / rec['rel_path']
        if _is_complete_pdf(dest):
            skipped += 1
            continue
        if delay > 0 and ok > 0:
            time.sleep(delay)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            blob = _fetch_bytes(rec['url'], timeout=30.0)
            if not blob.startswith(b'%PDF') or b'%%EOF' not in blob[-2048:]:
                err += 1
                print(f'  [{i}/{len(files)}] INVALID_PDF {rec["rel_path"]} ({len(blob)}B)', flush=True)
                continue
            _atomic_write_bytes(dest, blob)
            ok += 1
            if ok <= 10 or ok % 25 == 0 or i == len(files):
                print(f'  [{i}/{len(files)}] downloaded={ok} skipped={skipped} err={err} last={rec["rel_path"]}', flush=True)
        except urllib.error.HTTPError as exc:
            recovered = False
            if exc.code == 404:
                for fb_url in _fallback_404_urls(rec['url']):
                    fb_rel = _rel_path_from_url(fb_url)
                    fb_dest = out_dir / fb_rel
                    if _is_complete_pdf(fb_dest):
                        skipped += 1
                        recovered = True
                        break
                    if delay > 0:
                        time.sleep(delay)
                    try:
                        fb_blob = _fetch_bytes(fb_url, timeout=30.0)
                        if fb_blob.startswith(b'%PDF') and b'%%EOF' in fb_blob[-2048:]:
                            fb_dest.parent.mkdir(parents=True, exist_ok=True)
                            _atomic_write_bytes(fb_dest, fb_blob)
                            ok += 1
                            recovered = True
                            print(f'  [{i}/{len(files)}] RECOVERED_404 {rec["rel_path"]} -> {fb_rel}', flush=True)
                            break
                    except Exception:
                        continue
            if not recovered:
                err += 1
                print(f'  [{i}/{len(files)}] HTTP_{exc.code} {rec["rel_path"]}', flush=True)
                if exc.code in (429, 503):
                    time.sleep(max(10.0, delay * 5))
        except Exception as exc:
            err += 1
            print(f'  [{i}/{len(files)}] ERR {rec["rel_path"]}: {exc}', flush=True)
    print(f'Done: downloaded={ok}, skipped={skipped}, err={err}', flush=True)


def run_self_tests() -> None:
    # 1. .pdff / .pdfff / trailing punctuation & duplicate slash normalization
    assert _canonical_pdf_url('/PDF/Music/July/07.12 IconThreeHands.kont.serb.yy.pdff') == (
        'https://www.oca.org/files/PDF/Music/July/07.12%20IconThreeHands.kont.serb.yy.pdf'
    )
    assert _canonical_pdf_url('http://oca.org/pdf/Music/July/test.pdfff') == (
        'https://www.oca.org/files/PDF/Music/July/test.pdf'
    )
    assert _canonical_pdf_url('/files/PDF/Music/February//0202.kon.meeting.obikhod.pdf') == (
        'https://www.oca.org/files/PDF/Music/February/0202.kon.meeting.obikhod.pdf'
    )
    # 2. Glued href normalization (primary clean .pdf + expanded second .pdf)
    glued_href = '/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf09-03-StTheoctistus-LIC-doxastichon-CC-tt'
    assert _canonical_pdf_url(glued_href) == (
        'https://www.oca.org/files/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf'
    )
    assert _expand_pdf_href(glued_href) == [
        'https://www.oca.org/files/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf',
        'https://www.oca.org/files/PDF/Music/September/09-03-StTheoctistus-LIC-doxastichon-CC-tt.pdf',
    ]
    # 3. HTML parsing with deduplication, .pdff fix, glued split, external domain & robots.txt rejection
    sample_html = '''
    <div id="main-col-contents">
      <a href="/PDF/Music/July/07.12 IconThreeHands.kont.serb.yy.pdff">Kontakion</a>
      <a href="/files/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf09-03-StTheoctistus-LIC-doxastichon-CC-tt">LIC</a>
      <a href="https://www.oca.org/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf">Dup</a>
      <a href="/files/PDF/sexual-misconduct/policy.pdf">Disallowed</a>
      <a href="https://example.org/other.pdf">External</a>
    </div>
    </div><div id="sidebar"></div>
    '''
    parsed = parse_pdfs_from_html(sample_html)
    assert parsed == [
        'https://www.oca.org/files/PDF/Music/July/07.12%20IconThreeHands.kont.serb.yy.pdf',
        'https://www.oca.org/files/PDF/Music/September/09.25-StSergius-LIC-HavingPlaced.pdf',
        'https://www.oca.org/files/PDF/Music/September/09-03-StTheoctistus-LIC-doxastichon-CC-tt.pdf',
    ], f'Unexpected parsed URLs: {parsed}'
    assert _rel_path_from_url(parsed[0]) == 'July/07.12 IconThreeHands.kont.serb.yy.pdf'
    assert _rel_path_from_url(parsed[2]) == 'September/09-03-StTheoctistus-LIC-doxastichon-CC-tt.pdf'
    assert normalize_pdf_hrefs(glued_href) == _expand_pdf_href(glued_href)
    # 4. Deterministic 404 typo-repair fallback candidates
    assert _fallback_404_urls('https://www.oca.org/files/PDF/Music/Tone5/GNE.T4.serb.pdf')[0] == (
        'https://www.oca.org/files/PDF/Music/Tone4/GNE.T4.serb.pdf'
    )
    assert 'https://www.oca.org/files/PDF/Music/Tone3/God.is.the.Lord.T3.serb.pdf' in _fallback_404_urls(
        'https://www.oca.org/files/PDF/Music/Supplemental/God.is.the.Lord.T3.serb.pdf',
    )
    assert 'https://www.oca.org/files/PDF/Music/July/07.31%20PreProcCross.kont.serb.tt.pdf' in _fallback_404_urls(
        'https://www.oca.org/files/PDF/Music/August/07.31%20PreProcCross.kont.serb.tt.pdf',
    )
    assert 'https://www.oca.org/files/PDF/Music/Lent/04%20Sun.prelent.kont.serb.yy.pdf' in _fallback_404_urls(
        'https://www.oca.org/files/PDF/Music/Lent/004%20Sun.prelent.kont.serb.yy.pdf',
    )
    assert 'https://www.oca.org/files/PDF/Music/December/12.18-24%20Ancestors.Kont.serb.tt.pdf' in _fallback_404_urls(
        'https://www.oca.org/files/PDF/Music/December/12.18-24%20Ancestors.Kont.serb.pdf',
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out/oca-music')
    ap.add_argument('--delay', type=float, default=1.0, help='Seconds between HTTP requests (default 1.0; use 10.0 for strict robots.txt Crawl-delay)')
    ap.add_argument('--catalog-only', action='store_true')
    ap.add_argument('--download-only', action='store_true')
    ap.add_argument('--repair-catalog', action='store_true', help='Normalize cached catalog.json URLs offline without crawling index pages')
    ap.add_argument('--self-test', action='store_true', help='Run offline URL-normalization unit tests and exit')
    ap.add_argument('--categories', nargs='*', default=None)
    ap.add_argument('--max-categories', type=int, default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--stratified', action='store_true')
    args = ap.parse_args()

    if args.self_test:
        run_self_tests()
        print('download_oca_music self-tests: PASS')
        return

    out_dir = Path(args.out)
    cat_path = out_dir / 'catalog.json'
    if args.repair_catalog and cat_path.is_file():
        existing = json.loads(cat_path.read_text(encoding='utf-8'))
        catalog = _save_catalog(cat_path, existing.get('categories', {}))
    elif args.download_only and cat_path.is_file():
        catalog = json.loads(cat_path.read_text(encoding='utf-8'))
    else:
        catalog = build_catalog(out_dir, delay=args.delay, max_categories=args.max_categories,
                                only_categories=args.categories)
    print(f'Catalog summary: {catalog["n_categories"]} categories, {catalog["n_unique_pdfs"]} unique PDFs.')
    if not args.catalog_only:
        download_files(catalog, out_dir, delay=args.delay, limit=args.limit,
                       stratified=args.stratified, only_categories=args.categories)


if __name__ == '__main__':
    main()
