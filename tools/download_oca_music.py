#!/usr/bin/env python3
"""Polite, resumable catalog builder and downloader for OCA Liturgical Music PDFs (oca.org).

Respects oca.org's robots.txt (only accesses /liturgics/music-downloads* and /files/PDF/Music/*,
never disallowed paths, and supports polite rate limiting via --delay).
Normalizes /PDF/Music/... URLs directly to /files/PDF/Music/... to deduplicate and avoid 301 redirects.
"""
from __future__ import annotations

import argparse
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


def _fetch_bytes(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={'User-Agent': UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _canonical_pdf_url(href: str) -> str | None:
    href = href.strip()
    if not href or '.pdf' not in href.lower():
        return None
    full = urllib.parse.urljoin(BASE, href)
    p = urllib.parse.urlsplit(full)
    if p.netloc.lower() not in ('www.oca.org', 'oca.org'):
        return None
    path = urllib.parse.unquote(p.path)
    # Strictly respect robots.txt disallow list
    if path.lower().startswith('/files/pdf/sexual-misconduct') or path.lower().startswith('/pdf/sexual-misconduct'):
        return None
    # Normalize /PDF/... -> /files/PDF/... to avoid 301 redirects and duplicates
    if path.startswith('/PDF/'):
        path = '/files' + path
    elif path.startswith('/pdf/'):
        path = '/files/PDF/' + path[5:]
    # Re-encode path spaces/special chars cleanly
    encoded = urllib.parse.quote(path, safe="/:@!$&'()*+,;=-._~")
    return f'{BASE}{encoded}'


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
    for href in re.findall(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', body, re.I):
        cu = _canonical_pdf_url(href)
        if cu and cu not in seen:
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


def _save_catalog(cat_cache: Path, crawled_cats: dict[str, dict]) -> dict:
    unique: dict[str, dict] = {}
    for slug, info in sorted(crawled_cats.items()):
        for u in info.get('pdfs', []):
            rel = _rel_path_from_url(u)
            if u not in unique:
                unique[u] = {'url': u, 'rel_path': rel, 'categories': [slug]}
            elif slug not in unique[u]['categories']:
                unique[u]['categories'].append(slug)
    data = {
        'source': INDEX_URL,
        'n_categories': len(crawled_cats),
        'n_unique_pdfs': len(unique),
        'categories': crawled_cats,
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
            err += 1
            print(f'  [{i}/{len(files)}] HTTP_{exc.code} {rec["rel_path"]}', flush=True)
            if exc.code in (429, 503):
                time.sleep(max(10.0, delay * 5))
        except Exception as exc:
            err += 1
            print(f'  [{i}/{len(files)}] ERR {rec["rel_path"]}: {exc}', flush=True)
    print(f'Done: downloaded={ok}, skipped={skipped}, err={err}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='out/oca-music')
    ap.add_argument('--delay', type=float, default=1.0, help='Seconds between HTTP requests (default 1.0; use 10.0 for strict robots.txt Crawl-delay)')
    ap.add_argument('--catalog-only', action='store_true')
    ap.add_argument('--download-only', action='store_true')
    ap.add_argument('--categories', nargs='*', default=None)
    ap.add_argument('--max-categories', type=int, default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--stratified', action='store_true')
    args = ap.parse_args()

    out_dir = Path(args.out)
    cat_path = out_dir / 'catalog.json'
    if args.download_only and cat_path.is_file():
        catalog = json.loads(cat_path.read_text())
    else:
        catalog = build_catalog(out_dir, delay=args.delay, max_categories=args.max_categories,
                                only_categories=args.categories)
    print(f'Catalog summary: {catalog["n_categories"]} categories, {catalog["n_unique_pdfs"]} unique PDFs.')
    if not args.catalog_only:
        download_files(catalog, out_dir, delay=args.delay, limit=args.limit,
                       stratified=args.stratified, only_categories=args.categories)


if __name__ == '__main__':
    main()
