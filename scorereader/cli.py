"""The command: a page of a score in, its notes out. Everything runs on this computer.

usage: python -m scorereader read <page.png | score.pdf> --out <folder> [--page N] [--name NAME] [--notation auto|western|byzantine] [--split-voices] [--abc] [--review] [--key-before K] [--words FILE | --tesseract [--language eng|auto|...] [--second FOLDER]] [--headnet FILE|off]
       python -m scorereader hymn <score.pdf | page1.png page2.png ...> --out <folder> [--pages 2-4] [--name NAME] [--notation auto|western|byzantine] [--split-voices] [--abc] [--review] [--words FILE | --tesseract [--language eng|auto|...] [--second FOLDER]] [--headnet FILE|off]
       python -m scorereader batch <input_folder> --out <folder> [--jobs N] [--resume] [--glob PATTERN] [--limit N] [--notation auto|western|byzantine] [--split-voices] [--abc] [--review] [--words FILE | --tesseract [--language eng|auto|...] [--second FOLDER]] [--headnet FILE|off]
       python -m scorereader folder <input_folder> --out <folder> [--jobs N] [--resume] [--glob PATTERN] [--limit N] [--notation auto|western|byzantine] [--split-voices] [--abc] [--review] [--words FILE | --tesseract [--language eng|auto|...] [--second FOLDER]] [--headnet FILE|off]
       python -m scorereader layers <page.png | score.pdf> --out <folder> [--page N]
       python -m scorereader layout <page.png | score.pdf> --out <folder> [--page N]

read    finds the staves and the systems, builds the clean page, reads it, and writes:
          <name>.musicxml     the notes
          <name>.notes.json   notes and dynamics with their positions on the page
          <name>.layout.json  the staves and systems that were found
          <name>.clean.png    the clean page that was read
          <name>.staves.png   the scan with the staves drawn on it (small), as a check
          <name>.layers.png   the clean page with each layer of ink in its own colour
hymn    reads the pages of a hymn in order (all pages of a PDF, or those of --pages; or some images) and joins
        them: <name>.musicxml holds the whole hymn, each staff of the systems as one part, and <name>.hymn.json says
        what was read on each page. Each page is also written as `read` writes it (<name>-p1..., counted from the
        first page that was read). The staves of all pages vote together for the key of the hymn; a page keeps
        another key only where most of its staves show it clearly. A page that shows no key signature has the key
        of the page before, and the staves keep their clefs from page to page unless a page shows others.
layers  does the first steps and writes the picture of the layers (no reading), to check a hard page at a glance.
layout  does only the first steps (no reading), to check a page fast.

A PDF that notation software wrote (Finale, MuseScore, Dorico, Sibelius, LilyPond, Encore) is read from its own
drawing, with its words: every sign is a character of a music font at its exact place (scorereader.vector; needs
pdfplumber). Vector Byzantine notation PDFs written with Neanes (SBMuFL) or St. Anthony's EZ fonts are read directly
as well (scorereader.byzantine). --notation auto|western|byzantine picks which notation to read (in auto mode, a dual
Western+Byzantine PDF reads its Western pages for `hymn`; pass --notation byzantine to read the Byzantine pages).
--drawing off reads a Western PDF page as an image instead.

The symbols are read with rules on the ink: no model, and only OpenCV and NumPy are needed. --key-before gives the
key of the page before in the same hymn (sharps +, flats -), for a page that shows no key signature.

--words gives a list of words (a text file: plain text, or lines of a word and its count; SCOREREADER_WORDS names it
too; plain text also tells which words follow each other, which mends short misread words with --tesseract). With it the words of a scan are read: the letter shapes of the hymn are grouped, and the groups are named so
that the page reads like the words of the list (scorereader.letters, scorereader.lyrics). `hymn` reads the words of all
pages together, which names the letters better than one page alone.

Use --tesseract to read scanned lyrics with the local Tesseract program (scorereader.ocr).
If Tesseract is available, the reader also checks printed directions when lyric OCR is off.
--second names a folder with a larger language file of Tesseract (its standard or its 'best' eng.traineddata; several
folders with the path separator between them; SCOREREADER_OCR_SECOND names them too). A row that the first file
does not read as words of the list alone is read with it as well, and the reading that fits the list best is kept.

The local neural networks use NumPy and OpenCV. Use --headnet FILE to select compatible HeadNet weights.
Use --headnet off or SCOREREADER_HEADNET=off to disable neural inference.
The reader can still use templates for dynamics and ornaments.

A PDF page is made into an image at 300 dpi with pdftoppm. A page that is a photo kept with no size of its own (a
phone picture at 72 dpi makes a page of 42 by 56 inches) is made as long as an A4 page at 300 dpi.

--review also writes <name>.review.html (scorereader.review): one page that opens offline in any browser, with the
pictures of the pages, callouts on the measures, notes and syllables that deserve a second look, and a player with a
solo and mute switch for each part. It is written after the other files, and changes none of them.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import fnmatch
import json
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from . import setting
from .page import clean_page, flat_paper
from .staves import draw, find_staves, ink_mask, line_y
from .systems import find_systems, is_short_response, lost_staves


PAGE_MAX = 17.0     # inches: a longer PDF page is a picture that was kept with no size of its own
PAGE_LONG = 3508    # pixels: such a page is made this long, as an A4 page at 300 dpi


def _cli_workers() -> int:
    """Bounded worker count respecting SCOREREADER_THREADS (1 = exact sequential)."""
    raw = setting('THREADS')
    if raw is not None and str(raw).strip():
        try:
            return max(1, int(str(raw).strip()))
        except ValueError:
            pass
    return min(os.cpu_count() or 4, 8)


def _pdf_page_sizes(path, first_page: int, last_page: int) -> dict[int, tuple[float, float]]:
    """Queries PDF page dimensions (pts) for `first_page..last_page` in one `pdfinfo` call."""
    try:
        told = subprocess.run(
            ['pdfinfo', '-f', str(first_page), '-l', str(last_page), str(path)],
            capture_output=True, text=True,
        ).stdout
    except OSError:
        return {}
    sizes: dict[int, tuple[float, float]] = {}
    for m in re.finditer(r'Page\s+(\d+)\s+size:\s+([\d.]+)\s+x\s+([\d.]+)\s+pts', told):
        sizes[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    # pdfinfo gives the unrotated dimensions. pdftoppm applies the rotation before recognition.
    for page, angle in re.findall(r'Page\s+(\d+)\s+rot:\s+(-?\d+)', told):
        number = int(page)
        if number in sizes and int(angle) % 180 == 90:
            sizes[number] = sizes[number][::-1]
    return sizes


def render(path, page: int, stem) -> None:
    """Makes <stem>.png of a PDF page: at 300 dpi, or as long as an A4 page when the page has no true size."""
    size = _pdf_page_sizes(path, page, page).get(page)
    huge = size is not None and max(size[0], size[1]) / 72 > PAGE_MAX
    scale = ['-scale-to', str(PAGE_LONG)] if huge else ['-r', '300']
    subprocess.run(['pdftoppm', *scale, '-gray', '-f', str(page), '-l', str(page), '-singlefile', '-png', str(path),
                    str(stem)], check=True, stderr=subprocess.PIPE)


def _render_grey_pgm(path: Path, page: int, huge: bool) -> np.ndarray | None:
    """Renders one PDF page directly to an in-memory grayscale array via `pdftoppm -gray` PGM stdout
    (eliminating PNG compression & temporary disk I/O with bit-identical grayscale pixels)."""
    scale = ['-scale-to', str(PAGE_LONG)] if huge else ['-r', '300']
    proc = subprocess.run(
        ['pdftoppm', *scale, '-gray', '-f', str(page), '-l', str(page), str(path)],
        capture_output=True, check=True,
    )
    if not proc.stdout:
        return None
    return cv2.imdecode(np.frombuffer(proc.stdout, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def load(path: Path, page: int, page_sizes: dict[int, tuple[float, float]] | None = None) -> tuple:
    """The page as a grey image, and a name for its output files."""
    if path.suffix.lower() == '.pdf':
        if page < 1 or not path.is_file():
            return None, f'{path.stem}-p{page}'
        sizes = page_sizes if page_sizes is not None else _pdf_page_sizes(path, page, page)
        size = sizes.get(page)
        huge = size is not None and max(size[0], size[1]) / 72 > PAGE_MAX
        try:
            grey = _render_grey_pgm(path, page, huge)
        except (subprocess.CalledProcessError, OSError):
            return None, f'{path.stem}-p{page}'
        if grey is None:
            with tempfile.TemporaryDirectory() as folder:
                stem = Path(folder) / 'page'
                try:
                    render(path, page, stem)
                except (subprocess.CalledProcessError, OSError):
                    return None, f'{path.stem}-p{page}'
                grey = cv2.imread(str(stem) + '.png', cv2.IMREAD_GRAYSCALE)
        return grey, f'{path.stem}-p{page}'
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), path.stem


def _is_pdf_cover_illustration_noise(source: Path, page: int, grey, staves: list[dict]) -> bool:
    """Rejects false-positive 1-to-2-staff OMR hits inside small cover icons or decorative title-page banners."""
    if source.suffix.lower() != '.pdf' or not source.is_file() or grey is None or not staves or len(staves) > 2:
        return False
    gw, gh = float(grey.shape[1]), float(grey.shape[0])
    if gw <= 0 or gh <= 0:
        return False
    max_span = max(float(st['right'] - st['left']) for st in staves) / gw
    narrow_only = max_span < 0.35
    if not narrow_only and not (page == 1 and len(staves) == 1):
        return False
    try:
        import logging
        import pdfplumber  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        with pdfplumber.open(str(source)) as pdf:
            if not (1 <= page <= len(pdf.pages)):
                return False
            pg = pdf.pages[page - 1]
            if not pg.images:
                return False
            pg_area = max(1.0, float(pg.width) * float(pg.height))
            img_area = sum(max(0.0, float(im.get('width', 0.0))) * max(0.0, float(im.get('height', 0.0))) for im in pg.images)
            n_strokes = len(pg.lines) + len(pg.rects) + len(pg.curves)
            if narrow_only and img_area < 0.45 * pg_area and n_strokes < 20:
                # A short choral response can occupy one small image on a page of text.
                return not is_short_response(ink_mask(grey), staves, require_double=False)
            if page == 1 and len(pdf.pages) >= 4 and len(staves) == 1 and img_area < 0.40 * pg_area and len(pg.rects) >= 100:
                sy = gh / max(1.0, float(pg.height))
                st0 = staves[0]
                mid_x = 0.5 * (float(st0['left']) + float(st0['right']))
                st_mid_y = 0.5 * (line_y(st0['lines'][0], mid_x) + line_y(st0['lines'][4], mid_x))
                pad = float(st0.get('space', 16.0))
                if any((float(im['top']) * sy - pad) <= st_mid_y <= (float(im['bottom']) * sy + pad) for im in pg.images):
                    return True
    except Exception:
        return False
    return False


def _sideways_photo(grey: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Use the clefs at the start of long staves to choose the direction of a sideways photo."""
    upright = cv2.rotate(grey, cv2.ROTATE_90_CLOCKWISE)
    staves = find_staves(upright)
    long = [s for s in staves if s['right'] - s['left'] >= 0.4 * upright.shape[1]]
    if len(long) < 2:
        return grey, []
    ink = ink_mask(upright)
    differences = []
    for staff in long:
        radius = round(2 * staff['space'])

        def density(x):
            y = round(line_y(staff['lines'][2], x))
            section = ink[max(0, y - radius):y + radius, x - radius:x + radius]
            return float(section.mean()) if section.size else 0

        differences.append(density(staff['left'] + radius) - density(staff['right'] - radius))
    # Grid lines alone give no direction. Require the same evidence on several staves.
    if sum(d > 0.04 for d in differences) > len(long) / 2:
        return upright, staves
    if sum(d < -0.04 for d in differences) > len(long) / 2:
        upright = cv2.rotate(grey, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return upright, find_staves(upright)
    return grey, []


def _map_pdf_footer(page, ready: dict, sx: float, sy: float) -> None:
    """Read a printed page cue or pronunciation below the last staff of a scanned PDF."""
    from .expression import vector
    from .vector import extract_decoded_pdf_words

    place = ready['places'][-1]
    staff = ready['staves'][place['staves'][-1]]
    center = (staff['left'] + staff['right']) / 2
    edge = staff['lines'][-1]
    chars = getattr(page, 'chars', ())
    pronunciation = 'pronounced' in ''.join(c.get('text') or '' for c in chars).lower()
    if not pronunciation and not any(c['text'] == '[' and c['x0'] * sx >= center
                                     and c['top'] * sy >= line_y(edge, c['x0'] * sx) for c in chars):
        return
    start, end = place['x'][-1]
    lines = place['lines'][-1]
    dx = start - staff['left']
    grey = ready['grey']
    words, _ = extract_decoded_pdf_words(page)
    visible = []
    for word in words:
        left, right = word['x0'] * sx, word['x1'] * sx
        top, bottom = word['top'] * sy, word['bottom'] * sy
        base = line_y(edge, (left + right) / 2)
        if not (0 <= left < right <= grey.shape[1] and 0 <= top < bottom <= grey.shape[0]):
            continue
        if (left < center and not pronunciation) or top < base:
            continue
        # A white patch can hide an earlier cue. Check both brackets against the page image.
        width = 0.42 * (bottom - top)
        strip = grey[round(top):round(bottom)]
        # A period in a page cue can occupy only one row of pixels.
        if pronunciation and any(c.isalpha() for c in word['text']):
            ink = strip[:, round(left):round(right)] < 180
            if ink.any(axis=1).sum() < 0.15 * (bottom - top):
                continue
        minimum = 0.3 * (bottom - top)
        if word['text'].startswith('['):
            ink = strip[:, round(left):round(left + width)] < 180
            if ink.any(axis=1).sum() < minimum:
                continue
        if word['text'].endswith(']'):
            ink = strip[:, max(0, round(right - width)):round(right)] < 180
            if ink.any(axis=1).sum() < minimum:
                continue
        dy = lines[-1] - base
        visible.append(dict(word, x0=left + dx, x1=right + dx, top=top + dy, bottom=bottom + dy))
    system = dict(lines=lines, x0=start, x1=end)
    directions = vector(visible, [system])
    cues = [m for m in directions if m.get('page_turn') and m['text'].startswith('[')]
    if len(cues) == 1:
        place.setdefault('system_directions', []).extend(cues)
    for mark in directions:
        if mark.get('final_release') and 'pronounced' in mark['text'].lower():
            place.setdefault('system_directions', []).append(mark)


def _map_pdf_instructions(page, ready: dict) -> None:
    """Move a printed instruction with its system when the reader levels the staff."""
    from .expression import printed_instructions, vector

    words = printed_instructions(page)
    if not ready.get('places') or page.width <= 0 or page.height <= 0:
        return
    height, width = ready['grey'].shape
    sx, sy = width / float(page.width), height / float(page.height)
    for word in words:
        left, right = word['x0'] * sx, word['x1'] * sx
        top, bottom = word['top'] * sy, word['bottom'] * sy
        x = (left + right) / 2
        # Map a destination at the bottom of the page from the last staff line.
        footer = word.get('page_turn')
        edge = -1 if footer else 0
        for place in ready['places'][-1:] if footer else ready['places']:
            staff = ready['staves'][place['staves'][edge]]
            if not staff['left'] <= x <= staff['right']:
                continue
            start, end = place['x'][edge]
            lines = place['lines'][edge]
            dx = start - staff['left']
            dy = lines[edge] - line_y(staff['lines'][edge], x)
            box = dict(word, x0=left + dx, x1=right + dx, top=top + dy, bottom=bottom + dy)
            system = dict(lines=lines, x0=start, x1=end)
            if marks := vector([box], [system]):
                place.setdefault('system_directions', []).extend(marks)
                break
    _map_pdf_footer(page, ready, sx, sy)


def _pdf_instructions(source: Path, page: int, ready: dict) -> None:
    """Read printed directions above or below a scanned score."""
    import logging
    import pdfplumber

    logging.getLogger('pdfminer').setLevel(logging.ERROR)
    try:
        with pdfplumber.open(str(source), pages=[page]) as pdf:
            if pdf.pages:
                _map_pdf_instructions(pdf.pages[0], ready)
    except Exception:
        # A PDF can render as an image even if the annotation reader cannot open it.
        logging.getLogger(__name__).debug('Cannot read PDF instructions on page %s.', page, exc_info=True)


def prepare(source: Path, page: int, page_sizes: dict[int, tuple[float, float]] | None = None,
            *, drawing: str = 'auto') -> dict | None:
    """The first steps on the image of a page: {'grey', 'stem' (a name for its files), 'staves', 'systems', 'clean',
    'places'}; None when the file cannot be opened. A page with no staff has no 'clean'."""
    original, stem = load(source, page, page_sizes=page_sizes)
    if original is None:
        return None
    grey = flat_paper(original)
    staves = find_staves(grey)
    if not staves and source.suffix.lower() != '.pdf' and grey.shape[1] > grey.shape[0]:
        grey, staves = _sideways_photo(grey)
    if staves and _is_pdf_cover_illustration_noise(source, page, grey, staves):
        staves = []
    ready = {'grey': grey, 'stem': stem, 'staves': staves}
    if staves:
        systems = find_systems(grey, staves)
        ready['staves'], ready['systems'] = lost_staves(grey, staves, systems)
        ready['clean'], ready['places'] = clean_page(grey, ready['staves'], ready['systems'])
        if drawing == 'auto' and source.suffix.lower() == '.pdf' and source.is_file():
            _pdf_instructions(source, page, ready)
    if not ready['staves']:
        # The Byzantine reader flattens the paper for its own staff check.
        # A second pass can turn a decorative border into a false staff.
        ready['grey'] = original
    return ready


def _text_table(pg, chars: list[dict]) -> bool:
    """Identify a text table with borders that resemble a staff."""
    if pg.lines or pg.curves or len(chars) < 200 or len(pg.rects) < 40:
        return False
    rows = {}
    columns = {}
    for rect in pg.rects:
        w, h = rect['width'], rect['height']
        if w <= 1.5 and h <= 1.5:
            continue
        if w >= 10 and h <= 1.5:
            rows.setdefault(round(rect['top']), set()).add(round(rect['x0']))
        elif h >= 8 and w <= 1.5:
            columns.setdefault(round(rect['x0']), set()).add(round(rect['top']))
        elif w < 10 or h < 8:
            return False
    # Allow two rules for headings. Five separate rules can form a staff.
    if (len(rows) < 7 or sum(len(xs) < 4 for xs in rows.values()) > 2
            or sum(len(ys) >= 4 for ys in columns.values()) < 5):
        return False
    # Unknown fonts can encode notes as ordinary letters.
    families = ('timesnewroman', 'copperplategothic', 'helvetica', 'arial', 'lucidacalligraphy')
    for c in chars:
        font = (c.get('fontname') or '').split('+')[-1].lower().replace(' ', '')
        text = c.get('text') or ''
        if font == 'symbol' and text == '\uf0b7':
            continue
        if (not font.startswith(families) or '(cid:' in text or any(
                '\ue000' <= ch <= '\uf8ff' or '\u2669' <= ch <= '\u266f' for ch in text)):
            return False
    return True


def _is_digital_prose_pg(pg, chars: list[dict]) -> bool:
    from .vector import (  # noqa: PLC0415
        _is_aloisen, _is_nwc, _is_smufl, _is_sonata, _is_special_music,
    )

    if pg.images:
        return False
    if (len(pg.lines) + len(pg.rects) + len(pg.curves)) >= 5:
        return _text_table(pg, chars)
    if len(chars) < 20:
        return False
    byz_skip = ('BZByzantina', 'BZFthores', 'BZIson', 'BZLoipa', 'BZXronos', 'BZPalaia',
                'EZPsaltica', 'EZ-Psaltica', 'EZ Psaltica', 'EZSpecial', 'EZ-Special', 'EZ Special',
                'EZFthora', 'EZ-Fthora', 'EZ Fthora', 'EZOxeia', 'EZ-Oxeia', 'EZ Oxeia', 'Neanes', 'Psaltica', 'Byzant')
    rule_chars = 0
    for c in chars:
        fn = c.get('fontname') or ''
        fn_low = fn.lower()
        if ('tte' in fn_low or _is_sonata(fn) or _is_smufl(fn) or _is_aloisen(fn)
                or _is_nwc(fn) or _is_special_music(fn) or any(bf.lower() in fn_low for bf in byz_skip)):
            return False
        txt = c.get('text') or ''
        if '(cid:' in txt or any('\ue000' <= ch <= '\uf8ff' for ch in txt):
            return False
        if txt in ('_', '-', '=', '\u2013', '\u2014', '\u2015', '\u2500'):
            rule_chars += 1
            if rule_chars >= 20:
                return False
    return True


def _is_non_byzantine_pg(pg, chars: list[dict]) -> bool:
    from .vector import (  # noqa: PLC0415
        _is_aloisen, _is_nwc, _is_smufl, _is_sonata, _is_special_music,
    )

    other_byz = (
        'bzbyzantina', 'bzfthores', 'bzison', 'bzloipa', 'bzxronos', 'bzpalaia',
        'mkbyz', 'kalophonia', 'pandora', 'melodos', 'neume', 'byzant',
        'mousik', 'papadike', 'synergia',
    )
    safe_pua_fonts = (
        'neanes', 'ezpsaltica', 'ez-psaltica', 'ezspecial', 'ez-special',
        'ezfthora', 'ez-fthora', 'ezoxeia', 'ez-oxeia', 'ezomega',
        'albxhr', 'symbol', 'wingdings', 'webdings',
    )
    pg_w = max(1.0, float(pg.width))
    pg_h = max(1.0, float(pg.height))
    pg_area = pg_w * pg_h
    imgs = pg.images
    if imgs:
        img_area = sum(max(0.0, float(im.get('width', 0.0))) * max(0.0, float(im.get('height', 0.0))) for im in imgs)
        if (len(imgs) >= 3 or img_area >= 0.20 * pg_area
                or any(float(im.get('width', 0.0)) >= 0.50 * pg_w and float(im.get('height', 0.0)) >= 0.05 * pg_h for im in imgs)):
            return False

    west_music_chars = 0
    rule_chars = 0
    for c in chars:
        fn = c.get('fontname') or ''
        fn_clean = fn.split('+')[-1].strip().lower()
        if (not fn_clean or fn_clean in ('unknown', '[none]', 'none')
                or 'cidfont' in fn_clean or 'tte' in fn_clean
                or re.fullmatch(r'f\d+|t3.*|font0.*', fn_clean) is not None):
            return False
        if any(ob in fn_clean for ob in other_byz):
            return False
        if 'psalt' in fn_clean and 'ezpsalt' not in fn_clean and 'ez-psalt' not in fn_clean:
            return False
        txt = c.get('text') or ''
        if '(cid:' in txt:
            return False
        is_west_m = (_is_sonata(fn) or _is_smufl(fn) or _is_aloisen(fn) or _is_nwc(fn))
        if is_west_m and txt and not txt.isspace():
            west_music_chars += 1
        if any('\ue000' <= ch <= '\uf8ff' for ch in txt):
            if not (is_west_m or _is_special_music(fn) or any(sf in fn_clean for sf in safe_pua_fonts)):
                return False
        if txt in ('_', '-', '=', '\u2013', '\u2014', '\u2015', '\u2500'):
            rule_chars += 1

    if rule_chars >= 20 and west_music_chars == 0:
        return False
    if west_music_chars >= 8:
        return True
    n_strokes = len(pg.lines) + len(pg.rects) + len(pg.curves)
    return n_strokes < 20


def _is_pure_bz_pg(pg, chars: list[dict]) -> bool:
    from .vector import _is_aloisen, _is_nwc, _is_smufl, _is_sonata  # noqa: PLC0415

    if pg.images or (len(pg.lines) + len(pg.rects) + len(pg.curves)) >= 20:
        return False
    bz_tags = ('bzbyzantina', 'bzfthores', 'bzison', 'bzloipa', 'bzxronos', 'bzpalaia',
               'ez psaltica', 'ez special', 'ez fthora', 'ez oxeia')
    bz_count = 0
    for c in chars:
        fn = c.get('fontname') or ''
        if _is_sonata(fn) or _is_smufl(fn) or _is_aloisen(fn) or _is_nwc(fn):
            return False
        fn_low = fn.lower()
        if any(bt in fn_low for bt in bz_tags):
            bz_count += 1
    return bz_count >= 10


def _prescan_pdf_pages(source: Path, page_nums: list[int]) -> dict[int, dict]:
    """Single-open PDF page pre-classifier for `read_hymn` so multi-page booklets extract `page.chars` once."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return {}
    try:
        import logging
        import pdfplumber  # noqa: PLC0415
        from .byzantine import _detect_family  # noqa: PLC0415
        from .vector import _is_aloisen, _is_nwc, _is_smufl, _is_sonata  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        out_meta: dict[int, dict] = {}
        with pdfplumber.open(str(source)) as pdf:
            n_total = len(pdf.pages)
            for pno in page_nums:
                if not (1 <= pno <= n_total) or pno in out_meta:
                    continue
                pg = pdf.pages[pno - 1]
                chars = pg.chars
                is_prose = _is_digital_prose_pg(pg, chars)
                byz_fam = None if is_prose else _detect_family(chars)
                pure_bz = False if (is_prose or byz_fam is not None) else _is_pure_bz_pg(pg, chars)
                non_byz = True if is_prose else (False if (byz_fam is not None or pure_bz) else _is_non_byzantine_pg(pg, chars))
                has_west_char = False if is_prose else any(
                    _is_sonata(c.get('fontname') or '') or _is_smufl(c.get('fontname') or '')
                    or _is_aloisen(c.get('fontname') or '') or _is_nwc(c.get('fontname') or '')
                    or 'tte' in (c.get('fontname') or '').lower() or '(cid:' in (c.get('text') or '')
                    for c in chars
                )
                no_west_staff = (
                    byz_fam is not None and not has_west_char
                    and (len(pg.lines) + len(pg.rects)) < 5
                )
                out_meta[pno] = {
                    'digital_prose': is_prose,
                    'byz_family': byz_fam,
                    'pure_bz': pure_bz,
                    'non_byz': non_byz,
                    'skip_vec_west': is_prose or pure_bz or no_west_staff,
                }
        return out_meta
    except Exception:
        return {}


def _is_digital_prose_page(source: Path, page: int) -> bool:
    """Check for digital prose and tables before the page render."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return False
    try:
        import logging
        import pdfplumber  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        with pdfplumber.open(str(source)) as pdf:
            if not (1 <= page <= len(pdf.pages)):
                return False
            pg = pdf.pages[page - 1]
            return _is_digital_prose_pg(pg, pg.chars)
    except Exception:
        return False


def _is_non_byzantine_pdf_page(source: Path, page: int) -> bool:
    """Returns True when a PDF page (after `drawn_byzantine` already returned None) provably holds no
    non-vector, scanned, outlined, or BZByzantina Byzantine notation — i.e., pure digital prose, blank divider,
    small-icon cover/title page, or vector Western staff page — so `--notation byzantine` skips 300-DPI
    `pdftoppm` rendering and scanned-Byzantine OMR."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return False
    try:
        import logging
        import pdfplumber  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        with pdfplumber.open(str(source)) as pdf:
            if not (1 <= page <= len(pdf.pages)):
                return False
            pg = pdf.pages[page - 1]
            return _is_non_byzantine_pg(pg, pg.chars)
    except Exception:
        return False


def _is_pure_bz_font_page(source: Path, page: int) -> bool:
    """Returns True when a PDF page is a digital legacy-font Byzantine page (e.g. BZByzantina) with zero raster
    images, <20 vector strokes, and zero Western music fonts, so Western `read_hymn` on a Dual PDF skips it cleanly."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return False
    try:
        import logging
        import pdfplumber  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        with pdfplumber.open(str(source)) as pdf:
            if not (1 <= page <= len(pdf.pages)):
                return False
            pg = pdf.pages[page - 1]
            return _is_pure_bz_pg(pg, pg.chars)
    except Exception:
        return False


def drawn(source: Path, page: int, name: str | None) -> dict | None:
    """What the drawing of a PDF page gives, when notation software wrote it: no image is read. None for a scan,
    and when pdfplumber is not installed (the page is then read as an image)."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return None
    try:
        from .vector import read_pdf_page  # noqa: PLC0415
        return read_pdf_page(source, page, title=name or '')
    except (ImportError, OSError):
        return None
    except Exception as exc:
        if type(exc).__module__.startswith(('pdfminer', 'pdfplumber')):
            return None
        raise


def drawn_byzantine(source: Path, page: int, name: str | None, state_before: dict | None = None) -> dict | None:
    """What a vector Byzantine notation PDF page gives (Neanes SBMuFL or St. Anthony's EZ fonts; needs pdfplumber).
    Returns None when the page does not hold decodable vector Byzantine notation."""
    if source.suffix.lower() != '.pdf' or not source.is_file():
        return None
    try:
        from .byzantine import read_byzantine_page  # noqa: PLC0415
        score = read_byzantine_page(source, page, title=name or '', state_before=state_before)
        if score and (cue := score.pop('_scan_prefix', None)):
            from . import byz_prefix

            grey, _ = load(source, page)
            if grey is not None:
                return byz_prefix.read(grey, cue, score, name or '', state_before)
        return score
    except (ImportError, OSError):
        return None
    except Exception as exc:
        if type(exc).__module__.startswith(('pdfminer', 'pdfplumber')):
            return None
        raise


def scanned_byzantine(source: Path, page: int, name: str | None, grey=None,
                      state_before: dict | None = None, ocr: bool = False,
                      drawing: str = 'auto', language: str | None = None) -> dict | None:
    """Reads a scanned, photographed, outlined, or non-vector (e.g. BZByzantina) Byzantine page."""
    # Never misread a pure digital prose page or a vector Western page on a dual-notation PDF as scanned Byzantine!
    if grey is None and source.suffix.lower() == '.pdf' and source.is_file() and drawing == 'auto':
        if _is_digital_prose_page(source, page):
            return None
        if drawn(source, page, None) is not None:
            return None
    if grey is None:
        grey, _ = load(source, page)
        if grey is None:
            return None
    # Guard against scanned Western staff pages (5-line staves)
    flat = flat_paper(grey)
    staves = find_staves(flat)
    if staves:
        gw = float(grey.shape[1]) or 1.0
        max_span = max(float(st['right'] - st['left']) for st in staves) / gw
        if len(staves) >= 3 and max_span >= 0.45:
            return None
        # Low-staff-count or narrow hit (e.g. decorative horizontal rules/borders): verify whether
        # Western OMR actually finds musical content before rejecting Byzantine OMR.
        if max_span >= 0.35:
            systems = find_systems(flat, staves)
            st_kept, sys_kept = lost_staves(flat, staves, systems)
            if st_kept:
                from .reader import read_page  # noqa: PLC0415
                clean, places = clean_page(flat, st_kept, sys_kept)
                w_res = read_page(clean, places)
                if (len(w_res.get('notes') or ()) >= 2
                        or len(w_res.get('heads') or ()) >= 2
                        or any(b.get('rests') for pt in (w_res.get('parts') or ()) for b in pt)):
                    return None
    page_text = ''
    pdf_words: list[dict] | None = None
    annotation_words = []
    excerpt = None
    if drawing == 'auto' and source.suffix.lower() == '.pdf' and source.is_file():
        try:
            import logging
            import pdfplumber  # noqa: PLC0415

            logging.getLogger('pdfminer').setLevel(logging.ERROR)
            with pdfplumber.open(str(source)) as pdf:
                if 1 <= page <= len(pdf.pages):
                    pg = pdf.pages[page - 1]
                    sx = grey.shape[1] / float(pg.width)
                    sy = grey.shape[0] / float(pg.height)
                    from .vector import covered_score, extract_decoded_pdf_words  # noqa: PLC0415
                    from . import byz_repeats  # noqa: PLC0415
                    annotation_words = [dict(w, x0=w['x0'] * sx, x1=w['x1'] * sx,
                                             top=w['top'] * sy, bottom=w['bottom'] * sy)
                                        for w in byz_repeats.text_annotations(pg)]
                    raw_words, _ = extract_decoded_pdf_words(pg)
                    skip_fonts = ('BZByzantina', 'BZFthores', 'BZIson', 'BZLoipa', 'BZXronos', 'BZPalaia',
                                  'EZPsaltica', 'EZ-Psaltica', 'EZ Psaltica', 'EZSpecial', 'EZ-Special', 'EZ Special',
                                  'EZFthora', 'EZ-Fthora', 'EZ Fthora', 'EZOxeia', 'EZ-Oxeia', 'EZ Oxeia', 'Neanes')
                    kept = [
                        w for w in raw_words
                        if (w.get('fontname') or '').lower() not in ('', 'unknown')
                        and '(cid:' not in (w.get('text') or '')
                        and not any(sf in (w.get('fontname') or '') for sf in skip_fonts)
                    ]
                    page_text = ' '.join(w['text'] for w in kept[:40])
                    if kept:
                        from . import byz_excerpt, byz_tempo  # noqa: PLC0415
                        if 'alternat' in page_text.lower() and _is_pure_bz_pg(pg, pg.chars):
                            excerpt = byz_excerpt.read(pg.chars, kept, grey, sx, sy)
                        tempos = byz_tempo.words(pg.chars)
                        if tempos and covered_score(pg):
                            tempos = byz_tempo.visible_words(grey, tempos, sx, sy)
                        kept.extend(tempos)
                        pdf_words = [{
                            'text': w['text'],
                            'fontname': w.get('fontname', ''),
                            'x0': float(w['x0']) * sx,
                            'x1': float(w['x1']) * sx,
                            'top': float(w['top']) * sy,
                            'bottom': float(w['bottom']) * sy,
                        } for w in kept]
        except Exception:
            pass
    from .byz_scan import read_byzantine_image  # noqa: PLC0415
    bres = read_byzantine_image(grey, title=name or '', state_before=state_before,
                                page_text=page_text, pdf_words=pdf_words, ocr=ocr,
                                language=language, excerpt=excerpt, annotation_words=annotation_words)
    if staves and bres is not None:
        n_mel = sum(1 for n in (bres.get('notes') or ()) if not n.get('ison'))
        if n_mel < 6:
            return None
    return bres


def word_list(path: str | None, ocr: bool = False, language: str | None = None):
    """The list of words for the words of a scan: from --words / SCOREREADER_WORDS, or the bundled offline English
    lexicon when `ocr` is enabled with English active and no path is given. Passing 'off' disables the lexicon."""
    path = path or setting('WORDS')
    if path and path.lower() in ('off', 'none'):
        return None
    if not path:
        if not ocr:
            return None
        from . import ocr as _ocr, scripts as _scripts  # noqa: PLC0415
        active_lang = _scripts.resolve_language(language) if language else _ocr.language()
        if not (_scripts.has_english(active_lang) or _scripts.is_auto_language(active_lang)):
            return None
        from .lyrics import default_words  # noqa: PLC0415
        return default_words()
    from .lyrics import load_words  # noqa: PLC0415
    return load_words(path)


_CID_RE = re.compile(r'\(cid:\d+\)')
_PAGE_LABEL_RE = re.compile(r'^(?:page|pg\.?|p\.?)\s*\d+(?:\s*(?:of|/)\s*\d+)?$', re.I)


def _strip_pua_and_cid(text: str) -> str:
    """Removes `(cid:...)` tokens and Private-Use-Area codepoints (`U+E000..U+F8FF`) from lyric text."""
    if not text:
        return ''
    cleaned = _CID_RE.sub('', text)
    if any('\ue000' <= ch <= '\uf8ff' for ch in cleaned):
        cleaned = ''.join(ch for ch in cleaned if not ('\ue000' <= ch <= '\uf8ff'))
    return cleaned


def _is_page_or_footer_texts(texts: list[str], allow_single_digit: bool = True) -> bool:
    """Returns True when a row of lyric tokens is a copyright/URL footer or isolated page number."""
    non_empty = [t.strip() for t in texts if t and t.strip()]
    if not non_empty:
        return True
    from .vector import _is_footer_row  # noqa: PLC0415
    if _is_footer_row([{'text': t} for t in non_empty]):
        return True
    joined = ' '.join(non_empty)
    if _PAGE_LABEL_RE.fullmatch(joined):
        return True
    if allow_single_digit and len(non_empty) == 1:
        tok = non_empty[0].strip('-–—. ')
        if tok.isdigit():
            return True
    return False


def map_pdf_words_to_clean(raw_words: list[dict], page_size: tuple[float, float], ready: dict,
                           page_idx: int = 0, *, markings=()) -> tuple[list[dict], list[dict]]:
    """Maps embedded digital PDF words (in PDF points) onto the clean page's coordinates and groups them into
    (bands, syllables) ready for `lyrics.set_under()`. Used for outlined-music PDFs whose glyphs were converted
    to curves while lyrics stayed digital text."""
    import numpy as np  # noqa: PLC0415
    from .scripts import normalize_lyric  # noqa: PLC0415
    from .staves import line_y  # noqa: PLC0415
    from .vector import (  # noqa: PLC0415
        _HYPHENS, _VOICE_MARGIN_LABELS, _is_aloisen,
        _is_nwc, _is_smufl, _is_sonata, _is_special_music, _is_symbolic_ornament_font,
    )

    pg_w, pg_h = float(page_size[0]), float(page_size[1])
    grey = ready.get('grey')
    staves = ready.get('staves') or []
    places = ready.get('places') or []
    if grey is None or not staves or not places or pg_w <= 0 or pg_h <= 0:
        return [], []

    sx = grey.shape[1] / pg_w
    sy = grey.shape[0] / pg_h
    space = float(np.median([st['space'] for st in staves]))
    byz_skip = ('BZByzantina', 'BZFthores', 'BZIson', 'BZLoipa', 'BZXronos', 'BZPalaia',
                'EZPsaltica', 'EZ-Psaltica', 'EZ Psaltica', 'EZSpecial', 'EZ-Special', 'EZ Special',
                'EZFthora', 'EZ-Fthora', 'EZ Fthora', 'EZOxeia', 'EZ-Oxeia', 'EZ Oxeia', 'Neanes')

    # Precompute each system's bounding interval and horizontal shift on the grey image.
    sys_info: list[dict] = []
    for place in places:
        st_idxs = place['staves']
        first_st = staves[st_idxs[0]]
        last_st = staves[st_idxs[-1]]
        mid_x0 = 0.5 * (first_st['left'] + first_st['right'])
        mid_x1 = 0.5 * (last_st['left'] + last_st['right'])
        top_grey = line_y(first_st['lines'][0], mid_x0) - (place['lines'][0][0] - place['top'])
        bot_grey = line_y(last_st['lines'][4], mid_x1) + (place['bottom'] - place['lines'][-1][4])
        dx = float(place['x'][0][0] - first_st['left'])
        sys_x0 = min(pair[0] for pair in place['x'])
        sys_x1 = max(pair[1] for pair in place['x'])
        clean_ys = np.array([y for lines in place['lines'] for y in lines], dtype=float)
        sys_info.append({
            'place': place, 'st_idxs': st_idxs, 'top_grey': top_grey, 'bot_grey': bot_grey,
            'dx': dx, 'x0': sys_x0, 'x1': sys_x1, 'clean_ys': clean_ys,
        })

    mapped: list[dict] = []
    for w in raw_words:
        fname = w.get('fontname') or ''
        if (fname.lower() in ('', 'unknown') or _is_symbolic_ornament_font(fname)
                or _is_sonata(fname) or _is_smufl(fname) or _is_aloisen(fname)
                or _is_nwc(fname) or _is_special_music(fname) or any(bf in fname for bf in byz_skip)):
            continue
        raw_text = w.get('text', '')
        if '(cid:' in raw_text or (float(w['bottom']) - float(w['top'])) < 2.0:
            continue
        raw_norm = _strip_pua_and_cid(normalize_lyric(raw_text, fname))
        if not raw_norm.strip():
            continue
        gx0, gx1 = float(w['x0']) * sx, float(w['x1']) * sx
        gtop, gbot = float(w['top']) * sy, float(w['bottom']) * sy
        gmid_x = 0.5 * (gx0 + gx1)
        gmid_y = 0.5 * (gtop + gbot)

        # Match the word to the system strip covering its vertical position on the grey image.
        owner = None
        best_dist = float('inf')
        for si in sys_info:
            if si['top_grey'] <= gmid_y <= si['bot_grey']:
                owner = si
                best_dist = 0.0
                break
            d = min(abs(gmid_y - si['top_grey']), abs(gmid_y - si['bot_grey']))
            if d < best_dist and d <= 0.75 * space:
                best_dist = d
                owner = si
        if owner is None:
            continue

        orig_ys = []
        for s_orig in owner['st_idxs']:
            st = staves[s_orig]
            cx = float(np.clip(gmid_x, st['left'], st['right']))
            for pts in st['lines']:
                orig_ys.append(line_y(pts, cx))
        orig_arr = np.array(orig_ys, dtype=float)
        order = np.argsort(orig_arr)
        orig_arr = orig_arr[order]
        clean_arr = owner['clean_ys'][order]
        dy = float(np.interp(gmid_y, orig_arr, clean_arr - orig_arr))

        cx0, cx1 = gx0 + owner['dx'], gx1 + owner['dx']
        ctop, cbot = gtop + dy, gbot + dy
        if cx1 < owner['x0'] - 2.0 * space or cx0 > owner['x1'] + 2.0 * space:
            continue
        stripped = raw_norm.strip(_HYPHENS)
        if stripped and cx1 <= owner['x0'] + 0.5 * space and stripped.lower() in _VOICE_MARGIN_LABELS:
            continue
        mapped.append({
            'raw': raw_norm, 'text': stripped,
            'x0': cx0, 'x1': cx1, 'top': ctop, 'bottom': cbot,
            'sys_x0': owner['x0'],
        })

    directions = [mark for place in places for mark in place.get('system_directions', ())]
    # The scanner can find a refrain after the PDF reader has collected the system instructions.
    directions.extend(m for m in markings if m.get('mark') == 'refrain' or m.get('text') == 'Final Refrain')
    if directions:
        from .expression import without_markings  # noqa: PLC0415
        # A printed cue and a sung word can share a row. Check each word before grouping the lyrics.
        mapped = without_markings(mapped, directions)
    if not mapped:
        return [], []

    # Cluster mapped words into horizontal rows by their baseline (`bottom`).
    mapped.sort(key=lambda item: (item['bottom'], item['x0']))
    row_groups: list[list[dict]] = []
    row_bots: list[float] = []
    for item in mapped:
        if row_groups and abs(item['bottom'] - row_bots[-1]) <= 0.45 * space:
            row_groups[-1].append(item)
            row_bots[-1] = float(np.median([it['bottom'] for it in row_groups[-1]]))
        else:
            row_groups.append([item])
            row_bots.append(item['bottom'])

    bands: list[dict] = []
    syllables: list[dict] = []
    for grp in row_groups:
        grp.sort(key=lambda item: item['x0'])
        non_empty = [it for it in grp if it['text']]
        if not non_empty:
            continue
        if _is_page_or_footer_texts([it['text'] for it in non_empty], allow_single_digit=True):
            continue

        row_syls: list[dict] = []
        for it in grp:
            raw = it['raw']
            txt = it['text']
            if not txt:
                if any(ch in _HYPHENS for ch in raw) and row_syls:
                    row_syls[-1]['join'] = True
                continue
            if raw[:1] in _HYPHENS and row_syls:
                row_syls[-1]['join'] = True
            row_syls.append({
                'text': txt,
                'x0': it['x0'],
                'x1': it['x1'],
                'join': raw[-1:] in _HYPHENS,
                'sure': 99.0,
            })
        if not row_syls:
            continue
        b_idx = len(bands)
        bands.append({
            'top': int(round(min(it['top'] for it in grp))),
            'bottom': int(round(max(it['bottom'] for it in grp))),
            'x0': int(round(min(it['x0'] for it in grp))),
            'x1': int(round(max(it['x1'] for it in grp))),
        })
        for syl in row_syls:
            syl['band'] = (page_idx, b_idx)
            syllables.append(syl)
    return bands, syllables


def attach_pdf_lyrics(source: Path, page: int, ready: dict, result: dict, page_idx: int = 0) -> int:
    """Extracts embedded digital lyrics from an outlined-music PDF page (no OCR needed) and attaches them to
    `result` via `lyrics.set_under()`. Returns the number of attached lyric entries (0 on pure scanned PDFs)."""
    if source.suffix.lower() != '.pdf' or not source.is_file() or not ready or not result or not result.get('layers'):
        return 0
    try:
        import logging
        import pdfplumber  # noqa: PLC0415

        logging.getLogger('pdfminer').setLevel(logging.ERROR)
        with pdfplumber.open(str(source)) as pdf:
            if not (1 <= page <= len(pdf.pages)):
                return 0
            pg = pdf.pages[page - 1]
            from .vector import covered_score, extract_decoded_pdf_words  # noqa: PLC0415
            if covered_score(pg):
                return 0
            raw_words, _ = extract_decoded_pdf_words(pg)
            if len(raw_words) < 2:
                return 0
            page_size = (float(pg.width), float(pg.height))
    except Exception:
        return 0

    bands, syllables = map_pdf_words_to_clean(raw_words, page_size, ready, page_idx=page_idx,
                                              markings=result.get('markings', ()))
    if not bands or not syllables:
        return 0
    from .lyrics import set_under  # noqa: PLC0415
    from .music import musicxml  # noqa: PLC0415
    orig_words = result['layers'].get('words')
    result['layers']['words'] = bands
    try:
        count = set_under(result, syllables, page=page_idx)
    finally:
        result['layers']['words'] = orig_words
    if count > 0:
        result['pdf_lyrics'] = True
        result['musicxml'] = musicxml(result['parts'], result.get('title', ''), result.get('names'))
    return count


def attach_ocr_lyrics_to_vector(source: Path, page: int, result: dict, lex=None,
                                opened: dict | None = None, page_idx: int = 0,
                                language: str | None = None) -> int:
    """Automatic 300-DPI lyric-band OCR fallback for digital vector PDF pages whose lyric font lacks a deterministic
    glyph map (`needs_lyric_ocr=True`) when `--tesseract` (`ocr=True`) is enabled. Attaches OCR'd lyric rows onto
    the exact vector notes of `ocr_target_staves` while preserving deterministic digital lyrics on other staves."""
    if (source.suffix.lower() != '.pdf' or not source.is_file() or not result
            or not result.get('vector') or not result.get('needs_lyric_ocr')):
        return 0
    vec_staves = result.get('vec_staves') or []
    pg_size = result.get('page_size')
    target_staves = set(result.get('ocr_target_staves') or ())
    if not vec_staves or not pg_size or pg_size[0] <= 0 or pg_size[1] <= 0 or not target_staves:
        return 0
    part_notes = result.get('part_notes') or []
    orig_notes = result.get('notes') or []
    if len(part_notes) != len(orig_notes):
        return 0
    mel_indices = [
        i for i, rn in enumerate(orig_notes)
        if not rn.get('ison') and int(rn.get('staff', -1)) in target_staves
    ]
    if not mel_indices:
        return 0

    grey, _ = load(source, page)
    if grey is None:
        return 0
    grey = flat_paper(grey)
    gh, gw = grey.shape[:2]
    if gw <= 0 or gh <= 0:
        return 0
    sx = gw / float(pg_size[0])
    sy = gh / float(pg_size[1])

    places: list[dict] = []
    for sys_id in sorted({int(st['system']) for st in vec_staves}):
        sys_sts = [st for st in vec_staves if int(st['system']) == sys_id]
        lines_px = [[float(y) * sy for y in st['lines']] for st in sys_sts]
        xs_px = [(int(round(float(st['x0']) * sx)), int(round(float(st['x1']) * sx))) for st in sys_sts]
        gap_px = max(2.0, float(sys_sts[0]['gap']) * sy)
        top_px = max(0, int(round(lines_px[0][0] - 4.0 * gap_px)))
        bot_px = min(gh, int(round(lines_px[-1][4] + 10.5 * gap_px)))
        places.append({
            'lines': lines_px,
            'x': xs_px,
            'top': top_px,
            'bottom': bot_px,
            'staves': [int(st['index']) for st in sys_sts],
        })

    from .layers import read_layers  # noqa: PLC0415
    from .lyrics import set_under  # noqa: PLC0415
    from .music import musicxml  # noqa: PLC0415
    from .ocr import read_rows  # noqa: PLC0415
    from .words import word_bands  # noqa: PLC0415

    try:
        layers = read_layers(grey, places)
    except ValueError:
        return 0
    layers['grey'] = grey
    all_bands = word_bands(layers)
    if not all_bands:
        return 0

    l_staves = layers.get('staves') or []
    kept_raw: list[tuple[int, dict]] = []
    old_to_new: dict[int, int] = {}
    for old_idx, band in enumerate(all_bands):
        over = [i for i, st in enumerate(l_staves) if st['rows'][4] < band['top']]
        if not over:
            continue
        up_i = max(over, key=lambda i: l_staves[i]['rows'][4])
        if up_i in target_staves:
            old_to_new[old_idx] = len(kept_raw)
            kept_raw.append((old_idx, band))
    if not kept_raw:
        return 0

    kept_bands: list[dict] = []
    for _, band in kept_raw:
        b_copy = dict(band)
        for ref_k in ('with', 'twin'):
            if ref_k in b_copy:
                if b_copy[ref_k] in old_to_new:
                    b_copy[ref_k] = old_to_new[b_copy[ref_k]]
                else:
                    b_copy.pop(ref_k, None)
        kept_bands.append(b_copy)
    layers['words'] = kept_bands

    proxy_notes = [dict(orig_notes[i], x=float(orig_notes[i]['x']) * sx) for i in mel_indices]
    proxy_part_notes = [part_notes[i] for i in mel_indices]
    proxy_bars = {
        int(s_idx): [float(bx) * sx for bx in bxs]
        for s_idx, bxs in (result.get('bars') or {}).items()
    }
    proxy_res = {
        'layers': layers,
        'notes': proxy_notes,
        'part_notes': proxy_part_notes,
        'bars': proxy_bars,
    }
    open_state = opened if opened is not None else {}
    syls = read_rows(layers, page_idx, lex, open_state, language_spec=language)
    if layers.get('detected_language'):
        result['detected_language'] = layers['detected_language']
    if not syls:
        return 0
    # Hygiene: strip any PUA/(cid:...) artifacts and drop copyright/footer/page-number bands.
    clean_syls: list[dict] = []
    by_band: dict[object, list[dict]] = {}
    for syl in syls:
        txt_s = _strip_pua_and_cid(str(syl.get('text') or ''))
        if not txt_s.strip():
            continue
        s_copy = dict(syl, text=txt_s) if txt_s != syl.get('text') else syl
        by_band.setdefault(s_copy.get('band'), []).append(s_copy)
    last_staff_bot = max((st['rows'][4] for st in l_staves), default=0.0)
    last_gap_px = max(2.0, float(vec_staves[-1]['gap']) * sy)
    for b_key, b_syls in by_band.items():
        b_idx = b_key[1] if isinstance(b_key, tuple) and len(b_key) >= 2 else None
        is_bottom_margin = (
            b_idx is not None and 0 <= b_idx < len(kept_bands)
            and kept_bands[b_idx]['top'] > last_staff_bot + 3.5 * last_gap_px
        )
        if _is_page_or_footer_texts([s['text'] for s in b_syls], allow_single_digit=is_bottom_margin):
            continue
        clean_syls.extend(b_syls)
    if not clean_syls:
        return 0
    count = set_under(proxy_res, clean_syls, page=page_idx)
    if count > 0:
        for p_note, orig_i in zip(proxy_notes, mel_indices):
            rn = orig_notes[orig_i]
            for key_l in ('lyric', 'syllabic', 'lyrics'):
                if key_l in p_note:
                    rn[key_l] = p_note[key_l]
        result['ocr_lyrics'] = True
        result['musicxml'] = musicxml(result['parts'], result.get('title', ''), result.get('names'))
    return count


def set_words(read: list[dict], lex, shapes: str | None = None, name: str = '',
              ocr: bool = False, language: str | None = None, keep: dict | None = None) -> int:
    """Reads the words of the pages of a hymn that were read as images, all pages together (one copyist draws a
    letter the same way on each page), and sets each syllable under its note. Returns how many were set.

    `shapes` names a file of letter shapes (--shapes): the shapes that earlier hymns named help to name the letters
    of this hymn, and the shapes that this hymn names are added to the file under `name` (in place of the ones it
    held under that name).

    `keep` (for --review): a dict that receives, for id() of each page's result, the syllables that were read on it
    (with Tesseract's confidence), so the review page can show the uncertain ones. It changes nothing that is set."""
    from .letters import page_glyphs
    images = [(i, result) for i, result in enumerate(read) if result.get('layers') and not result.get('pdf_lyrics')]
    if not images:
        return 0
    if ocr:
        opened = {}
        return sum(_page_ocr(result, i, lex, opened, language, keep) for i, result in images)
    glyphs = [glyph for i, result in images for glyph in page_glyphs(result['layers'], i)]
    return _set_glyphs(images, glyphs, lex, shapes, name, keep)


def _page_ocr(result: dict, number: int, lex, opened: dict, language: str | None, keep: dict | None) -> int:
    """Read one scan. Carry incomplete words across page boundaries."""
    from .expression import without_markings
    from .lyrics import set_under
    from .music import musicxml
    from .ocr import read_rows

    layers = result['layers']
    rows = read_rows(layers, number, lex, opened, language_spec=language)
    instructions = result.get('markings', []) + result.get('dynamics', [])
    rows = without_markings(rows, instructions, layers.get('words'))
    if layers.get('detected_language'):
        result['detected_language'] = layers['detected_language']
    if keep is not None:
        keep[id(result)] = list(rows)
    count = set_under(result, rows, number)
    result['musicxml'] = musicxml(result['parts'], result.get('title', ''), result.get('names'))
    return count


def _set_glyphs(images, glyphs, lex, shapes, name, keep) -> int:
    """Compare the letter shapes across all the pages of one hymn."""
    from .lyrics import load_shapes, read_words, save_shapes, set_under
    from .music import musicxml

    if shapes:
        known = [shape for shape in load_shapes(shapes) if shape['source'] != name]
        learned: list[dict] = []
        syllables = read_words(glyphs, lex, known, learned, name)
        if learned:
            save_shapes(shapes, known + learned)
    else:
        syllables = read_words(glyphs, lex)
    count = 0
    for number, result in images:
        if keep is not None:
            keep[id(result)] = [s for s in syllables if (s.get('band') or (None,))[0] == number]
        count += set_under(result, syllables, number)
        result['musicxml'] = musicxml(result['parts'], result.get('title', ''), result.get('names'))
    return count


def _merge_detected_languages(results: list[dict]) -> str | None:
    """Combines per-page `detected_language` codes into one canonical Tesseract spec (`eng` first if present)."""
    codes: list[str] = []
    for res in results:
        dl = res.get('detected_language')
        if dl:
            for code in str(dl).split('+'):
                if code and code not in codes:
                    codes.append(code)
    if not codes:
        return None
    if 'eng' in codes:
        codes = ['eng'] + [c for c in codes if c != 'eng']
    return '+'.join(codes)


def _count_result_notes(result: dict) -> int:
    """Counts all pitched non-rest notes emitted into MusicXML/ABC across `result['parts']`
    (including `reader.py` Ison drone parts omitted from `result['notes']`)."""
    parts = result.get('parts')
    if parts is not None:
        return sum(
            1 for part in parts for bar in part for note in (bar.get('notes') or ())
            if not note.get('rest') and int(note.get('voice', 1)) >= 1
        )
    return len(result.get('notes') or ())


def _count_result_syllables(result: dict) -> int:
    """Counts all pitched non-rest notes carrying a lyric across `result['parts']`."""
    parts = result.get('parts')
    if parts is not None:
        return sum(
            1 for part in parts for bar in part for note in (bar.get('notes') or ())
            if not note.get('rest') and int(note.get('voice', 1)) >= 1
            and (note.get('lyric') or note.get('lyrics'))
        )
    return sum(1 for note in (result.get('notes') or ()) if note.get('lyric') or note.get('lyrics'))


def _write_score_exports(out: Path, name: str, result: dict,
                         write_abc: bool = False, split_voices: bool = False) -> int | None:
    """Writes `<name>.musicxml` and optional `<name>.abc` from `result`, applying `explode_voices` when requested."""
    parts = result.get('parts')
    names = result.get('names')
    title = result.get('title') or name
    if split_voices and parts is not None and not result.get('byzantine'):
        from .music import explode_voices, musicxml  # noqa: PLC0415
        exp_parts, exp_names = explode_voices(parts, names)
        (out / f'{name}.musicxml').write_text(musicxml(exp_parts, title, exp_names), encoding='utf-8')
        if write_abc:
            from .abc_export import to_abc  # noqa: PLC0415
            (out / f'{name}.abc').write_text(to_abc(exp_parts, title, exp_names), encoding='utf-8')
        return len(exp_parts)
    (out / f'{name}.musicxml').write_text(result['musicxml'], encoding='utf-8')
    if write_abc and parts is not None:
        from .abc_export import to_abc  # noqa: PLC0415
        (out / f'{name}.abc').write_text(to_abc(parts, title, names), encoding='utf-8')
    return None


def _page_label(source: Path, page: int, number: int | None = None) -> str:
    where = f'{source.name}, page {page}' if source.suffix.lower() == '.pdf' else source.name
    return where if number is None else f'Page {number} \u00b7 {where}'


def _write_review(out: Path, name: str, entries: list[tuple], parts: list, names: dict | None, *,
                  write_abc: bool = False, split_voices: bool = False, byzantine: bool = False,
                  play: tuple | None = None, keep: dict | None = None):
    """Writes <name>.review.html (--review) after every other output was written; it reads what was read and
    changes none of it. `entries`: (result, stem, source, page, label) for each page that was read."""
    from .review import page_entry, try_write_review  # noqa: PLC0415
    pages = [page_entry(result, out, stem, source, page, label, syllables=(keep or {}).get(id(result)))
             for result, stem, source, page, label in entries]
    xml_path, abc_path = out / f'{name}.musicxml', out / f'{name}.abc'
    musicxml_text = xml_path.read_text(encoding='utf-8') if xml_path.is_file() else None
    abc_text = abc_path.read_text(encoding='utf-8') if (write_abc and abc_path.is_file()) else None
    play_parts = play_names = None
    if play is not None:
        play_parts, play_names = play
    elif split_voices and not byzantine and parts:
        from .music import explode_voices  # noqa: PLC0415
        play_parts, play_names = explode_voices(parts, names)
    return try_write_review(out, name, pages, parts, names, title=name, musicxml_text=musicxml_text,
                            abc_text=abc_text, play_parts=play_parts, play_names=play_names, byzantine=byzantine)


def write_page(out: Path, name: str, result: dict, write_abc: bool = False,
               split_voices: bool = False) -> None:
    """Writes what was read on a page that was read as an image: its notes as MusicXML, JSON, and optional ABC."""
    _write_score_exports(out, name, result, write_abc=write_abc, split_voices=split_voices)
    (out / f'{name}.notes.json').write_text(json.dumps(
        {'notes': result['notes'], 'dynamics': result.get('dynamics', []), 'markings': result.get('markings', []),
         'staves': result['staves'], 'systems': result['systems'],
         'key': result['key'], 'clefs': result['clefs'], 'space': result['layers']['space']},
        ensure_ascii=False), encoding='utf-8')


def read_one(command: str, source: Path, page: int, out: Path, name: str | None = None, drawing: str = 'auto',
             key_before: int | None = None, clefs_before: list[str] | None = None, key_hymn: int | None = None,
             looked: tuple | None = None, lex=None, shapes: str | None = None, ocr: bool = False,
             ties_before: list | None = None, meter_before: tuple | None = None,
             write_abc: bool = False, notation: str = 'auto',
             byzantine_state: dict | None = None, page_idx: int = 0,
             language: str | None = None, split_voices: bool = False,
             write_review: bool = False) -> tuple[int, dict, dict | None]:
    """Does `command` ('read', 'layers' or 'layout') on one page and writes its files to `out`. Returns the exit
    code, the summary that the command prints, and what the reader gave (None when nothing was read). `looked` is
    what a first look at the page gave already: (the drawing's result or None, what prepare() gave or None). With
    `lex` (a list of words) the words of an image page are read too. `ties_before`: the notes that a tie leaves
    over the end of the page before (see scorereader.reader.read_page)."""
    start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    result, ready = looked if looked else (None, None)
    if command == 'read' and result is None and looked is None:
        if notation == 'byzantine':
            if not source.is_file():
                print(f'ScoreReader: cannot open {source}. Give a PNG image or a PDF file.', file=sys.stderr)
                return 2, {}, None
            if source.suffix.lower() == '.pdf' and drawing == 'auto':
                result = drawn_byzantine(source, page, name, state_before=byzantine_state)
                if result is None and not _is_non_byzantine_pdf_page(source, page):
                    result = scanned_byzantine(source, page, name, state_before=byzantine_state,
                                               ocr=ocr, drawing=drawing, language=language)
            else:
                result = scanned_byzantine(source, page, name, state_before=byzantine_state,
                                           ocr=ocr, drawing=drawing, language=language)
            if result is None:
                loc = f'{source}, page {page}' if source.suffix.lower() == '.pdf' else str(source)
                print(f'ScoreReader: no Byzantine notation found on {loc}.', file=sys.stderr)
                return 1, {'name': name or (f'{source.stem}-p{page}' if source.suffix.lower() == '.pdf' else source.stem), 'staves': 0}, None
        elif drawing == 'auto':
            # A PDF that notation software wrote holds its signs and its words as they are: no image is read.
            result = drawn(source, page, name)
            if result is None and notation == 'auto':
                result = drawn_byzantine(source, page, name, state_before=byzantine_state)
    if result is not None:
        name = name or (f'{source.stem}-p{page}' if source.suffix.lower() == '.pdf' else source.stem)
        if command == 'read' and ocr and result.get('vector') and result.get('needs_lyric_ocr'):
            attach_ocr_lyrics_to_vector(source, page, result, lex=lex, page_idx=page_idx, language=language)
        exp_count = _write_score_exports(out, name, result, write_abc=write_abc, split_voices=split_voices)
        is_vec = bool(result.get('vector', True))
        notes_payload = {'notes': result['notes'], 'dynamics': result.get('dynamics', []), 'markings': result.get('markings', []),
                         'staves': result['staves'], 'systems': result['systems'],
                         'key': result['key'], 'clefs': result['clefs'], 'drawing': is_vec}
        summary = {'name': name, 'staves': result['staves'], 'systems': result['systems'],
                   'symbols': 'byzantine' if result.get('byzantine') else 'drawing',
                   'notes': _count_result_notes(result),
                   'syllables': _count_result_syllables(result),
                   'key': result['key'], 'clefs': result['clefs'], 'seconds': round(time.time() - start, 1)}
        if exp_count is not None:
            summary['parts'] = exp_count
        if result.get('detected_language'):
            summary['detected_language'] = result['detected_language']
        if result.get('byzantine'):
            notes_payload.update(byzantine=True, family=result.get('byzantine_family'), mode=result.get('mode'))
            summary.update(notation='byzantine', family=result.get('byzantine_family'), mode=result.get('mode'))
        (out / f'{name}.notes.json').write_text(json.dumps(notes_payload, ensure_ascii=False), encoding='utf-8')
        if write_review and command == 'read':
            _write_review(out, name, [(result, name, source, page, _page_label(source, page))],
                          result.get('parts') or [], result.get('names'), write_abc=write_abc,
                          split_voices=split_voices, byzantine=bool(result.get('byzantine')))
        return 0, summary, result
    ready = ready or prepare(source, page, drawing=drawing)
    if ready is None:
        print(f'ScoreReader: cannot open {source}. Give a PNG image or a PDF file.', file=sys.stderr)
        return 2, {}, None
    grey, staves = ready['grey'], ready['staves']
    name = name or ready['stem']
    if not staves:
        if command == 'read' and notation == 'auto':
            byz_img = scanned_byzantine(source, page, name, grey=grey, state_before=byzantine_state,
                                        ocr=ocr, drawing=drawing, language=language)
            if byz_img is not None:
                return read_one(command, source, page, out, name, drawing, looked=(byz_img, None),
                                write_abc=write_abc, notation='byzantine',
                                byzantine_state=byzantine_state, language=language,
                                write_review=write_review)
        print(f'ScoreReader: no staff found on {source}' + (f', page {page}' if source.suffix.lower() == '.pdf' else '')
              + '. Check that the page is upright and holds music.', file=sys.stderr)
        return 1, {'name': name, 'staves': 0}, None
    systems, clean, places = ready['systems'], ready['clean'], ready['places']
    cv2.imwrite(str(out / f'{name}.clean.png'), clean)
    cv2.imwrite(str(out / f'{name}.staves.png'), cv2.resize(draw(grey, staves), None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
    layout = {'source': str(source), 'page': page, 'width': int(grey.shape[1]), 'height': int(grey.shape[0]),
              'staves': staves, 'systems': systems, 'clean_page': places}
    (out / f'{name}.layout.json').write_text(json.dumps(layout))
    summary = {'name': name, 'staves': len(staves), 'systems': [len(system) for system in systems]}
    result = None
    if command in ('layers', 'read'):
        from .layers import picture, read_layers  # noqa: PLC0415
        from .reader import read_page  # noqa: PLC0415
        if command == 'layers':
            cv2.imwrite(str(out / f'{name}.layers.png'), picture(read_layers(clean, places)))
        else:
            result = read_page(clean, places, title=name, key_before=key_before, clefs_before=clefs_before, key_hymn=key_hymn,
                               ties_before=ties_before, layers=ready.get('layers'), meter_before=meter_before)
            cv2.imwrite(str(out / f'{name}.layers.png'), picture(result['layers']))
            pdf_syls = attach_pdf_lyrics(source, page, ready, result, page_idx=page_idx) if drawing == 'auto' else 0
            review_syls: dict | None = {} if (write_review and command == 'read') else None
            if pdf_syls:
                summary['syllables'] = pdf_syls
            elif lex or ocr:
                summary['syllables'] = set_words([result], lex, shapes, name, ocr, language=language, keep=review_syls)
                if result.get('detected_language'):
                    summary['detected_language'] = result['detected_language']
            write_page(out, name, result, write_abc=write_abc, split_voices=split_voices)
            summary.update(systems=result['systems'], symbols='own', notes=_count_result_notes(result),
                           key=result['key'], clefs=result['clefs'])
            if split_voices and result.get('parts') is not None and not result.get('byzantine'):
                from .music import explode_voices  # noqa: PLC0415
                summary['parts'] = len(explode_voices(result['parts'], result.get('names'))[0])
    summary['seconds'] = round(time.time() - start, 1)
    if write_review and command == 'read' and result is not None:
        _write_review(out, name, [(result, name, source, page, _page_label(source, page))],
                      result.get('parts') or [], result.get('names'), write_abc=write_abc,
                      split_voices=split_voices, keep=review_syls)
    return 0, summary, result


def _parse_pages(wanted: str) -> list[int]:
    if not re.fullmatch(r'\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*', wanted):
        raise ValueError(f'invalid --pages value: {wanted!r}')
    pages = []
    for piece in wanted.split(','):
        first, sep, last = piece.partition('-')
        lo = int(first)
        hi = int(last) if sep else lo
        if lo < 1 or hi < lo:
            raise ValueError(f'invalid --pages range: {piece!r}')
        pages.extend(range(lo, hi + 1))
    return pages


def page_numbers(source: Path, wanted: str | None) -> list[int]:
    """The pages of a source to read: those of `wanted` ('2-4' or '1,3,5'), or all pages of a PDF. An image is one page."""
    if wanted is not None:
        pages = _parse_pages(wanted)
        return [1] if source.suffix.lower() != '.pdf' else pages
    if source.suffix.lower() != '.pdf':
        return [1]
    told = subprocess.run(['pdfinfo', str(source)], capture_output=True, text=True).stdout
    count = re.search(r'Pages:\s+(\d+)', told)
    return list(range(1, int(count.group(1)) + 1)) if count else [1]


def _scan_previews(tasks, prepare_page):
    """Keep at most two pending scans. Executor.map alone can queue every page."""
    if _cli_workers() == 1 or len(tasks) < 2:
        yield from map(prepare_page, tasks)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(tasks), 2):
            yield from pool.map(prepare_page, tasks[start:start + 2])


def read_hymn(sources: list[Path], out: Path, name: str | None = None, pages: str | None = None, drawing: str = 'auto',
              key_before: int | None = None, lex=None, shapes: str | None = None, ocr: bool = False,
              write_abc: bool = False, notation: str = 'auto',
              language: str | None = None, split_voices: bool = False,
              write_review: bool = False) -> tuple[int, dict]:
    """Reads the pages of a hymn in order and joins them: <name>.musicxml holds the whole hymn. Each page is also
    written as `read` writes it. The key signature holds for the whole hymn: a first look at every page lets the
    staves of all pages vote for it together. A page without a key signature has the key of the page before, and
    the clefs of the page before are a witness for the clefs of a page. With `lex` (a list of words) the words of
    the pages that were read as images are read too, all pages together.

    When a PDF holds both Western and Byzantine notation (dual-notation hymn), `notation='auto'` reads the Western
    pages (avoiding duplicate hymns) and lists the skipped Byzantine page numbers in the summary; pass
    `notation='byzantine'` to read the Byzantine pages (carrying mode/pitch/ison state across pages)."""
    from .hymn import join_pages  # noqa: PLC0415
    from .layers import read_layers  # noqa: PLC0415
    from .music import musicxml  # noqa: PLC0415
    from .reader import page_starts  # noqa: PLC0415
    from .starts import hymn_page_keys  # noqa: PLC0415
    from .words import word_bands  # noqa: PLC0415
    start = time.time()
    name = name or sources[0].stem
    review_pages: list[tuple] = []
    review_syls: dict | None = {} if write_review else None
    for source in sources:
        if not source.is_file():
            print(f'ScoreReader: cannot open {source}. Give a PNG image or a PDF file.', file=sys.stderr)
            return 2, {}

    # Dedicated Byzantine multi-page path: carries pitch, scale, and ison state across pages cleanly.
    if notation == 'byzantine':
        read, told, byz_state = [], [], None
        page_idx = 0
        for source in sources:
            pnums = page_numbers(source, pages)
            prescan = _prescan_pdf_pages(source, pnums) if (source.suffix.lower() == '.pdf' and drawing == 'auto') else {}
            for page in pnums:
                page_idx += 1
                stem = f'{name}-p{page_idx}'
                if source.suffix.lower() == '.pdf' and drawing == 'auto':
                    meta = prescan.get(page)
                    if meta is not None:
                        b_res = drawn_byzantine(source, page, stem, state_before=byz_state) if meta['byz_family'] else None
                        if b_res is None and meta['byz_family'] is None and not meta['non_byz']:
                            b_res = scanned_byzantine(source, page, stem, state_before=byz_state,
                                                      ocr=ocr, drawing=drawing, language=language)
                        elif b_res is None and meta['byz_family'] is not None and not _is_non_byzantine_pdf_page(source, page):
                            b_res = scanned_byzantine(source, page, stem, state_before=byz_state,
                                                      ocr=ocr, drawing=drawing, language=language)
                    else:
                        b_res = drawn_byzantine(source, page, stem, state_before=byz_state)
                        if b_res is None and not _is_non_byzantine_pdf_page(source, page):
                            b_res = scanned_byzantine(source, page, stem, state_before=byz_state,
                                                      ocr=ocr, drawing=drawing, language=language)
                else:
                    b_res = scanned_byzantine(source, page, stem, state_before=byz_state,
                                              ocr=ocr, drawing=drawing, language=language)
                if b_res is None:
                    told.append({'name': stem, 'source': str(source), 'page': page, 'read': False, 'staves': 0})
                    continue
                byz_state = b_res.get('byzantine_state') or byz_state
                _, summary, result = read_one('read', source, page, out, stem, drawing, looked=(b_res, None),
                                              write_abc=write_abc, notation='byzantine')
                told.append(dict(summary, source=str(source), page=page, read=True))
                read.append(result)
                if result is not None:
                    review_pages.append((result, stem, source, page, _page_label(source, page, len(read))))
        if not read:
            print(f'ScoreReader: no Byzantine notation found in {sources[0]}.', file=sys.stderr)
            return 1, {'name': name, 'pages': told}
        parts, names = join_pages(read)
        out.mkdir(parents=True, exist_ok=True)
        (out / f'{name}.musicxml').write_text(musicxml(parts, name, names), encoding='utf-8')
        if write_abc:
            from .abc_export import to_abc  # noqa: PLC0415
            (out / f'{name}.abc').write_text(to_abc(parts, name, names), encoding='utf-8')
        summary = {'name': name, 'notation': 'byzantine', 'family': read[0].get('byzantine_family'),
                   'mode': read[0].get('mode'), 'pages': told, 'parts': len(parts),
                   'bars': max((len(part) for part in parts), default=0),
                   'notes': sum(_count_result_notes(result) for result in read),
                   'syllables': sum(_count_result_syllables(result) for result in read),
                   'seconds': round(time.time() - start, 1)}
        det_lang = _merge_detected_languages(read)
        if det_lang:
            summary['detected_language'] = det_lang
        (out / f'{name}.hymn.json').write_text(json.dumps(summary, ensure_ascii=False), encoding='utf-8')
        if write_review:
            _write_review(out, name, review_pages, parts, names, write_abc=write_abc, byzantine=True)
        return 0, summary

    # The first look: single-open PDF prescan + vector Western pass across all pages first so dual
    # Western+BZByzantina booklets know `has_western` before running 300-DPI rendering on non-Western pages.
    vec_west: list[tuple[Path, int, str, dict | None, dict | None]] = []
    pdf_sizes_by_src: dict[Path, dict[int, tuple[float, float]]] = {}
    has_western = False
    for source in sources:
        pnums = page_numbers(source, pages)
        if source.suffix.lower() == '.pdf' and pnums and source not in pdf_sizes_by_src:
            pdf_sizes_by_src[source] = _pdf_page_sizes(source, min(pnums), max(pnums))
        prescan = _prescan_pdf_pages(source, pnums) if (source.suffix.lower() == '.pdf' and drawing == 'auto') else {}
        for page in pnums:
            stem = f'{name}-p{len(vec_west) + 1}'
            meta = prescan.get(page)
            if drawing == 'auto' and (meta is None or not meta['skip_vec_west']):
                result = drawn(source, page, stem)
            else:
                result = None
            if result is not None:
                has_western = True
            vec_west.append((source, page, stem, result, meta))

    # Pre-classify vector Byzantine / digital prose pages sequentially (preserving `byz_state`),
    # then run independent scanned-page `prepare()` + `read_layers()` + `word_bands()` + `page_starts()`
    # in parallel across multi-page hymns when SCOREREADER_THREADS != 1.
    stage_meta: list[tuple[dict | None, bool, bool, dict | None]] = []
    byz_state_vec = None
    has_byzantine = False
    prep_tasks: list[tuple[int, Path, int]] = []
    for idx_v, (source, page, stem, result, meta) in enumerate(vec_west):
        byz_res = None
        initial_state = byz_state_vec
        pure_bz_cand = False
        if result is None and drawing == 'auto':
            if meta is None or meta['byz_family'] is not None:
                byz_res = drawn_byzantine(source, page, stem, state_before=byz_state_vec)
            if byz_res is not None:
                has_byzantine = True
                byz_state_vec = byz_res.get('byzantine_state') or byz_state_vec
            elif meta['pure_bz'] if meta is not None else _is_pure_bz_font_page(source, page):
                pure_bz_cand = True
        is_prose = (
            result is None and byz_res is None and not pure_bz_cand and drawing == 'auto'
            and (meta['digital_prose'] if meta is not None else _is_digital_prose_page(source, page))
        )
        stage_meta.append((byz_res, pure_bz_cand, is_prose, initial_state))
        if result is None and byz_res is None and not pure_bz_cand and not is_prose:
            prep_tasks.append((idx_v, source, page))

    def _prepare_scanned_page(item: tuple[int, Path, int]) -> tuple[int, dict | None, list[dict] | None]:
        idx_p, src_p, pno_p = item
        rdy = prepare(src_p, pno_p, page_sizes=pdf_sizes_by_src.get(src_p), drawing=drawing)
        st_shown = None
        if rdy is not None and rdy['staves']:
            lay = read_layers(rdy['clean'], rdy['places'])
            lay['words'] = word_bands(lay)
            rdy['layers'] = lay
            st_shown = page_starts(rdy['clean'], rdy['places'], layers=lay)
        return idx_p, rdy, st_shown

    previews = _scan_previews(prep_tasks, _prepare_scanned_page)
    # Short hymns can reuse both previews. For longer hymns, retain only the key votes.
    stream = len(prep_tasks) + sum(pure for _, pure, prose, _ in stage_meta if not prose) > 2

    looked, shown = [], []
    dividers = set()
    byz_state = None
    for idx_v, (source, page, stem, result, meta) in enumerate(vec_west):
        byz_res, pure_bz_cand, is_prose, initial_state = stage_meta[idx_v]
        # A scan can change the mode, pitch, or ison before a digital page.
        # Reuse the first reading once the two page states agree again.
        reread = byz_res is not None and byz_state != initial_state and notation == 'auto' and not has_western
        if reread:
            byz_res = drawn_byzantine(source, page, stem, state_before=byz_state)
        if byz_res is not None:
            byz_state = byz_res.get('byzantine_state') or byz_state
        ready = None
        st_shown = None
        if pure_bz_cand:
            if has_western or notation == 'western':
                byz_res = {'byzantine': True, '_skipped_bz': True}
            elif meta['digital_prose'] if meta is not None else _is_digital_prose_page(source, page):
                is_prose = True
        if is_prose:
            ready = {'grey': None, 'stem': stem, 'staves': [], 'digital_prose': True}
        elif result is None and byz_res is None:
            if pure_bz_cand or reread:
                _, ready, st_shown = _prepare_scanned_page((idx_v, source, page))
            else:
                index, ready, st_shown = next(previews)
                assert index == idx_v
        if result is None and byz_res is None and ready is None:
            print(f'ScoreReader: cannot open {source}. Give a PNG image or a PDF file.', file=sys.stderr)
            return 2, {}
        if ready is not None and ready['staves']:
            has_western = True
        elif ready is not None and not ready['staves'] and not ready.get('digital_prose') and notation == 'auto':
            byz_res = scanned_byzantine(source, page, stem, grey=ready['grey'], state_before=byz_state,
                                        ocr=ocr, drawing=drawing, language=language)
            if byz_res is not None:
                has_byzantine = True
                byz_state = byz_res.get('byzantine_state') or byz_state
        if ready is not None:
            if ready['staves'] and stream:
                ready = None
            elif not ready['staves']:
                ready['grey'] = None
        if result is None and st_shown is None:
            dividers.add(idx_v)
        shown.append(st_shown)
        looked.append((source, page, stem, result, byz_res, ready))
    previews.close()

    # Pure Byzantine selection in auto mode: emit the Byzantine pages cleanly without running Western OMR.
    if notation == 'auto' and has_byzantine and not has_western:
        read, told = [], []
        for source, page, stem, _, byz_res, _ in looked:
            if byz_res is None:
                told.append({'name': stem, 'source': str(source), 'page': page, 'read': False, 'staves': 0})
                continue
            _, summary, result = read_one('read', source, page, out, stem, drawing, looked=(byz_res, None),
                                          write_abc=write_abc, notation='byzantine')
            told.append(dict(summary, source=str(source), page=page, read=True))
            read.append(result)
            if result is not None:
                review_pages.append((result, stem, source, page, _page_label(source, page, len(read))))
        parts, names = join_pages(read)
        out.mkdir(parents=True, exist_ok=True)
        (out / f'{name}.musicxml').write_text(musicxml(parts, name, names), encoding='utf-8')
        if write_abc:
            from .abc_export import to_abc  # noqa: PLC0415
            (out / f'{name}.abc').write_text(to_abc(parts, name, names), encoding='utf-8')
        summary = {'name': name, 'notation': 'byzantine', 'family': read[0].get('byzantine_family'),
                   'mode': read[0].get('mode'), 'pages': told, 'parts': len(parts),
                   'bars': max((len(part) for part in parts), default=0),
                   'notes': sum(_count_result_notes(result) for result in read),
                   'syllables': sum(_count_result_syllables(result) for result in read),
                   'seconds': round(time.time() - start, 1)}
        det_lang = _merge_detected_languages(read)
        if det_lang:
            summary['detected_language'] = det_lang
        (out / f'{name}.hymn.json').write_text(json.dumps(summary, ensure_ascii=False), encoding='utf-8')
        if write_review:
            _write_review(out, name, review_pages, parts, names, write_abc=write_abc, byzantine=True)
        return 0, summary

    whole, page_keys = hymn_page_keys(shown, dividers=dividers)
    opened: dict = {}
    text_count = 0
    glyphs = []
    letter_pages = []
    read, told, stems = [], [], []
    read_meta: list[tuple[Path, int, int]] = []
    byzantine_skipped: list[int] = []
    clefs_by_width: dict[int, list[str]] = {}
    clefs_before = ties_before = meter_before = None
    for (source, page, stem, result, byz_res, ready), page_key in zip(looked, page_keys, strict=True):
        if result is None and byz_res is not None:
            # Skip Byzantine pages on a dual-notation PDF when reading the Western hymn.
            byzantine_skipped.append(page)
            told.append({'name': stem, 'source': str(source), 'page': page, 'read': False,
                         'staves': 0, 'skipped': 'byzantine'})
            continue
        if result is None and ready is not None and ready.get('digital_prose'):
            out.mkdir(parents=True, exist_ok=True)
            print(f'ScoreReader: no staff found on {source}, page {page}. Check that the page is upright and holds music.',
                  file=sys.stderr)
            ties_before = None
            told.append({'name': stem, 'staves': 0, 'source': str(source), 'page': page, 'read': False})
            continue
        if result is None and ready is None:
            ready = prepare(source, page, page_sizes=pdf_sizes_by_src.get(source), drawing=drawing)
            if ready is None or not ready['staves']:
                print(f'ScoreReader: cannot read {source}, page {page}, after the key check.', file=sys.stderr)
                return 2, {}
        first = (result, ready)
        page_width = max((len(s) for s in ready['systems']), default=0) if ready and ready.get('systems') else None
        page_clefs_before = clefs_by_width.get(page_width, clefs_before) if page_width else clefs_before
        code, summary, result = read_one('read', source, page, out, stem, drawing, key_before, page_clefs_before, page_key, first,
                                         ties_before=ties_before, meter_before=meter_before, write_abc=write_abc,
                                         notation='western', page_idx=len(read), split_voices=split_voices)
        del first, ready
        ties_before = result.get('ties_out') if result is not None else None
        told.append(dict(summary, source=str(source), page=page, read=result is not None))
        if result is not None:
            layers = result.get('layers')
            if layers:
                if not result.get('pdf_lyrics'):
                    if ocr:
                        text_count += _page_ocr(result, len(read), lex, opened, language, review_syls)
                    elif lex:
                        from .letters import page_glyphs
                        letter_pages.append((len(read), result))
                        glyphs.extend(page_glyphs(layers, len(read)))
                # The review and the lyric alignment only need the page geometry.
                result['layers'] = {k: layers[k] for k in ('space', 'staves', 'words') if k in layers}
                del layers
            read.append(result)
            stems.append(stem)
            read_meta.append((source, page, len(told) - 1))
            key_before = result['key']
            sc = result.get('system_clefs')
            if not sc and result.get('parts'):
                p_names = result.get('names') or {}
                cand_clefs = [
                    next((b['clef'] for b in pt if b.get('clef')), None)
                    for idx, pt in enumerate(result['parts'])
                    if p_names.get(idx) != 'Ison'
                ]
                if cand_clefs and all(c is not None for c in cand_clefs):
                    sc = cand_clefs
            if sc:
                clefs_by_width[len(sc)] = sc
                clefs_before = sc
            page_meter = result.get('meter')
            if page_meter is None and result.get('parts'):
                for pt in result['parts']:
                    for b in reversed(pt):
                        if b.get('time') is not None:
                            page_meter = b['time']
                            break
                    if page_meter is not None:
                        break
            meter_before = page_meter or meter_before
    if not read:
        return 1, {'name': name, 'pages': told}
    if ocr:
        vec_opened: dict = {}
        for idx_p, (stem, result, (src_p, pno_p, told_i)) in enumerate(zip(stems, read, read_meta)):
            if result.get('vector') and result.get('needs_lyric_ocr'):
                if attach_ocr_lyrics_to_vector(src_p, pno_p, result, lex=lex, opened=vec_opened,
                                               page_idx=idx_p, language=language):
                    _write_score_exports(out, stem, result, write_abc=write_abc, split_voices=split_voices)
                    notes_payload = {
                        'notes': result['notes'], 'dynamics': result.get('dynamics', []), 'markings': result.get('markings', []),
                        'staves': result['staves'], 'systems': result['systems'],
                        'key': result['key'], 'clefs': result['clefs'], 'drawing': True,
                    }
                    (out / f'{stem}.notes.json').write_text(
                        json.dumps(notes_payload, ensure_ascii=False), encoding='utf-8',
                    )
                    told[told_i]['syllables'] = _count_result_syllables(result)
                    if result.get('detected_language'):
                        told[told_i]['detected_language'] = result['detected_language']
    if letter_pages:
        text_count = _set_glyphs(letter_pages, glyphs, lex, shapes, name, review_syls)
    if text_count:
        for stem, result in zip(stems, read):
            if result.get('layers') and not result.get('pdf_lyrics'):
                write_page(out, stem, result, write_abc=write_abc, split_voices=split_voices)
    for result, (_, _, told_i) in zip(read, read_meta):
        if result.get('detected_language'):
            told[told_i]['detected_language'] = result['detected_language']
    parts, names = join_pages(read)
    joined_parts, joined_names = parts, names
    if split_voices:
        from .music import explode_voices  # noqa: PLC0415
        parts, names = explode_voices(parts, names)
    (out / f'{name}.musicxml').write_text(musicxml(parts, name, names), encoding='utf-8')
    if write_abc:
        from .abc_export import to_abc  # noqa: PLC0415
        (out / f'{name}.abc').write_text(to_abc(parts, name, names), encoding='utf-8')
    summary = {'name': name, 'pages': told, 'parts': len(parts), 'bars': max((len(part) for part in parts), default=0),
               'notes': sum(_count_result_notes(result) for result in read),
               'syllables': sum(_count_result_syllables(result) for result in read),
               'seconds': round(time.time() - start, 1)}
    det_lang = _merge_detected_languages(read)
    if det_lang:
        summary['detected_language'] = det_lang
    if byzantine_skipped:
        summary['byzantine_pages'] = byzantine_skipped
    if whole is not None:
        summary['key'] = whole
    (out / f'{name}.hymn.json').write_text(json.dumps(summary, ensure_ascii=False), encoding='utf-8')
    if write_review:
        entries = [(result, stem, src_p, pno_p, _page_label(src_p, pno_p, idx + 1))
                   for idx, (stem, result, (src_p, pno_p, _)) in enumerate(zip(stems, read, read_meta))]
        _write_review(out, name, entries, joined_parts, joined_names, write_abc=write_abc,
                      play=(parts, names) if split_voices else None, keep=review_syls)
    return 0, summary


_BATCH_SCORE_EXTS = ('.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff')
_BATCH_SKIP_SUFFIXES = ('.clean.png', '.staves.png', '.layers.png')
_BATCH_WORKER_CFG: dict = {}


def _batch_worker_threads(jobs: int) -> int:
    """Computes bounded per-worker SCOREREADER_THREADS = max(1, cpu_count // jobs) for parallel batch runs."""
    eff_jobs = max(1, int(jobs))
    cpu_n = os.cpu_count() or 4
    raw = setting('THREADS')
    if raw is not None and str(raw).strip():
        try:
            user_t = max(1, int(str(raw).strip()))
            return max(1, min(user_t, cpu_n // eff_jobs)) if eff_jobs > 1 else user_t
        except ValueError:
            pass
    return max(1, cpu_n // eff_jobs) if eff_jobs > 1 else min(cpu_n, 8)


def _count_summary_pages(summary: dict | None) -> int:
    """Counts read pages recorded in a `read_hymn` summary dict."""
    if not isinstance(summary, dict):
        return 0
    pages_val = summary.get('pages')
    if isinstance(pages_val, list):
        return sum(1 for p in pages_val if isinstance(p, dict) and p.get('read', True))
    if isinstance(pages_val, int):
        return pages_val
    return 0


def _is_valid_batch_output(sub_out: Path, stem: str, write_abc: bool = False,
                           write_review: bool = False) -> dict | None:
    """Checks whether all expected outputs for score `stem` already exist and are valid non-empty files.

    Returns the parsed `<stem>.hymn.json` summary dict when valid (safe to skip on `--resume`), else `None`.
    """
    hymn_path = sub_out / f'{stem}.hymn.json'
    xml_path = sub_out / f'{stem}.musicxml'
    if not (hymn_path.is_file() and xml_path.is_file()):
        return None
    try:
        if hymn_path.stat().st_size == 0 or xml_path.stat().st_size == 0:
            return None
        meta = json.loads(hymn_path.read_text(encoding='utf-8'))
        if not isinstance(meta, dict) or not meta.get('name'):
            return None
        if isinstance(meta.get('pages'), list) and not any(
            isinstance(p, dict) and p.get('read') for p in meta['pages']
        ):
            return None
        xml_txt = xml_path.read_text(encoding='utf-8')
        if '<score-partwise' not in xml_txt or '</score-partwise>' not in xml_txt:
            return None
        if write_abc:
            abc_path = sub_out / f'{stem}.abc'
            if not abc_path.is_file() or abc_path.stat().st_size == 0:
                return None
            abc_txt = abc_path.read_text(encoding='utf-8')
            if 'X:' not in abc_txt or 'K:' not in abc_txt:
                return None
        if write_review:
            rev_path = sub_out / f'{stem}.review.html'
            if not rev_path.is_file() or rev_path.stat().st_size == 0:
                return None
            rev_txt = rev_path.read_text(encoding='utf-8')
            if '</html>' not in rev_txt.lower():
                return None
        return meta
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return None


def _run_single_batch_item(
    idx: int,
    src: Path,
    rel: str,
    sub_out: Path,
    drawing: str,
    key_before: int | None,
    lex,
    shapes: str | None,
    ocr: bool,
    write_abc: bool,
    notation: str,
    language: str | None,
    split_voices: bool,
    write_review: bool,
) -> dict:
    """Converts one score inside a batch/folder run, catching exceptions cleanly without aborting the batch."""
    t0 = time.time()
    try:
        code_i, sum_i = read_hymn(
            [src], sub_out, src.stem, None, drawing, key_before, lex, shapes, ocr,
            write_abc=write_abc, notation=notation, language=language, split_voices=split_voices,
            write_review=write_review,
        )
        elapsed_i = round(time.time() - t0, 2)
        entry: dict = {
            'idx': idx,
            'source': rel,
            'name': src.stem,
            'out': str(sub_out),
            'status': 'ok' if code_i == 0 else 'failed',
            'code': code_i,
            'pages': _count_summary_pages(sum_i),
            'notes': int(sum_i.get('notes', 0)) if isinstance(sum_i, dict) else 0,
            'syllables': int(sum_i.get('syllables', 0)) if isinstance(sum_i, dict) else 0,
            'seconds': elapsed_i,
        }
        if isinstance(sum_i, dict):
            for extra_k in ('detected_language', 'notation', 'mode', 'parts', 'bars', 'key'):
                if extra_k in sum_i:
                    entry[extra_k] = sum_i[extra_k]
        return entry
    except Exception as exc:
        return {
            'idx': idx,
            'source': rel,
            'name': src.stem,
            'out': str(sub_out),
            'status': 'failed',
            'code': 2,
            'pages': 0,
            'notes': 0,
            'syllables': 0,
            'seconds': round(time.time() - t0, 2),
            'error': f'{type(exc).__name__}: {exc}',
        }


def _batch_worker_init(cfg: dict) -> None:
    """Initializes a spawned batch worker process with bounded thread env and cached word list."""
    global _BATCH_WORKER_CFG
    _BATCH_WORKER_CFG = dict(cfg)
    for k, v in (cfg.get('env') or {}).items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    cv2.setNumThreads(1)
    _BATCH_WORKER_CFG['lex'] = word_list(
        cfg.get('words_path'),
        ocr=bool(cfg.get('ocr')),
        language=cfg.get('language'),
    )


def _batch_worker_run(task: tuple[int, str, str, str]) -> dict:
    """Top-level worker entry point for `ProcessPoolExecutor` batch conversion."""
    idx, src_str, rel_str, sub_out_str = task
    cfg = _BATCH_WORKER_CFG
    return _run_single_batch_item(
        idx=idx,
        src=Path(src_str),
        rel=rel_str,
        sub_out=Path(sub_out_str),
        drawing=cfg['drawing'],
        key_before=cfg['key_before'],
        lex=cfg['lex'],
        shapes=cfg['shapes'],
        ocr=cfg['ocr'],
        write_abc=cfg['write_abc'],
        notation=cfg['notation'],
        language=cfg['language'],
        split_voices=cfg['split_voices'],
        write_review=cfg['write_review'],
    )


def _log_batch_progress(done_n: int, total_n: int, item: dict) -> None:
    """Prints concise live batch conversion progress to stderr (keeping stdout clean JSON)."""
    st = item.get('status', 'ok')
    src = item.get('source', '')
    if st == 'skipped':
        print(
            f'[{done_n}/{total_n}] skip {src} ({item.get("pages", 0)}p, {item.get("notes", 0)} notes, cached)',
            file=sys.stderr, flush=True,
        )
    elif st == 'ok':
        det = f", lang={item['detected_language']}" if item.get('detected_language') else ''
        print(
            f'[{done_n}/{total_n}] ok   {src} ({item.get("pages", 0)}p, {item.get("notes", 0)} notes, '
            f'{item.get("syllables", 0)} syls{det}, {item.get("seconds", 0.0):.1f}s)',
            file=sys.stderr, flush=True,
        )
    else:
        err = f': {item["error"]}' if item.get('error') else ''
        print(
            f'[{done_n}/{total_n}] fail {src} (code={item.get("code", 1)}{err})',
            file=sys.stderr, flush=True,
        )


def read_batch(folder: Path, out: Path, drawing: str = 'auto', key_before: int | None = None,
               lex=None, shapes: str | None = None, ocr: bool = False,
               write_abc: bool = False, notation: str = 'auto',
               language: str | None = None, split_voices: bool = False,
               write_review: bool = False, *, jobs: int = 1, resume: bool = False,
               glob_pattern: str | None = None, limit: int | None = None,
               words_path: str | None = None, auto_load_words: bool = False,
               summary_filename: str = 'batch_summary.json') -> tuple[int, dict]:
    """Converts every score in `folder` (recursively) into mirrored subdirectories under `out` with optional
    bounded multi-process parallelism (`--jobs N`) and idempotent resumability (`--resume`)."""
    start = time.time()
    if not folder.is_dir():
        print(f'ScoreReader: cannot open {folder}. Give a folder of score images or PDF files.', file=sys.stderr)
        return 2, {}

    out.mkdir(parents=True, exist_ok=True)
    folder_res = folder.resolve()
    out_res = out.resolve()
    out_inside_folder = out_res != folder_res and out_res.is_relative_to(folder_res)

    files: list[Path] = []
    for p in sorted(folder.rglob('*')):
        if not p.is_file():
            continue
        if out_inside_folder:
            try:
                if p.resolve().is_relative_to(out_res):
                    continue
            except OSError:
                pass
        if p.suffix.lower() not in _BATCH_SCORE_EXTS or p.name.lower().endswith(_BATCH_SKIP_SUFFIXES):
            continue
        if glob_pattern:
            rel_posix = p.relative_to(folder).as_posix()
            if not (fnmatch.fnmatch(p.name, glob_pattern) or fnmatch.fnmatch(rel_posix, glob_pattern)):
                continue
        files.append(p)
    if limit is not None:
        files = files[:max(0, int(limit))]

    eff_jobs = max(1, int(jobs or 1))
    if shapes:
        eff_jobs = 1
    per_worker_threads = _batch_worker_threads(eff_jobs)

    total_n = len(files)
    results_by_idx: dict[int, dict] = {}
    to_run: list[tuple[int, Path, str, Path]] = []
    done_n = 0

    for idx, src in enumerate(files):
        rel = str(src.relative_to(folder))
        sub_out = out / src.relative_to(folder).parent / src.stem
        if resume:
            cached = _is_valid_batch_output(sub_out, src.stem, write_abc=write_abc, write_review=write_review)
            if cached is not None:
                entry: dict = {
                    'idx': idx,
                    'source': rel,
                    'name': src.stem,
                    'out': str(sub_out),
                    'status': 'skipped',
                    'code': 0,
                    'pages': _count_summary_pages(cached),
                    'notes': int(cached.get('notes', 0)),
                    'syllables': int(cached.get('syllables', 0)),
                    'seconds': 0.0,
                }
                for extra_k in ('detected_language', 'notation', 'mode', 'parts', 'bars', 'key'):
                    if extra_k in cached:
                        entry[extra_k] = cached[extra_k]
                results_by_idx[idx] = entry
                done_n += 1
                _log_batch_progress(done_n, total_n, entry)
                continue
        to_run.append((idx, src, rel, sub_out))

    if to_run:
        use_proc_pool = eff_jobs > 1 and len(to_run) >= 2 and (lex is None or auto_load_words)
        use_thread_pool = eff_jobs > 1 and len(to_run) >= 2 and not use_proc_pool
        if use_proc_pool:
            env_keys = (
                'SCOREREADER_OCR_LANGUAGE', 'SCOREREADER_OCR_SECOND', 'SCOREREADER_HEADNET',
                'SCOREREADER_WORDS', 'SCOREREADER_OCR', 'SCOREREADER_TESSERACT',
                'SCOREREADER_NOTENET', 'SCOREREADER_HANDDET', 'TESSDATA_PREFIX',
            )
            worker_env = {k: os.environ.get(k) for k in env_keys}
            worker_env.update({
                'SCOREREADER_THREADS': str(per_worker_threads),
                'OPENBLAS_NUM_THREADS': '1',
                'OMP_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1',
            })
            worker_cfg = {
                'env': worker_env,
                'words_path': words_path,
                'drawing': drawing,
                'key_before': key_before,
                'shapes': shapes,
                'ocr': ocr,
                'write_abc': write_abc,
                'notation': notation,
                'language': language,
                'split_voices': split_voices,
                'write_review': write_review,
            }
            pkg_parent = str(Path(__file__).resolve().parent.parent)
            prev_pypath = os.environ.get('PYTHONPATH')
            pypath_parts = prev_pypath.split(os.pathsep) if prev_pypath else []
            if pkg_parent not in pypath_parts:
                os.environ['PYTHONPATH'] = (
                    pkg_parent + os.pathsep + prev_pypath if prev_pypath else pkg_parent
                )
            try:
                mp_ctx = multiprocessing.get_context('spawn')
                max_w = min(eff_jobs, len(to_run))
                with ProcessPoolExecutor(
                    max_workers=max_w,
                    mp_context=mp_ctx,
                    initializer=_batch_worker_init,
                    initargs=(worker_cfg,),
                ) as pool:
                    futs = [
                        pool.submit(_batch_worker_run, (idx, str(src), rel, str(sub_out)))
                        for idx, src, rel, sub_out in to_run
                    ]
                    for fut in as_completed(futs):
                        item = fut.result()
                        results_by_idx[item['idx']] = item
                        done_n += 1
                        _log_batch_progress(done_n, total_n, item)
            finally:
                if prev_pypath is None:
                    os.environ.pop('PYTHONPATH', None)
                else:
                    os.environ['PYTHONPATH'] = prev_pypath
        elif use_thread_pool:
            active_lex = lex if lex is not None else (
                word_list(words_path, ocr=ocr, language=language) if auto_load_words else None
            )
            prev_threads = os.environ.get('SCOREREADER_THREADS')
            os.environ['SCOREREADER_THREADS'] = str(per_worker_threads)
            try:
                with ThreadPoolExecutor(max_workers=min(eff_jobs, len(to_run))) as pool:
                    futs = [
                        pool.submit(
                            _run_single_batch_item,
                            idx, src, rel, sub_out, drawing, key_before, active_lex, shapes, ocr,
                            write_abc, notation, language, split_voices, write_review,
                        )
                        for idx, src, rel, sub_out in to_run
                    ]
                    for fut in as_completed(futs):
                        item = fut.result()
                        results_by_idx[item['idx']] = item
                        done_n += 1
                        _log_batch_progress(done_n, total_n, item)
            finally:
                if prev_threads is None:
                    os.environ.pop('SCOREREADER_THREADS', None)
                else:
                    os.environ['SCOREREADER_THREADS'] = prev_threads
        else:
            active_lex = lex if lex is not None else (
                word_list(words_path, ocr=ocr, language=language) if auto_load_words else None
            )
            for idx, src, rel, sub_out in to_run:
                item = _run_single_batch_item(
                    idx, src, rel, sub_out, drawing, key_before, active_lex, shapes, ocr,
                    write_abc, notation, language, split_voices, write_review,
                )
                results_by_idx[idx] = item
                done_n += 1
                _log_batch_progress(done_n, total_n, item)

    items = [
        {k: v for k, v in results_by_idx[i].items() if k != 'idx'}
        for i in range(total_n)
        if i in results_by_idx
    ]
    ok_count = sum(1 for it in items if it.get('status') == 'ok')
    skipped_count = sum(1 for it in items if it.get('status') == 'skipped')
    failed_count = sum(1 for it in items if it.get('status') == 'failed')
    elapsed = round(time.time() - start, 2)
    summary = {
        'folder': str(folder),
        'out': str(out),
        'total': total_n,
        'ok': ok_count,
        'skipped': skipped_count,
        'failed': failed_count,
        'pages': sum(int(it.get('pages', 0)) for it in items),
        'notes': sum(int(it.get('notes', 0)) for it in items),
        'syllables': sum(int(it.get('syllables', 0)) for it in items),
        'elapsed_seconds': elapsed,
        'seconds': elapsed,
        'jobs': eff_jobs,
        'worker_threads': per_worker_threads,
        'resume': bool(resume),
        'files': total_n,
        'read': ok_count + skipped_count,
        'items': items,
    }
    (out / summary_filename).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return (0 if (ok_count + skipped_count > 0 or total_n == 0) else 1), summary


def read_folder(folder: Path, out: Path, drawing: str = 'auto', key_before: int | None = None,
                lex=None, shapes: str | None = None, ocr: bool = False,
                write_abc: bool = False, notation: str = 'auto',
                language: str | None = None, split_voices: bool = False,
                write_review: bool = False, *, jobs: int = 1, resume: bool = False,
                glob_pattern: str | None = None, limit: int | None = None,
                words_path: str | None = None, auto_load_words: bool = False) -> tuple[int, dict]:
    """Reads every score inside `folder` (recursively) into matching subdirectories under `out`."""
    return read_batch(
        folder, out, drawing=drawing, key_before=key_before, lex=lex, shapes=shapes, ocr=ocr,
        write_abc=write_abc, notation=notation, language=language, split_voices=split_voices,
        write_review=write_review, jobs=jobs, resume=resume, glob_pattern=glob_pattern,
        limit=limit, words_path=words_path, auto_load_words=auto_load_words,
        summary_filename='folder.json',
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='scorereader', description='Reads the pages of a score on this computer.')
    parser.add_argument('command', choices=['read', 'hymn', 'folder', 'batch', 'layers', 'layout'])
    parser.add_argument('source', nargs='+')
    parser.add_argument('--out', required=True)
    parser.add_argument('--page', type=int, default=1)
    parser.add_argument('--pages', default=None, help="for hymn: the pages of the PDF, as '2-4' or '1,3,5' (all pages without it)")
    parser.add_argument('--name', default=None)
    parser.add_argument('--drawing', choices=['auto', 'off'], default='auto')
    parser.add_argument('--notation', choices=['auto', 'western', 'byzantine'], default='auto',
                        help="notation type to read: 'auto' (default), 'western', or 'byzantine' (vector Neanes/EZ PDFs and scanned/outlined Byzantine pages)")
    parser.add_argument('--words', default=None,
                        help='a text file with a list of words (or SCOREREADER_WORDS): the words of a scan are read with it')
    parser.add_argument('--shapes', default=None,
                        help='a file of letter shapes that the reader keeps (or SCOREREADER_SHAPES): what one hymn named helps the next')
    parser.add_argument('--tesseract', action='store_true',
                        help='read the words of a scan with Tesseract (or SCOREREADER_OCR=tesseract); it must be installed')
    parser.add_argument('--language', default=None,
                        help="lyric language for Tesseract (or SCOREREADER_OCR_LANGUAGE): 'eng' (default), 'auto' (detect script), "
                             "'rus'/'russian', 'chu'/'slavonic', 'ell'/'greek', 'grc'/'polytonic', 'ara'/'arabic', 'ron'/'romanian', "
                             "or combos like 'eng+ell', 'eng+ara'")
    parser.add_argument('--second', default=None,
                        help="the folder of a second language file of Tesseract (or SCOREREADER_OCR_SECOND), as its standard "
                             "'eng.traineddata': a second opinion on the rows that the first file does not read whole")
    parser.add_argument('--headnet', default=None,
                        help="select HeadNet weights or use 'off' to disable neural inference (SCOREREADER_HEADNET)")
    parser.add_argument('--key-before', type=int, default=None,
                        help='the key of the page before in the same hymn (sharps +, flats -), for a page that shows no key signature')
    parser.add_argument('--abc', action='store_true',
                        help='Write standalone ABC 2.1 notation to <name>.abc for read, hymn, batch, and folder commands.')
    parser.add_argument('--split-voices', action='store_true',
                        help='Explode closed-score vocal staves and divisi chords into independent vocal parts (Soprano, Alto, Tenor, Bass).')
    parser.add_argument('--review', action='store_true',
                        help='Also write <name>.review.html: one offline page with the scan, callouts on what deserves a '
                             'second look, and a player with a solo/mute switch for each part (read, hymn, batch, folder).')
    parser.add_argument('--jobs', '-j', type=int, default=1,
                        help='Number of parallel score workers for batch/folder conversion (default: 1).')
    parser.add_argument('--resume', '--skip-existing', action='store_true', dest='resume',
                        help='For batch/folder: skip scores whose expected outputs already exist and are valid.')
    parser.add_argument('--glob', dest='glob_pattern', default=None,
                        help="For batch/folder: only convert scores matching this filename or relative path glob (e.g. '*.pdf').")
    parser.add_argument('--limit', type=int, default=None,
                        help='For batch/folder: convert at most this many matching scores.')
    args = parser.parse_args(argv)
    shapes = args.shapes or setting('SHAPES')
    ocr = args.tesseract or setting('OCR') == 'tesseract'
    if args.jobs < 1:
        parser.error('--jobs must be >= 1')
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be >= 0')
    if args.language:
        from .scripts import resolve_language  # noqa: PLC0415
        os.environ['SCOREREADER_OCR_LANGUAGE'] = resolve_language(args.language)
    if args.second:
        os.environ['SCOREREADER_OCR_SECOND'] = args.second
    if args.headnet:
        os.environ['SCOREREADER_HEADNET'] = args.headnet
    if ocr:
        from .ocr import available, language_fallbacks, missing_languages  # noqa: PLC0415
        from .scripts import format_missing_langs_message  # noqa: PLC0415
        if not available():
            parser.error('Tesseract is not installed on this computer; without --tesseract the reader needs no model')
        miss = missing_languages(args.language)
        if miss:
            parser.error(format_missing_langs_message(miss))
        fbs = language_fallbacks(args.language)
        if fbs:
            fb_str = ', '.join(f"'{k}' -> '{v}'" for k, v in fbs.items())
            print(f'ScoreReader: Tesseract traineddata fallback active ({fb_str}).', file=sys.stderr)
    if args.command in ('folder', 'batch'):
        if len(args.source) > 1:
            parser.error(f'{args.command} takes one directory path')
        fn_batch = read_batch if args.command == 'batch' else read_folder
        code, summary = fn_batch(
            Path(args.source[0]), Path(args.out), args.drawing, args.key_before,
            None, shapes, ocr,
            write_abc=args.abc, notation=args.notation, language=args.language,
            split_voices=args.split_voices, write_review=args.review,
            jobs=args.jobs, resume=args.resume, glob_pattern=args.glob_pattern,
            limit=args.limit, words_path=args.words, auto_load_words=True,
        )
    elif args.command == 'hymn':
        if args.pages is not None:
            try:
                _parse_pages(args.pages)
            except ValueError as exc:
                parser.error(str(exc))
        code, summary = read_hymn([Path(source) for source in args.source], Path(args.out), args.name, args.pages,
                                  args.drawing, args.key_before, word_list(args.words, ocr=ocr, language=args.language),
                                  shapes, ocr, write_abc=args.abc, notation=args.notation, language=args.language,
                                  split_voices=args.split_voices, write_review=args.review)
    else:
        if len(args.source) > 1:
            parser.error(f'{args.command} takes one page; `hymn` reads several')
        if args.page < 1:
            parser.error('--page must be >= 1')
        code, summary, _ = read_one(
            args.command, Path(args.source[0]), args.page, Path(args.out), args.name, args.drawing,
            args.key_before,
            lex=word_list(args.words, ocr=ocr, language=args.language) if args.command == 'read' else None,
            shapes=shapes, ocr=ocr and args.command == 'read', write_abc=args.abc and args.command == 'read',
            notation=args.notation, language=args.language,
            split_voices=args.split_voices and args.command == 'read',
            write_review=args.review and args.command == 'read',
        )
    if summary:
        print(json.dumps(summary))
    return code


if __name__ == '__main__':
    sys.exit(main())
