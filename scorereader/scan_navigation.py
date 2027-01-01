"""Read navigation instructions in the margins and between systems."""
from __future__ import annotations

import re

import cv2
import numpy as np

from . import ocr


_INSTRUCTION = re.compile(
    r'After completing Verse \d+, repeat \w+ \d+, “[^”]+”'
    r"|Following [\w .’'-]+ prayers?,", re.I,
)


def continue_arrow(grey, staff):
    """Find a two-line Keep going cue with an arrow to the next system."""
    right, sp = int(staff['right']), staff['space']
    if sp < 10 or grey.shape[1] - right < 4 * sp:
        return
    top = max(0, round(staff['lines'][0][-1][1] - 2 * sp))
    margin = grey[top:round(top + 28 * sp), right:round(right + 14 * sp)]
    if not margin.size:
        return
    _, labels, stats, _ = cv2.connectedComponentsWithStats((margin < 226).astype(np.uint8))
    boxes = [(x, y, w, h, k) for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
             if h > sp and area > .25 * sp * sp]
    for a, b, u, v, j in boxes:
        if v < 5 * sp or not .24 * v < u < .9 * v:
            continue
        # The arrow curves to the right. Its point returns to the left below the system.
        mask = labels[b:b+v, a:a+u] == j
        if mask.mean() > .16 or mask[:v // 4].sum() < .25 * sp * sp:
            continue
        if mask[v * 2 // 5:v * 3 // 5, :u // 2].any() or not mask[-v // 8:, :u // 5].any():
            continue
        for x, y, w, h, k in boxes:
            if not (1.3 * h < w < 3 * h and 1.1 * sp < h < 3 * sp and .9 * h < b - y < 2.4 * h
                    and x < a < x + w and a + u > x + w):
                continue
            # A capital K precedes the three loops of the connected letters e, e and p.
            word = (labels[y:y+h, x:x+w] == k).astype(np.uint8)
            contours = cv2.findContours(word, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
            loops = sorted(cv2.boundingRect(c)[0] for c in contours if cv2.contourArea(c, True) > .002 * w * h)
            if (len(loops) != 3 or loops[0] < .28 * w or loops[-1] < .72 * w
                    or min(np.diff(loops)) < .10 * w or word[:, :w // 4].sum(axis=0).max() < .38 * h):
                continue
            # The initial g sits under Keep and the final g joins the arrow.
            for p, q, r, t, i in boxes:
                if not (x <= p < a < p + r < a + .55 * u and abs(q - b) < .6 * h and .6 * h < t < 1.7 * h):
                    continue
                first = (labels[q:q+t, p:p+r] == i).astype(np.uint8)
                edges = cv2.findContours(first, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]
                if any(cv2.contourArea(c, True) > .01 * r * t and cv2.boundingRect(c)[1] < t / 2 for c in edges):
                    return dict(mark='proceed', text='Keep going', x=right + x + w / 2,
                                y=top + (y + b + h) / 2, target_x=right)


def _caption_words(crop):
    try:
        return ocr._line(crop, lang='eng')
    except OSError:
        return []


def margin_refrain(grey, staff):
    """Check a caption that crosses the left edge before the system is cropped."""
    return _margin_caption(grey, staff, compact=False) or _margin_caption(grey, staff, compact=True)


def _confirmed_refrain(tokens):
    return (len(tokens) == 1 and tokens[0][0] in ('Refrain:', 'Refrain', 'REFRAIN:', 'REFRAIN')
            and tokens[0][3] >= 75)


def _margin_caption(grey, staff, *, compact):
    left, gap = int(staff['left']), staff['space']
    # A narrow initial can cross the crop boundary. Keep pencil marks farther right out of the word.
    reach, overhang = (5.5, .75) if compact else (11, 2)
    if gap < 7 or left < (1 + overhang) * gap:
        return None
    y = staff['lines'][0][0][1]
    start = max(0, round(left - reach * gap))
    top = max(0, round(y - 8 * gap))
    bottom = round(y - gap)
    if bottom <= top:
        return None
    ink = grey[top:bottom, start:round(left + reach * gap)] < 175
    if not ink.size or not ink[:, :round(left - start - overhang * gap)].any():
        return None
    occupied = np.flatnonzero(ink.any(axis=1))
    for run in np.split(occupied, np.flatnonzero(np.diff(occupied) > .35 * gap) + 1):
        if not run.size or not (.85 if compact else 1) * gap < len(run) < (1.5 if compact else 2.8) * gap:
            continue
        a, z = int(run[0]), int(run[-1]) + 1
        cols = np.flatnonzero(ink[a:z].any(axis=0))
        first, last = start + int(cols[0]), start + int(cols[-1]) + 1
        if not (0 < first < left - overhang * gap and last > left + gap):
            continue
        if compact:
            if first < left - 2 * gap or not 3.5 * gap < last - first < 5.5 * gap:
                continue
        elif not 5 * gap < last - first < 15 * gap:
            continue
        if not ocr.available():
            break
        pad = round((.45 if compact else .35) * gap)
        crop = grey[max(0, top + a - pad):top + z + pad, max(0, first - pad):last + pad]
        tokens = _caption_words(crop)
        if compact and not _confirmed_refrain(tokens):
            # A narrow letter can lose its crossbar at the original resolution.
            tokens = _caption_words(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        if _confirmed_refrain(tokens):
            return dict(mark='refrain', text=tokens[0][0], placement='above', x=(first + last) / 2,
                        y=top + (a + z) / 2, target_x=left)
    return None


def margin_repeat(grey, staff):
    """Read a vertical repeat instruction to the left of the first staff in a system."""
    left, sp = int(staff['left']), staff['space']
    if sp < 9 or left < 2.5 * sp or left > grey.shape[1]:
        return
    y = staff['lines'][0][0][1]
    top = max(0, round(y - 9 * sp))
    bottom = min(grey.shape[0], round(y + 21 * sp))
    start = max(0, round(left - 10 * sp))
    if bottom <= top:
        return
    margin = cv2.rotate(grey[top:bottom, start:left], cv2.ROTATE_90_CLOCKWISE)
    _, labels, stats, _ = cv2.connectedComponentsWithStats((margin < 224).astype(np.uint8))
    # Exclude the binding, the system bracket and the arrow that points to the staff.
    letters = [(x, y, w, h, k) for k, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1)
               if 1.15 * sp < h < 3.9 * sp and .25 * h < w < 4 * h and .07 * w * h < area < .7 * w * h
               and y + h <= margin.shape[0] - .4 * sp]
    if not 4 <= len(letters) <= 14 or not ocr.available():
        return
    a = min(x for x, _, _, _, _ in letters)
    z = max(x + w for x, _, w, _, _ in letters)
    height = np.median([h for _, _, _, h, _ in letters])
    if not 5.5 * height < z - a < 12 * height:
        return
    # The center of the words must be near the system start.
    cy = bottom - 1 - (a + z) / 2
    if not -2 * sp < cy - y < 10 * sp:
        return
    centers = np.array([(x + w / 2, t + h / 2) for x, t, w, h, _ in letters])
    if np.ptp(centers[:, 0]) < 3 * height:
        return
    slope, intercept = np.polyfit(centers[:, 0], centers[:, 1], 1)
    if abs(slope) > .25 or max(abs(centers[:, 0] * slope + intercept - centers[:, 1])) > .43 * height:
        return
    cx = slope * (a + z) / 2 + intercept
    mask = np.isin(labels, [k for *_, k in letters])
    ink = np.where(mask, margin, 255).astype(np.uint8)
    size = 48
    scale = size / height
    width = round((z - a) * scale) + 2 * size
    # Remove the slant of connected capitals if the upright reading fails.
    for slant in (0, .30, .50):
        matrix = np.float32([[1, slant, size / scale - a - slant * cx],
                             [-slope, 1, size / scale - intercept]]) * scale
        crop = cv2.warpAffine(ink, matrix, (width, size * 2), borderValue=255)
        text = ''.join(t for t, *_ in ocr._line(crop, lang='eng', psm='13')).upper()
        if len(text) >= 9 and text.endswith('ATHERE') and ocr._edit_dist(text[:-4], 'REPEAT', 2) <= 2:
            return dict(mark='repeat', text='REPEAT HERE', x=float(start + cx), y=cy, target_x=left)


def _bands(grey, space, left, top, right, bottom):
    left, top = max(0, round(left)), max(0, round(top))
    crop = grey[top:round(bottom), left:round(right)]
    if not crop.size:
        return
    ink = crop < 160
    rows = np.flatnonzero(ink.sum(axis=1) > 0.8 * space)
    for group in np.split(rows, np.where(np.diff(rows) > 0.2 * space)[0] + 1):
        if not group.size or not 1.35 * space < group[-1] - group[0] < 2.9 * space:
            continue
        a, b = int(group[0]), int(group[-1])
        cols = np.flatnonzero(ink[a:b + 1].any(axis=0))
        for run in np.split(cols, np.where(np.diff(cols) > 1.9 * space)[0] + 1):
            if run.size and run[-1] - run[0] > 16 * space:
                yield left + int(run[0]), top + a, left + int(run[-1]), top + b


def _opening_return(grey, staves, words):
    """Find opening words with three dots at the end of a repeated hymn."""
    from .expression import _RETURN_WORDS

    if len(staves) < 2 or not words:
        return None
    edges = [(i, x, kind) for i, staff in enumerate(staves[:-1])
             for x, kind in sorted(staff.get('repeat_edges', ()))]
    if [kind for _, _, kind in edges] != ['repeat_forward', 'repeat_backward']:
        return None
    staff = staves[-1]
    edge, top, space = staff['x1'], staff['rows'][0], staff['space']
    line = sorted((w for w in words if 0 < top - w['bottom'] < 2.5 * space
                   and edge - 18 * space < w['x0'] < edge), key=lambda w: w['x0'])
    if len(line) != 2 or abs(line[-1]['x1'] - edge) > 3 * space:
        return None
    phrase = ' '.join(w['text'] for w in line).rstrip('.…')
    if not _RETURN_WORDS.fullmatch(phrase + '...'):
        return None
    i, start, _ = edges[0]
    end = edges[1][1] if edges[1][0] == i else staves[i]['x1']
    # The first word can have syllable breaks. Check both words against the opening lyrics.
    base = staves[i]['rows'][-1]
    lyrics = sorted((w['x0'], w['text'].rstrip('.,!?:;-')) for w in words
                    if start < w['x0'] < end and 0 < w['top'] - base < 6 * space)
    first, last = phrase.split()
    if not any(first.startswith(word) and len(word) >= min(2, len(first)) and x < start + 10 * space
               and any(later == last for _, later in lyrics[j + 1:j + 5]) for j, (x, word) in enumerate(lyrics)):
        return None
    # The word crop can omit the last two dots. Confirm all three in the original scan.
    left = round(line[-1]['x1'] - 2 * space)
    y = round(min(w['top'] for w in line))
    bottom = round(max(w['bottom'] for w in line))
    if left < 0 or y < 0 or not space < bottom - y < 3 * space:
        return None
    strip = grey[y:bottom, left:round(edge + space)]
    if not strip.size:
        return None
    shapes = cv2.connectedComponentsWithStats((strip < 160).astype(np.uint8))[2]
    dots = sorted((x, t, w) for x, t, w, h, area in shapes[1:].tolist()
                  if 0.14 * space < min(w, h) and max(w, h) < 0.4 * space
                  and t >= 0.5 * (bottom - y) and area >= 0.5 * w * h)
    if len(dots) != 3 or max(t for _, t, _ in dots) - min(t for _, t, _ in dots) > 0.15 * space:
        return None
    if not all(0.4 * space < b[0] - a[0] < space for a, b in zip(dots, dots[1:])):
        return None
    right = left + dots[-1][0] + dots[-1][2]
    box = line[0]['x0'], y, right, bottom
    return dict(_direction(phrase + '...', 'repeat', box, len(staves) - 1, edge), after_note=True)


def _refrain(grey, staff, space):
    """Read a short repeat instruction below the last staff."""
    end = staff['x1']
    top = round(staff['rows'][4] + 1.75 * space)
    left = max(0, round(end - 15 * space))
    strip = grey[top:top + round(3.5 * space), left:round(end + 5 * space)]
    if not strip.size:
        return None
    x, y, w, h = cv2.boundingRect((strip < 160).astype(np.uint8))
    if not (x and y and x + w < strip.shape[1] and y + h < strip.shape[0]
            and abs(left + x + w - end) < 3 * space and 6 * space < w < 17 * space
            and space < h < 2.5 * space):
        return None
    box = left + x, top + y, left + x + w, top + y + h
    text = _read(grey, box, space, psm='8')
    if re.fullmatch(r"Repeat: [\w ,’'-]+(?:\.{3}|…)", text, re.I):
        return text, box
    return None


def _short_repeat(grey, end, top, bottom, space):
    """Read a short count in the blank area after a staff."""
    if space <= 0 or grey.shape[1] - end <= 16 * space:
        return None
    left, right = round(end + 0.65 * space), round(end + 22 * space)
    start = max(0, round(top - space))
    region = grey[start:round(bottom + 1.5 * space), left:right]
    if not region.size:
        return None
    x, y, w, h = cv2.boundingRect((region < 165).astype('uint8'))
    if not (0 < x < 5 * space and x + w < region.shape[1] and 4 * space < w < 19 * space
            and 0.9 * space < h < 3 * space and 0 < y and y + h < region.shape[0] and ocr.available()):
        return None
    box = left + x, start + y, left + x + w, start + y + h
    text = _read(grey, box, space)
    if re.fullmatch(r'\((?:repeat )?(?:twice|thrice|[1-9][0-9]? times)\)', text, re.I):
        return text, box
    return None


def right_edge(grey, end, top, bottom, space):
    """Keep an isolated direction beside a short staff."""
    if count := _short_repeat(grey, end, top, bottom, space):
        return min(round(count[1][2] + space), grey.shape[1])
    if grey.shape[1] - end > 28 * space:
        for x, _, right, _ in _bands(grey, space, end + space, top, grey.shape[1], bottom):
            if x - end <= 7 * space and right - x > 28 * space:
                return min(round(right + space), grey.shape[1])
    return 0


def lower_margin(grey, staff, under):
    """Keep a right-aligned direction or a verse instruction below the last lyric."""
    end, space = staff['right'], staff['space']
    y = staff['lines'][4][-1][1]
    for x, top, right, bottom in _bands(grey, space, staff['left'], y + under, end + space, y + 13 * space):
        if end - right < 2 * space and right - x > 28 * space and top > y + under:
            under = max(under, bottom + space - y)
    # A centered instruction can extend below the normal crop of the last system.
    prior = None
    for box in _bands(grey, space, staff['left'], y + 5 * space, end, y + 19 * space):
        left, top, right, bottom = box
        if right - left < 36 * space or abs(left + right - staff['left'] - end) > 6 * space:
            continue
        if (prior and 0 < top - prior[3] < space and bottom + space > y + under
                and ocr.available() and _INSTRUCTION.fullmatch(_read(grey, prior, space))):
            return bottom + space - y
        prior = box
    return under


def _read(grey, box, space, psm='7'):
    from .expression import _quotes

    x, y, right, bottom = box
    pad = round(space * 0.4)
    raw = grey[max(0, y - pad):bottom + pad, max(0, x - pad):right + pad]

    def read_line(crop, scale):
        image = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        try:
            words = ocr._line(image, lang='eng', psm=psm)
        except OSError:
            return ''
        text = ' '.join(w[0] for w in words)
        return _quotes(re.sub(r'^Proceedto ', 'Proceed to ', text))

    text = read_line(raw, 1.4)
    cue = re.fullmatch(r'(Proceed to “)([^”]+)(” in Tone [1-8]\.?)', text)
    if not cue:
        return text
    # A small dot can disappear when OCR reads the closing quotation mark.
    if re.search(r'(?<!\.)\.\.”', text):
        retry = read_line(raw, 1.2)
        return retry if retry == text.replace('..”', '...”') else text
    # Widen gaps in italic text. Accept added spaces only if all letters and punctuation agree.
    blank = (raw > 160).all(axis=0)
    copies = np.ones(raw.shape[1], dtype=int)
    for a, b in np.flatnonzero(np.diff(np.r_[False, blank, False])).reshape(-1, 2):
        if b - a >= 0.15 * space:
            copies[a:b] = 2
    retry = read_line(np.repeat(raw, copies, axis=1), 1.2)
    title = ' ?'.join(map(re.escape, cue[2]))
    if len(retry) > len(text) and re.fullmatch(re.escape(cue[1]) + title + re.escape(cue[3]), retry):
        return retry
    return text


def _direction(text, kind, box, staff, x):
    left, top, right, bottom = box
    return dict(mark=kind, text=text, staff=staff, target_x=x, box=list(box),
                x=(left + right) / 2, y=(top + bottom) / 2)


def _fine_after_bar(grey, staves, space, i):
    """Read a final instruction beside a bar that crosses two staves on ruled paper."""
    staff, lower = staves[i:i + 2]
    edges = staff.get('barlines')
    if not edges or staff['x1'] - edges[-1] < 10 * space:
        return None
    edge = edges[-1]
    top = round(staff['rows'][-1] + space)
    bottom = round(lower['rows'][0] - space)
    if bottom - top < 2 * space:
        return None
    stroke = grey[top:bottom, max(0, round(edge - space)):round(edge + space)]
    if not stroke.size or (stroke < 160).sum(axis=0).max() < 0.8 * stroke.shape[0]:
        return None
    left = round(edge + space)
    patch = grey[top:bottom, left:round(edge + 14 * space)]
    if not patch.size:
        return None
    ink = (patch < 172).astype('uint8')
    x, y, w, h = cv2.boundingRect(ink)
    if not (0 < x < 3 * space and 3 * space < w < 12 * space and 1.2 * space < h < 6 * space
            and 0 < y < y + h < ink.shape[0]):
        return None
    try:
        words = ocr._line(patch, lang='eng')
    except OSError:
        return None
    if (len(words) == 2 and words[1][0] == 'ne' and words[1][3] >= 70
            and re.fullmatch(r"f{1,2}[ei]['’]", words[0][0], re.I)):
        # The loop of a handwritten F can join the i. Check for a separate dot above its body.
        start, end = words[0][1:3]
        pieces = cv2.connectedComponentsWithStats(ink[:, start:end])[2][1:]
        if not any(a > (end - start) / 2 and b < y + h / 2 and 0.04 * h < v < 0.18 * h
                   and 0.5 * v < u < 1.5 * v for a, b, u, v, _ in pieces):
            return None
    elif len(words) != 1 or words[0][0] != 'Fine':
        return None
    box = left + x, top + y, left + x + w, top + y + h
    return dict(_direction('Fine', 'fine', box, i, edge), after_note=True)


def _vertical_count(grey, staff, space):
    """Read a number and five capital letters in a column beside the repeat bar."""
    left = round(staff['x1'] + 0.15 * space)
    top = max(0, round(staff['rows'][4] - 2 * space))
    strip = grey[top:top + round(13 * space), left:left + round(4.5 * space)]
    if not strip.size:
        return None
    boxes = cv2.connectedComponentsWithStats((strip < 160).astype(np.uint8))[2][1:]
    letters = sorted([(x, y, w, h) for x, y, w, h, n in boxes.tolist()
                      if 0.17 * space < w < 1.9 * space and 0.65 * space < h < 2.2 * space
                      and n > 0.17 * w * h], key=lambda q: q[1])
    if len(letters) != 6 or letters[2][2] > 0.66 * letters[1][2]:
        return None
    for a, b in zip(letters, letters[1:]):
        if not 0 <= b[1] - a[1] - a[3] < 1.1 * space or abs(a[0] - b[0]) > 0.85 * space:
            return None
    # Place the letters on one baseline for the word reader.
    height = max(h for _, _, _, h in letters)
    pieces = [np.pad(strip[y:y + h, x:x + w], ((height - h, 0), (3, 3)), constant_values=255)
              for x, y, w, h in letters]
    pieces.insert(1, np.full((height, height // 3), 255, np.uint8))
    image = np.pad(np.hstack(pieces), 12, constant_values=255)
    try:
        text = ''.join(word[0] for word in ocr._line(image, lang='eng', psm='7'))
    except OSError:
        return None
    # The narrow I can merge with a handwritten M.
    count = re.fullmatch(r'([2-9])T[IMWV~]{1,3}E{1,2}S', text, re.I)
    if count:
        box = (left + min(x for x, _, _, _ in letters), top + letters[0][1],
               left + max(x + w for x, _, w, _ in letters), top + letters[-1][1] + letters[-1][3])
        return count[1] + ' TIMES', box
    return None


def _ordinal_repeat(grey, staff, space):
    """Read an instruction above the last chord that gives a section number."""
    from .expression import normalize

    top = max(0, round(staff['rows'][0] - 4.5 * space))
    left = max(0, round(staff['x1'] - 20 * space))
    strip = grey[top:round(staff['rows'][0] - 0.65 * space), left:round(staff['x1'])]
    if not strip.size:
        return
    mask = (strip < 160).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if not (x and y and y + h < len(strip) and 0 < strip.shape[1] - x - w < 2 * space
            and 12 * space < w < 20 * space and 1.2 * space < h < 2.8 * space):
        return
    # Check for three words. The short middle word gives the section number.
    cols = np.flatnonzero(mask.any(axis=0))
    words = np.split(cols, np.where(np.diff(cols) > 0.7 * space)[0] + 1)
    if len(words) != 3 or not 1.2 * space < np.ptp(words[1]) < 3.5 * space:
        return
    box = left + x, top + y, left + x + w, top + y + h
    text = _read(grey, box, space)
    if re.fullmatch(r'Repeat \w+ section', text, re.I) and normalize(text) == 'repeat':
        return text, box
    # Increase the height of short pen strokes. A loop on the p can look like a g.
    pad = round(0.375 * space)
    patch = grey[max(0, box[1] - pad):box[3] + pad, max(0, box[0] - pad):box[2] + pad]
    image = cv2.resize(patch, None, fx=1, fy=1.5, interpolation=cv2.INTER_CUBIC)
    try:
        text = ' '.join(w[0] for w in ocr._line(image, lang='eng', psm='7'))
    except OSError:
        return
    if re.fullmatch(r'Re[pg]eat [1Il|][s5]t section', text, re.I):
        return 'Repeat 1st section', box
    if re.fullmatch(r'Repeat \w+ section', text, re.I) and normalize(text) == 'repeat':
        return text, box
    # The three words can have different baselines. Read the ordinal as a single short line.
    tokens = []
    for cols, mode in zip(words, ('7', '13', '7')):
        start, end = int(cols[0]), int(cols[-1]) + 1
        _, y, _, h = cv2.boundingRect(mask[:, start:end])
        patch = strip[y:y + h, start:end]
        image = cv2.resize(patch, (max(1, round(26 * (end - start) / h)), 26), interpolation=cv2.INTER_AREA)
        image = cv2.copyMakeBorder(image, 9, 9, 11, 11, cv2.BORDER_CONSTANT, value=255)
        try:
            result = ocr._line(image, lang='eng', psm=mode)
        except OSError:
            return
        if len(result) != 1:
            return
        tokens.append(result[0][0])
    first, ordinal, last = tokens
    command = f'Repeat {ordinal.lower()} section'
    if (re.fullmatch(r'Re[pg]eat', first, re.I) and last.lower() == 'section'
            and re.fullmatch(r'[1-9](?:st|nd|rd|th)', ordinal, re.I) and normalize(command) == 'repeat'):
        return command, box


def _count_above(grey, staff, space):
    """Check the short caption above the last notes of a repeated passage."""
    top = max(0, round(staff['rows'][0] - 2.8 * space))
    left = max(0, round(staff['x1'] - 12 * space))
    strip = grey[top:round(staff['rows'][0] - 0.22 * space), left:round(staff['x1'])]
    if not strip.size:
        return None
    x, y, w, h = cv2.boundingRect((strip < 165).astype(np.uint8))
    if not (x and y and w + x < strip.shape[1] and y + h < strip.shape[0]
            and 4.5 * space < w < 10 * space and space < h < 2.45 * space):
        return None
    box = (left + x, top + y, left + x + w, top + y + h)
    text = _read(grey, box, space)
    if re.fullmatch(r'[2-9] [t+]imes', text, re.I):
        return text.replace('+', 't'), box
    return None


def _pass_number(grey, staff, edge, space):
    """Read a digit and a colon just after the closing repeat."""
    left = max(0, round(edge - 0.1 * space))
    top = max(0, round(staff['rows'][0] - 2.85 * space))
    patch = grey[top:round(staff['rows'][0] - 0.18 * space), left:left + round(3.7 * space)]
    if not patch.size:
        return None
    stats = cv2.connectedComponentsWithStats((patch < 160).astype('uint8'))[2]
    shapes = sorted((x, y, w, h) for x, y, w, h, n in stats[1:].tolist() if n > 0.05 * space ** 2)
    if len(shapes) != 3:
        return None
    (x, y, w, h), a, b = shapes
    if not (x > 0 and y > 0 and 1.1 * space < h < 2.25 * space and x + w < a[0]
            and abs(a[0] - b[0]) < 0.2 * space and 0.45 * space < abs(a[1] - b[1]) < 1.2 * space
            and all(0.2 * space < size < 0.7 * space for dot in (a, b) for size in dot[2:])):
        return None
    try:
        text = ''.join(word[0] for word in ocr._line(patch, lang='eng'))
    except OSError:
        return None
    if re.fullmatch(r'[2-8]:', text):
        end = max(a[0] + a[2], b[0] + b[2])
        return int(text[0]), (left + x, top + y, left + end, top + y + h)
    return None


def _pass_list(grey, staff, omitted):
    """Check that an opening list skips the pass shown after the repeat."""
    space = (staff['rows'][4] - staff['rows'][0]) / 4
    if space < 6:
        return None
    left = max(0, round(staff['x0'] - 0.3 * space))
    top = max(0, round(staff['rows'][0] - 3.5 * space))
    patch = grey[top:round(staff['rows'][0] - 0.48 * space), left:left + round((3 * omitted + 1) * space)]
    if not patch.size:
        return None
    _, labels, stats, _ = cv2.connectedComponentsWithStats((patch < 160).astype('uint8'))
    digits = sorted((x, y, w, h, j) for j, (x, y, w, h, n) in enumerate(stats.tolist())
                    if j and 0.35 * space < w < 1.4 * space and 1.1 * space < h < 1.8 * space
                    and 0 < y < 0.85 * space and n > w * h * 0.15)
    if len(digits) != omitted or any(not 1.35 * space < b[0] - a[0] < 3 * space
                                    for a, b in zip(digits, digits[1:])):
        return None
    x, y, w, h, _ = digits[-1]
    dots = [(u, v, dw, dh) for u, v, dw, dh, _ in stats[1:].tolist()
            if x + w < u < x + w + space and y <= v <= y + h
            and 0.2 * space < dw < 0.7 * space and 0.2 * space < dh < 0.7 * space]
    if len(dots) != 2 or abs(dots[0][0] - dots[1][0]) > 0.2 * space:
        return None
    # Remove commas and any part of the clef that touches them before number recognition.
    height = max(r[3] for r in digits)
    images = [np.where(labels[v:v + dh, u:u + dw] == k, patch[v:v + dh, u:u + dw], 255)
              for u, v, dw, dh, k in digits]
    row = np.hstack([np.pad(im, ((height - im.shape[0], 0), (2, 2)), constant_values=255) for im in images])
    try:
        text = ''.join(word[0] for word in ocr._line(np.pad(row, 9, constant_values=255), lang='eng'))
    except OSError:
        return None
    prefix = ''.join(map(str, range(1, omitted)))
    if not text.startswith(prefix):
        return None
    if text[len(prefix):] != str(omitted + 1):
        # A blunt pen can close the top of a five. Check its left stroke and the turn to the right.
        start = np.argmax(images[-1] < 160, axis=1)
        if (omitted + 1 != 5 or text[len(prefix):] not in ('8', 's', 'S')
                or start[h // 4:h // 2 + 1].max() > 0.35 * w
                or start[h // 2:round(0.75 * h)].max() < 0.55 * w):
            return None
    box = (left + digits[0][0], top + min(r[1] for r in digits),
           left + max(u + dw for u, _, dw, _ in dots), top + max(r[1] + r[3] for r in digits))
    return ', '.join(prefix + str(omitted + 1)) + ':', box


def _interior_repeats(grey, staff, index, first):
    """Read a word above a closing repeat or over the note before a pitch cue."""
    space = (staff['rows'][4] - staff['rows'][0]) / 4
    y = staff['rows'][0]
    for edge, kind in staff.get('repeat_edges', ()):
        if (kind != 'repeat_backward' or space <= 0 or edge >= staff['x1'] - 6 * space
                or edge <= staff['x0'] + 7 * space):
            continue
        if label := _pass_number(grey, staff, edge, space):
            number, box = label
            if heading := _pass_list(grey, first, number):
                yield _direction(heading[0], 'repeat', heading[1], 0, first['x0'])
                yield dict(_direction(f'{number}:', 'repeat', box, index, box[2]), pass_number=number)
                continue
        # A count can start above a thick bar and extend over the empty staff.
        left = max(0, round(edge - 0.25 * space))
        top = max(0, round(y - 2.75 * space))
        image = grey[top:round(y - 0.12 * space), left:round(edge + 5.4 * space)]
        if image.size:
            x, dy, w, h = cv2.boundingRect((image < 160).astype('uint8'))
            if (0 < x < 1.7 * space and x + w < image.shape[1] and 1.9 * space < w < 5 * space
                    and 0 < dy and 1.1 * space < h < 2.5 * space):
                try:
                    text = ''.join(w[0] for w in ocr._line(image, lang='eng', psm='8'))
                except OSError:
                    text = ''
                if re.fullmatch(r'[2-9][xX]', text):
                    box = left + x, top + dy, left + x + w, top + dy + h
                    yield dict(_direction(text, 'repeat', box, index, edge), after_note=True)
                    continue
        top, bottom = max(0, round(y - 2.55 * space)), round(y - 0.3 * space)
        for offset in (0.35, 3.8):
            left = max(0, round(edge - (offset + 6.25) * space))
            right = round(edge - offset * space)
            image = grey[top:bottom, left:right]
            if not image.size:
                continue
            x, dy, w, h = cv2.boundingRect((image < 160).astype('uint8'))
            if not (0 < x and x + w < image.shape[1] and 3.5 * space < w < 6 * space and space < h < 2 * space):
                continue
            try:
                words = ocr._line(image, lang='eng')
            except OSError:
                continue
            if len(words) == 1 and words[0][0].lower() == 'repeat' and words[0][3] >= 65:
                box = left + x, top + dy, left + x + w, top + dy + h
                yield dict(_direction(words[0][0], 'repeat', box, index, edge), after_note=True)
                break


def align_ending(grey, staff, mark):
    """Use the left end of the bracket when the caption starts over a later note."""
    if mark.get('before_note') or not mark.get('box'):
        return
    left, top, right, bottom = mark['box']
    space = staff['space']
    edges = [x for x, kind in staff.get('repeat_edges', ())
             if kind == 'repeat_backward' and abs(right - x) < 2 * space]
    if not edges or bottom >= staff['rows'][0]:
        return
    a = max(0, round(left - 8 * space))
    b = max(0, round(top - 2 * space))
    crop = grey[b:round(bottom + 2 * space), a:round(right + 3 * space)]
    if not crop.size:
        return
    ink = (crop < 160).astype(np.uint8)
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(ink)[2][1:].tolist():
        if (not x or not 1.5 * space < left - (a + x) < 7 * space or b + y >= top
                or b + y + h < bottom or not any(abs(a + x + w - edge) < space for edge in edges)):
            continue
        # Require a continuous roof and a downstroke at the closing repeat.
        shape = ink[y:y + h, x:x + w]
        margin = max(1, round(0.45 * space))
        if shape[:margin].any(axis=0).all() and shape[:, -margin:].any(axis=1).all():
            mark.update(target_x=a + x, before_note=True)
            return


def _ending_captions(grey, staff):
    """Find short captions above the barlines of a handwritten staff."""
    space = staff['space']
    left = max(0, round(staff['x0'] + 3 * space))
    top = max(0, round(staff['rows'][0] - 2.8 * space))
    patch = grey[top:round(staff['rows'][0] - 0.24 * space), left:round(staff['x1'])]
    if not patch.size:
        return
    ink = patch < 160
    columns = np.flatnonzero(ink.sum(axis=0) > 0.07 * space)
    for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1.47 * space) + 1):
        if not run.size:
            continue
        x, end = int(run[0]), int(run[-1]) + 1
        if not 6.8 * space < end - x < 11.2 * space:
            continue
        glyphs = ink[:, x:end]
        rows = np.flatnonzero(glyphs.sum(axis=1) > 0.18 * space)
        if not rows.size:
            continue
        y, bottom = int(rows[0]), int(rows[-1]) + 1
        if y and space < bottom - y < 2.2 * space and 0.1 < glyphs[y:bottom].mean() < 0.5:
            yield left + x, top + y, left + end, top + bottom


def _ending_number(grey, box, staff, number):
    """Check the ordinal and the word after it. A page crop can cut the top of the ordinal."""
    x, y, right, bottom = box
    space = staff['space']
    pad = round(0.33 * space)
    limit = round(staff['rows'][0] - 0.24 * space)
    crop = grey[max(0, y - pad):min(bottom + pad, limit), x:right]
    for border, scale in ((0, 1), (round(0.4 * space), 1.5)):
        image = np.pad(crop, border, constant_values=255)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        try:
            text = ''.join(w[0].replace(' ', '') for w in ocr._line(image, lang='eng')).lower()
        except OSError:
            return False
        if number == 1 and re.fullmatch(r'[1|l][s456]?[t7]ending', text):
            return True
        if (number == 2 and text.startswith('2n') and len(text) >= 8
                and ocr._edit_dist(text[3:], 'ending') <= (3 if text[2] == 'd' else 2)):
            return True
    return False


def _ending_pair(grey, staves):
    """Match the two endings on one staff or across a system break."""
    captions = []
    for i, staff in enumerate(staves):
        space = staff['space']
        if (space < 6 or staff.get('thick', 0) < 0.18 * space
                or sum(s.get('system') == staff.get('system') for s in staves) != 1):
            continue
        for box in _ending_captions(grey, staff):
            edge = max((x for x in staff.get('barlines', ()) if x < box[0]), default=staff['x0'])
            if box[0] - edge < 12 * space:
                captions.append((i, box, space, edge))
    for (i, first, _, _), (j, second, gap, end) in zip(captions, captions[1:]):
        if i == j and not first[2] < end < second[0]:
            continue
        if i != j and (j != i + 1 or second[0] > staves[j]['x0'] + 12 * gap):
            continue
        if _ending_number(grey, first, staves[i], 1) and _ending_number(grey, second, staves[j], 2):
            yield dict(_direction('1st ending', 'repeat', first, i, first[0]), pass_number=1)
            yield dict(_direction('2nd ending', 'repeat', second, j, second[0]), pass_number=2)


def endings(grey, staves):
    """Keep explicit ordinal readings when the same caption matches both checks."""
    from . import scan_endings

    pairs = list(_ending_pair(grey, staves))
    yield from pairs
    for i, number, box in scan_endings.detect(grey, staves, {m['staff'] for m in pairs}):
        label = '1st ending' if number == 1 else '2nd ending'
        staff = staves[i]
        target = staff['x0'] if box[1] < staff.get('top', 0) else box[0]
        yield dict(_direction(label, 'repeat', box, i, target), pass_number=number)


def divide_endings(grey, staves, heads, bars, repeats):
    """Use the second hook as a measure boundary when a chant omits the internal barline."""
    from . import scan_endings

    last = len(staves) - 1
    if last < 0 or not repeats.get(last, {}).get(0, {}).get('backward'):
        return None
    staff = staves[last]
    space = staff['space']
    if any(staff['x0'] + 2 * space < x < staff['x1'] - 4 * space for x in bars[last]):
        return None
    ending = scan_endings.three_passes(grey, staff)
    if ending is None:
        return None
    hook, box = ending
    attacks = sorted(h['cx'] for h in heads if h['staff'] == last)
    start = next((i for i, x in enumerate(attacks) if x >= hook - .5 * space), None)
    if (not start or attacks[start] > hook + 1.5 * space or attacks[start - 1] > hook - space
            or attacks[-1] >= box[0]):
        return None
    bars[last].append((attacks[start - 1] + attacks[start]) / 2)
    bars[last].sort()
    return dict(_direction('(3)', 'repeat', box, last, box[2]), after_note=True)


def apply_endings(parts, staff_bars, triple=None):
    """Close an open repeat when two numbered captions identify the final alternate measures."""
    if len(parts) != 1 or not staff_bars:
        return
    bars = parts[0]
    if any(bar.get('ending_start') or bar.get('ending_stop') for bar in bars):
        return
    if triple:
        pair = staff_bars[max(staff_bars)]
        if len(pair) == 2 and pair[0].get('repeat_backward') and not pair[1].get('repeat_backward'):
            for bar, number in zip(pair, ('1,2', '3')):
                bar.update(ending_start=number, ending_num=number, ending_stop=True)
        return
    captions = [(i, m) for i, bar in enumerate(bars) for m in bar.get('markings', ()) if m['mark'] == 'repeat']
    if len(captions) != 2:
        return
    (first, a), (second, b) = captions
    if (first >= second or a['onset'] or b['onset']
            or (a.get('pass_number'), a.get('text')) != (1, '1st ending')
            or (b.get('pass_number'), b.get('text')) != (2, '2nd ending')):
        return
    # A later system can contain more music outside the second ending.
    if not any(bars[second] is bar for bar in staff_bars[max(staff_bars)]):
        return
    starts = [i for i, bar in enumerate(bars) if bar.get('repeat_forward')]
    if len(starts) != 1 or starts[0] >= first:
        return
    if any(bar.get('repeat_backward') and i != second - 1 for i, bar in enumerate(bars)):
        return
    bars[first]['ending_start'] = '1'
    bars[second - 1].update(ending_stop=True, ending_num='1', repeat_backward=True)
    bars[second]['ending_start'] = '2'
    bars[-1].update(ending_stop=True, ending_num='2')


def without_numbers(heads, captions):
    """Discard a false note if both its head and its stem lie in an ending number."""
    removed = set()
    for mark in captions:
        x, y, right, bottom = mark['box']
        for head in heads:
            if (head['staff'] == mark['staff'] and x <= head['cx'] <= x + 0.2 * (right - x)
                    and y <= head['cy'] <= bottom and head['stems'] and not head['hollow']
                    and all(y <= s.get('end', -1) <= bottom for s in head['stems'])):
                removed.add(id(head))
    return [h for h in heads if id(h) not in removed] if removed else heads


def replaces_prefix(full: dict, part: dict, space: float) -> bool:
    """Keep the complete repeat instruction when word OCR stops before a quoted title."""
    if not full.get('section_repeat') or part['mark'] != 'repeat' or full['staff'] != part['staff']:
        return False
    command, quote, _ = full['text'].partition(' “')
    if not quote or command.rstrip(':,') != part['text'].rstrip('.:,'):
        return False
    left, top, right, bottom = full['box']
    x, y, end, base = part['box']
    return abs(x - left) < space and end < right and min(base, bottom) > max(y, top)


def _pass_box(grey, staff):
    """Separate a heading from the clef and the stems on the top line."""
    space, line = staff['space'], staff['rows'][0]
    top = max(0, round(line - 2.5 * space))
    left = max(0, round(staff['x0'] + 4.5 * space))
    patch = grey[top:round(line - .28 * space), left:round(staff['x0'] + 17 * space)]
    if not patch.size:
        return None
    stats = cv2.connectedComponentsWithStats((patch < 160).astype(np.uint8))[2]
    boxes = sorted((x, y, w, h) for x, y, w, h, area in stats[1:].tolist()
                   if h >= .8 * space and w >= .25 * space and area >= .1 * space ** 2)
    if not boxes or not 5 <= len(boxes) <= 10:
        return None
    if (max(boxes[0][2], boxes[-1][2]) > .8 * space
            or min(boxes[0][3], boxes[-1][3]) < 1.2 * space):
        return None
    return (left + boxes[0][0], top + min(y for _, y, _, _ in boxes),
            left + max(x + w for x, _, w, _ in boxes), top + max(y + h for _, y, _, h in boxes))


def pass_headings(grey, staves, words):
    """Confirm the first two pass numbers against a third-pass heading on the next system."""
    from .scan_endings import _text

    numbered = [w for w in words if w['text'] == '(2)']
    if not numbered:
        return
    upper = [i for i, s in enumerate(staves) if not s.get('number', 0)]
    for i, j in zip(upper, upper[1:]):
        staff = staves[i]
        space = staff['space']
        if not any(0 < staff['rows'][0] - w['top'] < 3 * space
                   and staff['x0'] < w['x0'] < staff['x0'] + 17 * space for w in numbered):
            continue
        a, b = _pass_box(grey, staff), _pass_box(grey, staves[j])
        if not a or not b:
            continue
        text = _text(grey[a[1]:a[3], a[0]:a[2]], 1.5)
        if not re.fullmatch(r'\(?1\)?&\(2\)', text):
            continue
        if _text(grey[b[1]:b[3], b[0]:b[2]], 1.5) != '(3rdtime)':
            continue
        first = '(1) & (2)' if '1)' in text else '(1 & (2)'
        yield _direction(first, 'repeat', a, i, staff['x0'])
        yield _direction('(3rd Time)', 'repeat', b, j, staves[j]['x0'])


def _confirm_spoken_line(grey, box, pad, text, line):
    """Check a damaged abbreviation against the full line at two crop sizes."""
    expected = text.split()[1:]
    if len(line) < 7 or len(expected) != len(line) or expected[-1].lower() != 'etc.':
        return False
    # A speck can split a word. Permit one misread letter in the rest of the sentence.
    words = [w['text'].replace('.', '') for w in line[:-1]]
    if any(len(a) != len(b) for a, b in zip(words, expected[:-1])):
        return False
    if sum(a != b for a, b in zip(''.join(words), ''.join(expected[:-1]))) > 1:
        return False
    left, top, right, bottom = box
    crop = grey[max(0, top - pad - 1):bottom + pad + 1, left:right]
    try:
        return text == ' '.join(t[0] for t in ocr._line(crop, lang='eng'))
    except OSError:
        return False


def spoken_start(grey, staves, words):
    """Check for a reading instruction if the clef touches the first word."""
    from .expression import normalize

    staff = staves[0]
    space, left = staff['space'], staff['x0']
    for last in words:
        ending = last['text'].lower().rstrip('.')
        if ending != 'etc' and not re.fullmatch(r'[a-z]{1,2}\.c', ending):
            continue
        if not 0 < staff['rows'][0] - last.get('bottom', staff['rows'][0]) < 6 * space:
            continue
        middle = (last['top'] + last['bottom']) / 2
        line = sorted((w for w in words if w['top'] < middle < w['bottom'] and left <= w['x0'] <= last['x0']),
                      key=lambda w: w['x0'])
        if len(line) < 4 or not 4 * space < line[0]['x0'] - left < 14 * space:
            continue
        top = round(min(w['top'] for w in line))
        bottom = round(max(w['bottom'] for w in line))
        pad, right = round(0.15 * space), round(last['x1'] + space)
        offset = max(0, round(left))
        crop = grey[max(0, top - pad):bottom + pad, offset:right]
        if not crop.size:
            continue
        try:
            tokens = ocr._line(crop, lang='eng')
        except OSError:
            return None
        text = ' '.join(t[0] for t in tokens)
        if normalize(text, direction=True) != 'read-aloud':
            continue
        # The last period can fall outside the word box.
        if (text.split(' ', 1)[1].rstrip('.') == ' '.join(w['text'] for w in line).rstrip('.')
                or _confirm_spoken_line(grey, (offset, top, right, bottom), pad, text, line)):
            box = offset + tokens[0][1], top, offset + tokens[-1][2], bottom
            return _direction(text, 'read-aloud', box, 0, left)
    return None


def service_destination(grey, staves, words):
    """Read a service book instruction as full lines. A single digit can fall between the word boxes."""
    from .expression import _page_turn

    staff = staves[-1]
    space = staff['space']
    base = staff['rows'][-1]
    for start in words:
        if start['text'].lower() != 'now' or not 2 * space < start['top'] - base < 32 * space:
            continue
        y = (start['top'] + start['bottom']) / 2
        first = sorted((w for w in words if w['top'] < y < w['bottom']), key=lambda w: w['x0'])
        tokens = [w['text'].lower() for w in first]
        if len(tokens) < 5 or first[0] is not start or tokens[1] not in ('sing', 'chant') or 'tone' not in tokens:
            continue
        lines = [first]
        bottom = max(w['bottom'] for w in first)
        tail = [w for w in words if bottom <= w['top'] < bottom + space
                and w['x0'] < first[-1]['x1'] and w['x1'] > start['x0']]
        if tail:
            lines.append(sorted(tail, key=lambda w: w['x0']))
        rows = []
        for line in lines:
            left, right = round(line[0]['x0']), round(line[-1]['x1'])
            top = round(min(w['top'] for w in line))
            bottom = round(max(w['bottom'] for w in line))
            # Include a final period. Keep the text on adjacent lines out of the crop.
            dx, dy = round(space), round(0.15 * space)
            raw = grey[max(0, top - dy):bottom + dy, max(0, left - dx):right + dx]
            try:
                text = ' '.join(t[0] for t in ocr._line(raw, lang='eng'))
            except OSError:
                return None
            # A speck in a capital O can look like the tail of Q in a printed section name.
            def title(match):
                name = match[0].replace('Q', 'O')
                return name if name in ('TROPARION', 'KONTAKION', 'THEOTOKION', 'DOXASTIKON') else match[0]

            text = re.sub(r'\b[A-Z]*Q[A-Z]+\b', title, text)
            rows.append([dict(text=text, x0=left, x1=right, top=top, bottom=bottom)])
        if cue := _page_turn(rows, 0, staves):
            return cue
    return None


def _refrain_gap(grey, staves, i, word, gap):
    """Read a return below a stretch of staff with no music."""
    staff = staves[i]
    left, top, right, bottom = box = tuple(word[k] for k in ('x0', 'top', 'x1', 'bottom'))
    text = word['text']
    enclosed = text == '(Refrain)'
    if ((not enclosed and text.rstrip(':').lower() != 'refrain') or left < staff['x0'] or right > staff['x1']
            or not 5 * gap < right - left < 16 * gap):
        return None
    rows = staff['rows']
    start = max(0, round(left - (7 if enclosed else 5) * gap))
    edges = staff.get('double_barlines', ())
    before = max((x for x in edges if 0 < left - x < 4.5 * gap), default=None)
    after = min((x for x in edges if 0 < x - right < 6 * gap), default=None)
    last = staff['x1'] - right < 5 * gap
    # A singer can return to the refrain before a new verse or at the end of the line.
    end = max(right, (after if after is not None else staff['x1']) - gap)
    band = grey[round(rows[0]):round(rows[4]), start:round(end)]
    if not band.size:
        return None
    ink = (band < 165).mean(axis=0)
    if np.any(ink[round(left) - start:] > .4):
        return None
    if before is None and (last or enclosed):
        # The scan can lose the last double bar on one staff. Check both strokes here.
        full = np.flatnonzero(ink > .85)
        if len(full) and .4 * gap < full[-1] - full[0] < gap and np.count_nonzero(np.diff(full) > 1) == 1:
            before = start + float(full[-1])
    if before is not None:
        if enclosed and after is None:
            # The system ends here. Both voices can release together at different horizontal positions.
            return dict(_direction(text, 'refrain', box, i, staff['x1']), placement='below', final_release=True)
        return dict(_direction(text, 'refrain', box, i, before), placement='below', after_note=True)
    if enclosed or not 6 * gap < left - staff['x0'] < 11 * gap:
        return None
    if after is not None:
        return dict(_direction(text, 'refrain', box, i, after), placement='below', before_note=True)
    if (last and not edges and staff['x1'] - staff['x0'] < 26 * gap
            and not any(s.get('number') == 0 for s in staves[i + 1:])):
        # A short final system can contain only the clef, the key, and the return.
        for j in reversed(range(i)):
            prior = staves[j]
            if prior.get('number') == 0 and prior.get('system') != staff.get('system'):
                return dict(_direction(text, 'refrain', box, j, prior['x1']), placement='below',
                            target_y=prior['rows'][4], final_release=True, after_note=True)
    return None


def _numbered_refrain(grey, staves, words, word):
    """Read the ode number or separate a numbered title from the stem below it."""
    left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
    ode = re.fullmatch(r'Refrain([1-9])-?', word['text'])
    for i, staff in enumerate(staves):
        rows = staff['rows']
        gap = (rows[4] - rows[0]) / 4
        if (staff.get('number', 0) or not -gap < left - staff['x0'] < 10 * gap
                or not top < bottom < rows[0] < top + 8 * gap):
            continue
        if ode:
            before = sorted((w for w in words if w['x1'] < left and abs(w['top'] - top) < gap),
                            key=lambda w: w['x0'])
            if (len(before) != 2 or before[0]['text'] != 'Ode' or not re.fullmatch(r'[1-9]', before[1]['text'])
                    or left - before[1]['x1'] > 2 * gap):
                continue
            # OCR can attach the separator to the title. Require a stroke between the two words.
            a, b = round(before[1]['x1']), round(left)
            stroke = grey[round(top):round(bottom), a:b] < 160
            if not stroke.size or stroke.sum(axis=1).max() < .35 * gap:
                continue
            text = f"Ode {before[1]['text']} - Refrain {ode[1]}"
            box = before[0]['x0'], min(top, before[0]['top']), right, bottom
        else:
            if not (2.3 * gap <= bottom - top < 4 * gap and left < staff['x0'] + 5 * gap):
                continue
            number = next((w for w in words if re.fullmatch(r'[1-9]:', w['text'])
                           and 0 < w['x0'] - right < gap and abs(w['top'] - top) < gap), None)
            if not number:
                continue
            right = number['x1']
            ink = grey[round(top):round(bottom), round(left):round(right)] < 175
            # A thin vertical stem has fewer dark pixels per row than the heading.
            dense = np.flatnonzero(ink.sum(axis=1) > .35 * gap)
            if not dense.size:
                continue
            first = np.split(dense, np.flatnonzero(np.diff(dense) > .35 * gap) + 1)[0]
            end = round(top) + int(first[-1]) + 1
            if not .8 * gap < end - top < 2.3 * gap:
                continue
            pad = round(.25 * gap)
            crop = grey[max(0, round(top) - pad):end + pad, max(0, round(left) - pad):round(right) + pad]
            tokens = _caption_words(crop)
            if ([w[0] for w in tokens] != ['Refrain', number['text']] or min(w[3] for w in tokens) < 75):
                continue
            box = left, top, right, end
            text = 'Refrain ' + number['text']
        return dict(_direction(text, 'refrain', box, i, staff['x0']), placement='above')
    return None


def refrain_headings(grey, staves, words):
    """Read the caption over an opening or a double bar. Keep its number or singer group."""
    from .expression import normalize

    for word in words:
        if word['text'] not in ('Refrain', 'Refrain:', 'REFRAIN', 'REFRAIN:', '(Refrain)'):
            if 'efr' in word['text'].lower() and (cue := _numbered_refrain(grey, staves, words, word)):
                yield cue
            continue
        left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
        height = bottom - top
        y = (top + bottom) / 2
        for i, staff in enumerate(staves):
            rows = staff['rows']
            gap = (rows[4] - rows[0]) / 4
            # Each part can have a separate return in parentheses under the empty staff.
            below = (y - rows[4]) / gap
            under = (1 < below < 7 if word['text'] == '(Refrain)'
                     else not staff.get('number', 0) and 3 < below < 7)
            if under and .8 * gap < height < 2.3 * gap:
                if cue := _refrain_gap(grey, staves, i, word, gap):
                    yield cue
                    break
            over_repeat = word['text'] == '(Refrain)' and any(
                kind == 'repeat_forward' and abs(x - left) < gap for x, kind in staff.get('repeat_edges', ()))
            limit = 2.8 if over_repeat else 2.3
            if (staff.get('number', 0) or not .8 * gap < height < limit * gap
                    or not 1.5 * gap < rows[0] - y < 8 * gap or bottom >= rows[0]):
                continue
            center = (left + right) / 2
            inner = any(abs(edge - left) < gap and edge > staff['x0'] + 14 * gap
                        for edge in staff.get('double_barlines', ()))
            opening = any(kind == 'repeat_forward' and 0 < left - x < 4 * gap
                          for x, kind in staff.get('repeat_edges', ()))
            width = 12 if opening or word['text'] != 'Refrain' else 3.5
            centered = (word['text'] == 'REFRAIN:' and abs(center - (staff['x0'] + staff['x1']) / 2) < gap
                        and not any(w is not word and abs((w['top'] + w['bottom']) / 2 - y) < gap for w in words))
            if not inner and not centered and (rows[0] - y >= 5.5 * gap or not -gap < left - staff['x0'] < width * gap):
                continue
            if any(w['text'].isalpha() and len(w['text']) > 1 and 0 <= left - w['x1'] < 1.4 * height
                   and abs((w['top'] + w['bottom']) / 2 - y) < .5 * height for w in words):
                break
            text = word['text']
            for suffix in sorted(words, key=lambda w: w['x0']):
                if not (0 <= suffix['x0'] - right < 1.4 * height
                        and abs((suffix['top'] + suffix['bottom']) / 2 - y) < .5 * height):
                    continue
                right = suffix['x1']
                text += ' ' + suffix['text']
            if text == 'REFRAIN':
                # Two detached dots can lie beyond the last capital.
                edge = round(right + gap)
                if np.any(grey[round(top):round(bottom), round(right):edge] < 175):
                    pad = round(.45 * gap)
                    raw = grey[max(0, round(top) - pad):round(bottom) + pad, max(0, round(left) - pad):edge + pad]
                    tokens = _caption_words(raw)
                    if len(tokens) == 1 and tokens[0][0] == 'REFRAIN:' and tokens[0][3] >= 70:
                        text = 'REFRAIN:'
                        right = round(left) - pad + tokens[0][2]
            # The narrow I in a group name can disappear between two small capitals.
            if '(' in text and normalize(text, direction=True) != 'refrain':
                pad = round(.5 * gap)
                crop = grey[max(0, round(top) - pad):round(bottom) + pad,
                            max(0, round(left) - pad):round(right) + pad]
                tokens = _caption_words(crop)
                if len(tokens) != 2 or min(w[3] for w in tokens) < 70 or tokens[0][0] != word['text']:
                    break
                text = ' '.join(w[0] for w in tokens)
            if normalize(text, direction=True) == 'refrain':
                box = left, top, right, bottom
                target = center if inner else staff['x0']
                yield dict(_direction(text, 'refrain', box, i, target), placement='above')
            break


def read(grey, staves, space, words, captions=None):
    """Apply a verse direction at the release and a singer heading at the next attack."""
    from .expression import normalize

    yield from endings(grey, staves) if captions is None else captions
    yield from pass_headings(grey, staves, words)
    yield from refrain_headings(grey, staves, words)
    if opening := _opening_return(grey, staves, words):
        yield opening
    if staves and (prompt := spoken_start(grey, staves, words)):
        yield prompt
    if staves and (cue := service_destination(grey, staves, words)):
        yield cue
    for i in range(len(staves) - 1):
        if fine := _fine_after_bar(grey, staves, space, i):
            yield fine

    # The colon in a singer heading can fall outside the crop of the word TIME.
    for word in words:
        if word['text'] != 'THIRD':
            continue
        x, y = round(word['x0']), round(word['top'])
        for i, staff in enumerate(staves):
            if not 0 < staff['rows'][0] - y < 10 * space:
                continue
            for box in _bands(grey, space, x - space, y - space, x + 32 * space, y + 2.4 * space):
                text = _read(grey, box, space)
                if text.startswith('THIRD TIME:') and normalize(text) == 'repeat':
                    yield _direction(text, 'repeat', box, i, staff['x0'])
            break

    for i, staff in enumerate(staves):
        yield from _interior_repeats(grey, staff, i, staves[0])
        top, bottom = staff['rows'][0], staff['rows'][4]
        right = staff['x1']
        gap = (bottom - top) / 4
        if gap >= 6 and (command := _ordinal_repeat(grey, staff, gap)):
            text, box = command
            yield dict(_direction(text, 'repeat', box, i, right), section_repeat=True)
        if i == len(staves) - 1 and gap >= 6:
            if refrain := _refrain(grey, staff, gap):
                text, box = refrain
                yield dict(_direction(text, 'repeat', box, i, right), section_repeat=True)
        if gap >= 6 and any(kind == 'repeat_backward' and abs(edge - right) < 2 * gap
                            for edge, kind in staff.get('repeat_edges', ())):
            if count := _vertical_count(grey, staff, gap) or _count_above(grey, staff, gap):
                text, box = count
                yield _direction(text, 'repeat', box, i, right)
        if count := _short_repeat(grey, right, top, bottom, space):
            text, box = count
            yield _direction(text, 'repeat', box, i, right)
        if grey.shape[1] - right > 28 * space:
            for box in _bands(grey, space, right + space, top, grey.shape[1], bottom):
                if box[0] - right > 7 * space or box[2] - box[0] < 28 * space:
                    continue
                text = _read(grey, box, space)
                if normalize(text) == 'proceed':
                    yield _direction(text, 'proceed', box, i, right)
        stop = staves[i + 1]['rows'][0] - 3 * space if i + 1 < len(staves) else grey.shape[0]
        if stop - bottom < 8 * space:
            continue
        prior = None
        for box in _bands(grey, space, 0, bottom + 4 * space, grey.shape[1], min(stop, bottom + 20 * space)):
            x, y, end, base = box
            # The page crop can put the next line of a verse instruction below a gap.
            if prior and 0 < y - prior[1][3] < prior[2] * space:
                text = prior[0] + ' ' + _read(grey, box, space)
                box = (min(x, prior[1][0]), prior[1][1], max(end, prior[1][2]), base)
                prior = None
            elif end - x > 36 * space or (end - x > 28 * space and right - end < 2 * space):
                text = _read(grey, box, space)
                if _INSTRUCTION.fullmatch(text):
                    # OCR can join the fourth dot to a spaced ellipsis.
                    text = text.replace('. . ..”', '. . . .”')
                    prior = text, box, 6
                    continue
                if text.startswith('THIRD TIME:') and text.endswith(' and'):
                    prior = text, box, 1
                    continue
            else:
                continue
            kind = normalize(text)
            if kind == 'proceed':
                yield _direction(text, kind, box, i, right)
            elif kind == 'repeat' and text.lower().lstrip('(').startswith(
                    ('repeat', 'third time:', 'after completing verse ', 'following ')):
                yield dict(_direction(text, kind, box, i, right), section_repeat=True)
