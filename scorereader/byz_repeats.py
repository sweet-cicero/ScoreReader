"""Read repeat instructions and tempo signs on Byzantine pages."""
from __future__ import annotations

import re

from . import byz_tempo, expression


def _brackets(grey):
    """Pair round brackets of equal size and opposite curvature."""
    import cv2
    import numpy as np

    width = grey.shape[1]
    _, labels, stats, _ = cv2.connectedComponentsWithStats((grey < 180).astype('uint8'))
    arcs = []
    for n, (x, y, w, h, area) in enumerate(stats[1:].tolist(), 1):
        if not (0.01 * width < h < 0.023 * width and 0.26 * h < w < 0.6 * h
                and 0.11 * w * h < area < 0.42 * w * h):
            continue
        # An italic letter can enter the bounding box of a bracket.
        mask = labels[y:y + h, x:x + w] == n
        edge = max(1, round(0.12 * h))
        ends = np.nonzero(mask[:edge] | mask[-edge:])[1]
        middle = np.nonzero(mask[round(0.45 * h):round(0.55 * h)])[1]
        if not ends.size or not middle.size:
            continue
        curve = ends.mean() - middle.mean()
        if abs(curve) > 0.15 * w:
            arcs.append((x, y, w, h, area, curve))
    for x, y, w, h, area, curve in arcs:
        if curve <= 0:
            continue
        for a, b, u, v, size, bend in arcs:
            if (bend < 0 and 2.8 * h < a - x < 14 * h and abs(y - b) < 0.2 * h
                    and abs(h - v) < 0.18 * h and abs(w - u) < 0.22 * w and abs(area - size) < 0.3 * area):
                yield x, min(y, b), a + u, max(y + h, b + v)


def scan(grey, words):
    """Read a parenthesized repeat at the end of a scanned melody row."""
    from .ocr import _line

    result = list(words)
    for x, top, right, bottom in _brackets(grey):
        pad = round(0.25 * (bottom - top))
        crop = grey[max(0, top - pad):bottom + pad, max(0, x - pad):right + pad]
        try:
            tokens = _line(crop, lang='eng', psm='7')
        except OSError:
            break
        text = ' '.join(t[0] for t in tokens)
        if not (text.startswith('(') and text.endswith(')') and expression.normalize(text) == 'repeat'):
            continue
        # Lyric OCR can append a syllable hyphen to the same instruction.
        result = [w for w in result if not (x <= (w['x0'] + w['x1']) / 2 <= right
                  and top <= (w['top'] + w['bottom']) / 2 <= bottom and w['text'].rstrip('-') == text)]
        result.append(dict(text=text, x0=x, x1=right, top=top, bottom=bottom))
    return result


def _line_right(item, line):
    """Use the font widths when a longer verse sets the width of a FreeText annotation."""
    from pdfminer.pdfexceptions import PDFException
    from pdfminer.pdfinterp import PDFResourceManager
    from pdfminer.pdftypes import PDFStream, resolve1

    appearance = item['data'].get('AP')
    stream = appearance.get('N') if isinstance(appearance, dict) else None
    if not isinstance(stream, PDFStream):
        return None
    try:
        # Only a single font and an unscaled, left-aligned text matrix give a direct width.
        content = stream.get_data()
        fonts = re.findall(rb'/(\w+)\s+([\d.]+)\s+Tf\b', content)
        if len(fonts) != 1 or re.search(rb'\b(?:Tc|Tw|Tz|cm)\b', content):
            return None
        encoded = line.encode('cp1252')
        if not re.search(rb'\b1 0 0 1 0 [-\d.]+ Tm\s*\(' + re.escape(encoded) + rb'\)\s*Tj\b', content):
            return None
        name, size = fonts[0]
        resources = resolve1(stream['Resources'])
        spec = resolve1(resolve1(resources['Font'])[name.decode('ascii')])
        font = PDFResourceManager().get_font(None, spec)
        width = font.string_width(encoded.rstrip()) * float(size)
    except (PDFException, KeyError, TypeError, ValueError, AttributeError):
        return None
    if 0 < width <= item['x1'] - item['x0']:
        return item['x0'] + width
    return None


def _annotation_text(line):
    text = line.strip()
    if expression.normalize(text) == 'repeat':
        return text
    return expression._quotes(' '.join(text.split()))


def _font_descents(page) -> dict[str, float]:
    """Read the distance below the baseline from the bounds of each Type 3 font."""
    from pdfminer.pdftypes import resolve1

    resources = getattr(getattr(page, 'page_obj', None), 'resources', {})
    fonts = resolve1(resources.get('Font'))
    descents = {}
    if isinstance(fonts, dict):
        for ref in fonts.values():
            font = resolve1(ref)
            if not isinstance(font, dict) or getattr(font.get('Subtype'), 'name', '') != 'Type3':
                continue
            box, matrix = resolve1(font.get('FontBBox')), resolve1(font.get('FontMatrix'))
            desc = resolve1(font.get('FontDescriptor'))
            if not (isinstance(desc, dict) and isinstance(box, list) and len(box) == 4
                    and isinstance(matrix, list) and len(matrix) == 6):
                continue
            name = getattr(desc.get('FontName'), 'name', None)
            if name and all(isinstance(n, (float, int)) for n in (box[1], box[3], matrix[3])):
                # A negative vertical scale reverses the upper and lower limits.
                depth = -min(box[1] * matrix[3], box[3] * matrix[3])
                if 0 < depth <= 0.5:
                    descents[name] = depth
    return descents


def annotations(page, printed: list[dict] | None = None) -> list[dict]:
    """Record missing descents in PDF words. Read tempo signs and visible FreeText instructions."""
    chars = getattr(page, 'chars', [])
    if printed:
        # Some Type 3 fonts report the baseline as the bottom of the character box.
        baselines = {(c['fontname'], c['top']) for c in chars
                     if c.get('matrix') and c['matrix'][5] == c.get('y0') and c.get('upright')}
        descents = _font_descents(page) if baselines else {}
        for word in printed:
            if (word.get('fontname'), word['top']) in baselines:
                word['_descent'] = descents.get(word['fontname'], 0.25)
    return byz_tempo.words(chars) + text_annotations(page)


def text_annotations(page) -> list[dict]:
    """Read visible repeat instructions from the annotation layer of a PDF page."""
    words = []
    for item in page.annots:
        data = item.get('data', {})
        if getattr(data.get('Subtype'), 'name', '') != 'FreeText':
            continue
        # The PDF flags 1, 2 and 32 hide the annotation from the screen.
        if int(data.get('F') or 0) & (1 | 2 | 32):
            continue
        text = item.get('contents')
        if not isinstance(text, str) or not text.strip():
            continue
        words.extend(annotation_lines(item))
    return words


def annotation_lines(item) -> list[dict]:
    """Keep the printed lines of a repeat separate from the verse text."""
    if destination := expression.page_destination(item):
        return [destination]
    words = []
    text = item['contents']
    # A verse and a repeat can share a FreeText annotation. Empty lines affect the printed position.
    lines = text.splitlines()
    height = (item['bottom'] - item['top']) / len(lines)
    for i, line in enumerate(lines):
        single = command = _annotation_text(line)
        if i + 1 < len(lines) and command:
            joined = _annotation_text(line.strip() + ' ' + lines[i + 1].strip())
            if expression.normalize(joined) == 'repeat':
                command = joined
        if expression.normalize(command) == 'repeat' or expression._PAGE_TURN.fullmatch(command):
            top = item['top'] + i * height
            # A trailing space extends the annotation by about one quarter of the line height.
            spaces = len(line) - len(line.rstrip(' '))
            right = item['x1'] - spaces * height / 4
            if len(lines) > 1 and command == single:
                right = _line_right(item, line) or right
            if right <= item['x0']:
                right = item['x1']
            words.append(dict(text=command, x0=item['x0'], x1=right, top=top, bottom=top + height))
    return words


def merge_annotations(words: list[dict], annotations: list[dict]) -> list[dict]:
    """Replace OCR text inside a printed annotation. Keep the other lyrics and tempo signs."""
    boxes = [dict(box=[w['x0'], w['top'], w['x1'], w['bottom']]) for w in annotations]
    return expression.without_markings(words, boxes) + annotations


def _single_print(word: dict) -> dict:
    # Two PDF text layers can put each character at the same position twice.
    text = word['text']
    if text.startswith('((') and text[::2] == text[1::2] and expression.normalize(text[::2]) == 'repeat':
        return dict(word, text=text[::2])
    return word


def _bounds(phrase):
    """Estimate the printed extent without changing the lyric positions or line grouping."""
    # Latin text usually extends about one quarter of the font size below the baseline.
    def descent(word):
        return (word['bottom'] - word['top']) * word.get('_descent', 0)

    return (min(w['top'] + descent(w) for w in phrase), max(w['bottom'] + descent(w) for w in phrase))


def _sung_count(word, words, rows, events):
    """A heading can precede the first row. A count beside the neumes can occupy two lines."""
    height = word['bottom'] - word['top']
    candidates = [w for w in words if w is not word and word['bottom'] - 0.25 * height <= w['bottom']
                  <= word['bottom'] + 1.8 * height and word['x0'] - height <= w['x0'] <= word['x1'] + 10 * height]
    for offset in (0, 1):
        line = [w for w in candidates if (w['bottom'] - word['bottom'] > 0.5 * height) == offset]
        phrase = [word, *sorted(line, key=lambda w: w['x0'])]
        text = ' '.join(w['text'] for w in phrase)
        if not expression._TIMES.fullmatch(text.strip('()')) or expression.normalize(text) != 'repeat':
            continue
        left, right = min(w['x0'] for w in phrase), max(w['x1'] for w in phrase)
        top, bottom = _bounds(phrase)
        y = (top + bottom) / 2
        if not events:
            continue
        first = events[0]['row']
        heading = y < rows[first].get('top', rows[first]['y'])
        if heading:
            if rows[first]['y'] - y > 8 * height:
                continue
            row = first
        else:
            row = min((e['row'] for e in events), key=lambda r: abs(rows[r]['y'] - y))
            if abs(rows[row]['y'] - y) > 2 * height:
                continue
        return dict(mark='repeat', text=text, staff=row, placement='above' if heading else 'below',
                    x=(left + right) / 2, y=y, box=[left, top, right, bottom], **({'_event': 0} if heading else {}))


def _printed_title(text, words):
    """Keep straight quotes when the PDF uses them around a title."""
    if text.count('“') == text.count('”') == 1 and sum(w['text'].count('"') for w in words) == 2:
        return text.replace('“', '"').replace('”', '"')
    return text


def _alternate(phrase, words, rows, events):
    """Place a tune label at its first neume or an instruction after a response."""
    first = phrase[0]
    height = first['bottom'] - first['top']
    left = first['x0']
    # An inline label ends before the first sung word.
    if len(phrase) >= 2 and phrase[1]['text'].lower() == 'version:':
        phrase = phrase[:2]
    text = ' '.join(w['text'] for w in phrase)
    if text.startswith('['):
        if not text.endswith(']'):
            phrase += sorted((w for w in words if w['x0'] >= left - height
                              and 0.6 * height < w['bottom'] - first['bottom'] < 1.6 * height),
                             key=lambda w: w['x0'])
        text = re.sub(r'(?<=\[) | (?=\])', '', ' '.join(w['text'] for w in phrase))
        if expression.normalize(text, direction=True) != 'performance-note':
            return None
        top, bottom = _bounds(phrase)
        prior = next((e['row'] for e in reversed(events) if rows[e['row']]['y'] <= bottom), None)
        if prior is None or top - rows[prior]['y'] > 3 * height:
            return None
        right = max(w['x1'] for w in phrase)
        return dict(mark='performance-note', text=text, staff=prior, placement='below',
                    x=(left + right) / 2, y=(top + bottom) / 2, box=[left, top, right, bottom])
    if text.startswith('* '):
        text = '*' + text[2:]
    if len(phrase) == 1 or not expression.version_title(text):
        return None
    top, bottom = _bounds(phrase)
    right = phrase[-1]['x1']
    y = (top + bottom) / 2
    for i, event in enumerate(events):
        row = event['row']
        dy = rows[row]['y'] - y
        inline = (text.lower().endswith(' version:') and -3 * height <= dy <= height
                  and event.get('x0', left) >= right - height)
        if inline or 0 < dy < 10 * height:
            return dict(mark='section-choice', text=text, staff=row, _event=i,
                        placement='below' if inline else 'above',
                        x=(left + right) / 2, y=y, box=[left, top, right, bottom])
    return None


def _instructions(words, rows, events):
    """Read page turns and repeat instructions. Include a second line with a title or alternate ending."""
    if not events:
        return
    last = events[-1]['row']
    if turn := expression.day_destination(words, last, rows[last]['y'], events[-1].get('x1')):
        yield dict(turn, placement='below')
    for word in words:
        key = expression._key(word['text'].rstrip('.')).split(' ')[0]
        if not (key in ('continue', 'alternate', 'alternative', 'deacon', 'priest') or key in expression._ENDING_STARTS
                or key in ('once', 'repeat', 'twice', 'thrice', 'two', 'three', 'four', 'five', 'then', 'sung', '3rd', 'third')
                or word['text'].lower().startswith(('(on', '(at', '(with', 'and repeat:'))):
            continue
        height = word['bottom'] - word['top']
        line = sorted((w for w in words if abs(w['bottom'] - word['bottom']) <= 0.32 * height),
                      key=lambda w: w['x0'])
        if key in ('alternate', 'alternative'):
            # Overprinted labels can contain repeated words and repeated letters at the same position.
            clean = []
            for item in line:
                if clean and abs(item['x0'] - clean[-1]['x0']) < 0.1 * height:
                    prior, current = clean[-1]['text'], item['text']
                    if prior == current or current[::2] == current[1::2] == prior:
                        continue
                    if prior[::2] == prior[1::2] == current:
                        clean.pop()
                clean.append(item)
            if not any(w is word for w in clean):
                continue
            line = clean
        start = line.index(word)
        if start and line[start - 1]['text'] in ('(', '[', '*'):
            start -= 1
        phrase = line[start:]
        if key in ('deacon', 'priest'):
            text = ' '.join(w['text'] for w in phrase)
            if not expression._SPOKEN_CALL.fullmatch(text):
                continue
            top, bottom = _bounds(phrase)
            left, right = phrase[0]['x0'], phrase[-1]['x1']
            for i, event in enumerate(events):
                row = event['row']
                if 0 < rows[row]['y'] - bottom < 8 * height:
                    yield dict(mark='performance-note', text=text, staff=row, _event=i, placement='above',
                               x=(left + right) / 2, y=(top + bottom) / 2, box=[left, top, right, bottom])
                    break
            continue
        if key in ('alternate', 'alternative'):
            if choice := _alternate(phrase, words, rows, events):
                yield choice
                continue
        # A cue beside the first syllable applies to the neumes directly above it.
        inline = (not start and len(line) > 1 and word['text'].endswith(':')
                  and expression.ending_label(word['text']) and line[1]['x0'] - word['x1'] > height)
        if inline:
            phrase = [word]
        for wrap in (False, True):
            if wrap:
                if key not in ('repeat', 'at'):
                    break
                phrase += sorted((w for w in words if 0.6 * height < w['bottom'] - word['bottom'] < 1.55 * height),
                                 key=lambda w: w['x0'])
            text = expression._quotes(' '.join(w['text'] for w in phrase))
            text = re.sub(r'(?<=[(\[]) | (?=[]):])', '', text)
            if key == 'continue':
                destination = expression._PAGE_TURN.fullmatch(text)
                if start or not destination:
                    break
                top, bottom = _bounds(phrase)
                row = events[-1]['row']
                if destination['section']:
                    # The next section can start on the same page.
                    row = next((e['row'] for e in reversed(events) if rows[e['row']]['y'] < top), None)
                if row is not None and 0 < top - rows[row]['y'] <= 12 * height:
                    left, right = phrase[0]['x0'], phrase[-1]['x1']
                    yield dict(mark='proceed', text=text, staff=row, placement='below',
                               x=(left + right) / 2, y=(top + bottom) / 2, box=[left, top, right, bottom])
                break
            # The response can end without punctuation immediately before the instruction.
            if text.lower() in ('(repeat)', '(repeat).'):
                if not start or expression._key(line[start - 1]['text']) != 'now':
                    continue
            elif not expression.repeat_rubric(re.sub(' +', ' ', text)):
                continue
            ending = expression.ending_label(text)
            if ending and start:
                continue
            if key == 'third' and not ending and (start or text.lower() != 'third time:'):
                continue
            text = _printed_title(text, phrase)
            left, right = min(w['x0'] for w in phrase), max(w['x1'] for w in phrase)
            top, bottom = _bounds(phrase)
            y = (top + bottom) / 2
            # The count can sit beside the last neume. A role assignment precedes the new melody.
            prior = [e['row'] for e in events if rows[e['row']].get('top', rows[e['row']]['y']) <= y]
            target = None
            if inline:
                if not prior or not 0 <= y - rows[prior[-1]]['y'] <= 2 * height:
                    break
                row = prior[-1]
                target = next(i for i, e in enumerate(events) if e['row'] == row)
            elif ending or key == 'third' or expression._ASSIGNMENT.fullmatch(text) or not prior:
                target = next((i for i, e in enumerate(events) if rows[e['row']]['y'] > y), None)
                if target is None or rows[events[target]['row']]['y'] - y > 10 * height:
                    break
                row = events[target]['row']
            else:
                row = prior[-1]
                if key == '3rd':
                    # The ending label sits to the left of its first neume.
                    target = next(i for i, e in enumerate(events) if e['row'] == row)
                if expression._SHORT_COUNT.fullmatch(text) and y - rows[row]['y'] > 3 * height:
                    break
            # The first note gives the time. The height of the heading gives the placement.
            above = target is not None and y < rows[row]['y']
            yield dict(mark='repeat', text=text, staff=row, placement='above' if above else 'below',
                       x=(left + right) / 2, y=y, box=[left, top, right, bottom],
                       **({'_event': target} if target is not None else {}))
            break


def read(words: list[dict], rows: list[dict], events: list[dict]) -> tuple[list[dict], list[dict]]:
    """Remove directions from the lyrics and identify their melody rows."""
    repeats = byz_tempo.directions(words, rows, events)
    seen = set()
    printed = [_single_print(w) for w in words]
    instructions = list(_instructions(printed, rows, events))
    repeats.extend(instructions)
    printed = expression.without_markings(printed, instructions)
    for word in printed:
        if expression._key(word['text']) in ('sung', 'sing'):
            if mark := _sung_count(word, printed, rows, events):
                repeats.append(mark)
            continue
        if (expression._key(word['text']).split(' ')[0] not in expression._REPEAT_STARTS
                and not expression._COUNT.fullmatch(word['text'])):
            continue
        height = word['bottom'] - word['top']
        line = sorted((w for w in printed if abs(w['bottom'] - word['bottom']) <= 0.32 * height),
                      key=lambda w: w['x0'])
        start = line.index(word)
        phrase = expression._phrase(line, start)
        if not phrase or phrase[1] != 'repeat':
            continue
        end, _, text = phrase
        text = _printed_title(text, line[start:end])
        if start and line[start - 1]['text'] == '(' and text.endswith(')'):
            start -= 1
            text = '(' + text
        if expression.ending_label(text):
            # Only a complete heading or a separate cue can introduce an ending.
            continue
        count = expression._COUNT.fullmatch(text) or expression._WRITTEN_COUNT.fullmatch(text.strip('()'))
        # A second instruction can follow the count on the same line.
        adjacent = count and end < len(line) and line[end]['text'].startswith('(')
        # A complete instruction in parentheses can touch the last syllable of a verse.
        after_verse = (start and end == len(line) and text.startswith('(') and text.endswith(')')
                       and line[start - 1]['text'].endswith(('.', '!', '?')))
        if not adjacent and not after_verse and expression._in_lyrics(line, start, end, 'repeat', height):
            continue
        x0, x1 = line[start]['x0'], line[end - 1]['x1']
        top, bottom = _bounds(line[start:end])
        y = (top + bottom) / 2
        # A replacement ending starts with the next melody after the printed verses.
        if text.lower().rstrip(']).').endswith('but the following ending'):
            target = next((i for i, e in enumerate(events) if rows[e['row']]['y'] > bottom), None)
            if target is not None and rows[events[target]['row']]['y'] - bottom < 10 * height:
                repeats.append(dict(mark='repeat', text=text, staff=events[target]['row'], placement='above',
                                    x=(x0 + x1) / 2, y=y, box=[x0, top, x1, bottom], _event=target))
                continue
        # Some instructions follow a block of verses. A mode signature can occupy a row without notes.
        # A count can sit beside the neumes, above the lyrics.
        def precedes(row):
            if count and 'top' in row:
                # The center of a small italic count can sit just above the top of the neumes.
                return row['top'] <= y + 0.25 * height
            # An instruction in parentheses can follow the final neume on the same line.
            if (row.get('top', row['y']) <= y < row['y'] and text.startswith('(') and text.endswith(')')
                    and row.get('items') and all('x1' in item and item['x1'] <= x0 for item in row['items'])):
                return True
            return (row.get('top', row['y']) if count or after_verse else row['y']) <= y

        row = max((e['row'] for e in events if precedes(rows[e['row']])), default=None)
        if row is None or (row, text) in seen:
            continue
        # A spoken response in the paragraph below the music can have its own count.
        if count and y - rows[row]['y'] > 3 * height:
            continue
        seen.add((row, text))
        # A count beside Neanes notation can sit above the neume ink and below the font box center.
        melody = rows[row]
        above = (count and any(it.get('font') == 'Neanes' for it in melody.get('items', ()))
                 and y < melody['y'] - 0.4 * melody['size'])
        repeats.append(dict(mark='repeat', text=text, staff=row, placement='above' if above else 'below',
                            x=(x0 + x1) / 2, y=y, box=[x0, top, x1, bottom]))
    return expression.without_markings(words, repeats), repeats


def read_scan(words: list[dict], lyrics: list[dict], rows: list[dict],
              events: list[dict]) -> tuple[list[dict], list[dict]]:
    """Read confirmed instructions before nearby lyric fragments can change their text."""
    if not lyrics or not words:
        return read(words or lyrics, rows, events)
    remaining, confirmed = read(words, rows, events)
    # The lyric reader can also find a direction outside the confirmed boxes.
    pending = expression.without_markings(lyrics, confirmed)
    sung, extra = read(pending + remaining, rows, events)
    return sung, confirmed + extra


def attach(parts: list, notes: list[dict], repeats: list[dict], *, rest_rows: list[int] | None = None) -> list[dict]:
    """Apply the tempo at the selected note. Include final rests before a repeat."""
    if not parts or not repeats:
        return []
    # A measure can contain several rows. Read exact durations from the melody part.
    melody = (n for bar in parts[0] for n in bar['notes'])
    printed = (n for n in notes if not n.get('ison'))
    starts, ends = [], {}
    for note, event in zip(printed, melody):
        starts.append((note['bar'], event['onset']))
        ends[note['staff']] = note['bar'], event['onset'] + event['length']
    rest_ends = {}
    if rest_rows:
        # A rest can start a new bar. Keep the note indices for tempo signs and headings.
        rests = ((i, r) for i, bar in enumerate(parts[0]) for r in bar.get('rests', ()))
        for row, (bar, rest) in zip(rest_rows, rests, strict=True):
            rest_ends[row] = bar, rest['onset'] + rest['length']
    records = []
    for mark in repeats:
        mark = mark.copy()
        target = mark.pop('_event', None)
        bar, onset = ends[mark['staff']] if target is None else starts[target]
        if target is None and mark['mark'] in ('repeat', 'proceed') and mark['staff'] in rest_ends:
            bar, onset = max((bar, onset), rest_ends[mark['staff']])
        direction = dict(mark=mark['mark'], text=mark['text'], placement=mark['placement'], onset=onset, voice=1)
        parts[0][bar].setdefault('markings', []).append(direction)
        records.append(dict(mark, bar=bar, onset=float(onset), voice=1))
    return records
