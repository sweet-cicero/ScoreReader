#!/usr/bin/env python3
"""Rosetta Stone Byzantine Font Decoder.

Uses Antiochian dual Western+Byzantine PDFs (where both notations set the exact same hymn
and English lyrics) to empirically extract and verify the exact glyph tables for:
  1. Neanes (SBMuFL U+E000..U+E2FF, 1,870 PDFs)
  2. St. Anthony's EZ family (EZPsaltica, EZSpecial-I, EZSpecial-II, EZFthora, EZOxeia, 602 PDFs)
  3. BZ family (BZByzantina, BZIson, BZLoipa, BZFthores, 16 PDFs)
"""
from __future__ import annotations

import json
import logging
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

logging.getLogger('pdfminer').setLevel(logging.ERROR)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import pdfplumber
from scorereader.vector import read_pdf_page

STEPS = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
SEMI_TO_DIA = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 5, 10: 6, 11: 6}


def norm_syl(s: str) -> str:
    return re.sub(r'[^a-z]', '', (s or '').lower())


def midi_to_dia(note: dict) -> int:
    """Exact diatonic step index (C4=28, D4=29, E4=30, F4=31, G4=32, A4=33, B4=34)."""
    if 'step' in note and 'octave' in note:
        return 7 * int(note['octave']) + STEPS.index(note['step'])
    midi = note['midi']
    return 7 * (midi // 12 - 1) + SEMI_TO_DIA[midi % 12]


def extract_western_syllables(pdf_path: Path, page_nums: list[int]) -> list[dict]:
    """Returns list of syllable groups: [{'syl': str, 'notes': [(dia, midi, len), ...], 'ison': step|None}]."""
    groups = []
    for pno in page_nums:
        r = read_pdf_page(pdf_path, pno)
        if r is None:
            continue
        # Build ison timeline per staff+bar
        ison_by_sb = defaultdict(list)
        mel_notes = []
        for n in r['notes']:
            if n.get('ison'):
                ison_by_sb[(n['staff'], n['bar'])].append(n)
            else:
                mel_notes.append(n)
        for n in mel_notes:
            dia = midi_to_dia(n)
            # find active ison at this staff/bar/onset
            iso = None
            for iz in ison_by_sb.get((n['staff'], n['bar']), []):
                if iz['onset'] - 1e-3 <= n['onset'] < iz['onset'] + iz['length'] + 1e-3:
                    iso = iz.get('step')
                    break
            syl = norm_syl(n.get('lyric', ''))
            if syl:
                groups.append({'syl': syl, 'raw': n.get('lyric', ''), 'notes': [(dia, n['midi'], round(n['length'], 3), n.get('step'))], 'ison': iso})
            elif groups:
                # melisma note attached to previous syllable!
                groups[-1]['notes'].append((dia, n['midi'], round(n['length'], 3), n.get('step')))
    return groups


def extract_byz_clusters(pdf_path: Path, page_nums: list[int], family: str) -> list[dict]:
    """Extracts ordered neume clusters paired with lyrics beneath them."""
    clusters = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for pno in page_nums:
            p = pdf.pages[pno - 1]
            neumes = []
            text_chars = []
            for c in p.chars:
                fn = c['fontname'].split('+')[-1]
                ch = c['text']
                if not ch or ch == ' ' or ch == '\uF020':
                    continue
                is_byz = False
                norm_fn = fn.replace('-Regular', '').replace('-', '')
                if family == 'Neanes' and 'Neanes' in fn:
                    is_byz = True
                    norm_fn = 'Neanes'
                elif family == 'EZ' and norm_fn.startswith('EZ') and 'Omega' not in norm_fn:
                    is_byz = True
                elif family == 'BZ' and norm_fn.startswith('BZ'):
                    is_byz = True
                if is_byz:
                    neumes.append({
                        'x0': float(c['x0']), 'x1': float(c['x1']),
                        'cx': (float(c['x0']) + float(c['x1'])) / 2,
                        'top': float(c['top']), 'bottom': float(c['bottom']),
                        'size': float(c['size']), 'font': norm_fn,
                        'code': ord(ch) if len(ch) == 1 else -1, 'text': ch,
                    })
                else:
                    text_chars.append(c)
            if len(neumes) < 8:
                continue
            # Extract lyric words from non-Byzantine chars
            words = p.extract_words(x_tolerance=1.5, y_tolerance=2, extra_attrs=['fontname', 'size'])
            words = [w for w in words if not (
                (family == 'Neanes' and 'Neanes' in w['fontname']) or
                (family == 'EZ' and w['fontname'].split('+')[-1].startswith('EZ') and 'Omega' not in w['fontname']) or
                (family == 'BZ' and w['fontname'].split('+')[-1].startswith('BZ'))
            )]
            # Cluster neumes into rows (vertical gap > 28pt)
            rows = []
            for n in sorted(neumes, key=lambda z: z['bottom']):
                if not rows or n['bottom'] - rows[-1]['y_max'] > 28:
                    rows.append({'y_min': n['bottom'], 'y_max': n['bottom'], 'items': [n]})
                else:
                    rows[-1]['y_max'] = max(rows[-1]['y_max'], n['bottom'])
                    rows[-1]['items'].append(n)
            # Skip header rows (< 5 neumes)
            for row in rows:
                items = sorted(row['items'], key=lambda z: z['x0'])
                if len(items) < 5:
                    continue
                ry = sorted(z['bottom'] for z in items)[len(items) // 2]
                # Find lyric row directly below this neume row (within +4..+42pt)
                rwords = [w for w in words if ry - 4 <= w['top'] <= ry + 42 and norm_syl(w['text'])]
                if len(rwords) < 3:
                    continue
                # Keep the dominant y-band of lyrics (exclude next neume row's text or headers)
                wy_med = sorted(w['top'] for w in rwords)[len(rwords) // 2]
                rwords = sorted([w for w in rwords if abs(w['top'] - wy_med) <= 10], key=lambda w: w['x0'])
                # Partition neume items into horizontal clusters (within ~12pt of each other or mapped to nearest lyric)
                # For each lyric syllable, grab neumes whose x falls in the Voronoi interval around that word!
                w_mids = [(w['x0'] + w['x1']) / 2 for w in rwords]
                for wi, wd in enumerate(rwords):
                    lo = (w_mids[wi - 1] + w_mids[wi]) / 2 if wi > 0 else wd['x0'] - 25
                    hi = (w_mids[wi] + w_mids[wi + 1]) / 2 if wi + 1 < len(rwords) else wd['x1'] + 25
                    own = [it for it in items if lo <= it['cx'] < hi]
                    clusters.append({
                        'syl': norm_syl(wd['text']),
                        'raw': wd['text'],
                        'items': [(it['font'], it['code'], round(it['bottom'] - ry, 1), round(it['x0'] - wd['x0'], 1)) for it in own],
                    })
    return clusters


def decode_family(family: str, max_pdfs: int = 80):
    inv = json.load(open(ROOT / 'out/antiochian-music/library_inventory.json'))
    cands = []
    for r in inv['files']:
        if r['category'] != 'vector_dual':
            continue
        fs = r.get('fonts', [])
        if family == 'Neanes' and any('Neanes' in f for f in fs):
            cands.append(r)
        elif family == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in fs) and not any('Neanes' in f for f in fs):
            cands.append(r)
        elif family == 'BZ' and any('BZByzantina' in f for f in fs):
            cands.append(r)
    # Prefer shorter dual PDFs (2-6 pages) where Western and Byzantine align 1-to-1
    cands.sort(key=lambda r: (r['pages'], r['rel_path']))

    step_votes = defaultdict(Counter)       # (font, code) -> Counter(diatonic_delta)
    melisma_votes = defaultdict(Counter)    # (font, code) -> Counter(tuple of deltas)
    dur_votes = defaultdict(Counter)        # (font, code) -> Counter(total_dur)
    ison_votes = defaultdict(Counter)       # (font, code) -> Counter(ison_note_letter)
    abs_pitch_votes = defaultdict(Counter)  # (font, code) -> Counter(current western step C..B) — decodes MARTYRIAI!
    cooccur_step = defaultdict(Counter)     # (font, code) -> Counter(delta) even when multiple glyphs present
    n_used = 0
    n_aligned_syls = 0

    for r in cands[:max_pdfs]:
        pdf_path = ROOT / 'out/antiochian-music' / r['rel_path']
        # Classify pages into Western vs Byzantine
        w_pages, b_pages = [], []
        try:
            with pdfplumber.open(str(pdf_path)) as pdf:
                for i, p in enumerate(pdf.pages, 1):
                    pfonts = {c['fontname'].split('+')[-1] for c in p.chars}
                    has_b = (family == 'Neanes' and any('Neanes' in f for f in pfonts)) or \
                            (family == 'EZ' and any('EZPsaltica' in f or 'EZ-Psaltica' in f for f in pfonts)) or \
                            (family == 'BZ' and any('BZByzantina' in f for f in pfonts))
                    if has_b:
                        b_pages.append(i)
                    else:
                        w_pages.append(i)
        except Exception:
            continue
        if not w_pages or not b_pages:
            continue
        wsyls = extract_western_syllables(pdf_path, w_pages)
        bsyls = extract_byz_clusters(pdf_path, b_pages, family)
        if len(wsyls) < 10 or len(bsyls) < 10:
            continue
        # Align syllable sequences
        sm = SequenceMatcher(None, [x['syl'] for x in wsyls], [x['syl'] for x in bsyls], autojunk=False)
        if sm.ratio() < 0.65:
            continue
        n_used += 1
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != 'equal':
                continue
            for wi, bi in zip(range(i1, i2), range(j1, j2)):
                if wi == 0 or bi == 0:
                    continue
                n_aligned_syls += 1
                prev_dia = wsyls[wi - 1]['notes'][-1][0]
                cur_notes = wsyls[wi]['notes']
                step_seq = []
                p_d = prev_dia
                for d, _, _, _ in cur_notes:
                    step_seq.append(d - p_d)
                    p_d = d
                step_seq = tuple(step_seq)
                tot_dur = round(sum(l for _, _, l, _ in cur_notes), 3)
                end_step = cur_notes[-1][3]
                iso = wsyls[wi]['ison']
                items = bsyls[bi]['items']
                uniq_codes = [(fn, code) for fn, code, _, _ in items]
                # If single glyph in cluster and single note in Western -> PURE 1-to-1 vote!
                if len(uniq_codes) == 1 and len(cur_notes) == 1:
                    step_votes[uniq_codes[0]][step_seq[0]] += 1
                    dur_votes[uniq_codes[0]][tot_dur] += 1
                # Also record co-occurrence for every glyph in cluster (reveals modifiers, gorgons, klasmas, isons, melismas!)
                for k in set(uniq_codes):
                    if len(cur_notes) == 1:
                        cooccur_step[k][step_seq[0]] += 1
                    else:
                        melisma_votes[k][step_seq] += 1
                    dur_votes[k][tot_dur] += 1
                    if iso:
                        ison_votes[k][iso] += 1
                    if end_step:
                        abs_pitch_votes[k][end_step] += 1

    print(f'\n================ ROSETTA STONE: {family} ({n_used} dual PDFs, {n_aligned_syls} aligned syllables) ================')
    print('\n--- PURE 1-to-1 QUANTITY NEUMES (single glyph -> single Western step) ---')
    for k, cnt in sorted(step_votes.items(), key=lambda x: -sum(x[1].values())):
        tot = sum(cnt.values())
        if tot < 3:
            continue
        top_s, top_n = cnt.most_common(1)[0]
        pct = 100.0 * top_n / tot
        d_top = dur_votes[k].most_common(3)
        print(f'  {k[0]:14s} U+{k[1]:04X} ({chr(k[1]-0xF000) if 0xF020<=k[1]<=0xF07E else " ":1s})  n={tot:5d}  step={top_s:+2d} ({pct:5.1f}%)  top3={cnt.most_common(3)}  durs={d_top}')

    print('\n--- ALL CO-OCCURRING GLYPHS (modifiers, compounds, durations, isons, melismas) ---')
    all_keys = sorted(set(cooccur_step) | set(melisma_votes) | set(dur_votes),
                      key=lambda k: -(sum(cooccur_step[k].values()) + sum(melisma_votes[k].values())))
    for k in all_keys[:90]:
        sc = cooccur_step[k]
        mc = melisma_votes[k]
        dc = dur_votes[k]
        ic = ison_votes[k]
        pc = abs_pitch_votes[k]
        tot = sum(sc.values()) + sum(mc.values())
        if tot < 5:
            continue
        s_str = str(sc.most_common(3)) if sc else ''
        m_str = str(mc.most_common(2)) if sum(mc.values()) >= 3 else ''
        d_str = str(dc.most_common(3))
        i_str = f'ison={ic.most_common(2)}' if ic and ic.most_common(1)[0][1] / max(1, sum(ic.values())) > 0.55 and sum(ic.values()) >= 5 else ''
        p_str = f'pitch={pc.most_common(2)}' if pc and pc.most_common(1)[0][1] / max(1, sum(pc.values())) > 0.60 and sum(pc.values()) >= 8 else ''
        ch = chr(k[1] - 0xF000) if 0xF020 <= k[1] <= 0xF07E else (chr(k[1]) if 0x20 <= k[1] <= 0x7E else ' ')
        print(f'  {k[0]:14s} U+{k[1]:04X} ({ch}) tot={tot:5d} 1n={sum(sc.values()):4d} mel={sum(mc.values()):4d} steps={s_str:30s} durs={d_str:32s} {m_str:26s} {i_str} {p_str}')


if __name__ == '__main__':
    for fam in ('Neanes', 'EZ'):
        decode_family(fam, max_pdfs=120)
