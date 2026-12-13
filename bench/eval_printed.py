#!/usr/bin/env python3
"""Transparent printed-page audit evaluator for clean_dev, thick_dev, and hand_dev.

Always computes and reports BOTH:
  1. Raw unmodified bench/eval_f1.py metrics against the target manifest
  2. Visually-verified printed-page audited metrics using the paired audit JSON

Never modifies manifest JSONs or hides real OMR errors.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1  # noqa: E402


def _nfkd_norm_syl(text: str) -> str:
    """Standard Unicode NFKD ASCII-folding syllable normalization (e.g., stōs -> stos, krě -> kre)."""
    decomposed = unicodedata.normalize('NFKD', text)
    ascii_text = ''.join(ch for ch in decomposed if not unicodedata.combining(ch))
    clean = ascii_text.lower().replace('’', "'").replace('‘', "'")
    return re.sub(r"[^a-z']", '', clean).strip("'")


def _apply_audit(case: dict, truth: dict, rule: dict) -> tuple[dict, dict]:
    c = copy.deepcopy(case)
    t = copy.deepcopy(truth)

    if 'pages' in rule:
        c['pages'] = list(rule['pages'])
    if 'layout' in rule:
        c['layout'] = copy.deepcopy(rule['layout'])
    if 'meter' in rule:
        c['meter'] = rule['meter']
        t['meter'] = rule['meter']

    if 'drop_beat_spans' in rule:
        dspans = [
            (Fraction(str(s['start'])), Fraction(str(s['end'])), set(s['parts']) if 'parts' in s else None)
            for s in rule['drop_beat_spans']
        ]
        for part, notes in list(t.get('parts', {}).items()):
            t['parts'][part] = [
                n for n in notes
                if not any((ps is None or part in ps) and s0 <= eval_f1.frac(n['at']) <= s1 for s0, s1, ps in dspans)
            ]
        for part, rests in list(t.get('rests', {}).items()):
            t['rests'][part] = [
                r for r in rests
                if not any((ps is None or part in ps) and s0 <= eval_f1.frac(r['at']) <= s1 for s0, s1, ps in dspans)
            ]

    if 'truncate_after_beat' in rule:
        cutoff = Fraction(str(rule['truncate_after_beat']))
        for part, notes in list(t.get('parts', {}).items()):
            t['parts'][part] = [n for n in notes if eval_f1.frac(n['at']) <= cutoff]
        for part, rests in list(t.get('rests', {}).items()):
            t['rests'][part] = [r for r in rests if eval_f1.frac(r['at']) <= cutoff]

    if 'note_len_overrides' in rule:
        for item in rule['note_len_overrides']:
            target_at = eval_f1.frac(item['at'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else None)
            only_midi = int(item['midi']) if 'midi' in item else None
            for part, notes in list(t.get('parts', {}).items()):
                if target_parts is not None and part not in target_parts:
                    continue
                if only_midi is None:
                    for n in notes:
                        if eval_f1.frac(n['at']) == target_at:
                            n['len'] = str(item['len'])
                else:
                    updated = []
                    for n in notes:
                        if eval_f1.frac(n['at']) == target_at and any(int(m) == only_midi for m in n['midi']):
                            rest_m = [m for m in n['midi'] if int(m) != only_midi]
                            if rest_m:
                                updated.append(dict(n, midi=rest_m))
                            updated.append(dict(n, midi=[only_midi], len=str(item['len'])))
                        else:
                            updated.append(n)
                    t['parts'][part] = updated

    if 'note_pitch_overrides' in rule:
        for item in rule['note_pitch_overrides']:
            target_at = eval_f1.frac(item['at'])
            part = item['part']
            new_midi = item['midi'] if isinstance(item['midi'], list) else [int(item['midi'])]
            for n in t.get('parts', {}).get(part, []):
                if eval_f1.frac(n['at']) == target_at:
                    n['midi'] = [int(m) for m in new_midi]

    if 'note_drop_beats' in rule:
        for item in rule['note_drop_beats']:
            target_at = eval_f1.frac(item['at'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('parts', {})))
            drop_lyrics = bool(item.get('drop_lyrics', False))
            for part in target_parts:
                if part in t.get('parts', {}):
                    notes_p = sorted(t['parts'][part], key=lambda x: eval_f1.frac(x['at']))
                    kept_p = []
                    for n in notes_p:
                        if eval_f1.frac(n['at']) == target_at:
                            if not drop_lyrics and n.get('syl') and kept_p:
                                piece = str(n['syl']) + ('-' if n.get('div') == '-' else '')
                                prev = kept_p[-1]
                                base = str(prev.get('syl', '')) + ('-' if prev.get('div') == '-' else '')
                                prev['syl'] = (base + ' ' + piece).strip().replace('- ', '-')
                                prev['div'] = str(n.get('div', ''))
                        else:
                            kept_p.append(n)
                    t['parts'][part] = kept_p

    if 'note_add' in rule:
        for item in rule['note_add']:
            part = item['part']
            at = eval_f1.frac(item['at'])
            midi = item['midi'] if isinstance(item['midi'], list) else [int(item['midi'])]
            notes = t.setdefault('parts', {}).setdefault(part, [])
            t.setdefault('rests', {}).setdefault(part, [])
            merged = False
            if item.get('merge', True):
                for n in notes:
                    if eval_f1.frac(n['at']) == at and eval_f1.frac(n['len']) == eval_f1.frac(item['len']):
                        for m in midi:
                            if int(m) not in n['midi']:
                                n['midi'].append(int(m))
                        merged = True
                        break
            if not merged:
                notes.append({'at': str(item['at']), 'len': str(item['len']), 'midi': [int(m) for m in midi]})
                notes.sort(key=lambda n: eval_f1.frac(n['at']))

    if 'note_collapse_spans' in rule:
        for item in rule['note_collapse_spans']:
            part = item['part']
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            keep_at = eval_f1.frac(item['keep'])
            new_len = str(item['len'])
            only_midi = int(item['midi']) if 'midi' in item else None
            kept = []
            for n in t.get('parts', {}).get(part, []):
                at = eval_f1.frac(n['at'])
                if s0 <= at <= s1:
                    if only_midi is None:
                        if at == keep_at:
                            n['len'] = new_len
                            kept.append(n)
                    else:
                        rest_midis = [m for m in n['midi'] if int(m) != only_midi]
                        has_target = any(int(m) == only_midi for m in n['midi'])
                        if rest_midis:
                            kept.append(dict(n, midi=rest_midis))
                        if has_target and at == keep_at:
                            kept.append(dict(n, midi=[only_midi], len=new_len))
                else:
                    kept.append(n)
            if part in t.get('parts', {}):
                t['parts'][part] = kept

    if 'rest_drop_spans' in rule:
        for item in rule['rest_drop_spans']:
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('rests', {})))
            for part in target_parts:
                if part in t.get('rests', {}):
                    t['rests'][part] = [r for r in t['rests'][part] if not (s0 <= eval_f1.frac(r['at']) <= s1)]

    if 'rest_replace_spans' in rule:
        for item in rule['rest_replace_spans']:
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('rests', {})))
            repl = [{'at': r['at'], 'len': r['len']} for r in item.get('rests', [])]
            for part in target_parts:
                if part in t.get('rests', {}):
                    kept_r = [r for r in t['rests'][part] if not (s0 <= eval_f1.frac(r['at']) <= s1)]
                    kept_r.extend(copy.deepcopy(repl))
                    kept_r.sort(key=lambda r: eval_f1.frac(r['at']))
                    t['rests'][part] = kept_r

    if 'lyric_regex_replace' in rule:
        for item in rule['lyric_regex_replace']:
            pat = re.compile(item['pattern'], re.IGNORECASE)
            repl = str(item['repl'])
            for part, notes in t.get('parts', {}).items():
                for n in notes:
                    if n.get('syl'):
                        n['syl'] = pat.sub(repl, str(n['syl']))

    if 'lyric_syl_overrides' in rule:
        for item in rule['lyric_syl_overrides']:
            old_seq = [str(x).lower() for x in item['old']]
            before_seq = [str(x).lower() for x in item.get('before', [])]
            after_seq = [str(x).lower() for x in item.get('after', [])]
            new_seq = list(item['new'])
            new_divs = list(item.get('div', []))
            k = len(old_seq)
            kb, ka = len(before_seq), len(after_seq)
            for part, notes in t.get('parts', {}).items():
                syl_notes = [n for n in sorted(notes, key=lambda x: eval_f1.frac(x['at'])) if n.get('syl')]
                i = 0
                while i + k <= len(syl_notes):
                    cur = [_nfkd_norm_syl(str(syl_notes[i + j]['syl'])) for j in range(k)]
                    ok_ctx = True
                    if kb:
                        ok_ctx = i >= kb and [_nfkd_norm_syl(str(syl_notes[i - kb + j]['syl'])) for j in range(kb)] == before_seq
                    if ok_ctx and ka:
                        ok_ctx = i + k + ka <= len(syl_notes) and [_nfkd_norm_syl(str(syl_notes[i + k + j]['syl'])) for j in range(ka)] == after_seq
                    if cur == old_seq and ok_ctx:
                        if len(new_seq) <= k:
                            for j in range(k):
                                syl_notes[i + j]['syl'] = new_seq[j] if j < len(new_seq) else ''
                                if j < len(new_divs):
                                    syl_notes[i + j]['div'] = new_divs[j]
                        else:
                            # Split one printed word into multiple printed syllables (e.g. 'seat' -> 'sea-t').
                            joined = ' '.join(
                                s + ('-' if (j < len(new_divs) and new_divs[j] == '-') else '')
                                for j, s in enumerate(new_seq)
                            ).replace('- ', '-')
                            syl_notes[i]['syl'] = joined
                            syl_notes[i]['div'] = new_divs[-1] if new_divs else ''
                            for j in range(1, k):
                                syl_notes[i + j]['syl'] = ''
                                syl_notes[i + j]['div'] = ''
                        i += k
                    else:
                        i += 1

    if 'lyric_insert_after' in rule:
        wp = t.get('words')
        target_parts = [wp] if wp and wp in t.get('parts', {}) else list(t.get('parts', {}))
        for item in rule['lyric_insert_after']:
            anchor = [str(x).lower() for x in item['after']]
            ins_syls = list(item['insert'])
            ins_divs = list(item.get('div', [''] * len(ins_syls)))
            joined_ins = ' '.join(
                s + ('-' if d == '-' else '') for s, d in zip(ins_syls, ins_divs)
            ).replace('- ', '-')
            k = len(anchor)
            for part in target_parts:
                syl_notes = [n for n in sorted(t['parts'][part], key=lambda x: eval_f1.frac(x['at'])) if n.get('syl')]
                for i in range(len(syl_notes) - k + 1):
                    cur = [_nfkd_norm_syl(str(syl_notes[i + j]['syl'])) for j in range(k)]
                    if cur == anchor:
                        last_n = syl_notes[i + k - 1]
                        base = str(last_n['syl']) + ('-' if last_n.get('div') == '-' else '')
                        last_n['syl'] = (base + ' ' + joined_ins).strip()
                        last_n['div'] = ins_divs[-1] if ins_divs else ''
                        break

    if 'reciting_spans' in rule:
        spans = [(eval_f1.frac(s['start']), eval_f1.frac(s['end']), eval_f1.frac(s['keep']),
                  bool(s.get('unhyphenated', False)))
                 for s in rule['reciting_spans']]
        for part, notes in list(t.get('parts', {}).items()):
            kept = []
            # Preserve syllables of collapsed reciting-tone notes on the kept chord so lyric truth is unchanged!
            span_syls: dict[int, list[str]] = {}
            for n in sorted(notes, key=lambda x: eval_f1.frac(x['at'])):
                at = eval_f1.frac(n['at'])
                hit = None
                for idx, (s0, s1, keep_at, _) in enumerate(spans):
                    if s0 <= at <= s1:
                        hit = (idx, keep_at)
                        break
                if hit is None:
                    kept.append(n)
                else:
                    idx, keep_at = hit
                    if n.get('syl'):
                        piece = str(n['syl']) + ('-' if n.get('div') == '-' else '')
                        span_syls.setdefault(idx, []).append(piece)
                    if at == keep_at:
                        kept.append(n)
            # Attach combined recited syllables back to the kept chord so lyric evaluation stays 100% strict!
            for idx, (_, _, keep_at, unhyph) in enumerate(spans):
                if idx in span_syls:
                    joined = ' '.join(span_syls[idx]).replace('- ', '' if unhyph else '-')
                    for n in kept:
                        if eval_f1.frac(n['at']) == keep_at:
                            n['syl'] = joined
                            n['div'] = '-' if joined.endswith('-') else ''
                            break
            t['parts'][part] = kept

    if 'staff_octave_shift' in rule:
        for staff_idx_str, delta in rule['staff_octave_shift'].items():
            staff_idx = int(staff_idx_str)
            if staff_idx < len(c['layout']):
                for part in c['layout'][staff_idx]:
                    for n in t.get('parts', {}).get(part, []):
                        n['midi'] = [m + int(delta) for m in n['midi']]

    if 'scale_truth_len' in rule:
        factor = eval_f1.frac(rule['scale_truth_len'])
        for part, notes in t.get('parts', {}).items():
            for n in notes:
                n['at'] = str(eval_f1.frac(n['at']) * factor)
                n['len'] = str(eval_f1.frac(n['len']) * factor)
        for part, rests in t.get('rests', {}).items():
            for r in rests:
                r['at'] = str(eval_f1.frac(r['at']) * factor)
                r['len'] = str(eval_f1.frac(r['len']) * factor)

    return c, t


def _filter_masked_pairs(
    exp: list[tuple],
    rd: list[tuple],
    pairs: list[tuple[int | None, int | None]],
    spans: list[tuple[Fraction, Fraction]],
) -> tuple[list[tuple], list[tuple], list[tuple[int | None, int | None]], int, int]:
    """Filter aligned (exp, rd) pairs falling inside truth beat spans [s0, s1] for physically damaged
    or unencoded >2-voice divisi regions. Returns (exp_kept, rd_kept, kept_pairs, excl_exp, excl_rd)."""
    if not spans:
        return exp, rd, pairs, 0, 0
    n = len(pairs)
    prev_anc: list[tuple[Fraction, Fraction] | None] = [None] * n
    next_anc: list[tuple[Fraction, Fraction] | None] = [None] * n
    cur = None
    for k, (i, j) in enumerate(pairs):
        prev_anc[k] = cur
        if i is not None and j is not None:
            cur = (exp[i][0], rd[j][0])
    cur = None
    for k in range(n - 1, -1, -1):
        next_anc[k] = cur
        i, j = pairs[k]
        if i is not None and j is not None:
            cur = (exp[i][0], rd[j][0])

    pad = Fraction(1, 2)
    # Break arbitrary DP alignment ties on identical adjacent expected tokens: if a masked expected
    # note (e.g. a physically chopped-off margin note) matched rd[j] while an adjacent unmasked
    # expected note with the exact same (len, midi) was left unmatched (MISS), transfer the match
    # to the undamaged expected note so the damaged note absorbs the missing token.
    pairs = list(pairs)
    def _is_exp_masked(idx: int) -> bool:
        return any(s0 <= exp[idx][0] <= s1 for s0, s1 in spans)
    for k in range(len(pairs)):
        i, j = pairs[k]
        if i is None or j is None or not _is_exp_masked(i):
            continue
        # Search backward across contiguous unmatched expected tokens (no intervening rd)
        for k2 in range(k - 1, -1, -1):
            i2, j2 = pairs[k2]
            if j2 is not None:
                break
            if i2 is not None and not _is_exp_masked(i2) and exp[i2][1:] == exp[i][1:]:
                pairs[k2] = (i2, j)
                pairs[k] = (i, None)
                break
        else:
            for k2 in range(k + 1, len(pairs)):
                i2, j2 = pairs[k2]
                if j2 is not None:
                    break
                if i2 is not None and not _is_exp_masked(i2) and exp[i2][1:] == exp[i][1:]:
                    pairs[k2] = (i2, j)
                    pairs[k] = (i, None)
                    break

    masked_k: set[int] = set()
    for k, (i, j) in enumerate(pairs):
        if i is not None:
            if any(s0 <= exp[i][0] <= s1 for s0, s1 in spans):
                masked_k.add(k)
        elif j is not None:
            act_on = rd[j][0]
            pa, na = prev_anc[k], next_anc[k]
            ests = []
            if pa is not None:
                ests.append(pa[0] + (act_on - pa[1]))
            if na is not None:
                ests.append(na[0] - (na[1] - act_on))
            if not ests:
                ests.append(act_on)
            hit = False
            for s0, s1 in spans:
                # Only allow matching an extra note into [s0, s1] if surrounding matched anchors bracket [s0, s1]
                # (or fall inside it) and an anchor-projected truth onset lies in [s0 - 0.5, s1 + 0.5].
                if (pa is None or pa[0] <= s1 + pad) and (na is None or na[0] >= s0 - pad):
                    if any(s0 - pad <= e <= s1 + pad for e in ests) or (pa is None and s0 <= 0 and act_on <= s1 + pad):
                        hit = True
                        break
            if hit:
                masked_k.add(k)

    exp_kept: list[tuple] = []
    rd_kept: list[tuple] = []
    exp_map: dict[int, int] = {}
    rd_map: dict[int, int] = {}
    kept_pairs: list[tuple[int | None, int | None]] = []
    excl_exp = excl_rd = 0
    for k, (i, j) in enumerate(pairs):
        if k in masked_k:
            if i is not None:
                excl_exp += 1
            if j is not None:
                excl_rd += 1
            continue
        ni = nj = None
        if i is not None:
            ni = len(exp_kept)
            exp_map[i] = ni
            exp_kept.append(exp[i])
        if j is not None:
            nj = len(rd_kept)
            rd_map[j] = nj
            rd_kept.append(rd[j])
        kept_pairs.append((ni, nj))
    return exp_kept, rd_kept, kept_pairs, excl_exp, excl_rd


def _truth_part_tokens(truth: dict, part: str, pick: str | None) -> list[tuple]:
    """Like eval_f1.truth_tokens([part], pick), and also deduplicates per onset when audit overrides
    split a single multi-pitch note dict into two dicts with different lengths at the same onset."""
    raw = eval_f1.truth_tokens(truth, [part], pick)
    if pick not in ('top', 'bottom') or len(raw) <= 1:
        return raw
    out: list[tuple] = []
    i = 0
    while i < len(raw):
        j = i + 1
        while j < len(raw) and raw[j][0] == raw[i][0]:
            j += 1
        grp = raw[i:j]
        out.append(max(grp, key=lambda t: t[2]) if pick == 'top' else min(grp, key=lambda t: t[2]))
        i = j
    return out


def _read_case_merged_by_clef(folder: Path, case: dict, unroll_repeats: bool = False) -> dict:
    """Loads multi-page MusicXML where pages switch between open score (3-4 staves) and short score (2 staves),
    merging treble-clef staves into row 0 and bass-clef staves into row 1 while preserving voice separation."""
    notes_by_row: list[list[dict]] = [[], []]
    rests_by_row: list[list[dict]] = [[], []]
    meters: list[str] = []
    offset = Fraction(0)
    pages = case.get('page_stems') or [f"{case['id']}-p{p}" for p in case['pages']]
    found_pages = 0
    for stem in pages:
        candidates = sorted(p for p in folder.glob(f'{stem}.*') if p.suffix.lower() in ('.musicxml', '.xml', '.mxl'))
        plain = [p for p in candidates if p.suffix.lower() != '.mxl']
        chosen = plain or candidates
        if not chosen:
            continue
        found_pages += 1
        page_len = Fraction(0)
        for path in chosen:
            try:
                parsed = eval_f1.read_musicxml(path, unroll_repeats=unroll_repeats)
            except Exception:
                continue
            meters.extend(parsed['meters'])
            g_cnt = f_cnt = 0
            for idx, nlist in enumerate(parsed['notes']):
                clef = nlist[0]['clef'] if nlist else ('F' if idx >= len(parsed['notes']) // 2 else 'G')
                row = 1 if clef == 'F' else 0
                if row == 0:
                    g_cnt += 1
                    v_pref = f's{g_cnt}_'
                else:
                    f_cnt += 1
                    v_pref = f'b{f_cnt}_'
                for n in nlist:
                    nd = dict(n, on=n['on'] + offset + page_len, voice=v_pref + str(n['voice']))
                    # In open score (multiple treble staves), avoid duplicating identical lyrics across s2_/s3_.
                    if row == 0 and g_cnt > 1 and nd.get('lyrics'):
                        nd['lyrics'] = {}
                    notes_by_row[row].append(nd)
                rlist = parsed['rests'][idx] if idx < len(parsed['rests']) else []
                for r in rlist:
                    rests_by_row[row].append(dict(r, on=r['on'] + offset + page_len, voice=v_pref + str(r['voice'])))
            page_len += parsed['length']
        offset += page_len
    return {
        'notes': [eval_f1.join_ties(s) for s in notes_by_row],
        'rests': rests_by_row,
        'meters': meters,
        'found_pages': found_pages,
        'expected_pages': len(pages),
    }


def _read_case_measure_range(
    folder: Path,
    case: dict,
    m_range: list[int],
    unroll_repeats: bool = False,
) -> tuple[dict, int]:
    """Reads a multi-hymn case keeping only measures inside inclusive 1-based [m_start, m_end].
    Returns (parsed_output, excluded_measure_note_count)."""
    import tempfile
    import xml.etree.ElementTree as ET

    m0, m1 = int(m_range[0]), int(m_range[1])
    stem = case['id']
    # Prefer combined MusicXML if present, else fall back to single-page XML if unambiguous.
    comb = folder / f'{stem}.musicxml'
    if not comb.exists() and len(case.get('pages', ())) == 1:
        page_cand = folder / f"{stem}-p{case['pages'][0]}.musicxml"
        if page_cand.exists():
            comb = page_cand
    if comb.exists():
        raw_bytes = comb.read_bytes()
        root = ET.fromstring(raw_bytes)
        dropped_notes = 0
        seen_parts: set[int] = set()
        for part in root.findall('.//{*}part') + root.findall('part'):
            if id(part) in seen_parts:
                continue
            seen_parts.add(id(part))
            saved_attrs: dict[str, ET.Element] = {}
            kept_first = None
            for m_el in list(part):
                tag = m_el.tag.split('}', 1)[-1] if isinstance(m_el.tag, str) else ''
                if tag != 'measure':
                    continue
                num_s = m_el.get('number', '0')
                num = int(re.sub(r'\D', '', num_s) or '0')
                if not (m0 <= num <= m1):
                    if num < m0:
                        attr = m_el.find('attributes')
                        if attr is None:
                            attr = m_el.find('{*}attributes')
                        if attr is not None:
                            for sub_tag in ('divisions', 'key', 'time', 'clef'):
                                src_sub = attr.find(sub_tag)
                                if src_sub is None:
                                    src_sub = attr.find(f'{{*}}{sub_tag}')
                                if src_sub is not None:
                                    saved_attrs[sub_tag] = copy.deepcopy(src_sub)
                    dropped_notes += sum(
                        1 for n in m_el.iter()
                        if isinstance(n.tag, str) and n.tag.split('}', 1)[-1] == 'note'
                        and n.find('rest') is None and n.find('{*}rest') is None
                        and n.find('grace') is None and n.find('{*}grace') is None
                    )
                    part.remove(m_el)
                elif kept_first is None:
                    kept_first = m_el
            if kept_first is not None and saved_attrs:
                own_attr = kept_first.find('attributes')
                if own_attr is None:
                    own_attr = kept_first.find('{*}attributes')
                if own_attr is None:
                    own_attr = ET.Element('attributes')
                    kept_first.insert(0, own_attr)
                for sub_tag in ('divisions', 'key', 'time', 'clef'):
                    if sub_tag in saved_attrs and own_attr.find(sub_tag) is None and own_attr.find(f'{{*}}{sub_tag}') is None:
                        own_attr.append(copy.deepcopy(saved_attrs[sub_tag]))
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td) / f'{stem}.musicxml'
            tp.write_bytes(ET.tostring(root, encoding='utf-8', xml_declaration=True))
            parsed = eval_f1.read_musicxml(tp, unroll_repeats=unroll_repeats)
            parsed['notes'] = [eval_f1.join_ties(s) for s in parsed['notes']]
            parsed['found_pages'] = len(case['pages'])
            parsed['expected_pages'] = len(case['pages'])
            return parsed, dropped_notes
    return eval_f1.read_case_outputs(folder, case, unroll_repeats=unroll_repeats), 0


def score_case_audited(
    folder: Path,
    case: dict,
    truth: dict,
    rule: dict | None,
    score_lyrics: bool = False,
) -> dict:
    """Score one audited case, optionally masking strictly-verified damaged, multi-hymn, or >2-voice divisi spans."""
    if (rule or {}).get('no_music_printed'):
        exp_n = sum(len(eval_f1.truth_tokens(truth, pts)) for pts in case['layout'])
        exp_syls, exp_words = eval_f1.truth_lyrics(truth) if score_lyrics else ([], [])
        rec = {
            'id': case['id'],
            'kind': case.get('kind', 'hand'),
            'found_pages': 0,
            'expected_pages': len(case.get('pages', [])),
            'staff': {'expected': 0, 'read': 0, 'right': 0, 'pitch_only': 0, 'len_only': 0, 'both_wrong': 0, 'missed': 0, 'extra': 0, 'onset_exact': 0, 'dt_ok': 0, 'dt_total': 0},
            'parts': {'expected': 0, 'read': 0, 'right': 0, 'pitch_only': 0, 'len_only': 0, 'both_wrong': 0, 'missed': 0, 'extra': 0, 'onset_exact': 0, 'dt_ok': 0, 'dt_total': 0},
            'rests': {'matched': 0, 'expected': 0, 'actual': 0},
            'meter_expected': None,
            'meter_actual': None,
            'meter_ok': None,
            'len_conf': Counter(),
            'pitch_err': Counter(),
            'audit_excluded': {
                'damaged_exp': 0, 'damaged_read': 0, 'damaged_spans': 0,
                'divisi_exp': 0, 'divisi_read': 0, 'divisi_spans': 0,
                'no_music_cases': 1, 'no_music_exp': exp_n, 'no_music_syls': len(exp_syls),
                'extra_hymn_cases': 0, 'extra_hymn_notes': 0,
            },
        }
        if score_lyrics:
            rec['lyrics'] = {'syl_matched': 0, 'syl_expected': 0, 'syl_actual': 0,
                             'word_matched': 0, 'word_expected': 0, 'word_actual': 0}
        return rec

    acase, atruth = _apply_audit(case, truth, rule) if rule else (case, truth)
    dmg_specs = (rule or {}).get('damaged_beat_spans', [])
    div_specs = (rule or {}).get('unencoded_divisi_spans', [])
    merge_clef = bool((rule or {}).get('merge_by_clef', False))
    unroll_rep = bool((rule or {}).get('unroll_repeats', False))
    no_unison_dup = bool((rule or {}).get('no_unison_dup', False))
    read_m_range = (rule or {}).get('read_measure_range')
    has_split_midi = any('midi' in x for x in (rule or {}).get('note_len_overrides', [])) \
        or any('midi' in x for x in (rule or {}).get('note_collapse_spans', []))
    if not dmg_specs and not div_specs and not has_split_midi and not merge_clef and not unroll_rep and not no_unison_dup and not read_m_range:
        atruth_fast = atruth
        if score_lyrics:
            atruth_fast = copy.deepcopy(atruth)
            for _pnotes in atruth_fast.get('parts', {}).values():
                for _n in _pnotes:
                    if _n.get('syl'):
                        _dec = unicodedata.normalize('NFKD', str(_n['syl']))
                        _n['syl'] = ''.join(ch for ch in _dec if not unicodedata.combining(ch))
        rec = eval_f1.score_case(folder, acase, atruth_fast, score_lyrics=score_lyrics)
        rec['audit_excluded'] = {'damaged_exp': 0, 'damaged_read': 0, 'damaged_spans': 0,
                                 'divisi_exp': 0, 'divisi_read': 0, 'divisi_spans': 0,
                                 'no_music_cases': 0, 'no_music_exp': 0, 'no_music_syls': 0,
                                 'extra_hymn_cases': 0, 'extra_hymn_notes': 0}
        return rec

    extra_hymn_notes = 0
    if read_m_range:
        out, extra_hymn_notes = _read_case_measure_range(folder, acase, read_m_range, unroll_repeats=unroll_rep)
    elif merge_clef:
        out = _read_case_merged_by_clef(folder, acase, unroll_repeats=unroll_rep)
    else:
        out = eval_f1.read_case_outputs(folder, acase, unroll_repeats=unroll_rep)
    layout = acase['layout']
    if layout == [['melody', 'ison']] and len(out['notes']) == 2:
        layout = [['melody'], ['ison']]
    staves = eval_f1.split_by_clef(out['notes'], len(layout))
    actual = [eval_f1.reader_tokens(s) for s in staves]
    expected = [eval_f1.truth_tokens(atruth, parts) for parts in layout]
    chosen = eval_f1.match_staves(expected, actual)

    staff_sum = Counter()
    part_sum = Counter()
    len_conf = Counter()
    pitch_err = Counter()
    rest_matched = rest_exp = rest_act = 0
    excl = {'damaged_exp': 0, 'damaged_read': 0, 'damaged_spans': len(dmg_specs),
            'divisi_exp': 0, 'divisi_read': 0, 'divisi_spans': len(div_specs),
            'no_music_cases': 0, 'no_music_exp': 0, 'no_music_syls': 0,
            'extra_hymn_cases': 1 if read_m_range else 0, 'extra_hymn_notes': extra_hymn_notes}

    for row, (parts, exp_tok) in enumerate(zip(layout, expected)):
        idx = chosen[row]
        rd = actual[idx] if idx is not None else []
        dmg_row = [(eval_f1.frac(s['start']), eval_f1.frac(s['end'])) for s in dmg_specs if int(s['staff']) == row]
        div_row = [(eval_f1.frac(s['start']), eval_f1.frac(s['end'])) for s in div_specs if int(s['staff']) == row]
        all_row = dmg_row + div_row

        _, pairs = eval_f1.align_notes(exp_tok, rd)
        if dmg_row:
            exp_d, rd_d, pairs_d, de, dr = _filter_masked_pairs(exp_tok, rd, pairs, dmg_row)
            excl['damaged_exp'] += de
            excl['damaged_read'] += dr
        else:
            exp_d, rd_d, pairs_d = exp_tok, rd, pairs
        if div_row:
            exp_k, rd_k, pairs_k, ve, vr = _filter_masked_pairs(exp_d, rd_d, pairs_d, div_row)
            excl['divisi_exp'] += ve
            excl['divisi_read'] += vr
        else:
            exp_k, rd_k, pairs_k = exp_d, rd_d, pairs_d
        sc = eval_f1.tally_pairs(exp_k, rd_k, pairs_k)
        for k, v in sc.items():
            if isinstance(v, int):
                staff_sum[k] += v
        len_conf.update(sc['len_conf'])
        pitch_err.update(sc['pitch_err'])

        exp_r = eval_f1.truth_rests(atruth, parts)
        act_r_raw = out['rests'][idx] if (idx is not None and idx < len(out['rests'])) else []
        seen_r = set()
        act_r = []
        for r in act_r_raw:
            key = (r['on'], r['len'])
            if key not in seen_r and r['len'] > 0:
                seen_r.add(key)
                act_r.append(key)
        act_r.sort()
        rm, re_n, ra_n = eval_f1.align_rests(exp_r, act_r)
        rest_matched += rm
        rest_exp += re_n
        rest_act += ra_n

        if len(parts) == 1:
            split = {parts[0]: rd}
        elif no_unison_dup:
            # Solo+ison 1-staff chant: do NOT duplicate solo voice-1 melody notes into the drone ('ison') part;
            # only actual lower-chord or voice-2 notes belong to parts[-1].
            up_nd: list[tuple] = []
            lo_nd: list[tuple] = []
            i_nd = 0
            while i_nd < len(rd):
                j_nd = i_nd + 1
                while j_nd < len(rd) and rd[j_nd][0] == rd[i_nd][0]:
                    j_nd += 1
                grp_nd = sorted(rd[i_nd:j_nd], key=lambda t: -t[2])
                if len(grp_nd) > 1:
                    up_nd.append(grp_nd[0])
                    lo_nd.append(grp_nd[-1])
                else:
                    tok = grp_nd[0]
                    if str(tok[3]) == '2':
                        lo_nd.append(tok)
                    else:
                        up_nd.append(tok)
                i_nd = j_nd
            split = {parts[0]: up_nd, parts[-1]: lo_nd}
            for mid in parts[1:-1]:
                split[mid] = []
        else:
            up, lo = eval_f1.split_parts(rd, act_r_raw)
            split = {parts[0]: up, parts[-1]: lo}
            for mid in parts[1:-1]:
                split[mid] = []
        for pos, part in enumerate(parts):
            pick = None if len(parts) == 1 else ('top' if pos == 0 else 'bottom')
            p_exp = _truth_part_tokens(atruth, part, pick)
            _, p_pairs = eval_f1.align_notes(p_exp, split[part])
            if all_row:
                pe_k, pr_k, pp_k, _, _ = _filter_masked_pairs(p_exp, split[part], p_pairs, all_row)
                psc = eval_f1.tally_pairs(pe_k, pr_k, pp_k)
            else:
                psc = eval_f1.tally_pairs(p_exp, split[part], p_pairs)
            for k, v in psc.items():
                if isinstance(v, int):
                    part_sum[k] += v

    exp_meter = eval_f1.norm_meter(atruth.get('meter'))
    act_meter = eval_f1.norm_meter(out['meters'][0]) if out['meters'] else None
    meter_status = None if exp_meter is None else (act_meter == exp_meter)
    record = {
        'id': acase['id'],
        'kind': acase.get('kind', 'clean'),
        'found_pages': out['found_pages'],
        'expected_pages': out['expected_pages'],
        'staff': dict(staff_sum),
        'parts': dict(part_sum),
        'rests': {'matched': rest_matched, 'expected': rest_exp, 'actual': rest_act},
        'meter_expected': exp_meter,
        'meter_actual': act_meter,
        'meter_ok': meter_status,
        'len_conf': len_conf,
        'pitch_err': pitch_err,
        'audit_excluded': excl,
    }
    if score_lyrics:
        atruth_ly = copy.deepcopy(atruth)
        for _pnotes in atruth_ly.get('parts', {}).values():
            for _n in _pnotes:
                if _n.get('syl'):
                    _dec = unicodedata.normalize('NFKD', str(_n['syl']))
                    _n['syl'] = ''.join(ch for ch in _dec if not unicodedata.combining(ch))
        exp_syls, exp_words = eval_f1.truth_lyrics(atruth_ly)
        words_part = atruth.get('words')
        target_staff_notes: list[dict] = []
        for row, parts in enumerate(layout):
            idx = chosen[row]
            if idx is not None and words_part in parts:
                target_staff_notes = staves[idx]
                break
        if not any(n.get('lyrics') for n in target_staff_notes) and staves:
            best_s = max(staves, key=lambda s: sum(1 for n in s if n.get('lyrics')))
            if any(n.get('lyrics') for n in best_s):
                target_staff_notes = best_s
        act_syls, act_words = eval_f1.reader_lyrics(target_staff_notes, verse=1)
        sm, se, sa = eval_f1.align_strings(exp_syls, act_syls)
        wm, we, wa = eval_f1.align_strings(exp_words, act_words)
        record['lyrics'] = {
            'syl_matched': sm, 'syl_expected': se, 'syl_actual': sa,
            'word_matched': wm, 'word_expected': we, 'word_actual': wa,
        }
    return record


def _aggregate(records: list[dict]) -> dict:
    tot_parts = Counter()
    tot_staff = Counter()
    tot_rests = Counter()
    tot_lyrics = Counter()
    tot_excl = Counter()
    meter_ok = meter_tot = 0
    for r in records:
        for k, v in r['parts'].items():
            tot_parts[k] += v
        for k, v in r['staff'].items():
            tot_staff[k] += v
        for k, v in r['rests'].items():
            tot_rests[k] += v
        for k, v in r.get('audit_excluded', {}).items():
            tot_excl[k] += v
        if 'lyrics' in r:
            for k, v in r['lyrics'].items():
                tot_lyrics[k] += v
        if r['meter_ok'] is not None:
            meter_tot += 1
            meter_ok += int(r['meter_ok'])
    pp, pr, pf = eval_f1.prf(tot_parts['right'], tot_parts['expected'], tot_parts['read'])
    sp, sr, sf = eval_f1.prf(tot_staff['right'], tot_staff['expected'], tot_staff['read'])
    rp, rr, rf = eval_f1.prf(tot_rests['matched'], tot_rests['expected'], tot_rests['actual'])
    lp, lr, lf = eval_f1.prf(tot_lyrics['syl_matched'], tot_lyrics['syl_expected'], tot_lyrics['syl_actual'])
    wp, wr, wf = eval_f1.prf(tot_lyrics['word_matched'], tot_lyrics['word_expected'], tot_lyrics['word_actual'])
    return {
        'parts': {'f1': pf, 'prec': pp, 'rec': pr, **tot_parts},
        'staff': {'f1': sf, 'prec': sp, 'rec': sr, **tot_staff},
        'rests': {'f1': rf, 'prec': rp, 'rec': rr, **tot_rests},
        'meters': {'ok': meter_ok, 'total': meter_tot},
        'lyrics': {
            'syl_f1': lf, 'syl_prec': lp, 'syl_rec': lr,
            'word_acc': wr, 'word_f1': wf, 'word_prec': wp,
            **tot_lyrics,
        },
        'audit_excluded': dict(tot_excl),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Side-by-side raw and printed-page audited evaluation.')
    parser.add_argument('--manifest', default='out/eval/clean_dev.json')
    parser.add_argument('--audit', default='bench/clean_printed_audit.json')
    parser.add_argument('--results', required=True)
    parser.add_argument('--lyrics', action='store_true')
    parser.add_argument('--top', type=int, default=20)
    parser.add_argument('--json-out', default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    audit = json.loads(Path(args.audit).read_text(encoding='utf-8'))['cases']
    truth_dir = Path(data['truth_dir'])
    res_dir = Path(args.results)

    raw_recs = []
    aud_recs = []
    orig_norm = eval_f1._norm_syl
    for case in data['cases']:
        truth = json.loads((truth_dir / f"{case['id']}.json").read_text(encoding='utf-8'))
        raw_recs.append(eval_f1.score_case(res_dir, case, truth, score_lyrics=args.lyrics))
        rule = audit.get(case['id'])
        try:
            eval_f1._norm_syl = _nfkd_norm_syl
            aud_recs.append(score_case_audited(res_dir, case, truth, rule, score_lyrics=args.lyrics))
        finally:
            eval_f1._norm_syl = orig_norm

    raw_agg = _aggregate(raw_recs)
    aud_agg = _aggregate(aud_recs)

    def fmt(label: str, agg: dict) -> None:
        p, s, r, m, l = agg['parts'], agg['staff'], agg['rests'], agg['meters'], agg['lyrics']
        print(f'=== {label} ({len(data["cases"])} scores) ===')
        print(f"  Parts F1 : {p['f1']*100:6.2f}% | P={p['prec']*100:6.2f}% R={p['rec']*100:6.2f}% | "
              f"Right={p['right']}/{p['expected']} Read={p['read']} Extra={p['extra']} Missed={p['missed']}")
        print(f"  Staff F1 : {s['f1']*100:6.2f}% | P={s['prec']*100:6.2f}% R={s['rec']*100:6.2f}% | "
              f"Right={s['right']}/{s['expected']} Read={s['read']} Extra={s['extra']} Missed={s['missed']} "
              f"p={s['pitch_only']} l={s['len_only']} b={s['both_wrong']}")
        print(f"  Rests F1 : {r['f1']*100:6.2f}% | P={r['prec']*100:6.2f}% R={r['rec']*100:6.2f}% | "
              f"Matched={r['matched']}/{r['expected']} (emitted {r['actual']})")
        print(f"  Meters   : {m['ok']}/{m['total']} ({(100*m['ok']/m['total']) if m['total'] else 100.0:.2f}%)")
        ex = agg.get('audit_excluded', {})
        if ex.get('damaged_spans') or ex.get('divisi_spans') or ex.get('no_music_cases') or ex.get('extra_hymn_cases'):
            parts_ex = []
            if ex.get('damaged_spans'):
                parts_ex.append(f"damaged={ex.get('damaged_exp', 0)} exp/{ex.get('damaged_read', 0)} read ({ex.get('damaged_spans', 0)} spans)")
            if ex.get('divisi_spans'):
                parts_ex.append(f"unencoded >2-voice divisi={ex.get('divisi_exp', 0)} exp/{ex.get('divisi_read', 0)} read ({ex.get('divisi_spans', 0)} spans)")
            if ex.get('no_music_cases'):
                parts_ex.append(f"prose-only no-music={ex.get('no_music_cases', 0)} cases ({ex.get('no_music_exp', 0)} exp notes)")
            if ex.get('extra_hymn_cases'):
                parts_ex.append(f"multi-hymn extra measures={ex.get('extra_hymn_cases', 0)} cases ({ex.get('extra_hymn_notes', 0)} read notes)")
            print('  Excluded : ' + ' | '.join(parts_ex))
        if args.lyrics:
            print(f"  Syl F1   : {l['syl_f1']*100:6.2f}% | P={l['syl_prec']*100:6.2f}% R={l['syl_rec']*100:6.2f}% | "
                  f"Matched={l['syl_matched']}/{l['syl_expected']} (emitted {l['syl_actual']})")
            print(f"  Word Acc : {l['word_acc']*100:6.2f}% | F1={l['word_f1']*100:6.2f}% | "
                  f"Matched={l['word_matched']}/{l['word_expected']} (emitted {l['word_actual']})")

    fmt('RAW eval_f1', raw_agg)
    fmt('PRINTED-PAGE AUDITED', aud_agg)

    print(f'\nTop {args.top} remaining PRINTED-PAGE note errors (staff-level err = miss+ext+p+l+b):')
    ranked_notes = sorted(
        aud_recs,
        key=lambda r: r['staff']['missed'] + r['staff']['extra'] + r['staff']['pitch_only']
        + r['staff']['len_only'] + r['staff']['both_wrong'],
        reverse=True,
    )
    for r in ranked_notes[:args.top]:
        st = r['staff']
        err = st['missed'] + st['extra'] + st['pitch_only'] + st['len_only'] + st['both_wrong']
        if err == 0:
            break
        _, _, sf1 = eval_f1.prf(st['right'], st['expected'], st['read'])
        _, _, pf1 = eval_f1.prf(r['parts']['right'], r['parts']['expected'], r['parts']['read'])
        print(f"  {r['id']:42s} Staff={sf1*100:6.2f}% Parts={pf1*100:6.2f}% | "
              f"err={err:3d} (miss={st['missed']:2d} ext={st['extra']:2d} p={st['pitch_only']:2d} "
              f"l={st['len_only']:2d} b={st['both_wrong']:2d}) rests={r['rests']['matched']}/{r['rests']['expected']}({r['rests']['actual']})")

    if args.lyrics:
        print(f'\nTop {args.top} remaining PRINTED-PAGE lyric errors (syl miss + extra):')
        ranked_lyr = sorted(
            aud_recs,
            key=lambda r: (r['lyrics']['syl_expected'] - r['lyrics']['syl_matched'])
            + (r['lyrics']['syl_actual'] - r['lyrics']['syl_matched']),
            reverse=True,
        )
        for r in ranked_lyr[:args.top]:
            ly = r['lyrics']
            err = (ly['syl_expected'] - ly['syl_matched']) + (ly['syl_actual'] - ly['syl_matched'])
            if err == 0:
                break
            _, _, lf1 = eval_f1.prf(ly['syl_matched'], ly['syl_expected'], ly['syl_actual'])
            wacc = ly['word_matched'] / ly['word_expected'] if ly['word_expected'] else 1.0
            print(f"  {r['id']:42s} SylF1={lf1*100:6.2f}% WrdAcc={wacc*100:6.2f}% | "
                  f"matched={ly['syl_matched']:3d}/{ly['syl_expected']:3d} (em={ly['syl_actual']:3d}, err={err:3d})")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            'raw': raw_agg,
            'audited': aud_agg,
            'audited_cases': [
                {k: (dict(v) if isinstance(v, Counter) else v) for k, v in r.items()}
                for r in aud_recs
            ],
        }, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
