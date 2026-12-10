#!/usr/bin/env python3
"""Extracts aligned (56x40x3) multi-task NoteNet training patches strictly from *_dev splits.

Uses ONLY:
  - out/eval/hand_dev.json  (out/eval/h5_hand_dev)
  - out/eval/clean_dev.json (out/eval/r6_5f_clean_dev)
  - out/eval/thick_dev.json (out/eval/r6_5f_thick_dev)
Strictly ZERO holdout splits are ever referenced or opened.
"""
from __future__ import annotations

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1, eval_printed  # noqa: E402
from scorereader import hymn as Hmod, notenet as NN, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.music import musicxml  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402

# Scores whose truth has non-OMR structural mismatches (extra pages/hymns, unprinted ison, 2x white-note scale,
# prose-only pages, mixed open/short page widths) where false_positive or length labels must not be corrupted.
SKIP_ALL = {
    'wedding-service--s2',          # prose-only sideways booklet
    'orthros-doxastikon-t8--s2',    # multi-hymn fragment
    'orthros-doxastikon-t8--s3',    # multi-hymn fragment
    'trisagion-oldziey',            # mixed 4/2-staff pages in raw eval_f1
    'koinonikon-sing-song',         # mixed 2/3-staff pages in raw eval_f1
    'koinonikon-sing-song--s2',
    'koinonikon-sing-song--s3',
    'thomas-koinonikon',
}
SKIP_LEN_LABELS = {
    'communion-receive-me-today--s2',  # white-note 2x mensural durations
}
NO_FP_LABELS = {
    'ascension-troparion--s2', 'transfiguration-antiphon', 'nativity-koinonikon-fixed',
    'liturgy-him-who-blesses', 'pascha-al-masih-qam-tone5', 'pascha-canon-ode-1',
    'pascha-canon-ode-6', 'pascha-canon-ode-7', 'pascha-canon-ode-8', 'pascha-canon-ode-8--s2',
    'pascha-canon-ode-9', 'pascha-doxastikon', 'pascha-doxastikon--s2', 'orthros-doxology-t8--s2',
    'transfiguration-forefeast', 'pascha-al-masih-qam', 'pascha-hypakoe', 'pascha-hypakoe--s2',
    'hierarchical-xenia-prokeimenon--s2', 'cherubic-lvovsky', 'wedding-service',
    'transfiguration-koinonikon-serbian', 'memorial-troparia--s2', 'pascha-angel-cried--s2',
}

# Diatonic pitch ladder (C=0, D=2, E=4, F=5, G=7, A=9, B=11)
_BASE_MIDI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_STEPS = ('C', 'D', 'E', 'F', 'G', 'A', 'B')
_SHARP_ORDER = ('F', 'C', 'G', 'D', 'A', 'E', 'B')
_FLAT_ORDER = ('B', 'E', 'A', 'D', 'G', 'C', 'F')


def _key_alter(step: str, key: int) -> int:
    if key > 0 and step in _SHARP_ORDER[:key]:
        return 1
    if key < 0 and step in _FLAT_ORDER[:-key]:
        return -1
    return 0


def _step_from_midi_shift(cur_step: str, cur_oct: int, d_diatonic: int, key: int) -> int:
    idx = cur_oct * 7 + _STEPS.index(cur_step) + d_diatonic
    oct_new, s_idx = divmod(idx, 7)
    st = _STEPS[s_idx]
    return 12 * (oct_new + 1) + _BASE_MIDI[st] + _key_alter(st, key)


def _pnum(p: Path) -> int:
    stem = p.name.replace('.layout.json', '')
    tail = stem.rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _extract_case(args):
    split_name, case, res_str, truth_str, audit_rule = args
    sid = case['id']
    if sid in SKIP_ALL:
        return []
    res_dir = Path(res_str)
    truth = json.loads(Path(truth_str).read_text(encoding='utf-8'))
    if audit_rule is not None:
        case, truth = eval_printed._apply_audit(case, truth, audit_rule)
    # Build masked damaged/divisi spans per staff so damaged pencil/hole-punch regions never poison labels.
    masked_by_staff: dict[int, list[tuple[Fraction, Fraction]]] = {}
    if audit_rule:
        for sp_item in list(audit_rule.get('damaged_beat_spans', [])) + list(audit_rule.get('unencoded_divisi_spans', [])):
            masked_by_staff.setdefault(int(sp_item['staff']), []).append(
                (eval_f1.frac(sp_item['start']), eval_f1.frac(sp_item['end']))
            )

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if not lps:
        return []

    imgs_places = []
    for lp in lps:
        pp = lp.with_name(lp.name.replace('.layout.json', '.clean.png'))
        if not pp.exists():
            continue
        img = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        lay = json.loads(lp.read_text(encoding='utf-8'))
        imgs_places.append((img, lay['clean_page'], lp))
    if not imgs_places:
        return []

    starts_all, layers_list = [], []
    for img, places, _ in imgs_places:
        if places:
            L = read_layers(img, places)
            L['words'] = word_bands(L)
            starts_all.append(reader.page_starts(img, places, layers=L))
            layers_list.append(L)
        else:
            starts_all.append([])
            layers_list.append(None)

    k_hymn = hymn_key(starts_all) if len(starts_all) >= 2 else None
    page_outs = []
    key_before = clefs_before = ties_before = meter_before = None
    for (img, places, lp), L in zip(imgs_places, layers_list):
        out = reader.read_page(
            img, places, title=sid,
            key_before=key_before, clefs_before=clefs_before,
            key_hymn=k_hymn, ties_before=ties_before,
            layers=L, meter_before=meter_before,
        )
        page_outs.append((out, L, lp))
        if out.get('staves'):
            key_before = out.get('key', key_before)
            if out.get('clefs'):
                w = max((s['number'] for s in out['layers']['staves']), default=0) + 1
                clefs_before = [out['clefs'][i] for i in range(min(w, len(out['clefs'])))]
            ties_before = out.get('ties_out') or None
            if out.get('meter'):
                meter_before = out['meter']

    # Build per-staff MusicXML timeline AND keep direct pointer from each emitted note to its page + head!
    # We compute exact global onset per page exactly as eval_f1.read_case_outputs does.
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        page_xmls = sorted(res_dir.glob(f'{sid}-p*.musicxml'),
                           key=lambda p: int(p.stem.rsplit('-p', 1)[-1]) if p.stem.rsplit('-p', 1)[-1].isdigit() else 0)
        if len(page_xmls) != len(page_outs):
            # Fallback to manifest page numbers
            page_xmls = [tdp / f'{sid}-p{p}.musicxml' for p in case['pages']]
        page_offsets = []
        cur_off = Fraction(0)
        for (p_out, _, _), p_xml in zip(page_outs, page_xmls):
            target_x = tdp / p_xml.name
            target_x.write_text(p_out['musicxml'], encoding='utf-8')
            page_offsets.append(cur_off)
            try:
                parsed = eval_f1.read_musicxml(target_x, unroll_repeats=False)
                cur_off += parsed['length']
            except Exception:
                pass

        # Map each page's emitted notes (grouped by staff row 0..W-1) with exact global onset + pointer to (p_idx, head)
        # First pre-extract patches for all ocr_heads on each page.
        page_patches = []
        page_head_lookup = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not L.get('ocr_heads'):
                page_patches.append(np.zeros((0, 3, NN.PATCH_H, NN.PATCH_W), dtype=np.uint8))
                page_head_lookup.append({})
                continue
            hds = L['ocr_heads']
            patches = NN.extract_patches(L, hds)
            page_patches.append(patches)
            # Index heads by (staff, round(cx), round(cy)) for exact matching to p_out['notes']
            by_st: dict[int, list[tuple[int, dict]]] = {}
            for hi, hd in enumerate(hds):
                by_st.setdefault(int(hd['staff']), []).append((hi, hd))
            page_head_lookup.append(by_st)

        # Build exact token-to-(page_idx, head_idx, note_dict, key) lookup per part-row!
        # Use p_out['notes'] (which carries exact 'staff', 'bar', 'x', 'mark'['y'], 'mark'['sign'])
        # joined with cumulative bar onsets from p_out['parts'] (which mirrors musicxml()).
        note_meta_by_row: dict[int, dict[tuple, dict]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            p_key = int(p_out.get('key', 0))
            st_keys = p_out.get('staff_keys') or {}
            # Index detailed notes (with exact mark['y'] & mark['sign']) by (row_i, bar_idx, round(x), midi)
            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is None or not (0 <= int(si_dn) < len(staves)):
                    continue
                r_dn = int(staves[int(si_dn)].get('number', 0))
                det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)
            for row_i, part_bars in enumerate(p_out['parts']):
                row_map = note_meta_by_row.setdefault(row_i, {})
                b_on = p_off
                for bar_i, bar in enumerate(part_bars):
                    b_len = Fraction(0)
                    for n in bar['notes']:
                        n_end = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                        if n_end > b_len:
                            b_len = n_end
                    # Match each non-rest note in bar to its exact ocr_head via (x, place/mark['y'])
                    for n in bar['notes']:
                        if n.get('rest') or n.get('grace'):
                            continue
                        nx = float(n.get('x', -1e9))
                        n_midi = int(n['midi'])
                        n_place = n.get('place')
                        # Look up exact detailed note from p_out['notes'] if available
                        dn_match = None
                        for dn in det_by_key.get((row_i, bar_i), ()):
                            if int(dn['midi']) == n_midi and abs(float(dn.get('x', -1e9)) - nx) <= 2.0:
                                dn_match = dn
                                break
                        best_hi = None
                        best_d = 1e9
                        if dn_match is not None:
                            si = int(dn_match['staff'])
                            ny = float((dn_match.get('mark') or {}).get('y', -1e9))
                            for hi, hd in page_head_lookup[p_idx].get(si, ()):
                                d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                if d < best_d:
                                    best_d = d
                                    best_hi = (hi, si, hd)
                        elif n_place is not None:
                            for si, st in enumerate(staves):
                                if int(st.get('number', 0)) != row_i:
                                    continue
                                ny_est = float(st['rows'][2]) - float(n_place) * (float(st.get('space') or sp) * 0.5)
                                for hi, hd in page_head_lookup[p_idx].get(si, ()):
                                    d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny_est)
                                    if d < best_d:
                                        best_d = d
                                        best_hi = (hi, si, hd)
                        if best_hi is None or best_d > 1.5 * sp:
                            continue
                        hi, si, hd = best_hi
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        key_tok = (g_on, g_len, n_midi)
                        if key_tok not in row_map:
                            row_map[key_tok] = {
                                'p_idx': p_idx, 'h_idx': hi, 'hd': hd,
                                'step': str(n['step']), 'alter': int(n['alter']), 'octave': int(n['octave']),
                                'key': int(st_keys[si] if isinstance(st_keys, list) and si < len(st_keys)
                                           else (st_keys.get(si, p_key) if isinstance(st_keys, dict) else p_key)),
                                'tie': bool(n.get('tie_start') or n.get('tie_stop')),
                                'sign': ((dn_match or {}).get('mark') or {}).get('sign'),
                            }
                    b_on += b_len

        out_xml = eval_f1.read_case_outputs(tdp, case, unroll_repeats=False)
        layout = case['layout']
        if layout == [['melody', 'ison']] and len(out_xml['notes']) == 2:
            layout = [['melody'], ['ison']]
        staves_xml = eval_f1.split_by_clef(out_xml['notes'], len(layout))
        actual = [eval_f1.reader_tokens(s) for s in staves_xml]
        expected = [eval_f1.truth_tokens(truth, parts) for parts in layout]
        chosen = eval_f1.match_staves(expected, actual)

        samples = []
        allow_fp = sid not in NO_FP_LABELS
        allow_len = sid not in SKIP_LEN_LABELS
        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_meta_by_row:
                continue
            rd_tok = actual[idx]
            row_map = note_meta_by_row[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            row_masked = masked_by_staff.get(row_i, [])
            # Only label false positives if this row doesn't have massive unaligned overflow
            row_allow_fp = allow_fp and (len(rd_tok) <= len(exp_tok) + 18) and not row_masked
            for ei, ri in pairs:
                if ri is None:
                    continue
                if ei is not None and row_masked and any(s0 <= exp_tok[ei][0] <= s1 for s0, s1 in row_masked):
                    continue
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                meta = row_map.get((rd_on, rd_len, rd_midi))
                if meta is None:
                    continue
                patch = page_patches[meta['p_idx']][meta['h_idx']]
                # Default ignore = -100
                y_kind = -100
                y_dpitch = -100
                y_dot = -100
                y_flags = -100
                y_acc = -100

                if ei is None:
                    if row_allow_fp:
                        y_kind = 3  # false positive!
                    else:
                        continue
                else:
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    dm = int(exp_midi) - int(rd_midi)
                    if abs(dm) > 4:
                        # Huge clef/octave/alignment mismatch — don't poison NoteNet
                        continue
                    # 1. Kind, Dot, Flags (only on untied single-head notes with standard lengths <= 4)
                    if allow_len and not meta['tie']:
                        if exp_len in (Fraction(1, 4), Fraction(3, 8), Fraction(1, 2), Fraction(3, 4),
                                       Fraction(1), Fraction(3, 2)):
                            y_kind = 0  # filled
                            y_dot = 1 if exp_len.numerator == 3 else 0
                            if exp_len in (Fraction(1), Fraction(3, 2)):
                                y_flags = 0
                            elif exp_len in (Fraction(1, 2), Fraction(3, 4)):
                                y_flags = 1
                            else:
                                y_flags = 2
                        elif exp_len in (Fraction(2), Fraction(3)):
                            y_kind = 1  # hollow half
                            y_dot = 1 if exp_len == Fraction(3) else 0
                        elif exp_len == Fraction(4):
                            y_kind = 2  # whole
                            y_dot = 0
                    else:
                        # Tied note: still know filled vs hollow from rd_len if matched or skip len
                        pass

                    # 2. Pitch offset (dpitch in {-2, -1, 0, +1, +2}) and Accidental (none, sharp, flat, natural)
                    st_name, cur_alt, cur_oct, k_sig = meta['step'], meta['alter'], meta['octave'], meta['key']
                    k_alt = _key_alter(st_name, k_sig)
                    if dm == 0:
                        y_dpitch = 2  # index 2 -> dpitch = 0
                        # Accidental label ONLY when explicitly printed or confirmed none
                        if meta['sign'] in ('sharp', 'flat', 'natural'):
                            y_acc = ('none', 'sharp', 'flat', 'natural').index(meta['sign'])
                        elif cur_alt == k_alt:
                            y_acc = 0  # none
                    else:
                        # Check if a pure diatonic shift d in {-2, -1, +1, +2} explains exp_midi exactly!
                        matched_d = [
                            d for d in (-2, -1, 1, 2)
                            if _step_from_midi_shift(st_name, cur_oct, d, k_sig) == int(exp_midi)
                        ]
                        # Also check if pure accidental on CURRENT diatonic step explains exp_midi!
                        nat_midi = 12 * (cur_oct + 1) + _BASE_MIDI[st_name]
                        req_alt = int(exp_midi) - nat_midi
                        if len(matched_d) == 1 and abs(dm) >= 2:
                            # Clear diatonic step error (e.g. +/- 2 or 3 semitones = 1-2 steps!)
                            y_dpitch = NN.DPITCH_VALS.index(matched_d[0])
                        elif abs(dm) == 1:
                            # 1-semitone error: could be diatonic half-step (E<->F, B<->C) OR missed accidental!
                            if matched_d and req_alt == k_alt:
                                # e.g. F4 vs E4 in C major where E4 has natural key alter -> could be step OR accidental
                                # If current alter != key_alter (spurious accidental!) -> acc=none, dpitch=0!
                                if cur_alt != k_alt:
                                    y_dpitch = 2
                                    y_acc = 0
                                elif len(matched_d) == 1:
                                    y_dpitch = NN.DPITCH_VALS.index(matched_d[0])
                            elif req_alt in (-1, 0, 1) and req_alt != cur_alt:
                                y_dpitch = 2
                                if req_alt == 1:
                                    y_acc = 1  # sharp
                                elif req_alt == -1:
                                    y_acc = 2  # flat
                                else:
                                    y_acc = 3 if k_alt != 0 else 0  # natural canceling key sig!
                        elif len(matched_d) == 1:
                            y_dpitch = NN.DPITCH_VALS.index(matched_d[0])

                is_err = int(ei is None or exp_tok[ei][1] != rd_len or exp_tok[ei][2] != rd_midi)
                samples.append((
                    patch, y_kind, y_dpitch, y_dot, y_flags, y_acc,
                    0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2),
                    is_err, sid,
                ))
        return samples


def main() -> int:
    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    splits = [
        ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/h5_hand_dev', {}),
        ('clean_dev', ROOT / 'out/eval/clean_dev.json', ROOT / 'out/eval/r6_5f_clean_dev', clean_audit),
        ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev', {}),
    ]
    tasks = []
    for sp_name, man_path, res_dir, aud_map in splits:
        if not man_path.exists() or not res_dir.exists():
            continue
        data = json.loads(man_path.read_text(encoding='utf-8'))
        td = Path(data['truth_dir'])
        for c in data['cases']:
            tp = td / f"{c['id']}.json"
            if tp.exists():
                tasks.append((sp_name, c, str(res_dir), str(tp), aud_map.get(c['id'])))
    print(f'Extracting NoteNet patches from {len(tasks)} *_dev scores (ZERO holdout)...', flush=True)
    all_s = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_extract_case, tasks):
            all_s.extend(res)
    n = len(all_s)
    patches = np.stack([s[0] for s in all_s], axis=0)  # (N, 3, 56, 40) uint8
    y_kind = np.array([s[1] for s in all_s], dtype=np.int16)
    y_dpitch = np.array([s[2] for s in all_s], dtype=np.int16)
    y_dot = np.array([s[3] for s in all_s], dtype=np.int16)
    y_flags = np.array([s[4] for s in all_s], dtype=np.int16)
    y_acc = np.array([s[5] for s in all_s], dtype=np.int16)
    split_id = np.array([s[6] for s in all_s], dtype=np.uint8)
    is_err = np.array([s[7] for s in all_s], dtype=np.uint8)
    sids = np.array([s[8] for s in all_s], dtype=object)

    out_path = Path('/tmp/scorereader_v6/notenet_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        patches=patches, y_kind=y_kind, y_dpitch=y_dpitch, y_dot=y_dot,
        y_flags=y_flags, y_acc=y_acc, split_id=split_id, is_err=is_err, sids=sids,
    )
    print(f'Saved {n} patches ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | hard_err={is_err.sum()}')
    for nm, arr in (('kind', y_kind), ('dpitch', y_dpitch), ('dot', y_dot), ('flags', y_flags), ('acc', y_acc)):
        vals, cnts = np.unique(arr[arr >= 0], return_counts=True)
        print(f'  {nm:7s}: {dict(zip(vals.tolist(), cnts.tolist()))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
