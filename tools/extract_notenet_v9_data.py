#!/usr/bin/env python3
"""Live-aligned active-learning NoteNet v9 patch extractor strictly from *_dev splits.

Key upgrades over extract_notenet_v7/v8_data.py:
  1. Runs reader.read_page WITH the deployed NoteNet ensemble ENABLED so alignment across noisy
     handwritten pages (e.g. communion-receive-me-today--s2) stays ~98.8% locked instead of drifting
     under classical-only alignment and poisoning y_kind / y_dpitch!
  2. Hooks notenet.predict() inside each worker to snapshot the EXACT pre-NoteNet (4, 80, 80) uint8
     patches, pre-NoteNet `place`, and live ensemble probabilities BEFORE NoteNet shifts or drops heads.
  3. Preserves EVERY genuine bent-staff/ledger dpitch=+/-2 where live NoteNet already matched truth
     (y_dpitch = d_applied when dm == 0), while cleanly correcting live pitch errors via
     d_total = d_applied + d_extra (e.g. un-poisoning centered dp=-2 errors back to dp=0!).
  4. Rescues real notes wrongly dropped as FP by live NoteNet (`nn_dropped`) using exact chronological
     bracketing between neighboring matched notes + exact pitch match -> relabeled with true y_kind
     and is_err=1! Unmatched `nn_dropped` FPs (pk[3] >= 0.50) are kept as clean y_kind=3, is_err=0
     anchors so NoteNet never forgets how to reject the 350+ already-solved handwritten FPs.

STRICT HOLDOUT GUARD: Uses ONLY out/eval/{hand,clean,thick}_dev.json. Zero holdout splits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

os.environ.pop('SCOREREADER_NOTENET', None)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1, eval_printed  # noqa: E402
from scorereader import notenet as NN, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402
from tools.extract_handdet_v6_data import SKIP_HARD_NEG_HEADS, _in_spans  # noqa: E402

PATCH_H = 80
PATCH_W = 80
PX_PER_SP = 8.0
DPITCH_VALS = (-2, -1, 0, 1, 2)

SKIP_ALL = {
    'wedding-service--s2',          # 13-page sideways prose booklet, zero music staves
    'orthros-doxastikon-t8--s2',    # Tone 7 + Tone 8 multi-hymn fragment
    'orthros-doxastikon-t8--s3',    # Tone 7 + Tone 8 multi-hymn fragment
}

_BASE_MIDI = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_STEPS = ('C', 'D', 'E', 'F', 'G', 'A', 'B')
_SHARP_ORDER = ('F', 'C', 'G', 'D', 'A', 'E', 'B')
_FLAT_ORDER = ('B', 'E', 'A', 'D', 'G', 'C', 'F')
_CLEF_DIAT0 = {'G': 4 * 7 + 6, 'F': 3 * 7 + 1, 'C': 4 * 7 + 0}  # B4, D3, C4


def _key_alter(step: str, key: int) -> int:
    if key > 0 and step in _SHARP_ORDER[:key]:
        return 1
    if key < 0 and step in _FLAT_ORDER[:-key]:
        return -1
    return 0


def _midi_from_clef_place(clef: str, place_i: int, key: int) -> int:
    d0 = _CLEF_DIAT0.get(clef or 'G', 34)
    idx = d0 + int(place_i)
    oct_v, s_idx = divmod(idx, 7)
    st = _STEPS[s_idx]
    return 12 * (oct_v + 1) + _BASE_MIDI[st] + _key_alter(st, key)


def _step_from_midi_shift(cur_step: str, cur_oct: int, d_diatonic: int, key: int) -> int:
    idx = cur_oct * 7 + _STEPS.index(cur_step) + d_diatonic
    oct_new, s_idx = divmod(idx, 7)
    st = _STEPS[s_idx]
    return 12 * (oct_new + 1) + _BASE_MIDI[st] + _key_alter(st, key)


def _pnum(p: Path) -> int:
    stem = p.name.replace('.layout.json', '')
    tail = stem.rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _len_to_kind_dot_flags(
    exp_len: Fraction, has_real_stem: bool, allow_stemmed_whole: bool = False,
) -> tuple[int, int, int]:
    y_kind = y_dot = y_flags = -100
    if exp_len in (Fraction(1, 4), Fraction(3, 8), Fraction(1, 2), Fraction(3, 4),
                   Fraction(1), Fraction(3, 2)):
        y_kind = 0
        y_dot = 1 if exp_len.numerator == 3 else 0
        if exp_len in (Fraction(1), Fraction(3, 2)):
            y_flags = 0
        elif exp_len in (Fraction(1, 2), Fraction(3, 4)):
            y_flags = 1
        else:
            y_flags = 2
    elif exp_len in (Fraction(2), Fraction(3)):
        y_kind = 1
        y_dot = 1 if exp_len == Fraction(3) else 0
    elif exp_len == Fraction(4):
        if not has_real_stem or allow_stemmed_whole:
            y_kind = 2
            y_dot = 0
    elif exp_len in (Fraction(6), Fraction(8)):
        if not has_real_stem:
            y_kind = 2
            y_dot = 1 if exp_len == Fraction(6) else 0
    return y_kind, y_dot, y_flags


_ORIG_PREDICT = NN.predict


def _install_hook():
    if getattr(NN.predict, '_v9_hooked', False):
        return

    def _hooked_predict(layers, heads, weights=None):
        probs = _ORIG_PREDICT(layers, heads, weights=weights)
        if probs is not None and heads:
            patches = NN.extract_patches(
                layers, heads, in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=True,
            )
            layers['_v9_nn_snap'] = {
                'heads': list(heads),
                'id_to_idx': {id(h): i for i, h in enumerate(heads)},
                'pre_place': [float(h['place']) for h in heads],
                'pre_cy': [float(h['cy']) for h in heads],
                'pre_cx': [float(h['cx']) for h in heads],
                'pre_staff': [int(h['staff']) for h in heads],
                'pre_hollow': [bool(h.get('hollow')) for h in heads],
                'patches': patches,
                'probs': probs,
            }
        return probs

    _hooked_predict._v9_hooked = True  # type: ignore[attr-defined]
    NN.predict = _hooked_predict


def _extract_case(args):
    _install_hook()
    split_name, case, res_str, truth_str, audit_rule, round_place = args
    sid = case['id']
    if sid in SKIP_ALL:
        return [], {'rescued': 0, 'kept_drop_fp': 0, 'live_fp': 0, 'live_err': 0}
    res_dir = Path(res_str)
    truth = json.loads(Path(truth_str).read_text(encoding='utf-8'))
    if audit_rule is not None:
        case, truth = eval_printed._apply_audit(case, truth, audit_rule)
    merge_clef = bool((audit_rule or {}).get('merge_by_clef', False))
    unroll_rep = bool((audit_rule or {}).get('unroll_repeats', False))
    read_m_range = (audit_rule or {}).get('read_measure_range')

    masked_by_staff: dict[int, list[tuple[Fraction, Fraction]]] = {}
    if audit_rule:
        for key_sp in ('damaged_spans', 'divisi_spans', 'damaged_beat_spans', 'unencoded_divisi_spans'):
            for sp_item in (audit_rule.get(key_sp) or ()):
                masked_by_staff.setdefault(int(sp_item['staff']), []).append(
                    (eval_f1.frac(sp_item['start']), eval_f1.frac(sp_item['end']))
                )

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if not lps:
        return [], {'rescued': 0, 'kept_drop_fp': 0, 'live_fp': 0, 'live_err': 0}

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
        return [], {'rescued': 0, 'kept_drop_fp': 0, 'live_fp': 0, 'live_err': 0}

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
    clefs_by_width: dict[int, list[str]] = {}
    key_before = clefs_before = ties_before = meter_before = None
    for (img, places, lp), L in zip(imgs_places, layers_list):
        pw = max((len(p['lines']) for p in places), default=0) if places else 0
        page_cb = clefs_by_width.get(pw, clefs_before) if pw else clefs_before
        out = reader.read_page(
            img, places, title=sid,
            key_before=key_before, clefs_before=page_cb,
            key_hymn=k_hymn, ties_before=ties_before,
            layers=L, meter_before=meter_before,
        )
        page_outs.append((out, L, lp))
        if out.get('staves'):
            key_before = out.get('key', key_before)
            sc = out.get('system_clefs')
            if sc:
                clefs_by_width[len(sc)] = sc
                clefs_before = sc
            ties_before = out.get('ties_out') or None
            if out.get('meter'):
                meter_before = out['meter']

    stats = {'rescued': 0, 'kept_drop_fp': 0, 'live_fp': 0, 'live_err': 0}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        page_xmls = sorted(res_dir.glob(f'{sid}-p*.musicxml'),
                           key=lambda p: int(p.stem.rsplit('-p', 1)[-1]) if p.stem.rsplit('-p', 1)[-1].isdigit() else 0)
        if len(page_xmls) != len(page_outs):
            page_xmls = [tdp / f'{sid}-p{p}.musicxml' for p in case['pages']]
        page_offsets = []
        cur_off = Fraction(0)
        for (p_out, _, _), p_xml in zip(page_outs, page_xmls):
            target_x = tdp / p_xml.name
            target_x.write_text(p_out['musicxml'], encoding='utf-8')
            page_offsets.append(cur_off)
            try:
                parsed = eval_f1.read_musicxml(target_x, unroll_repeats=unroll_rep)
                cur_off += parsed['length']
            except Exception:
                pass

        page_head_lookup = []
        page_snaps = []
        synth_fp_patches: list[np.ndarray] = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not L.get('ocr_heads'):
                page_head_lookup.append({})
                page_snaps.append(None)
                continue
            hds = L['ocr_heads']
            snap = L.get('_v9_nn_snap')
            page_snaps.append(snap)
            by_st: dict[int, list[tuple[int, dict]]] = {}
            for hi, hd in enumerate(hds):
                by_st.setdefault(int(hd['staff']), []).append((hi, hd))
            page_head_lookup.append(by_st)

            # Synthetic non-head patches (rests, accidentals, barlines, lyric bands)
            neg_pts = []
            for r in (p_out.get('rests') or []):
                si_r = r.get('staff')
                if si_r is not None and 0 <= int(si_r) < len(L['staves']):
                    rx = 0.5 * (float(r['x0']) + float(r['x1'])) if ('x0' in r and 'x1' in r) else float(r.get('x', 0.0))
                    ry = 0.5 * (float(r['top']) + float(r['bottom'])) if ('top' in r and 'bottom' in r) else float(L['staves'][int(si_r)]['rows'][2])
                    neg_pts.append({'staff': int(si_r), 'cx': rx, 'cy': ry})
            for sg in (p_out.get('note_signs') or [])[:12]:
                si_s = sg.get('staff')
                if si_s is not None and 0 <= int(si_s) < len(L['staves']):
                    sx = 0.5 * (float(sg['x0']) + float(sg['x1']))
                    sy = 0.5 * (float(sg['top']) + float(sg['bottom']))
                    neg_pts.append({'staff': int(si_s), 'cx': sx, 'cy': sy})
            for si_b, bxs in (p_out.get('bars') or {}).items():
                if 0 <= int(si_b) < len(L['staves']) and bxs:
                    mid_y = float(L['staves'][int(si_b)]['rows'][2])
                    for bx in bxs[:3]:
                        if not any(h['staff'] == int(si_b) and abs(float(h['cx']) - float(bx)) <= 0.8 * float(L['space']) for h in hds):
                            neg_pts.append({'staff': int(si_b), 'cx': float(bx), 'cy': mid_y})
            bare_p = L.get('bare')
            if bare_p is not None:
                for wb in (L.get('words') or [])[:6]:
                    if wb.get('few'):
                        continue
                    si_w = int(wb.get('staff', -1))
                    if not (0 <= si_w < len(L['staves'])):
                        continue
                    wy0, wy1 = max(0, int(wb['top'])), min(bare_p.shape[0], int(wb['bottom']))
                    if wy1 <= wy0 + 3:
                        continue
                    row_b = bare_p[wy0:wy1] > 0
                    col_sum = row_b.sum(axis=0)
                    xs_w = np.where(col_sum >= 3)[0]
                    if len(xs_w) >= 10:
                        for frac_i in (0.25, 0.55, 0.80):
                            wx = float(xs_w[int(frac_i * (len(xs_w) - 1))])
                            wy = 0.5 * (wy0 + wy1)
                            if not any(h['staff'] == si_w and abs(float(h['cx']) - wx) <= 1.2 * float(L['space']) and abs(float(h['cy']) - wy) <= 1.2 * float(L['space']) for h in hds):
                                neg_pts.append({'staff': si_w, 'cx': wx, 'cy': wy})
            if neg_pts:
                np_arr = NN.extract_patches(
                    L, neg_pts[:24], in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=round_place,
                )
                for j_n in range(len(np_arr)):
                    synth_fp_patches.append(np_arr[j_n])

        # Build note_meta_by_row and staff clef/row lookup
        note_meta_by_row: dict[int, dict[tuple, list[list[dict]]]] = {}
        active_ties: dict[tuple[int, int], list[tuple[Fraction, list[dict], Fraction]]] = {}
        staff_info_by_page: list[dict[int, tuple[int, str, int, float]]] = []  # si -> (target_row, clef, key, sp)
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            st_info: dict[int, tuple[int, str, int, float]] = {}
            staff_info_by_page.append(st_info)
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            p_key = int(p_out.get('key', 0))
            st_keys = p_out.get('staff_keys') or {}
            row_to_clef: dict[int, str] = {}
            row_to_target: dict[int, int] = {}
            for row_i, part_bars in enumerate(p_out['parts']):
                first_c = next((b.get('clef') for b in part_bars if b.get('clef')), 'G')
                row_to_clef[row_i] = str(first_c)
                row_to_target[row_i] = (1 if first_c == 'F' else 0) if merge_clef else row_i
            for si_s, st_s in enumerate(staves):
                rn = int(st_s.get('number', 0))
                tr = row_to_target.get(rn, rn)
                cl = row_to_clef.get(rn, 'G')
                ky = int(st_keys[si_s] if isinstance(st_keys, list) and si_s < len(st_keys)
                         else (st_keys.get(si_s, p_key) if isinstance(st_keys, dict) else p_key))
                st_info[si_s] = (tr, cl, ky, float(st_s.get('space') or sp))

            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is None or not (0 <= int(si_dn) < len(staves)):
                    continue
                r_dn = int(staves[int(si_dn)].get('number', 0))
                det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)

            for row_i, part_bars in enumerate(p_out['parts']):
                target_row = row_to_target[row_i]
                row_map = note_meta_by_row.setdefault(target_row, {})
                b_on = p_off
                for bar_i, bar in enumerate(part_bars):
                    b_len = Fraction(0)
                    for n in (*(bar.get('notes') or ()), *(bar.get('rests') or ())):
                        if n.get('grace'):
                            continue
                        n_end = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                        if n_end > b_len:
                            b_len = n_end
                    if b_len == 0 and bar.get('pad_length'):
                        b_len = max(b_len, eval_f1.frac(bar['pad_length']))
                    elif bar.get('pad_to'):
                        b_len = max(b_len, eval_f1.frac(bar['pad_to']))
                    for n in bar['notes']:
                        if n.get('rest') or n.get('grace'):
                            continue
                        nx = float(n.get('x', -1e9))
                        n_midi = int(n['midi'])
                        n_place = n.get('place')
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
                        snap = page_snaps[p_idx]
                        snap_idx = snap['id_to_idx'].get(id(hd)) if snap is not None else None
                        if snap_idx is None:
                            continue
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        t_start = bool(n.get('tie_start'))
                        t_stop = bool(n.get('tie_stop'))

                        bare_m = L['bare'] > 0
                        bh_m, bw_m = bare_m.shape
                        sp_m = float(staves[si].get('space') or sp)
                        cx_m, cy_m = float(hd['cx']), float(hd['cy'])
                        st_bars_m = (p_out.get('bars') or {}).get(si, ())
                        ax0_m = max(0, int(round(cx_m - 2.45 * sp_m)))
                        ax1_m = min(bw_m, int(round(cx_m - 0.42 * sp_m)))
                        ay0_m = max(0, int(round(cy_m - 1.00 * sp_m)))
                        ay1_m = min(bh_m, int(round(cy_m + 1.00 * sp_m)))
                        st_end_m = float((p_out.get('ends') or {}).get(si, 0.0)) if isinstance(p_out.get('ends'), dict) else 0.0
                        if st_end_m > 0:
                            ax0_m = max(ax0_m, int(round(st_end_m + 0.12 * sp_m)))
                        left_bars_m = [bx for bx in st_bars_m if ax0_m <= bx <= ax1_m]
                        if left_bars_m:
                            ax0_m = max(ax0_m, int(round(max(left_bars_m) + 0.12 * sp_m)))
                        has_left_acc = False
                        if ax1_m > ax0_m + 3 and ay1_m > ay0_m + 3:
                            win_m = bare_m[ay0_m:ay1_m, ax0_m:ax1_m].copy()
                            for _, o_m in page_head_lookup[p_idx].get(si, ()):
                                if o_m is hd:
                                    continue
                                ox0_m = max(0, int(o_m['x0']) - ax0_m - 1)
                                ox1_m = min(win_m.shape[1], int(o_m['x1']) - ax0_m + 2)
                                oy0_m = max(0, int(o_m['y0']) - ay0_m - 1)
                                oy1_m = min(win_m.shape[0], int(o_m['y1']) - ay0_m + 2)
                                if ox1_m > ox0_m and oy1_m > oy0_m:
                                    win_m[oy0_m:oy1_m, ox0_m:ox1_m] = False
                                for stm_m in (o_m.get('stems') or ()):
                                    sx_m = int(round(float(stm_m['x']))) - ax0_m
                                    if -2 <= sx_m < win_m.shape[1] + 2:
                                        win_m[:, max(0, sx_m - 2):min(win_m.shape[1], sx_m + 3)] = False
                            has_left_acc = int(win_m.sum()) >= max(8, int(round(0.14 * sp_m * sp_m)))

                        _sg_raw = ((dn_match or {}).get('mark') or {}).get('sign')
                        meta_entry = {
                            'p_idx': p_idx, 'h_idx': hi, 'si': si, 'snap_idx': snap_idx, 'hd': hd,
                            'step': str(n['step']), 'alter': int(n['alter']), 'octave': int(n['octave']),
                            'key': int(st_keys[si] if isinstance(st_keys, list) and si < len(st_keys)
                                       else (st_keys.get(si, p_key) if isinstance(st_keys, dict) else p_key)),
                            'tie': bool(t_start or t_stop),
                            'note_len': g_len,
                            'sign': _sg_raw if _sg_raw is not None else hd.get('sign'),
                            'has_left_acc': has_left_acc,
                            'cx': cx_m, 'sp': sp_m,
                        }
                        t_key = (target_row, n_midi)
                        if t_stop and active_ties.get(t_key):
                            matched_ci = None
                            for ci, (c_on, c_list, c_len) in enumerate(active_ties[t_key]):
                                if c_on + c_len == g_on:
                                    matched_ci = ci
                                    break
                            if matched_ci is None:
                                matched_ci = 0
                            c_on, c_list, c_len = active_ties[t_key][matched_ci]
                            c_list.append(meta_entry)
                            new_len = c_len + g_len
                            if t_start:
                                active_ties[t_key][matched_ci] = (c_on, c_list, new_len)
                            else:
                                active_ties[t_key].pop(matched_ci)
                                row_map.setdefault((c_on, new_len, n_midi), []).append(c_list)
                        elif t_start:
                            active_ties.setdefault(t_key, []).append((g_on, [meta_entry], g_len))
                        else:
                            row_map.setdefault((g_on, g_len, n_midi), []).append([meta_entry])
                    b_on += b_len
        for (target_row, n_midi), chains in active_ties.items():
            row_map = note_meta_by_row.setdefault(target_row, {})
            for c_on, c_list, c_len in chains:
                row_map.setdefault((c_on, c_len, n_midi), []).append(c_list)

        if read_m_range:
            out_xml, _ = eval_printed._read_case_measure_range(tdp, case, read_m_range, unroll_repeats=unroll_rep)
        elif merge_clef:
            out_xml = eval_printed._read_case_merged_by_clef(tdp, case, unroll_repeats=unroll_rep)
        else:
            out_xml = eval_f1.read_case_outputs(tdp, case, unroll_repeats=unroll_rep)

        layout = case['layout']
        if layout == [['melody', 'ison']] and len(out_xml['notes']) == 2:
            layout = [['melody'], ['ison']]
        staves_xml = eval_f1.split_by_clef(out_xml['notes'], len(layout))
        actual = [eval_f1.reader_tokens(s) for s in staves_xml]
        expected = [eval_f1.truth_tokens(truth, parts) for parts in layout]
        chosen = eval_f1.match_staves(expected, actual)

        # Collect all NoteNet-dropped heads grouped by target_row
        dropped_by_row: dict[int, list[dict]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            snap = page_snaps[p_idx]
            if L is None or snap is None:
                continue
            kept_ids = {id(h) for h in (L.get('ocr_heads') or ())}
            st_info = staff_info_by_page[p_idx]
            for s_i, h_raw in enumerate(snap['heads']):
                if id(h_raw) in kept_ids:
                    continue
                pk = snap['probs']['kind'][s_i]
                if float(pk[3]) < 0.15:
                    continue
                si_d = snap['pre_staff'][s_i]
                if si_d not in st_info:
                    continue
                tr, cl, ky, sp_d = st_info[si_d]
                pre_pl_i = int(round(snap['pre_place'][s_i]))
                midi_d = _midi_from_clef_place(cl, pre_pl_i, ky)
                dropped_by_row.setdefault(tr, []).append({
                    'p_idx': p_idx, 'si': si_d, 'snap_idx': s_i,
                    'cx': snap['pre_cx'][s_i], 'sp': sp_d,
                    'pre_place': snap['pre_place'][s_i],
                    'midi': midi_d, 'clef': cl, 'key': ky, 'hd': h_raw,
                    'patch': snap['patches'][s_i], 'pk': pk,
                    'rescued': False,
                })

        samples = []
        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        allow_fp_case = (sid not in SKIP_HARD_NEG_HEADS and not read_m_range)

        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_meta_by_row:
                continue
            rd_tok = actual[idx]
            row_map = note_meta_by_row[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            row_masked = masked_by_staff.get(row_i, [])
            n_row_miss = sum(1 for e_k, r_k in pairs if e_k is not None and r_k is None)
            n_row_ext = sum(1 for e_k, r_k in pairs if e_k is None and r_k is not None)
            if split_name == 'clean_dev':
                row_allow_fp = allow_fp_case and (abs(len(rd_tok) - len(exp_tok)) <= 6) and not row_masked
            elif split_name == 'hand_dev':
                row_allow_fp = allow_fp_case and not (not merge_clef and n_row_miss >= 8 and n_row_ext >= 8)
            else:
                row_allow_fp = False

            ext_run = [0] * len(pairs)
            pi_k = 0
            while pi_k < len(pairs):
                if pairs[pi_k][0] is None and pairs[pi_k][1] is not None:
                    pj_k = pi_k
                    while pj_k < len(pairs) and pairs[pj_k][0] is None and pairs[pj_k][1] is not None:
                        pj_k += 1
                    rlen = pj_k - pi_k
                    for pk_j in range(pi_k, pj_k):
                        ext_run[pk_j] = rlen
                    pi_k = pj_k
                else:
                    pi_k += 1

            missed_tie_pairs: set[int] = set()
            for pk_i, (ei_k, ri_k) in enumerate(pairs):
                if ei_k is None or ri_k is None:
                    continue
                e_on, e_len, e_midi = exp_tok[ei_k]
                r_on, r_len, r_midi, _ = rd_tok[ri_k]
                if e_midi != r_midi or e_len <= r_len:
                    continue
                rem = e_len - r_len
                extra_idxs = []
                for nb in range(max(0, pk_i - 6), min(len(pairs), pk_i + 8)):
                    if nb == pk_i:
                        continue
                    e_nb, r_nb = pairs[nb]
                    if e_nb is None and r_nb is not None:
                        nb_on, nb_len, nb_midi, _ = rd_tok[r_nb]
                        if nb_midi == r_midi and nb_len <= rem and abs(nb_on - r_on) <= e_len + Fraction(2):
                            extra_idxs.append(nb)
                if extra_idxs:
                    missed_tie_pairs.add(pk_i)
                    for nb in extra_idxs:
                        missed_tie_pairs.add(nb)

            # First map every pair_idx with ri != None to its meta_chain so we know chronological positions
            pair_chains: dict[int, list[dict]] = {}
            for p_idx_pair, (ei, ri) in enumerate(pairs):
                if ri is None:
                    continue
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                chains = row_map.get((rd_on, rd_len, rd_midi))
                if chains:
                    pair_chains[p_idx_pair] = chains.pop(0)

            # Helper to get chronological coordinate (p_idx, si, cx, sp) of a matched pair
            def _pair_pos(pk_idx: int):
                mc = pair_chains.get(pk_idx)
                if not mc:
                    return None
                m0 = mc[0]
                return (m0['p_idx'], m0['si'], m0['cx'], m0['sp'])

            def _pos_le(a, b, tol_sp: float = 1.6):
                # True if a <= b + tol_sp chronologically on the page/staff
                if a[0] != b[0]:
                    return a[0] < b[0]
                if a[1] != b[1]:
                    return a[1] < b[1]
                return a[2] <= b[2] + tol_sp * max(a[3], b[3])

            # Rescue NoteNet-dropped real notes using exact chronological bracketing + exact pitch match!
            row_drops = dropped_by_row.get(idx, [])
            if row_drops and split_name in ('hand_dev', 'clean_dev') and not read_m_range:
                for p_idx_pair, (ei, ri) in enumerate(pairs):
                    if ei is None or ri is not None:
                        continue
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    if row_masked and _in_spans(exp_on, row_masked):
                        continue
                    prev_pos = None
                    for bk in range(p_idx_pair - 1, -1, -1):
                        if pairs[bk][0] is not None and pairs[bk][1] is not None and bk in pair_chains:
                            prev_pos = _pair_pos(bk)
                            break
                    next_pos = None
                    for fw in range(p_idx_pair + 1, len(pairs)):
                        if pairs[fw][0] is not None and pairs[fw][1] is not None and fw in pair_chains:
                            next_pos = _pair_pos(fw)
                            break
                    if prev_pos is None and next_pos is None:
                        continue
                    cands_r = []
                    cands_r1 = []
                    for dr in row_drops:
                        if dr['rescued'] or abs(dr['pre_place']) > 6.5:
                            continue
                        dpos = (dr['p_idx'], dr['si'], dr['cx'], dr['sp'])
                        if prev_pos is not None and not _pos_le(prev_pos, dpos, 1.8):
                            continue
                        if next_pos is not None and not _pos_le(dpos, next_pos, 1.8):
                            continue
                        if dr['midi'] == int(exp_midi):
                            cands_r.append((dr, 0))
                        else:
                            # Also check +/-1 diatonic step match for slightly misaligned NoteNet-dropped real notes
                            for d1 in (-1, 1):
                                if _midi_from_clef_place(dr['clef'], int(round(dr['pre_place'])) + d1, dr['key']) == int(exp_midi):
                                    cands_r1.append((dr, d1))
                                    break
                    pick_r = cands_r[0] if len(cands_r) == 1 else (cands_r1[0] if (not cands_r and len(cands_r1) == 1) else None)
                    if pick_r is not None:
                        dr, d_r = pick_r
                        hd_r = dr['hd']
                        has_rs = any(not s.get('lost') for s in (hd_r.get('stems') or ()))
                        yk_r, ydt_r, yfl_r = _len_to_kind_dot_flags(exp_len, has_rs)
                        if yk_r >= 0:
                            dr['rescued'] = True
                            stats['rescued'] += 1
                            samples.append((dr['patch'], yk_r, DPITCH_VALS.index(d_r), ydt_r, yfl_r, -100, sp_code, 1, sid))

            # Keep non-rescued confident NoteNet-dropped FPs as clean y_kind=3, is_err=0 anchors!
            if row_drops and row_allow_fp:
                rescued_pts = [(d['p_idx'], d['si'], d['cx'], d['sp']) for d in row_drops if d['rescued']]
                for dr in row_drops:
                    if dr['rescued'] or float(dr['pk'][3]) < 0.55:
                        continue
                    # Don't add FP anchor if near a rescued note OR if a missed note of same pitch exists on this row
                    if any(rp[0] == dr['p_idx'] and rp[1] == dr['si'] and abs(rp[2] - dr['cx']) <= 1.5 * dr['sp']
                           for rp in rescued_pts):
                        continue
                    if any(pairs[pk_m][1] is None and pairs[pk_m][0] is not None and int(exp_tok[pairs[pk_m][0]][2]) == dr['midi']
                           for pk_m in range(len(pairs))):
                        continue
                    stats['kept_drop_fp'] += 1
                    samples.append((dr['patch'], 3, -100, -100, -100, -100, sp_code, 0, sid))

            seen_heads: set[tuple[int, int]] = set()
            for p_idx_pair, (ei, ri) in enumerate(pairs):
                if ri is None or p_idx_pair not in pair_chains:
                    continue
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                if row_masked:
                    if ei is not None and _in_spans(exp_tok[ei][0], row_masked):
                        continue
                    if _in_spans(rd_on, row_masked):
                        continue
                meta_chain = pair_chains[p_idx_pair]
                for meta in meta_chain:
                    hk_id = (int(meta['p_idx']), int(meta['h_idx']))
                    if hk_id in seen_heads:
                        continue
                    seen_heads.add(hk_id)
                    snap = page_snaps[meta['p_idx']]
                    s_i = meta['snap_idx']
                    patch = snap['patches'][s_i]
                    pre_pl_f = float(snap['pre_place'][s_i])
                    pre_pl_i = int(round(pre_pl_f))
                    post_pl_i = int(round(float(meta['hd']['place'])))
                    d_applied = post_pl_i - pre_pl_i
                    y_kind = y_dpitch = y_dot = y_flags = y_acc = -100
                    is_e = 0

                    if ei is None:
                        if p_idx_pair in missed_tie_pairs:
                            continue
                        max_run = 2 if split_name == 'clean_dev' else 6
                        if not row_allow_fp or ext_run[p_idx_pair] > max_run:
                            continue
                        near_miss = any(
                            pairs[nb][1] is None
                            for nb in range(max(0, p_idx_pair - 3), min(len(pairs), p_idx_pair + 4))
                        )
                        same_pitch_shift = any(
                            pairs[nb][1] is None and pairs[nb][0] is not None and int(exp_tok[pairs[nb][0]][2]) == int(rd_midi)
                            for nb in range(max(0, p_idx_pair - 10), min(len(pairs), p_idx_pair + 11))
                        )
                        if near_miss or same_pitch_shift:
                            continue
                        hd_fp = meta['hd']
                        hs_fp = hd_fp.get('symnet')
                        sym_fp_p = float(hs_fp[0] + hs_fp[1] + hs_fp[2] + hs_fp[3]) if hs_fp is not None else 0.0
                        has_real_stem = any(not s.get('lost') for s in (hd_fp.get('stems') or ()))
                        if split_name == 'clean_dev':
                            if not hd_fp.get('from_handdet') and sym_fp_p >= 0.88 and abs(float(hd_fp.get('place', 0.0))) <= 4.5:
                                continue
                        elif merge_clef:
                            if has_real_stem and sym_fp_p >= 0.70:
                                continue
                        elif split_name == 'hand_dev' and n_row_miss >= 2:
                            hdp_fp = max(
                                float(hd_fp.get('handdet_prob', 0.0) or 0.0),
                                float(hd_fp.get('hd_max_head_prob', 0.0) or 0.0),
                            )
                            if abs(float(hd_fp.get('place', 0.0))) <= 4.5 and (
                                hdp_fp >= 0.85 or sym_fp_p >= 0.90 or (has_real_stem and sym_fp_p >= 0.80)
                            ):
                                continue
                        y_kind = 3
                        is_e = 1
                        stats['live_fp'] += 1
                    else:
                        exp_on, exp_len, exp_midi = exp_tok[ei]
                        dm = int(exp_midi) - int(rd_midi)
                        if abs(dm) > 4:
                            continue
                        is_swap_or_miss = (
                            dm != 0 and (
                                any(
                                    pairs[nb][0] is not None and pairs[nb][1] is not None and nb != p_idx_pair
                                    and int(exp_tok[pairs[nb][0]][2]) == int(rd_midi)
                                    and int(rd_tok[pairs[nb][1]][2]) == int(exp_midi)
                                    for nb in range(max(0, p_idx_pair - 3), min(len(pairs), p_idx_pair + 4))
                                )
                                or any(
                                    pairs[nb][1] is None and pairs[nb][0] is not None
                                    and int(exp_tok[pairs[nb][0]][2]) == int(rd_midi)
                                    for nb in range(max(0, p_idx_pair - 6), min(len(pairs), p_idx_pair + 7))
                                )
                            )
                        )
                        if is_swap_or_miss:
                            continue
                        if not meta['tie'] and p_idx_pair not in missed_tie_pairs:
                            has_rs = any(not s.get('lost') for s in (meta['hd'].get('stems') or ()))
                            near_same_miss = any(
                                pairs[nb][1] is None and pairs[nb][0] is not None
                                and int(exp_tok[pairs[nb][0]][2]) == int(exp_midi)
                                for nb in range(max(0, p_idx_pair - 6), min(len(pairs), p_idx_pair + 7))
                            )
                            allow_sw = (
                                split_name == 'hand_dev' and exp_len == Fraction(4)
                                and rd_len in (Fraction(1), Fraction(2), Fraction(3))
                                and not near_same_miss
                            )
                            y_kind, y_dot, y_flags = _len_to_kind_dot_flags(
                                exp_len, has_rs, allow_stemmed_whole=allow_sw,
                            )

                        st_name, cur_alt, cur_oct, k_sig = meta['step'], meta['alter'], meta['octave'], meta['key']
                        k_alt = _key_alter(st_name, k_sig)
                        if dm == 0:
                            if -2 <= d_applied <= 2:
                                y_dpitch = DPITCH_VALS.index(d_applied)
                            sg_v = meta['sign']
                            if sg_v in (1, 'sharp'):
                                y_acc = 1
                            elif sg_v in (-1, 'flat'):
                                y_acc = 2
                            elif sg_v in (0, 'natural'):
                                y_acc = 3
                            elif cur_alt == k_alt:
                                y_acc = 0
                        else:
                            matched_d = [
                                d for d in (-2, -1, 1, 2)
                                if _step_from_midi_shift(st_name, cur_oct, d, k_sig) == int(exp_midi)
                            ]
                            nat_midi = 12 * (cur_oct + 1) + _BASE_MIDI[st_name]
                            req_alt = int(exp_midi) - nat_midi
                            if len(matched_d) == 1 and abs(dm) >= 2:
                                d_total = d_applied + matched_d[0]
                                if -2 <= d_total <= 2:
                                    # Guard against poisoning centered inside-staff heads as new +/-2 shifts
                                    if abs(d_total) == 2 and abs(pre_pl_f) < 5.0 and abs(pre_pl_f - pre_pl_i) < 0.28:
                                        pass
                                    else:
                                        y_dpitch = DPITCH_VALS.index(d_total)
                            elif abs(dm) == 1:
                                if cur_alt != k_alt and req_alt == k_alt:
                                    if -2 <= d_applied <= 2:
                                        y_dpitch = DPITCH_VALS.index(d_applied)
                                    y_acc = 0
                                elif len(matched_d) == 1 and cur_alt == k_alt:
                                    d_total = d_applied + matched_d[0]
                                    if -2 <= d_total <= 2:
                                        if not (abs(d_total) == 2 and abs(pre_pl_f) < 5.0 and abs(pre_pl_f - pre_pl_i) < 0.28):
                                            y_dpitch = DPITCH_VALS.index(d_total)
                                elif req_alt in (-1, 0, 1) and req_alt != cur_alt:
                                    if meta.get('has_left_acc'):
                                        if -2 <= d_applied <= 2:
                                            y_dpitch = DPITCH_VALS.index(d_applied)
                                        y_acc = 1 if req_alt == 1 else (2 if req_alt == -1 else (3 if k_alt != 0 else 0))

                        # Flag as hard error if live OMR got pitch/len wrong OR live NoteNet was uncertain/wrong
                        if dm != 0 or (exp_len != rd_len and not meta['tie'] and p_idx_pair not in missed_tie_pairs):
                            is_e = 1
                        elif split_name in ('hand_dev', 'clean_dev'):
                            for yt_v, k_nm in ((y_kind, 'kind'), (y_dpitch, 'dpitch'), (y_dot, 'dot'), (y_flags, 'flags'), (y_acc, 'acc')):
                                if yt_v < 0:
                                    continue
                                pr_k = snap['probs'][k_nm][s_i]
                                if int(pr_k.argmax()) != yt_v or float(pr_k[yt_v]) < 0.65:
                                    is_e = 1
                                    break
                        if is_e:
                            stats['live_err'] += 1

                    if y_kind == -100 and y_dpitch == -100 and y_dot == -100 and y_flags == -100 and y_acc == -100:
                        continue
                    samples.append((patch, y_kind, y_dpitch, y_dot, y_flags, y_acc, sp_code, is_e, sid))

        for sp_patch in synth_fp_patches:
            samples.append((sp_patch, 3, -100, -100, -100, -100, sp_code, 0, sid))
        return samples, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('out_pos', nargs='?', default=None)
    ap.add_argument('--out', default='out/retrain_v9/notenet_v9_dev.npz')
    ap.add_argument('--only', default='', help='Optional comma-separated case ids for dry-run inspection')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('EXTRACT_WORKERS', '14')))
    args = ap.parse_args()
    out_path = Path(args.out_pos if args.out_pos else args.out)
    only_set = {s.strip() for s in args.only.split(',') if s.strip()} if args.only else None

    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    clean_dir = ROOT / 'out/eval/r6_5f_clean_dev'
    if not clean_dir.exists():
        clean_dir = ROOT / 'out/eval/r6_5f1_clean_dev'
    hand_dir = ROOT / 'out/eval/h5_hand_dev'
    splits = [
        ('hand_dev', ROOT / 'out/eval/hand_dev.json', hand_dir, hand_audit),
        ('clean_dev', ROOT / 'out/eval/clean_dev.json', clean_dir, clean_audit),
        ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev', {}),
    ]
    tasks = []
    for sp_name, man_path, res_dir, aud_map in splits:
        assert 'holdout' not in str(man_path).lower() and 'clean_all' not in str(man_path).lower()
        if not man_path.exists() or not res_dir.exists():
            continue
        data = json.loads(man_path.read_text(encoding='utf-8'))
        td = Path(data['truth_dir'])
        for c in data['cases']:
            if only_set is not None and c['id'] not in only_set:
                continue
            tp = td / f"{c['id']}.json"
            if tp.exists():
                tasks.append((sp_name, c, str(res_dir), str(tp), aud_map.get(c['id']), True))

    n_workers = min(args.workers, max(1, len(tasks)))
    print(f'Extracting LIVE-ALIGNED NoteNet v9 (4x{PATCH_H}x{PATCH_W}) patches from {len(tasks)} *_dev scores '
          f'(workers={n_workers}, ZERO holdout)...', flush=True)
    all_s = []
    tot_stats = {'rescued': 0, 'kept_drop_fp': 0, 'live_fp': 0, 'live_err': 0}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res, st in ex.map(_extract_case, tasks):
            all_s.extend(res)
            for k in tot_stats:
                tot_stats[k] += st[k]
    n = len(all_s)
    patches = np.stack([s[0] for s in all_s], axis=0)
    y_kind = np.array([s[1] for s in all_s], dtype=np.int16)
    y_dpitch = np.array([s[2] for s in all_s], dtype=np.int16)
    y_dot = np.array([s[3] for s in all_s], dtype=np.int16)
    y_flags = np.array([s[4] for s in all_s], dtype=np.int16)
    y_acc = np.array([s[5] for s in all_s], dtype=np.int16)
    split_id = np.array([s[6] for s in all_s], dtype=np.uint8)
    is_err = np.array([s[7] for s in all_s], dtype=np.uint8)
    sids = np.array([s[8] for s in all_s], dtype=object)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        patches=patches, y_kind=y_kind, y_dpitch=y_dpitch, y_dot=y_dot,
        y_flags=y_flags, y_acc=y_acc, split_id=split_id, is_err=is_err, sids=sids,
        round_place_tick=np.array([1], dtype=np.int32),
    )
    real_fp = int(((y_kind == 3) & (is_err == 1)).sum())
    kept_fp = int(((y_kind == 3) & (is_err == 0)).sum())
    print(f'Saved {n} patches ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | '
          f'hard_err={is_err.sum()} (live_err={tot_stats["live_err"]}, rescued_drops={tot_stats["rescued"]}, '
          f'live_fp={tot_stats["live_fp"]}, kept_drop_fp={tot_stats["kept_drop_fp"]}, '
          f'real_fp={real_fp}, anchor_fp={kept_fp})')
    for nm, arr in (('kind', y_kind), ('dpitch', y_dpitch), ('dot', y_dot), ('flags', y_flags), ('acc', y_acc)):
        vals, cnts = np.unique(arr[arr >= 0], return_counts=True)
        print(f'  {nm:7s}: {dict(zip(vals.tolist(), cnts.tolist()))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
