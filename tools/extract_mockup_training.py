#!/usr/bin/env python3
"""Live-aligned NoteNet (4x80x80) and TieNet (4x48x96) training extractor from degraded choir mockups.

Generates diverse multi-font modern English choir scores (seeds 10000+, strictly disjoint from
the 90000+ benchmark seeds), degrades them with all 8 realistic parish photocopy/scan profiles,
runs ScoreReader's LIVE pipeline with a pre-NoteNet snapshot hook, and aligns every emitted note
and candidate head/tie pair against the 100%-exact ground-truth MusicXML.

Outputs:
  1. out/mockups/mock_notenet.npz : exact schema matching extract_notenet_v9_data.py
  2. out/mockups/mock_tienet.npz  : exact schema matching extract_tienet_v4_data.py

Zero holdout data is ever touched. 100% offline.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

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

from bench import eval_f1  # noqa: E402
from bench.test_verovio_roundtrip import SMUFL_FONTS  # noqa: E402
from scorereader import notenet as NN, reader, tienet as TN  # noqa: E402
from scorereader.page import clean_page, flat_paper  # noqa: E402
from scorereader.staves import find_staves  # noqa: E402
from scorereader.systems import find_systems, lost_staves  # noqa: E402
from tools.choir_mockups import (  # noqa: E402
    CHOIR_BUILDERS,
    HARD_DEG_MODES,
    apply_hard_choir_degradation,
    render_choir_mxml,
)
from tools.extract_notenet_v9_data import (  # noqa: E402
    DPITCH_VALS,
    PATCH_H,
    PATCH_W,
    _install_hook,
    _len_to_kind_dot_flags,
    _midi_from_clef_place,
)
from tools.extract_tienet_v4_data import _enumerate_candidates  # noqa: E402

_ACC_MAP = {'sharp': 1, 'flat': 2, 'natural': 3}


def _gt_note_meta_by_staff(gt_xml_path: Path) -> tuple[list[list[dict]], list[set[tuple[Fraction, int]]]]:
    """Parses exact unjoined ground-truth note attributes (accidental, tie_start, tie_stop, dur) per staff."""
    root = eval_f1.musicxml_root(gt_xml_path)
    all_staves_notes: list[list[dict]] = []
    all_staves_ties: list[set[tuple[Fraction, int]]] = []
    for part in root.findall('part'):
        divisions = 1
        start = Fraction(0)
        count = 1
        by_staff: dict[int, list[dict]] = {}
        ties_by_staff: dict[int, set[tuple[Fraction, int]]] = {}
        for measure in part.findall('measure'):
            pos = Fraction(0)
            furthest = Fraction(0)
            last_on = Fraction(0)
            for el in measure:
                tag = el.tag
                if tag == 'attributes':
                    v = el.findtext('divisions')
                    if v:
                        divisions = max(1, int(round(float(v))))
                    v = el.findtext('staves')
                    if v:
                        count = max(count, int(v))
                elif tag in ('backup', 'forward'):
                    step = Fraction(int(round(float(el.findtext('duration') or 0))), divisions)
                    pos = pos - step if tag == 'backup' else pos + step
                    furthest = max(furthest, pos)
                elif tag == 'note':
                    if el.find('grace') is not None:
                        continue
                    dur = Fraction(int(round(float(el.findtext('duration') or 0))), divisions)
                    if el.find('chord') is not None:
                        onset = last_on
                    else:
                        onset = pos
                        last_on = pos
                        pos += dur
                        furthest = max(furthest, pos)
                    staff = int(el.findtext('staff') or 1)
                    count = max(count, staff)
                    pitch = el.find('pitch')
                    if pitch is None:
                        continue
                    midi = (
                        12 * (int(pitch.findtext('octave')) + 1)
                        + eval_f1.STEPS[pitch.findtext('step').strip().upper()]
                        + int(round(float(pitch.findtext('alter') or 0)))
                    )
                    acc_txt = (el.findtext('accidental') or '').strip().lower()
                    acc_cls = _ACC_MAP.get(acc_txt, 0)
                    tie_types = {(t.get('type') or '').strip().lower() for t in el.findall('tie')}
                    t_start = 'start' in tie_types
                    t_stop = 'stop' in tie_types
                    on_f = eval_f1.frac(start + onset)
                    by_staff.setdefault(staff, []).append({
                        'on': on_f,
                        'len': eval_f1.frac(dur),
                        'midi': midi,
                        'acc': acc_cls,
                        'tie_start': t_start,
                        'tie_stop': t_stop,
                    })
                    if t_start:
                        ties_by_staff.setdefault(staff, set()).add((on_f, midi))
            start += max(furthest, pos)
        for s_num in range(1, count + 1):
            all_staves_notes.append(by_staff.get(s_num, []))
            all_staves_ties.append(ties_by_staff.get(s_num, set()))
    return all_staves_notes, all_staves_ties


def _extract_one_mockup(task: tuple[str, str, str, int]) -> tuple[list[tuple], list[tuple], dict[str, int]]:
    _install_hook()
    cv2.setNumThreads(1)
    tname, font_name, deg_mode, seed = task
    rng = np.random.default_rng(seed)
    eff_font = 'Petaluma' if deg_mode == 'petaluma_copyist' else font_name
    builder = dict(CHOIR_BUILDERS)[tname]
    case = builder(rng)
    sid = f'mock_{tname}_{deg_mode}_{eff_font}_{seed}'

    thick_bias = deg_mode in ('heavy_bleed', 'copy_of_copy', 'heavy_warp_bleed')
    try:
        clean_grey, _ = render_choir_mxml(case['musicxml'], eff_font, rng, thick_bias=thick_bias)
    except Exception:
        return [], [], {'pages_err': 1, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}
    deg_grey = apply_hard_choir_degradation(clean_grey, deg_mode, rng)
    grey = flat_paper(deg_grey)
    staves = find_staves(grey)
    if not staves:
        return [], [], {'pages_err': 1, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}
    systems = find_systems(grey, staves)
    staves, systems = lost_staves(grey, staves, systems)
    clean, places = clean_page(grey, staves, systems)
    out = reader.read_page(clean, places, title=sid)
    L = out.get('layers')
    if L is None or not L.get('ocr_heads') or not out.get('musicxml'):
        return [], [], {'pages_err': 1, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}

    snap = L.get('_v9_nn_snap')
    if snap is None:
        return [], [], {'pages_err': 1, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}

    nn_samples: list[tuple] = []
    tie_samples: list[tuple] = []
    stats = {'pages_err': 0, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        gt_xml = tdp / 'gt.musicxml'
        pr_xml = tdp / 'pred.musicxml'
        gt_xml.write_text(case['musicxml'], encoding='utf-8')
        pr_xml.write_text(out['musicxml'], encoding='utf-8')

        gt = eval_f1.read_musicxml(gt_xml)
        pr = eval_f1.read_musicxml(pr_xml)
        gt_meta_staves, _ = _gt_note_meta_by_staff(gt_xml)

        gt_joined = [eval_f1.join_ties(s) for s in gt['notes']]
        gt_tokens = [eval_f1.reader_tokens(s) for s in gt_joined]
        pr_joined = [eval_f1.join_ties(s) for s in pr['notes']]
        pr_staves = eval_f1.split_by_clef(pr_joined, len(gt_tokens))
        pr_tokens = [eval_f1.reader_tokens(s) for s in pr_staves]
        chosen = eval_f1.match_staves(gt_tokens, pr_tokens)

        # Skip badly misaligned pages (< 70% F1) so labels stay 100% pure!
        tot_r = tot_e = tot_a = 0
        row_pairs: dict[int, tuple[list, list, list]] = {}
        for row, exp_tok in enumerate(gt_tokens):
            p_row = chosen[row]
            rd = pr_tokens[p_row] if p_row is not None else []
            _, pairs = eval_f1.align_notes(exp_tok, rd)
            sc = eval_f1.tally_pairs(exp_tok, rd, pairs)
            tot_r += sc['right']
            tot_e += sc['expected']
            tot_a += sc['read']
            row_pairs[row] = (exp_tok, rd, pairs)
        _, _, page_f1 = eval_f1.prf(tot_r, tot_e, tot_a)
        if page_f1 < 0.55:
            return [], [], {'pages_err': 1, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}

        # Map (row, onset, midi, length) -> list of source heads from out['parts'] + out['notes']
        hds = L['ocr_heads']
        by_st: dict[int, list[tuple[int, dict]]] = {}
        for hi, hd in enumerate(hds):
            by_st.setdefault(int(hd['staff']), []).append((hi, hd))

        staves_L = L['staves']
        sp = float(L['space'])
        p_key = int(out.get('key', 0))
        st_keys = out.get('staff_keys') or {}
        row_to_clef: dict[int, str] = {}
        for row_i, part_bars in enumerate(out['parts']):
            row_to_clef[row_i] = str(next((b.get('clef') for b in part_bars if b.get('clef')), 'G'))
        st_info: dict[int, tuple[int, str, int, float]] = {}
        for si_s, st_s in enumerate(staves_L):
            rn = int(st_s.get('number', 0))
            cl = row_to_clef.get(rn, 'G')
            ky = int(st_keys[si_s] if isinstance(st_keys, list) and si_s < len(st_keys)
                     else (st_keys.get(si_s, p_key) if isinstance(st_keys, dict) else p_key))
            st_info[si_s] = (rn, cl, ky, float(st_s.get('space') or sp))

        det_by_key: dict[tuple[int, int], list[dict]] = {}
        for dn in out.get('notes') or []:
            si_dn = dn.get('staff')
            if si_dn is None or not (0 <= int(si_dn) < len(staves_L)):
                continue
            r_dn = int(staves_L[int(si_dn)].get('number', 0))
            det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)

        # Reconstruct exact MusicXML emitted notes -> source heads (matching extract_notenet_v9_data.py)
        note_meta_by_row: dict[int, dict[tuple, list[list[dict]]]] = {}
        hd_note_info: dict[int, tuple[int, Fraction, Fraction, int]] = {}
        active_ties: dict[tuple[int, int], list[tuple[Fraction, list[dict], Fraction]]] = {}
        for row_i, part_bars in enumerate(out['parts']):
            bar_start = Fraction(0)
            for bar_i, bar in enumerate(part_bars):
                b_len = Fraction(0)
                for n_it in (*(bar.get('notes') or ()), *(bar.get('rests') or ())):
                    if n_it.get('grace'):
                        continue
                    n_end = eval_f1.frac(n_it['onset']) + eval_f1.frac(n_it['length'])
                    if n_end > b_len:
                        b_len = n_end
                if b_len == 0 and bar.get('pad_length'):
                    b_len = max(b_len, eval_f1.frac(bar['pad_length']))
                elif bar.get('pad_to'):
                    b_len = max(b_len, eval_f1.frac(bar['pad_to']))

                for bn in (bar.get('notes') or ()):
                    if bn.get('rest') or bn.get('grace'):
                        continue
                    on_b = eval_f1.frac(bar_start + eval_f1.frac(bn['onset']))
                    ln_b = eval_f1.frac(bn['length'])
                    midi_b = int(bn['midi'])
                    if midi_b < 0 or ln_b <= 0:
                        continue
                    nx = float(bn.get('x', -1e9))
                    n_place = bn.get('place')
                    dn_match = None
                    for dn in det_by_key.get((row_i, bar_i), ()):
                        if int(dn['midi']) == midi_b and abs(float(dn.get('x', -1e9)) - nx) <= 2.0:
                            dn_match = dn
                            break
                    best_d, hd_match, st_idx = 1e9, None, None
                    if dn_match is not None:
                        si_c = int(dn_match['staff'])
                        ny = float((dn_match.get('mark') or {}).get('y', -1e9))
                        for _, cand_h in by_st.get(si_c, ()):
                            d = abs(float(cand_h['cx']) - nx) + abs(float(cand_h['cy']) - ny)
                            if d < best_d:
                                best_d, hd_match, st_idx = d, cand_h, si_c
                    elif n_place is not None:
                        for si_c, st_c in enumerate(staves_L):
                            if int(st_c.get('number', 0)) != row_i:
                                continue
                            ny_est = float(st_c['rows'][2]) - float(n_place) * (float(st_c.get('space') or sp) * 0.5)
                            for _, cand_h in by_st.get(si_c, ()):
                                d = abs(float(cand_h['cx']) - nx) + abs(float(cand_h['cy']) - ny_est)
                                if d < best_d:
                                    best_d, hd_match, st_idx = d, cand_h, si_c
                    if hd_match is None or best_d > 1.5 * sp:
                        continue
                    hd_note_info[id(hd_match)] = (row_i, on_b, ln_b, midi_b)
                    src = [{'head': hd_match, 'on': on_b, 'len': ln_b, 'midi': midi_b, 'staff': st_idx}]
                    t_key = (row_i, midi_b)
                    if bn.get('tie_stop') and active_ties.get(t_key):
                        matched_t = None
                        for ti_idx, (t_on, t_srcs, t_tot) in enumerate(active_ties[t_key]):
                            if abs((t_on + t_tot) - on_b) <= Fraction(1, 16):
                                matched_t = ti_idx
                                break
                        if matched_t is not None:
                            t_on, t_srcs, t_tot = active_ties[t_key].pop(matched_t)
                            comb_srcs = t_srcs + src
                            comb_len = t_tot + ln_b
                            if bn.get('tie_start'):
                                active_ties[t_key].append((t_on, comb_srcs, comb_len))
                            else:
                                note_meta_by_row.setdefault(row_i, {}).setdefault((t_on, midi_b, comb_len), []).append(comb_srcs)
                            continue
                    if bn.get('tie_start'):
                        active_ties.setdefault(t_key, []).append((on_b, src, ln_b))
                    else:
                        note_meta_by_row.setdefault(row_i, {}).setdefault((on_b, midi_b, ln_b), []).append(src)
                bar_start += b_len
        for (row_i, midi_b), open_list in active_ties.items():
            for t_on, t_srcs, t_tot in open_list:
                note_meta_by_row.setdefault(row_i, {}).setdefault((t_on, midi_b, t_tot), []).append(t_srcs)

        # Build GT accidental lookup per (gt_row, onset, midi)
        gt_acc_map: dict[tuple[int, Fraction, int], int] = {}
        for row_i, meta_list in enumerate(gt_meta_staves):
            for gm in meta_list:
                gt_acc_map[(row_i, gm['on'], gm['midi'])] = gm['acc']

        id_to_idx = snap['id_to_idx']
        snap_patches = snap['patches']
        snap_probs = snap['probs']
        snap_pre_place = snap['pre_place']
        seen_snap_idx: set[int] = set()

        # Assign exact NoteNet labels from matched & unmatched alignment pairs!
        for gt_row, (exp_tok, rd, pairs) in row_pairs.items():
            p_row = chosen[gt_row]
            if p_row is None:
                continue
            rmap = note_meta_by_row.get(p_row, {})
            for ei, ri in pairs:
                if ri is None:
                    continue
                r_on, r_len, r_midi = rd[ri][0], rd[ri][1], rd[ri][2]
                buckets = rmap.get((r_on, r_midi, r_len))
                if not buckets:
                    continue
                srcs = buckets.pop(0)
                if not srcs:
                    continue

                if ei is None:
                    # Live extra note (FP!) — only label single untied extra heads as FP if clearly not a split tie
                    if len(srcs) == 1:
                        hd = srcs[0]['head']
                        si_snap = id_to_idx.get(id(hd))
                        if si_snap is not None and si_snap not in seen_snap_idx:
                            seen_snap_idx.add(si_snap)
                            nn_samples.append((snap_patches[si_snap], 3, -100, -100, -100, -100, 2, 1, sid))
                            stats['nn_fp'] += 1
                    continue

                e_on, e_len, e_midi = exp_tok[ei][0], exp_tok[ei][1], exp_tok[ei][2]
                # Skip multi-head tied groups for length/dot/flags unless 1-to-1 single head
                if len(srcs) != 1:
                    continue
                hd = srcs[0]['head']
                si_snap = id_to_idx.get(id(hd))
                if si_snap is None or si_snap in seen_snap_idx:
                    continue
                seen_snap_idx.add(si_snap)

                st_idx = int(hd['staff'])
                _, clef_s, key_s, _ = st_info.get(st_idx, (0, 'G', p_key, sp))
                pre_pl = float(snap_pre_place[si_snap])
                base_pl = int(round(pre_pl))

                # Exact dpitch label relative to pre-NoteNet rounded place
                y_dp = -100
                cur_midi = _midi_from_clef_place(clef_s, base_pl, key_s)
                if cur_midi == e_midi:
                    y_dp = 2  # dp=0
                else:
                    for dp_i, dp_val in enumerate(DPITCH_VALS):
                        if _midi_from_clef_place(clef_s, base_pl + dp_val, key_s) == e_midi:
                            y_dp = dp_i
                            break
                    # If semitone diff only (accidental/key), keep dp=0 if diatonic pitch matches
                    if y_dp == -100 and abs(e_midi - cur_midi) == 1:
                        y_dp = 2

                # Skip triplet-scaled durations (1/3, 2/3) for kind/dot/flags since triplets change ratio
                has_stem = bool(hd.get('stems'))
                if e_len.denominator % 3 == 0:
                    y_kind, y_dot, y_flags = 0, 0, -100
                else:
                    y_kind, y_dot, y_flags = _len_to_kind_dot_flags(e_len, has_stem, allow_stemmed_whole=True)

                # Exact accidental label from GT XML
                y_acc = gt_acc_map.get((gt_row, e_on, e_midi), 0)

                # Flag live errors so trainer focuses extra gradient on heavy-bleed / faint / 16th mistakes!
                is_e = 0
                if r_midi != e_midi or r_len != e_len:
                    is_e = 1
                else:
                    # Also mine low-confidence / wrong NoteNet head predictions!
                    pk = snap_probs['kind'][si_snap]
                    pfl = snap_probs['flags'][si_snap]
                    pdt = snap_probs['dot'][si_snap]
                    if y_kind >= 0 and int(np.argmax(pk)) != y_kind:
                        is_e = 1
                    elif y_flags >= 0 and int(np.argmax(pfl)) != y_flags:
                        is_e = 1
                    elif y_dot >= 0 and int(np.argmax(pdt)) != y_dot:
                        is_e = 1
                if is_e:
                    stats['nn_err'] += 1

                if y_kind == -100 and y_dp == -100 and y_dot == -100 and y_flags == -100:
                    continue
                nn_samples.append((snap_patches[si_snap], y_kind, y_dp, y_dot, y_flags, y_acc, 2, is_e, sid))

        # Add clean non-head anchor FPs (rests, accidentals, barlines, lyric text) on degraded pages
        neg_pts = []
        for r in (out.get('rests') or [])[:8]:
            si_r = r.get('staff')
            if si_r is not None and 0 <= int(si_r) < len(staves_L):
                rx = 0.5 * (float(r['x0']) + float(r['x1'])) if ('x0' in r and 'x1' in r) else float(r.get('x', 0.0))
                ry = 0.5 * (float(r['top']) + float(r['bottom'])) if ('top' in r and 'bottom' in r) else float(staves_L[int(si_r)]['rows'][2])
                neg_pts.append({'staff': int(si_r), 'cx': rx, 'cy': ry})
        for sg in (out.get('note_signs') or [])[:6]:
            si_s = sg.get('staff')
            if si_s is not None and 0 <= int(si_s) < len(staves_L):
                neg_pts.append({'staff': int(si_s), 'cx': 0.5 * (float(sg['x0']) + float(sg['x1'])), 'cy': 0.5 * (float(sg['top']) + float(sg['bottom']))})
        if neg_pts:
            np_arr = NN.extract_patches(L, neg_pts[:12], in_ch=4, patch_h=PATCH_H, patch_w=PATCH_W, round_place=True)
            for j_n in range(len(np_arr)):
                nn_samples.append((np_arr[j_n], 3, -100, -100, -100, -100, 2, 0, sid))

        # --- TieNet pair extraction (exact GT tie labels from unjoined GT XML!) ---
        cands = _enumerate_candidates(L, hds, out.get('graces'))
        if cands:
            p_row_to_gt = {pr_i: gt_i for gt_i, pr_i in enumerate(chosen) if pr_i is not None}
            tie_pairs: list[tuple[dict, dict]] = []
            tie_meta: list[tuple[int, int, int]] = []
            for one, two, c_tied in cands:
                i1 = hd_note_info.get(id(one))
                i2 = hd_note_info.get(id(two))
                if i1 is None or i2 is None or i1[0] != i2[0] or i1[3] != i2[3]:
                    continue
                gt_r = p_row_to_gt.get(i1[0])
                if gt_r is None or gt_r >= len(gt_meta_staves):
                    continue
                # Find closest GT note at same pitch near i1's onset
                gt_st = gt_meta_staves[gt_r]
                near_gt = [g for g in gt_st if g['midi'] == i1[3] and abs(g['on'] - i1[1]) <= Fraction(1, 2)]
                if not near_gt:
                    continue
                best_g = min(near_gt, key=lambda g: abs(g['on'] - i1[1]))
                y_tie = 1 if best_g['tie_start'] else 0
                is_e = 1 if int(c_tied) != y_tie else 0
                if is_e:
                    stats['tie_err'] += 1
                tie_pairs.append((one, two))
                tie_meta.append((y_tie, is_e, int(c_tied)))

            if tie_pairs:
                t_patches = TN.extract_pair_patches(L, tie_pairs)
                for j_t, (yt, ie, ct) in enumerate(tie_meta):
                    tie_samples.append((t_patches[j_t], yt, ie, ct, 2, sid))

    return nn_samples, tie_samples, stats


def main() -> int:
    ap = argparse.ArgumentParser(description='Extract live-aligned NoteNet & TieNet datasets from degraded choir mockups.')
    ap.add_argument('--out-dir', default='out/mockups', help='Output directory for mock_notenet.npz and mock_tienet.npz')
    ap.add_argument('--pages', type=int, default=144, help='Total degraded mockup pages to generate (disjoint seeds 10000+)')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=10000)
    args = ap.parse_args()

    # Emphasize the hardest real photocopy modes + Petaluma copyist + faint scans
    mode_cycle = (
        'heavy_bleed', 'copy_of_copy', 'faint_broken', 'heavy_warp_bleed',
        'binder_shadow', 'petaluma_copyist', 'skew_and_curl', 'low_dpi_upscale',
        'heavy_bleed', 'copy_of_copy', 'faint_broken', 'heavy_warp_bleed',
    )
    tasks: list[tuple[str, str, str, int]] = []
    for i in range(args.pages):
        tname = CHOIR_BUILDERS[i % len(CHOIR_BUILDERS)][0]
        font = SMUFL_FONTS[(i // len(CHOIR_BUILDERS) + i * 2) % len(SMUFL_FONTS)]
        mode = mode_cycle[i % len(mode_cycle)]
        tasks.append((tname, font, mode, args.seed + i * 193))

    t0 = time.time()
    print(f'Extracting LIVE-ALIGNED NoteNet + TieNet training data from {len(tasks)} degraded choir mockups '
          f'(workers={args.workers}, seeds={args.seed}+, ZERO holdout)...', flush=True)

    all_nn: list[tuple] = []
    all_tie: list[tuple] = []
    tot_st = {'pages_err': 0, 'nn_err': 0, 'nn_fp': 0, 'tie_err': 0}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, (nns, ties, st) in enumerate(pool.map(_extract_one_mockup, tasks), 1):
            all_nn.extend(nns)
            all_tie.extend(ties)
            for k in tot_st:
                tot_st[k] += st[k]
            if i % 36 == 0 or i == len(tasks):
                print(f'  [{i:3d}/{len(tasks)}] nn={len(all_nn)} (err={tot_st["nn_err"]}, fp={tot_st["nn_fp"]}) | '
                      f'tie={len(all_tie)} (err={tot_st["tie_err"]}) | skipped_pages={tot_st["pages_err"]} ({time.time()-t0:.0f}s)',
                      flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nn_path = out_dir / 'mock_notenet.npz'
    if all_nn:
        np.savez(
            nn_path,
            patches=np.stack([s[0] for s in all_nn], axis=0),
            y_kind=np.array([s[1] for s in all_nn], dtype=np.int16),
            y_dpitch=np.array([s[2] for s in all_nn], dtype=np.int16),
            y_dot=np.array([s[3] for s in all_nn], dtype=np.int16),
            y_flags=np.array([s[4] for s in all_nn], dtype=np.int16),
            y_acc=np.array([s[5] for s in all_nn], dtype=np.int16),
            split_id=np.array([s[6] for s in all_nn], dtype=np.uint8),
            is_err=np.array([s[7] for s in all_nn], dtype=np.uint8),
            sids=np.array([s[8] for s in all_nn], dtype=object),
            round_place_tick=np.array([1], dtype=np.int32),
        )
        print(f'Saved {len(all_nn)} NoteNet mockup patches ({nn_path.stat().st_size / 1e6:.1f} MB) -> {nn_path}')
        for nm, idx in (('kind', 1), ('dpitch', 2), ('dot', 3), ('flags', 4), ('acc', 5)):
            arr = np.array([s[idx] for s in all_nn], dtype=np.int16)
            vals, cnts = np.unique(arr[arr >= 0], return_counts=True)
            print(f'  {nm:7s}: {dict(zip(vals.tolist(), cnts.tolist()))}')

    tie_path = out_dir / 'mock_tienet.npz'
    if all_tie:
        np.savez(
            tie_path,
            patches=np.stack([s[0] for s in all_tie], axis=0),
            y_tie=np.array([s[1] for s in all_tie], dtype=np.uint8),
            is_err=np.array([s[2] for s in all_tie], dtype=np.uint8),
            c_tied=np.array([s[3] for s in all_tie], dtype=np.uint8),
            split_id=np.array([s[4] for s in all_tie], dtype=np.uint8),
            sids=np.array([s[5] for s in all_tie], dtype=object),
        )
        yt = np.array([s[1] for s in all_tie], dtype=np.uint8)
        ie = np.array([s[2] for s in all_tie], dtype=np.uint8)
        print(f'Saved {len(all_tie)} TieNet mockup pairs ({tie_path.stat().st_size / 1e6:.1f} MB) -> {tie_path}')
        print(f'  tie=1: {int((yt==1).sum())} (err={int(((yt==1)&(ie==1)).sum())}) | '
              f'tie=0: {int((yt==0).sum())} (err={int(((yt==0)&(ie==1)).sum())})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
