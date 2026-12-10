#!/usr/bin/env python3
"""Extracts hard-negative + audited-positive (4, 112, W) HandDetNet v7 staff strips strictly from *_dev splits.

Upgrades over extract_handdet_v6_data.py:
  1. Direct model-peak hard-negative mining from deployed HandDetNet (`scorereader/handdet.npz`):
     on every trusted strip (`trust_head_bg == 1 and allow_head_neg` for heads, `trust_rest_bg == 1` for rests,
     `trust_acc_bg == 1` for accidentals), mines every HandDetNet local maximum with `prob >= 0.22` that lies
     > 5.5 strip px away from every same-group GT positive (capped at top-12 per group per strip).
     Turns 23 post-pipeline head hard negatives into ~2,500+ real model FP / near-FP hard negatives!
  2. Low-threshold HandDetNet peak snapping (`prob >= 0.12`) fallback during missed-head mining
     (Cases 1, 2, 3a, 3b) to recover faded stencil noteheads & lyric-touching notes at exact sub-pixel centers.
  3. Respects all audit span keys (`damaged_spans`, `divisi_spans`, `damaged_beat_spans`, `unencoded_divisi_spans`).
  4. Strictly *_dev splits ONLY (hand_dev, clean_dev, thick_dev); ZERO holdout files ever touched.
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
from scorereader import handdet as HD, music as M, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402
from tools.extract_handdet_v5_data import (  # noqa: E402
    SKIP_ALL,
    STRIP_H,
    _expected_acc_ch,
    _find_acc_blob,
    _find_ink_blob,
    _find_rest_blob,
    _midi_to_place,
    _pnum,
)

# Verified scores with real printed extra endings/verses/measures not in single-pass truth:
# NEVER label their unaligned extra notes as hard negatives!
SKIP_HARD_NEG_HEADS = {
    'ascension-holy-fathers',
    'ascension-holy-fathers--s2',
    'transfiguration-antiphon',
    'nativity-koinonikon-fixed',
    'ascension-antiphon',
    'ascension-antiphon--s2',
    'pascha-al-masih-qam-tone5',
    'liturgy-lords-prayer-responses--s2',
    'pascha-canon-ode-8',
    'pascha-canon-ode-8--s2',
    'koinonikon-sing-song',
    'koinonikon-sing-song--s2',
    'koinonikon-sing-song--s3',
    'lazarus-megalynarion',
    'annunciation-troparion',
}


_WORKER_HD_W = None


def _get_worker_hd_w():
    global _WORKER_HD_W
    if _WORKER_HD_W is None:
        _WORKER_HD_W = HD.load_weights()
    return _WORKER_HD_W


def _find_hd_peak_near(
    peaks: list[dict], x_est: float, y_gt: float, rx: float, ry: float, sp: float,
    avoid_pts: list[tuple[float, float]],
) -> tuple[float, float] | None:
    best = None
    for pk in peaks:
        if pk['ch'] > 2:
            continue
        px, py = float(pk['cx']), float(pk['cy'])
        if abs(px - x_est) > rx or abs(py - y_gt) > ry:
            continue
        if any(abs(px - ax) <= 0.50 * sp and abs(py - ay) <= 0.50 * sp for ax, ay in avoid_pts):
            continue
        score = float(pk['prob']) - 0.15 * (abs(py - y_gt) / max(1.0, sp))
        if best is None or score > best[0]:
            best = (score, px, py)
    return (best[1], best[2]) if best is not None else None


def _in_spans(on: Fraction, spans: list[tuple[Fraction, Fraction]]) -> bool:
    return any(s <= on <= e for s, e in spans)


def _find_lyric_touching_head(
    ink: np.ndarray, holes: np.ndarray, acx: float, y_gt: float, sp: float,
    avoid_pts: list[tuple[float, float]], is_hollow: bool,
) -> tuple[float, float] | None:
    """Tight-box fallback for real printed notes touching lyric letters (e.g. D4 ison notes)."""
    h, w = ink.shape
    rx = max(4, int(round(0.65 * sp)))
    ry = max(4, int(round(0.55 * sp)))
    x0, x1 = max(0, int(round(acx)) - rx), min(w, int(round(acx)) + rx + 1)
    y0, y1 = max(0, int(round(y_gt)) - ry), min(h, int(round(y_gt)) + ry + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    if is_hollow:
        hp = holes[y0:y1, x0:x1] > 0
        if int(hp.sum()) >= max(4, int(round(0.05 * sp * sp))):
            ys, xs = np.nonzero(hp)
            gx, gy = x0 + float(xs.mean()), y0 + float(ys.mean())
            if not any(abs(gx - ax) <= 0.50 * sp and abs(gy - ay) <= 0.50 * sp for ax, ay in avoid_pts):
                return (gx, gy)
    ip = ink[y0:y1, x0:x1] > 0
    if int(ip.sum()) >= max(6, int(round(0.14 * sp * sp))):
        ys, xs = np.nonzero(ip)
        gx, gy = x0 + float(xs.mean()), y0 + float(ys.mean())
        if abs(gy - y_gt) <= 0.50 * sp and not any(abs(gx - ax) <= 0.50 * sp and abs(gy - ay) <= 0.50 * sp for ax, ay in avoid_pts):
            return (gx, gy)
    return None


def _extract_case(args):
    split_name, case, res_str, truth_str, audit_rule = args
    sid = case['id']
    if sid in SKIP_ALL:
        return []
    res_dir = Path(res_str)
    truth = json.loads(Path(truth_str).read_text(encoding='utf-8'))
    if audit_rule is not None:
        case, truth = eval_printed._apply_audit(case, truth, audit_rule)
    merge_clef = bool((audit_rule or {}).get('merge_by_clef', False))
    unroll_rep = bool((audit_rule or {}).get('unroll_repeats', False))
    read_m_range = (audit_rule or {}).get('read_measure_range')
    dmg_specs = list((audit_rule or {}).get('damaged_spans') or ()) + list((audit_rule or {}).get('damaged_beat_spans') or ())
    div_specs = list((audit_rule or {}).get('divisi_spans') or ()) + list((audit_rule or {}).get('unencoded_divisi_spans') or ())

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

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        page_xmls = sorted(res_dir.glob(f'{sid}-p*.musicxml'),
                           key=lambda p: int(p.stem.rsplit('-p', 1)[-1]) if p.stem.rsplit('-p', 1)[-1].isdigit() else 0)
        if len(page_xmls) != len(page_outs):
            page_xmls = [tdp / f'{sid}-p{p}.musicxml' for p in case['pages']]
        page_offsets = []
        cur_off = Fraction(0)
        for (p_out, _, _), p_xml in zip(page_outs, page_xmls):
            tx = tdp / p_xml.name
            tx.write_text(p_out['musicxml'], encoding='utf-8')
            page_offsets.append(cur_off)
            try:
                cur_off += eval_f1.read_musicxml(tx, unroll_repeats=unroll_rep)['length']
            except Exception:
                pass

        try:
            sc_case = eval_printed.score_case_audited(tdp, case, truth, audit_rule, score_lyrics=False)
            rs_info = sc_case.get('rests', {})
            rest_prec_ok = (rs_info.get('actual', 0) > 0 and rs_info.get('matched', 0) == rs_info.get('actual', 0))
            rest_all_ok = (rs_info.get('matched', 0) == rs_info.get('expected', 0)
                           and rs_info.get('actual', 0) == rs_info.get('expected', 0))
            semitone_errs = int((sc_case.get('pitch_err') or {}).get('semitone', 0))
        except Exception:
            rs_info = {}
            rest_prec_ok = False
            rest_all_ok = False
            semitone_errs = 99

        note_loc: dict[int, dict[tuple, list[tuple[int, int, float, float, bool, tuple | None, float, Fraction]]]] = {}
        active_ties: dict[tuple[int, int], list[tuple[Fraction, list[tuple[int, int, float, float, bool, tuple | None, float, Fraction]], Fraction]]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            by_st: dict[int, list[dict]] = {}
            for hd in L.get('ocr_heads') or []:
                by_st.setdefault(int(hd['staff']), []).append(hd)
            signs_by_st: dict[int, list[dict]] = {}
            for sg in (*(p_out.get('note_signs') or ()), *(p_out.get('signs') or ())):
                s_si = sg.get('staff')
                if s_si is not None:
                    signs_by_st.setdefault(int(s_si), []).append(sg)
            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is not None and 0 <= int(si_dn) < len(staves):
                    det_by_key.setdefault((int(staves[int(si_dn)].get('number', 0)), int(dn.get('bar', -1))), []).append(dn)
            for row_i, part_bars in enumerate(p_out['parts']):
                if merge_clef:
                    first_c = next((b.get('clef') for b in part_bars if b.get('clef')), None)
                    target_row = 1 if first_c == 'F' else 0
                else:
                    target_row = row_i
                rmap = note_loc.setdefault(target_row, {})
                b_on = p_off
                for bar_i, bar in enumerate(part_bars):
                    b_len = Fraction(0)
                    for n in bar['notes']:
                        if n.get('grace'):
                            continue
                        ne = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                        if ne > b_len:
                            b_len = ne
                    if b_len == 0 and bar.get('pad_length'):
                        b_len = max(b_len, eval_f1.frac(bar['pad_length']))
                    elif bar.get('pad_to'):
                        b_len = max(b_len, eval_f1.frac(bar['pad_to']))
                    for n in bar['notes']:
                        if n.get('rest') or n.get('grace'):
                            continue
                        nx = float(n.get('x', -1e9))
                        n_midi = int(n['midi'])
                        dn_m = None
                        for dn in det_by_key.get((row_i, bar_i), ()):
                            if int(dn['midi']) == n_midi and abs(float(dn.get('x', -1e9)) - nx) <= 2.0:
                                dn_m = dn
                                break
                        best = None
                        best_hd = None
                        best_d = 1e9
                        if dn_m is not None:
                            si = int(dn_m['staff'])
                            ny = float((dn_m.get('mark') or {}).get('y', -1e9))
                            for hd in by_st.get(si, ()):
                                d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                if d < best_d:
                                    best_d = d
                                    best = (si, float(hd['cx']), float(hd.get('raw_cy', hd['cy'])))
                                    best_hd = hd
                        elif n.get('place') is not None:
                            for si, st in enumerate(staves):
                                if int(st.get('number', 0)) != row_i:
                                    continue
                                ny_e = float(st['rows'][2]) - float(n['place']) * (float(st.get('space') or sp) * 0.5)
                                for hd in by_st.get(si, ()):
                                    d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny_e)
                                    if d < best_d:
                                        best_d = d
                                        best = (si, float(hd['cx']), float(hd.get('raw_cy', hd['cy'])))
                                        best_hd = hd
                        if best is None or best_d > 1.5 * sp:
                            continue
                        matched_sign = None
                        if best_hd is not None and best_hd.get('sign') is not None:
                            si_b, cx_b, cy_b = best
                            st_sp = float(staves[si_b].get('space') or sp)
                            want_s = int(best_hd['sign'])
                            for sg in signs_by_st.get(si_b, ()):
                                sg_k = sg.get('kind')
                                sg_v = 1 if sg_k == 'sharp' else (-1 if sg_k == 'flat' else (0 if sg_k == 'natural' else None))
                                if sg_v != want_s:
                                    continue
                                sx_c = float(sg['cx']) if 'cx' in sg else 0.5 * (float(sg.get('x0', 0.0)) + float(sg.get('x1', 0.0)))
                                if 'cy' in sg:
                                    sy_c = float(sg['cy'])
                                elif 'top' in sg and 'bottom' in sg:
                                    sy_c = 0.5 * (float(sg['top']) + float(sg['bottom']))
                                elif 'y0' in sg and 'y1' in sg:
                                    sy_c = 0.5 * (float(sg['y0']) + float(sg['y1']))
                                else:
                                    continue
                                if 0.3 * st_sp <= cx_b - sx_c <= 3.2 * st_sp and abs(sy_c - cy_b) <= 1.6 * st_sp:
                                    matched_sign = (sx_c, sy_c, sg_v)
                                    break
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        t_start = bool(n.get('tie_start'))
                        t_stop = bool(n.get('tie_stop'))
                        is_t = t_start or t_stop
                        has_stem = bool(best_hd and best_hd.get('stems'))
                        pl_val = float(best_hd.get('place', 0.0)) if best_hd is not None else float(n.get('place') or 0.0)
                        entry = (p_idx, best[0], best[1], best[2], is_t, matched_sign, pl_val, g_len, has_stem)
                        t_key = (target_row, n_midi)
                        if t_stop and active_ties.get(t_key):
                            # Attach continuation head to the oldest matching open tie chain whose end == g_on
                            matched_ci = None
                            for ci, (c_on, c_list, c_len) in enumerate(active_ties[t_key]):
                                if c_on + c_len == g_on:
                                    matched_ci = ci
                                    break
                            if matched_ci is None:
                                matched_ci = 0
                            c_on, c_list, c_len = active_ties[t_key][matched_ci]
                            c_list.append(entry)
                            new_len = c_len + g_len
                            if t_start:
                                active_ties[t_key][matched_ci] = (c_on, c_list, new_len)
                            else:
                                active_ties[t_key].pop(matched_ci)
                                rmap.setdefault((c_on, new_len, n_midi), []).extend(c_list)
                        elif t_start:
                            active_ties.setdefault(t_key, []).append((g_on, [entry], g_len))
                        else:
                            rmap.setdefault((g_on, g_len, n_midi), []).append(entry)
                    b_on += b_len
        # Flush any unclosed tie chains (e.g. tie hanging at page/piece boundary)
        for (target_row, n_midi), chains in active_ties.items():
            rmap = note_loc.setdefault(target_row, {})
            for c_on, c_list, c_len in chains:
                rmap.setdefault((c_on, c_len, n_midi), []).extend(c_list)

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

        pos_by_staff: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
        neg_by_staff: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
        seen_signs: set[tuple[int, int, int, int]] = set()
        row_anchors: dict[int, list[tuple[Fraction, int, int, float]]] = {}
        tot_exp = tot_miss = tot_ext = mined_heads = mined_accs = mined_rests = mined_negs = 0
        allow_head_neg = (sid not in SKIP_HARD_NEG_HEADS and not read_m_range)

        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_loc:
                continue
            rd_tok = actual[idx]
            rmap = note_loc[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            tot_exp += len(exp_tok)

            dmg_row = [(eval_f1.frac(s['start']), eval_f1.frac(s['end'])) for s in dmg_specs if int(s['staff']) == row_i]
            div_row = [(eval_f1.frac(s['start']), eval_f1.frac(s['end'])) for s in div_specs if int(s['staff']) == row_i]
            masked_spans = dmg_row + div_row

            seen_heads: set[tuple[int, int, int, int]] = set()
            pair_locs: list[tuple[int, int, float, float, Fraction] | None] = []
            onset_anchors: dict[Fraction, list[tuple[int, int, float, float]]] = {}
            for ei, ri in pairs:
                loc_entry = None
                if ei is not None and ri is None:
                    tot_miss += 1
                elif ei is None and ri is not None:
                    rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                    if not _in_spans(rd_on, masked_spans):
                        tot_ext += 1
                        if allow_head_neg and split_name == 'hand_dev':
                            locs = rmap.get((rd_on, rd_len, rd_midi))
                            if locs:
                                for p_idx, st_i, cx, cy, is_t_n, _, _, _, _ in locs:
                                    if not is_t_n:
                                        neg_by_staff.setdefault((p_idx, st_i), []).append((cx, cy, 0))
                                        mined_negs += 1
                elif ei is not None and ri is not None:
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                    locs = rmap.get((rd_on, rd_len, rd_midi))
                    if locs and abs(int(exp_midi) - int(rd_midi)) <= 4:
                        for loc_i, (p_idx, st_i, cx, cy, is_tie, m_sign, pl_val, ind_len, has_stem) in enumerate(locs):
                            if is_tie:
                                ch = 0 if ind_len < 2 else (1 if ind_len < 4 else 2)
                            elif exp_len >= 4 and ind_len < 4 and has_stem:
                                ch = 0 if ind_len < 2 else 1
                            else:
                                ch = 0 if exp_len < 2 else (1 if exp_len < 4 else 2)
                            hk = (p_idx, st_i, int(round(cx / 3.0)), int(round(cy / 3.0)))
                            if hk not in seen_heads:
                                seen_heads.add(hk)
                                pos_by_staff.setdefault((p_idx, st_i), []).append((cx, cy, ch))
                            if loc_i == 0:
                                loc_entry = (p_idx, st_i, cx, cy, exp_on)
                                onset_anchors.setdefault(exp_on, []).append((p_idx, st_i, cx, cy))
                                row_anchors.setdefault(row_i, []).append((exp_on, p_idx, st_i, cx))

                            if m_sign is not None and int(exp_midi) == int(rd_midi):
                                sx_c, sy_c, sg_v = m_sign
                                ach = 6 if sg_v == 1 else (7 if sg_v == -1 else 8)
                                sk_key = (p_idx, st_i, int(round(sx_c / 4.0)), int(round(sy_c / 4.0)))
                                if sk_key not in seen_signs:
                                    seen_signs.add(sk_key)
                                    pos_by_staff.setdefault((p_idx, st_i), []).append((sx_c, sy_c, ach))
                            elif m_sign is not None and abs(int(exp_midi) - int(rd_midi)) == 1 and split_name in ('hand_dev', 'thick_dev'):
                                # False accidental on a matched note -> explicit accidental hard negative!
                                sx_c, sy_c, _ = m_sign
                                neg_by_staff.setdefault((p_idx, st_i), []).append((sx_c, sy_c, 2))
                                mined_negs += 1
                            elif loc_i == 0 and m_sign is None and abs(int(exp_midi) - int(rd_midi)) == 1 and split_name in ('hand_dev', 'thick_dev'):
                                p_out_a, L_a, _ = page_outs[p_idx]
                                if L_a is not None and st_i < len(L_a['staves']):
                                    clef_a = p_out_a['clefs'][st_i]
                                    key_a = p_out_a['staff_keys'][st_i]
                                    ach = _expected_acc_ch(exp_midi, rd_midi, clef_a, key_a, pl_val)
                                    if ach is not None:
                                        sp_a = float(L_a['staves'][st_i].get('space') or L_a['space'])
                                        avoid_h = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                                        ab = _find_acc_blob(L_a['bare'], cx, cy, sp_a, p_out_a['bars'].get(st_i, []), avoid_h)
                                        if ab is not None:
                                            sk_key = (p_idx, st_i, int(round(ab[0] / 4.0)), int(round(ab[1] / 4.0)))
                                            if sk_key not in seen_signs:
                                                seen_signs.add(sk_key)
                                                pos_by_staff.setdefault((p_idx, st_i), []).append((ab[0], ab[1], ach))
                                                mined_accs += 1
                pair_locs.append(loc_entry)

            # Pre-run deployed HandDetNet at low threshold (0.12) on hand_dev/thick_dev staves for
            # exact missed-head peak snapping when classical ink-blob search misses faded/touching heads.
            hd_w_loc = _get_worker_hd_w()
            low_hd_cache: dict[tuple[int, int], list[dict]] = {}

            def _get_low_hd(p_i: int, st_k: int) -> list[dict]:
                key_c = (p_i, st_k)
                if key_c not in low_hd_cache:
                    _, L_c, _ = page_outs[p_i]
                    if hd_w_loc is not None and L_c is not None and st_k < len(L_c['staves']):
                        st_c, meta_c = HD.extract_staff_strip(L_c, st_k, in_ch=4, strip_h=STRIP_H)
                        hm_c = HD.forward_heatmaps(st_c, hd_w_loc)
                        low_hd_cache[key_c] = HD.decode_peaks(hm_c, meta_c, thresholds=(0.12,) * 9)
                    else:
                        low_hd_cache[key_c] = []
                return low_hd_cache[key_c]

            # GT-aligned missed head mining on hand_dev & thick_dev (Cases 1, 2, AND 3 + lyric-touching + HD-peak fallback)!
            if split_name in ('hand_dev', 'thick_dev'):
                n_p = len(pairs)
                for pi, (ei, ri) in enumerate(pairs):
                    if ei is None or ri is not None:
                        continue
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    if _in_spans(exp_on, masked_spans):
                        continue
                    ch_m = 0 if exp_len < 2 else (1 if exp_len < 4 else 2)
                    # Case 1: Same-onset vertical anchor (e.g. D4 ison under G4 melody, including lyric-touching)
                    if exp_on in onset_anchors:
                        for p_idx, st_i, acx, _ in onset_anchors[exp_on]:
                            p_out_m, L_m, _ = page_outs[p_idx]
                            if L_m is None or st_i >= len(L_m['staves']):
                                continue
                            st_m = L_m['staves'][st_i]
                            sp_m = float(st_m.get('space') or L_m['space'])
                            pl_gt = _midi_to_place(int(exp_midi), p_out_m['clefs'][st_i], p_out_m['staff_keys'][st_i])
                            if pl_gt is None:
                                continue
                            y_gt = float(st_m['rows'][2]) - 0.5 * sp_m * pl_gt
                            avoid = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                            blob = _find_ink_blob(L_m['bare'], acx, y_gt, 0.85 * sp_m, 0.70 * sp_m, sp_m,
                                                  p_out_m['bars'].get(st_i, []), avoid)
                            if blob is None:
                                blob = _find_lyric_touching_head(
                                    L_m['ink'], L_m['holes'], acx, y_gt, sp_m, avoid, is_hollow=(ch_m >= 1)
                                )
                            if blob is None:
                                blob = _find_hd_peak_near(_get_low_hd(p_idx, st_i), acx, y_gt, 0.85 * sp_m, 0.65 * sp_m, sp_m, avoid)
                            if blob is not None:
                                pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                                mined_heads += 1
                                break
                        continue

                    prev_loc = next((pair_locs[j] for j in range(pi - 1, max(-1, pi - 8), -1) if pair_locs[j] is not None), None)
                    next_loc = next((pair_locs[j] for j in range(pi + 1, min(n_p, pi + 8)) if pair_locs[j] is not None), None)

                    # Case 2: Sequential missed note between two matched neighbors on the SAME (p_idx, st_i)
                    if prev_loc is not None and next_loc is not None and prev_loc[0] == next_loc[0] and prev_loc[1] == next_loc[1]:
                        p_idx, st_i, xl, _, on_l = prev_loc
                        _, _, xr, _, on_r = next_loc
                        if xr > xl + 16.0 and on_l < exp_on < on_r:
                            p_out_m, L_m, _ = page_outs[p_idx]
                            if L_m is not None and st_i < len(L_m['staves']):
                                st_m = L_m['staves'][st_i]
                                sp_m = float(st_m.get('space') or L_m['space'])
                                if xr - xl <= 20.0 * sp_m:
                                    pl_gt = _midi_to_place(int(exp_midi), p_out_m['clefs'][st_i], p_out_m['staff_keys'][st_i])
                                    if pl_gt is not None:
                                        y_gt = float(st_m['rows'][2]) - 0.5 * sp_m * pl_gt
                                        frac = float(exp_on - on_l) / float(on_r - on_l)
                                        x_est = xl + (xr - xl) * frac
                                        rx_s = min(2.4 * sp_m, max(0.85 * sp_m, 0.45 * (xr - xl)))
                                        avoid = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                                        blob = _find_ink_blob(L_m['bare'], x_est, y_gt, rx_s, 0.70 * sp_m, sp_m,
                                                              p_out_m['bars'].get(st_i, []), avoid)
                                        if blob is None:
                                            blob = _find_hd_peak_near(_get_low_hd(p_idx, st_i), x_est, y_gt, rx_s, 0.65 * sp_m, sp_m, avoid)
                                        if blob is not None and xl + 0.45 * sp_m <= blob[0] <= xr - 0.45 * sp_m:
                                            pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                                            mined_heads += 1
                        continue

                    # Case 3a: Staff-start / leading missed note
                    if next_loc is not None and (prev_loc is None or (prev_loc[0], prev_loc[1]) != (next_loc[0], next_loc[1])):
                        p_idx, st_i, xr, _, on_r = next_loc
                        if 0 < float(on_r - exp_on) <= 8.0:
                            p_out_m, L_m, _ = page_outs[p_idx]
                            if L_m is not None and st_i < len(L_m['staves']):
                                st_m = L_m['staves'][st_i]
                                sp_m = float(st_m.get('space') or L_m['space'])
                                x_end_st = float(p_out_m['ends'][st_i]) if st_i < len(p_out_m.get('ends', ())) else float(st_m['x0']) + 2.5 * sp_m
                                xl_s = max(x_end_st + 0.25 * sp_m, xr - 11.0 * sp_m)
                                xr_s = xr - 0.55 * sp_m
                                if xr_s > xl_s + 0.4 * sp_m:
                                    pl_gt = _midi_to_place(int(exp_midi), p_out_m['clefs'][st_i], p_out_m['staff_keys'][st_i])
                                    if pl_gt is not None:
                                        y_gt = float(st_m['rows'][2]) - 0.5 * sp_m * pl_gt
                                        avoid = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                                        blob = _find_ink_blob(L_m['bare'], 0.5 * (xl_s + xr_s), y_gt, 0.5 * (xr_s - xl_s), 0.70 * sp_m, sp_m,
                                                              p_out_m['bars'].get(st_i, []), avoid)
                                        if blob is None:
                                            blob = _find_hd_peak_near(_get_low_hd(p_idx, st_i), 0.5 * (xl_s + xr_s), y_gt, 0.5 * (xr_s - xl_s), 0.65 * sp_m, sp_m, avoid)
                                        if blob is not None and xl_s <= blob[0] <= xr_s:
                                            pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                                            mined_heads += 1
                        continue

                    # Case 3b: Staff-end / trailing missed note
                    if prev_loc is not None and (next_loc is None or (prev_loc[0], prev_loc[1]) != (next_loc[0], next_loc[1])):
                        p_idx, st_i, xl, _, on_l = prev_loc
                        if 0 < float(exp_on - on_l) <= 8.0:
                            p_out_m, L_m, _ = page_outs[p_idx]
                            if L_m is not None and st_i < len(L_m['staves']):
                                st_m = L_m['staves'][st_i]
                                sp_m = float(st_m.get('space') or L_m['space'])
                                xl_s = xl + 0.55 * sp_m
                                xr_s = min(float(st_m['x1']) - 0.35 * sp_m, xl + 11.0 * sp_m)
                                if xr_s > xl_s + 0.4 * sp_m:
                                    pl_gt = _midi_to_place(int(exp_midi), p_out_m['clefs'][st_i], p_out_m['staff_keys'][st_i])
                                    if pl_gt is not None:
                                        y_gt = float(st_m['rows'][2]) - 0.5 * sp_m * pl_gt
                                        avoid = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                                        blob = _find_ink_blob(L_m['bare'], 0.5 * (xl_s + xr_s), y_gt, 0.5 * (xr_s - xl_s), 0.70 * sp_m, sp_m,
                                                              p_out_m['bars'].get(st_i, []), avoid)
                                        if blob is None:
                                            blob = _find_hd_peak_near(_get_low_hd(p_idx, st_i), 0.5 * (xl_s + xr_s), y_gt, 0.5 * (xr_s - xl_s), 0.65 * sp_m, sp_m, avoid)
                                        if blob is not None and xl_s <= blob[0] <= xr_s:
                                            pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                                            mined_heads += 1

        # Copy verified detected rests
        rest_copy_ok = rest_prec_ok or (rs_info.get('actual', 0) >= 3 and rs_info.get('matched', 0) >= 0.80 * rs_info.get('actual', 1))
        if rest_copy_ok:
            for p_idx, (p_out, L, _) in enumerate(page_outs):
                if L is None:
                    continue
                for r in p_out.get('rests') or []:
                    st_i = r.get('staff')
                    if st_i is None:
                        continue
                    st_i = int(st_i)
                    rx = 0.5 * (float(r['x0']) + float(r['x1'])) if ('x0' in r and 'x1' in r) else float(r.get('x', r.get('cx', 0.0)))
                    if 'top' in r and 'bottom' in r:
                        ry = 0.5 * (float(r['top']) + float(r['bottom']))
                    elif 'y0' in r and 'y1' in r:
                        ry = 0.5 * (float(r['y0']) + float(r['y1']))
                    else:
                        ry = float(L['staves'][st_i]['rows'][2])
                    rk = str(r.get('kind', ''))
                    rlen = r.get('length')
                    if rk == 'quarter' or rlen in (Fraction(1), Fraction(3, 2)):
                        rch = 3
                    elif rk == 'eighth' or rlen in (Fraction(1, 2), Fraction(3, 4), Fraction(1, 4)):
                        rch = 4
                    elif rk == 'block' or rlen in (Fraction(2), Fraction(3), Fraction(4)):
                        rch = 5
                    else:
                        continue
                    pos_by_staff.setdefault((p_idx, st_i), []).append((rx, ry, rch))
        elif rs_info.get('matched', 0) == 0 and rs_info.get('actual', 0) > 0 and split_name in ('hand_dev', 'thick_dev'):
            # Every emitted rest on this case was a false rest -> explicit rest hard negatives!
            for p_idx, (p_out, L, _) in enumerate(page_outs):
                if L is None:
                    continue
                for r in p_out.get('rests') or []:
                    st_i = r.get('staff')
                    if st_i is None:
                        continue
                    st_i = int(st_i)
                    rx = 0.5 * (float(r['x0']) + float(r['x1'])) if ('x0' in r and 'x1' in r) else float(r.get('x', r.get('cx', 0.0)))
                    ry = 0.5 * (float(r['top']) + float(r['bottom'])) if ('top' in r and 'bottom' in r) else float(L['staves'][st_i]['rows'][2])
                    neg_by_staff.setdefault((p_idx, st_i), []).append((rx, ry, 1))
                    mined_negs += 1

        # GT-aligned missed handwritten rest mining (ch=3,4,5) including same-onset polyphonic rests!
        if not rest_all_ok and split_name in ('hand_dev', 'thick_dev'):
            rd_rests_all = out_xml.get('rests') or []
            for row_i, parts in enumerate(layout):
                idx = chosen[row_i]
                if idx is None or row_i not in row_anchors:
                    continue
                exp_r_list = []
                seen_r_at = set()
                for part_name in parts:
                    for rr in (truth.get('rests') or {}).get(part_name, ()):
                        at_f = eval_f1.frac(rr['at'])
                        len_f = eval_f1.frac(rr['len'])
                        rk_exp = (at_f, len_f, part_name if merge_clef else '')
                        if rk_exp not in seen_r_at:
                            seen_r_at.add(rk_exp)
                            exp_r_list.append((at_f, len_f, part_name))
                if not exp_r_list:
                    continue
                rd_r_list = rd_rests_all[idx] if idx < len(rd_rests_all) else []
                exp_sorted = sorted(exp_r_list)
                seen_rd_r = set()
                rd_dedup = []
                for rr in rd_r_list:
                    rk_d = (rr['on'], rr['len'])
                    if rk_d not in seen_rd_r and rr['len'] > 0:
                        seen_rd_r.add(rk_d)
                        rd_dedup.append(rk_d)
                rd_dedup.sort()
                used_rd = set()
                missed_r = []
                for on_e, ln_e, p_nm in exp_sorted:
                    best_j = None
                    best_d = 1e9
                    for j, (on_r, ln_r) in enumerate(rd_dedup):
                        if j in used_rd or ln_r != ln_e:
                            continue
                        d_on = abs(float(on_r - on_e))
                        if d_on <= 12.0 and d_on < best_d:
                            best_d = d_on
                            best_j = j
                    if best_j is not None:
                        used_rd.add(best_j)
                    else:
                        missed_r.append((on_e, ln_e, p_nm))
                anchors = sorted(row_anchors[row_i], key=lambda x: x[0])
                _part_slot_4 = {'soprano': 0, 'alto': 1, 'tenor': 2, 'bass': 3}
                for r_at, r_len, p_nm in missed_r:
                    rch = 3 if r_len in (Fraction(1), Fraction(3, 2)) else (4 if r_len < 1 else 5)
                    want_slot4 = _part_slot_4.get(p_nm) if merge_clef else None
                    st_buckets: dict[tuple[int, int], list[tuple[Fraction, int, int, float]]] = {}
                    for a in anchors:
                        if want_slot4 is not None:
                            _, L_ck, _ = page_outs[a[1]]
                            if L_ck is not None and a[2] < len(L_ck['staves']):
                                st_ck = L_ck['staves'][a[2]]
                                sys_sz = sum(1 for _s in L_ck['staves'] if _s.get('system') == st_ck.get('system'))
                                if sys_sz == 4 and int(st_ck.get('number', -1)) != want_slot4:
                                    continue
                        st_buckets.setdefault((a[1], a[2]), []).append(a)
                    cand_windows = []
                    # Priority 0: Same-onset sounding note anchor on single-staff 2-voice scores ONLY
                    # (never on merge_by_clef open scores where Soprano/Alto or Tenor/Bass sit on separate staves!).
                    if not merge_clef:
                        for a in anchors:
                            if a[0] == r_at:
                                bp, bst, ax = a[1], a[2], a[3]
                                p_out_r, L_r, _ = page_outs[bp]
                                if L_r is not None and bst < len(L_r['staves']):
                                    sp_r = float(L_r['staves'][bst].get('space') or L_r['space'])
                                    cand_windows.append((bp, bst, ax - 1.2 * sp_r, ax + 1.2 * sp_r))
                    for (bp, bst), blist in st_buckets.items():
                        b_prev = [a for a in blist if a[0] < r_at]
                        b_next = [a for a in blist if a[0] > r_at]
                        if b_prev and b_next and float(r_at - b_prev[-1][0]) <= 8.0 and float(b_next[0][0] - r_at) <= 8.0:
                            p_out_r, L_r, _ = page_outs[bp]
                            if L_r is not None and bst < len(L_r['staves']):
                                sp_r = float(L_r['staves'][bst].get('space') or L_r['space'])
                                cand_windows.append((bp, bst, b_prev[-1][3] + 0.45 * sp_r, b_next[0][3] - 0.45 * sp_r))
                        elif b_next and not b_prev and float(b_next[0][0] - r_at) <= 6.0:
                            p_out_r, L_r, _ = page_outs[bp]
                            if L_r is not None and bst < len(L_r['staves']):
                                sp_r = float(L_r['staves'][bst].get('space') or L_r['space'])
                                x_end = float(p_out_r['ends'][bst]) if bst < len(p_out_r.get('ends', ())) else float(L_r['staves'][bst]['x0']) + 2.0 * sp_r
                                cand_windows.append((bp, bst, max(x_end + 0.35 * sp_r, b_next[0][3] - 9.0 * sp_r), b_next[0][3] - 0.45 * sp_r))
                    if not cand_windows:
                        prev_a = [a for a in anchors if a[0] < r_at]
                        next_a = [a for a in anchors if a[0] > r_at]
                        pa = prev_a[-1] if prev_a else None
                        na = next_a[0] if next_a else None
                        if pa is not None and na is not None and pa[1] == na[1] and pa[2] == na[2]:
                            p_out_r, L_r, _ = page_outs[pa[1]]
                            if L_r is not None and pa[2] < len(L_r['staves']):
                                sp_r = float(L_r['staves'][pa[2]].get('space') or L_r['space'])
                                cand_windows.append((pa[1], pa[2], pa[3] + 0.45 * sp_r, na[3] - 0.45 * sp_r))
                        else:
                            if na is not None:
                                p_idx, st_i = na[1], na[2]
                                p_out_r, L_r, _ = page_outs[p_idx]
                                if L_r is not None and st_i < len(L_r['staves']):
                                    sp_r = float(L_r['staves'][st_i].get('space') or L_r['space'])
                                    x_end = float(p_out_r['ends'][st_i]) if st_i < len(p_out_r.get('ends', ())) else float(L_r['staves'][st_i]['x0']) + 2.0 * sp_r
                                    cand_windows.append((p_idx, st_i, max(x_end + 0.35 * sp_r, na[3] - 7.0 * sp_r), na[3] - 0.45 * sp_r))
                            if pa is not None:
                                p_idx, st_i = pa[1], pa[2]
                                p_out_r, L_r, _ = page_outs[p_idx]
                                if L_r is not None and st_i < len(L_r['staves']):
                                    sp_r = float(L_r['staves'][st_i].get('space') or L_r['space'])
                                    cand_windows.append((p_idx, st_i, pa[3] + 0.45 * sp_r, min(float(L_r['staves'][st_i]['x1']) - 0.35 * sp_r, pa[3] + 7.0 * sp_r)))
                    for p_idx, st_i, xl_r, xr_r in cand_windows:
                        p_out_r, L_r, _ = page_outs[p_idx]
                        if L_r is None or st_i >= len(L_r['staves']):
                            continue
                        st_r = L_r['staves'][st_i]
                        sp_r = float(st_r.get('space') or L_r['space'])
                        x_end_r = float(p_out_r['ends'][st_i]) if st_i < len(p_out_r.get('ends', ())) else float(st_r['x0']) + 2.0 * sp_r
                        xl_r = max(xl_r, x_end_r + 0.35 * sp_r)
                        if xr_r <= xl_r + 0.35 * sp_r:
                            continue
                        # Allow multiple consecutive missed rests inside the same anchor window (e.g. two adjacent
                        # quarter rests before a note): only skip if the window already has enough rests for all
                        # consecutive missed rests sharing this same anchor span.
                        same_span_need = sum(
                            1 for m_at, m_ln, m_pm in missed_r
                            if (3 if m_ln in (Fraction(1), Fraction(3, 2)) else (4 if m_ln < 1 else 5)) == rch
                            and m_pm == p_nm and abs(float(m_at - r_at)) <= 2.5
                        )
                        have_in_win = sum(
                            1 for px, _, pc in pos_by_staff.get((p_idx, st_i), ())
                            if pc == rch and xl_r - 1.2 * sp_r <= px <= xr_r + 1.2 * sp_r
                        )
                        if have_in_win >= same_span_need:
                            break
                        avoid_all = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 5]
                        rb = _find_rest_blob(L_r['bare'], xl_r, xr_r, st_r['rows'], sp_r,
                                             p_out_r['bars'].get(st_i, []), avoid_all, rch)
                        if rb is not None and rb[0] >= x_end_r + 0.35 * sp_r:
                            pos_by_staff.setdefault((p_idx, st_i), []).append((rb[0], rb[1], rch))
                            mined_rests += 1
                            break
                        if r_len == Fraction(2) and rch == 5:
                            rb1 = _find_rest_blob(L_r['bare'], xl_r, xr_r, st_r['rows'], sp_r,
                                                  p_out_r['bars'].get(st_i, []), avoid_all, 3)
                            if rb1 is not None and rb1[0] >= x_end_r + 0.35 * sp_r:
                                pos_by_staff.setdefault((p_idx, st_i), []).append((rb1[0], rb1[1], 3))
                                mined_rests += 1
                                avoid_all2 = avoid_all + [(rb1[0], rb1[1])]
                                rb2 = _find_rest_blob(L_r['bare'], xl_r, xr_r, st_r['rows'], sp_r,
                                                      p_out_r['bars'].get(st_i, []), avoid_all2, 3)
                                if rb2 is not None and rb2[0] >= x_end_r + 0.35 * sp_r:
                                    pos_by_staff.setdefault((p_idx, st_i), []).append((rb2[0], rb2[1], 3))
                                    mined_rests += 1
                                break

        trust_head_bg = int(tot_miss == 0 and tot_exp > 0)
        trust_rest_bg = int(rest_all_ok)
        trust_acc_bg = int(tot_miss == 0 and semitone_errs == 0 and tot_exp > 0)
        trust_vec = np.array([trust_head_bg, trust_rest_bg, trust_acc_bg], dtype=np.uint8)
        is_hard = int(split_name == 'hand_dev' and (tot_miss >= 1 or tot_ext >= 2 or semitone_errs >= 2 or not rest_all_ok))

        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        hd_w_neg = _get_worker_hd_w()
        records = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None:
                continue
            for st_i in range(len(L['staves'])):
                pts_page = pos_by_staff.get((p_idx, st_i), [])
                negs_page = neg_by_staff.get((p_idx, st_i), [])
                if not pts_page and not negs_page:
                    continue
                strip, meta = HD.extract_staff_strip(L, st_i, in_ch=4, strip_h=STRIP_H)
                x0, y0, sc = meta['x_orig'], meta['y_orig'], meta['scale']
                w_pad = meta['w_pad']
                pts_strip = []
                for px, py, ch in pts_page:
                    xs = (px - x0) * sc
                    ys = (py - y0) * sc
                    if 0.0 <= xs < w_pad and 0.0 <= ys < STRIP_H:
                        pts_strip.append((xs, ys, float(ch)))
                negs_strip = []
                for nx, ny, grp in negs_page:
                    xs = (nx - x0) * sc
                    ys = (ny - y0) * sc
                    if 0.0 <= xs < w_pad and 0.0 <= ys < STRIP_H:
                        # Never paint a hard negative right on top of a confirmed same-group positive!
                        g_lo, g_hi = (0, 2) if grp == 0 else ((3, 5) if grp == 1 else (6, 8))
                        if not any(g_lo <= int(pch) <= g_hi and abs(pxs - xs) <= 5.0 and abs(pys - ys) <= 5.0
                                   for pxs, pys, pch in pts_strip):
                            negs_strip.append((xs, ys, float(grp)))
                # Model-peak hard-negative mining from deployed HandDetNet on 100%-trusted strips!
                has_masked_real = bool(dmg_specs or div_specs or (audit_rule or {}).get('truncate_after_beat'))
                can_mine_h = bool(trust_head_bg and allow_head_neg and not has_masked_real and len(pts_strip) > 0)
                can_mine_r = bool(trust_rest_bg and not read_m_range and not has_masked_real)
                can_mine_a = bool(trust_acc_bg and allow_head_neg and not has_masked_real and len(pts_strip) > 0)
                if hd_w_neg is not None and (can_mine_h or can_mine_r or can_mine_a):
                    st_sp_n = float(L['staves'][st_i].get('space') or L['space'])
                    end_x_n = float(p_out['ends'][st_i]) if st_i < len(p_out.get('ends', ())) else float(L['staves'][st_i]['x0']) + 2.0 * st_sp_n
                    hm_neg = HD.forward_heatmaps(strip, hd_w_neg)
                    pks_neg = HD.decode_peaks(hm_neg, meta, thresholds=(0.22,) * 9)
                    per_grp_added = [0, 0, 0]
                    for pk in pks_neg:
                        ch_p = int(pk['ch'])
                        grp_p = 0 if ch_p <= 2 else (1 if ch_p <= 5 else 2)
                        if (grp_p == 0 and not can_mine_h) or (grp_p == 1 and not can_mine_r) or (grp_p == 2 and not can_mine_a):
                            continue
                        if grp_p == 2 and float(pk['cx']) <= end_x_n + 0.35 * st_sp_n:
                            continue
                        if per_grp_added[grp_p] >= 12:
                            continue
                        xs = (float(pk['cx']) - x0) * sc
                        ys = (float(pk['cy']) - y0) * sc
                        if not (0.0 <= xs < w_pad and 0.0 <= ys < STRIP_H):
                            continue
                        g_lo, g_hi = (0, 2) if grp_p == 0 else ((3, 5) if grp_p == 1 else (6, 8))
                        if any(g_lo <= int(pch) <= g_hi and abs(pxs - xs) <= 5.5 and abs(pys - ys) <= 5.5
                               for pxs, pys, pch in pts_strip):
                            continue
                        if any(int(ng_g) == grp_p and abs(nxs - xs) <= 4.0 and abs(nys - ys) <= 4.0
                               for nxs, nys, ng_g in negs_strip):
                            continue
                        negs_strip.append((xs, ys, float(grp_p)))
                        per_grp_added[grp_p] += 1
                        mined_negs += 1
                if not pts_strip and not negs_strip:
                    continue
                records.append((
                    strip,
                    np.array(pts_strip, dtype=np.float32) if pts_strip else np.zeros((0, 3), dtype=np.float32),
                    np.array(negs_strip, dtype=np.float32) if negs_strip else np.zeros((0, 3), dtype=np.float32),
                    trust_vec,
                    sp_code,
                    is_hard,
                    sid,
                    mined_heads,
                    mined_accs,
                    mined_rests,
                    mined_negs,
                ))
        return records


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/scorereader_v7/handdet_v7_dev.npz')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    clean_dir = ROOT / 'out/eval/r6_5f_clean_dev'
    if not clean_dir.exists():
        clean_dir = ROOT / 'out/eval/r6_5f1_clean_dev'
    splits = [
        ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/h5_hand_dev', hand_audit),
        ('clean_dev', ROOT / 'out/eval/clean_dev.json', clean_dir, clean_audit),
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
    print(f'Extracting hard-mined HandDetNet v6 (4x{STRIP_H}xW, 9ch + hard_negs) strips from {len(tasks)} *_dev scores (workers={args.workers}, ZERO holdout)...', flush=True)
    recs = []
    tot_mh = tot_ma = tot_mr = tot_mn = 0
    seen_case_m = set()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_extract_case, tasks):
            recs.extend(r)
            if r:
                cid = r[0][6]
                if cid not in seen_case_m:
                    seen_case_m.add(cid)
                    tot_mh += r[0][7]
                    tot_ma += r[0][8]
                    tot_mr += r[0][9]
                    tot_mn += r[0][10]
    flat = np.concatenate([r[0] for r in recs], axis=2)
    widths = np.array([r[0].shape[2] for r in recs], dtype=np.int32)
    pts_flat = np.concatenate([r[1] for r in recs], axis=0)
    pts_cnts = np.array([len(r[1]) for r in recs], dtype=np.int32)
    neg_flat = np.concatenate([r[2] for r in recs], axis=0) if any(len(r[2]) for r in recs) else np.zeros((0, 3), dtype=np.float32)
    neg_cnts = np.array([len(r[2]) for r in recs], dtype=np.int32)
    trust_bg = np.stack([r[3] for r in recs], axis=0).astype(np.uint8)
    split_id = np.array([r[4] for r in recs], dtype=np.uint8)
    is_hard = np.array([r[5] for r in recs], dtype=np.uint8)
    sids = np.array([r[6] for r in recs], dtype=object)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path, flat=flat, widths=widths,
        pts_flat=pts_flat, pts_cnts=pts_cnts,
        neg_flat=neg_flat, neg_cnts=neg_cnts,
        trust_bg=trust_bg, split_id=split_id, is_hard=is_hard, sids=sids,
    )
    vals, cnts = np.unique(pts_flat[:, 2].astype(int), return_counts=True)
    nvals, ncnts = (np.unique(neg_flat[:, 2].astype(int), return_counts=True) if len(neg_flat) else (np.array([]), np.array([])))
    print(f'Saved {len(recs)} strips ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}', flush=True)
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | hard={is_hard.sum()}', flush=True)
    print(f'  Per-group trust_bg: head={trust_bg[:,0].sum()}/{len(recs)}, rest={trust_bg[:,1].sum()}/{len(recs)}, acc={trust_bg[:,2].sum()}/{len(recs)}', flush=True)
    print(f'  GT-aligned mined: +{tot_mh} missed heads, +{tot_ma} missed accs, +{tot_mr} missed rests | +{tot_mn} explicit hard-negatives ({len(neg_flat)} kept: {dict(zip(nvals.tolist(), ncnts.tolist()))})', flush=True)
    print(f'  Channel counts: {dict(zip(vals.tolist(), cnts.tolist()))}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
