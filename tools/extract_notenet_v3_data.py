#!/usr/bin/env python3
"""Extracts aligned (4 x 64 x 64) multi-task NoteNet v3 training patches strictly from *_dev splits.

Upgrades over v2:
  - 4 channels (grey, staff-lines+place, bare ink, enclosed holes) at 64x64 (8.0 x 8.0 staff spaces)
    so wide left-side handwritten accidentals, far-right augmentation dots, full stem beams/flags,
    and tiny white-note mensural hollow centers are all clearly visible!
  - Applies bench/hand_printed_audit.json + bench/clean_printed_audit.json (merge_by_clef,
    scale_truth_len, unroll_repeats, clefs_by_width) so communion-receive-me-today--s2,
    trisagion-oldziey, koinonikon-sing-song(--s2/--s3), thomas-koinonikon, and all HandDetNet v1
    rescued handwritten notes are cleanly included!
  - Hard-mines real non-head false-positive patches (rests, accidentals, dots, barlines) so NoteNet v3
    rejects non-notehead artifacts with near-100% precision on clean scans, Verovio, and handwritten scores.

Uses ONLY:
  - out/eval/hand_dev.json  (out/eval/h5_hand_dev)
  - out/eval/clean_dev.json (out/eval/r6_5f1_clean_dev or r6_5f_clean_dev)
  - out/eval/thick_dev.json (out/eval/r6_5f_thick_dev)
Strictly ZERO holdout splits are ever referenced or opened.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

# Always extract NoteNet training patches from the true pre-NoteNet input distribution
# (HandDetNet + classical + SymNet) so prior NoteNet weights never pre-correct dpitch/kind/acc labels!
os.environ['SCOREREADER_NOTENET'] = 'off'

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1, eval_printed  # noqa: E402
from scorereader import reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402

PATCH_H = 64
PATCH_W = 64
PX_PER_SP = 8.0
DPITCH_VALS = (-2, -1, 0, 1, 2)

# Only skip prose-only pages or multi-hymn fragments where truth does not align to the printed staves.
SKIP_ALL = {
    'wedding-service--s2',          # 13-page sideways prose booklet, zero music staves
    'orthros-doxastikon-t8--s2',    # Tone 7 + Tone 8 multi-hymn fragment
    'orthros-doxastikon-t8--s3',    # Tone 7 + Tone 8 multi-hymn fragment
}

# Scores with extra printed verses/hymns/endings/unmeasured drone cues where unaligned extra notes
# are real printed symbols (NOT false positives) and must never be labeled kind=3 (FP).
NO_FP_LABELS = {
    'ascension-troparion--s2', 'transfiguration-antiphon', 'nativity-koinonikon-fixed',
    'liturgy-him-who-blesses', 'pascha-al-masih-qam-tone5', 'pascha-al-masih-qam',
    'pascha-canon-ode-1', 'pascha-canon-ode-6', 'pascha-canon-ode-7',
    'pascha-canon-ode-8', 'pascha-canon-ode-8--s2', 'pascha-canon-ode-9',
    'pascha-doxastikon', 'pascha-doxastikon--s2', 'orthros-doxology-t8--s2',
    'orthros-theotokion-t8--s2', 'orthros-theotokion-t8--s3', 'transfiguration-forefeast',
    'transfiguration-magnificat', 'pascha-hypakoe', 'pascha-hypakoe--s2',
    'ascension-antiphon', 'ascension-antiphon--s2', 'liturgy-lords-prayer-responses--s2',
    'ascension-holy-fathers', 'ascension-holy-fathers--s2', 'pentecost-koinonikon',
    'carol-joy-in-bethlehem', 'resurrection-troparion-8--s2', 'resurrection-troparion-8--s3',
    'resurrection-troparion-8--s4', 'communion-mystical-supper', 'baptism-as-many',
    'pascha-cristo-ha-resucitado', 'liturgy-first-antiphon', 'liturgy-second-antiphon',
    'liturgy-gospel-alleluia', 'liturgy-gospel-alleluia--s2',
    'hierarchical-xenia-prokeimenon--s2', 'cherubic-lvovsky', 'wedding-service',
    'transfiguration-koinonikon-serbian', 'memorial-troparia--s2', 'pascha-angel-cried--s2',
}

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


def extract_patches_v3(layers: dict, pts_list: list[dict]) -> np.ndarray:
    """Extracts (N, 4, 64, 64) uint8 patches (grey, staff+place, bare, holes) at 8.0 px/sp."""
    n = len(pts_list)
    if n == 0:
        return np.zeros((0, 4, PATCH_H, PATCH_W), dtype=np.uint8)
    grey = layers.get('grey')
    bare = layers.get('bare')
    holes = layers.get('holes')
    ink_full = (layers['ink'].astype(np.uint8) * 255) if grey is None else (255 - grey).astype(np.uint8)
    bare_full = (bare > 0).astype(np.uint8) * 255 if bare is not None else ink_full
    holes_full = (holes > 0).astype(np.uint8) * 255 if holes is not None else np.zeros_like(ink_full)

    staves = layers['staves']
    global_sp = float(layers['space'])
    pad = max(80, int(round(6.0 * global_sp)))
    ink_pad = cv2.copyMakeBorder(ink_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    bare_pad = cv2.copyMakeBorder(bare_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    holes_pad = cv2.copyMakeBorder(holes_full, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    out = np.zeros((n, 4, PATCH_H, PATCH_W), dtype=np.uint8)
    half_h = PATCH_H / 2.0
    half_w = PATCH_W / 2.0
    for i, hd in enumerate(pts_list):
        st_i = int(hd['staff'])
        staff = staves[st_i] if 0 <= st_i < len(staves) else None
        sp = float(staff['space']) if (staff is not None and staff.get('space')) else global_sp
        if sp < 3.0:
            sp = global_sp
        scale = PX_PER_SP / sp
        cx = float(hd['cx']) + pad
        cy = float(hd['cy']) + pad
        mat = np.array([
            [scale, 0.0, half_w - cx * scale],
            [0.0, scale, half_h - cy * scale],
        ], dtype=np.float32)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        out[i, 0] = cv2.warpAffine(ink_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, 2] = cv2.warpAffine(bare_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[i, 3] = cv2.warpAffine(holes_pad, mat, (PATCH_W, PATCH_H), flags=interp,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ch1 = out[i, 1]
        if staff is not None:
            for r_y in staff['rows']:
                py = int(round(half_h + (float(r_y) - float(hd['cy'])) * scale))
                if 0 <= py < PATCH_H:
                    ch1[py, :] = 220
            if 'place' in hd:
                place_y = float(staff['rows'][2]) - float(hd['place']) * (sp * 0.5)
                py_p = int(round(half_h + (place_y - float(hd['cy'])) * scale))
                if 0 <= py_p < PATCH_H:
                    ch1[py_p, PATCH_W // 2 - 5:PATCH_W // 2 + 6] = 255
        ch1[PATCH_H // 2, PATCH_W // 2 - 2:PATCH_W // 2 + 3] = np.maximum(
            ch1[PATCH_H // 2, PATCH_W // 2 - 2:PATCH_W // 2 + 3], 128
        )
    return out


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
            target_x = tdp / p_xml.name
            target_x.write_text(p_out['musicxml'], encoding='utf-8')
            page_offsets.append(cur_off)
            try:
                parsed = eval_f1.read_musicxml(target_x, unroll_repeats=unroll_rep)
                cur_off += parsed['length']
            except Exception:
                pass

        page_patches = []
        page_head_lookup = []
        hard_fp_patches: list[np.ndarray] = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not L.get('ocr_heads'):
                page_patches.append(np.zeros((0, 4, PATCH_H, PATCH_W), dtype=np.uint8))
                page_head_lookup.append({})
                continue
            hds = L['ocr_heads']
            patches = extract_patches_v3(L, hds)
            page_patches.append(patches)
            by_st: dict[int, list[tuple[int, dict]]] = {}
            for hi, hd in enumerate(hds):
                by_st.setdefault(int(hd['staff']), []).append((hi, hd))
            page_head_lookup.append(by_st)

            # Harvest hard negative (non-head) patches from detected rests, accidentals, barlines & lyric bands!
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
            # Also harvest barline-staff intersections (common false-positive trigger for vertical strokes!)
            for si_b, bxs in (p_out.get('bars') or {}).items():
                if 0 <= int(si_b) < len(L['staves']) and bxs:
                    mid_y = float(L['staves'][int(si_b)]['rows'][2])
                    for bx in bxs[:3]:
                        if not any(h['staff'] == int(si_b) and abs(float(h['cx']) - float(bx)) <= 0.8 * float(L['space']) for h in hds):
                            neg_pts.append({'staff': int(si_b), 'cx': float(bx), 'cy': mid_y})
            # Also harvest lyric-band ink centers (common false-positive trigger for handwritten letters!)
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
                np_arr = extract_patches_v3(L, neg_pts[:28])
                for j_n in range(len(np_arr)):
                    hard_fp_patches.append(np_arr[j_n])

        note_meta_by_row: dict[int, dict[tuple, dict]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            p_key = int(p_out.get('key', 0))
            st_keys = p_out.get('staff_keys') or {}
            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is None or not (0 <= int(si_dn) < len(staves)):
                    continue
                r_dn = int(staves[int(si_dn)].get('number', 0))
                det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)
            for row_i, part_bars in enumerate(p_out['parts']):
                # When merge_by_clef=True, map treble parts to row 0 and bass parts to row 1.
                if merge_clef:
                    first_c = next((b.get('clef') for b in part_bars if b.get('clef')), None)
                    target_row = 1 if first_c == 'F' else 0
                else:
                    target_row = row_i
                row_map = note_meta_by_row.setdefault(target_row, {})
                b_on = p_off
                for bar_i, bar in enumerate(part_bars):
                    b_len = Fraction(0)
                    for n in bar['notes']:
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

        out_xml = (eval_printed._read_case_merged_by_clef(tdp, case, unroll_repeats=unroll_rep)
                   if merge_clef else eval_f1.read_case_outputs(tdp, case, unroll_repeats=unroll_rep))
        layout = case['layout']
        if layout == [['melody', 'ison']] and len(out_xml['notes']) == 2:
            layout = [['melody'], ['ison']]
        staves_xml = eval_f1.split_by_clef(out_xml['notes'], len(layout))
        actual = [eval_f1.reader_tokens(s) for s in staves_xml]
        expected = [eval_f1.truth_tokens(truth, parts) for parts in layout]
        chosen = eval_f1.match_staves(expected, actual)

        samples = []
        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        allow_fp = sid not in NO_FP_LABELS
        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_meta_by_row:
                continue
            rd_tok = actual[idx]
            row_map = note_meta_by_row[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            row_masked = masked_by_staff.get(row_i, [])
            # Strict FP purity: never label real printed notes from extra hymns, volta endings, or alignment
            # swaps as y_kind=3 (FP)! Only label isolated unmatched heads (contiguous run <= 2, no missed truth
            # note within +/-2 pair slots, and not a high-confidence in-staff classical notehead).
            row_allow_fp = allow_fp and (abs(len(rd_tok) - len(exp_tok)) <= 12) and not row_masked
            ext_run = [0] * len(pairs)
            pi_k = 0
            while pi_k < len(pairs):
                if pairs[pi_k][0] is None and pairs[pi_k][1] is not None:
                    pj_k = pi_k
                    while pj_k < len(pairs) and pairs[pj_k][0] is None and pairs[pj_k][1] is not None:
                        pj_k += 1
                    rlen = pj_k - pi_k
                    for pk in range(pi_k, pj_k):
                        ext_run[pk] = rlen
                    pi_k = pj_k
                else:
                    pi_k += 1
            for p_idx_pair, (ei, ri) in enumerate(pairs):
                if ri is None:
                    continue
                if ei is not None and row_masked and any(s0 <= exp_tok[ei][0] <= s1 for s0, s1 in row_masked):
                    continue
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                meta = row_map.get((rd_on, rd_len, rd_midi))
                if meta is None:
                    continue
                patch = page_patches[meta['p_idx']][meta['h_idx']]
                y_kind = y_dpitch = y_dot = y_flags = y_acc = -100

                if ei is None:
                    if not row_allow_fp or ext_run[p_idx_pair] >= 3:
                        continue
                    near_miss = any(
                        pairs[nb][1] is None
                        for nb in range(max(0, p_idx_pair - 2), min(len(pairs), p_idx_pair + 3))
                    )
                    if near_miss:
                        continue
                    hd_fp = meta['hd']
                    hs_fp = hd_fp.get('symnet')
                    sym_fp_p = float(hs_fp[0] + hs_fp[1] + hs_fp[2] + hs_fp[3]) if hs_fp is not None else 0.0
                    if not hd_fp.get('from_handdet') and sym_fp_p >= 0.88 and abs(float(hd_fp.get('place', 0.0))) <= 4.5:
                        continue
                    y_kind = 3
                else:
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    dm = int(exp_midi) - int(rd_midi)
                    if abs(dm) > 4:
                        continue
                    if not meta['tie']:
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
                            y_kind = 2
                            y_dot = 0

                    st_name, cur_alt, cur_oct, k_sig = meta['step'], meta['alter'], meta['octave'], meta['key']
                    k_alt = _key_alter(st_name, k_sig)
                    if dm == 0:
                        y_dpitch = 2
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
                            y_dpitch = DPITCH_VALS.index(matched_d[0])
                        elif abs(dm) == 1:
                            if matched_d and req_alt == k_alt:
                                if cur_alt != k_alt:
                                    y_dpitch = 2
                                    y_acc = 0
                                elif len(matched_d) == 1:
                                    y_dpitch = DPITCH_VALS.index(matched_d[0])
                            elif req_alt in (-1, 0, 1) and req_alt != cur_alt:
                                # Only assign y_acc > 0 when actual bare ink exists in the left accidental slot
                                # (prevents bar-carryover plain notes without a drawn accidental from poisoning acc!).
                                left_ink = float(patch[2, 22:42, 10:27].mean()) / 255.0
                                if left_ink >= 0.04:
                                    y_dpitch = 2
                                    if req_alt == 1:
                                        y_acc = 1
                                    elif req_alt == -1:
                                        y_acc = 2
                                    else:
                                        y_acc = 3 if k_alt != 0 else 0
                        elif len(matched_d) == 1:
                            y_dpitch = DPITCH_VALS.index(matched_d[0])

                is_err = int(ei is None or exp_tok[ei][1] != rd_len or exp_tok[ei][2] != rd_midi)
                samples.append((patch, y_kind, y_dpitch, y_dot, y_flags, y_acc, sp_code, is_err, sid))

        # Add hard negative rest/accidental patches (kind=3, is_err=1)
        for fp_p in hard_fp_patches:
            samples.append((fp_p, 3, -100, -100, -100, -100, sp_code, 1, sid))
        return samples


def main() -> int:
    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    clean_dir = ROOT / 'out/eval/r6_5f1_clean_dev'
    if not clean_dir.exists():
        clean_dir = ROOT / 'out/eval/r6_5f_clean_dev'
    hand_dir = ROOT / 'out/eval/h5_hand_dev'
    if not hand_dir.exists():
        hand_dir = ROOT / 'out/eval/baseline_hand_dev'
    splits = [
        ('hand_dev', ROOT / 'out/eval/hand_dev.json', hand_dir, hand_audit),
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
    n_workers = int(os.environ.get('EXTRACT_WORKERS', '12'))
    print(f'Extracting NoteNet v3 (4x64x64) patches from {len(tasks)} *_dev scores (workers={n_workers}, ZERO holdout)...', flush=True)
    all_s = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_extract_case, tasks):
            all_s.extend(res)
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

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/scorereader_v6/notenet_v3_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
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
