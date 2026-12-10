#!/usr/bin/env python3
"""Extracts clean-mask, GT-positive-mined (4, 112, W) HandDetNet v4 staff strips from *_dev splits.

Key upgrades over extract_handdet_v3_data.py:
  1. Per-channel-group background trust masks `trust_bg` of shape (N, 3):
       - col 0 (heads ch 0..2): 1 ONLY when tot_miss == 0 on this case!
       - col 1 (rests ch 3..5): 1 ONLY when rest_matched == rest_expected == rest_actual!
       - col 2 (accs  ch 6..8): 1 ONLY when tot_miss == 0 AND semitone_err == 0!
     Fixes the v3 poisoned-mask flaw where missed notes, missed cursive rests, and ~220 missed
     handwritten accidentals were actively trained as negative background (0.0).
  2. GT-aligned positive mining strictly within *_dev (ZERO holdout!):
       - Same-onset missed chord/ison notes (e.g. Kazan D4 whole-note isons under melody notes)
       - Sequential missed notes between matched neighbors (photocopy-hollowed circles, flat dashes,
         chant breves, low ledger-line notes)
       - Missed handwritten accidentals immediately left of pure-semitone-error matched notes
  3. Marks `is_hard` strips so train_handdet_v4.py upweights hard handwritten strips.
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
from scorereader import handdet as HD, music as M, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402

STRIP_H = 112
PX_PER_SP = 8.0

SKIP_ALL = {
    'wedding-service--s2',
    'orthros-doxastikon-t8--s2',
    'orthros-doxastikon-t8--s3',
}


def _pnum(p: Path) -> int:
    stem = p.name.replace('.layout.json', '')
    tail = stem.rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _midi_to_place(midi: int, clef: str, key: int) -> float | None:
    """Finds the diatonic pitch place on `clef` under `key` closest to `midi`."""
    alters = M.key_alters(key)
    mid_base = M.MIDDLE.get(clef, 34)
    best_p = None
    best_d = 99
    for pl in range(-14, 15):
        step_i = (mid_base + pl) % 7
        alt = alters.get(step_i, 0)
        _, _, _, m_val = M.pitch_of(pl, clef, alt)
        d = abs(m_val - midi)
        if d == 0:
            return float(pl)
        if d < best_d:
            best_d = d
            best_p = float(pl)
    return best_p if best_d <= 1 else None


def _expected_acc_ch(exp_midi: int, rd_midi: int, clef: str, key: int, place: float) -> int | None:
    """Infers printed accidental channel (6=sharp, 7=flat, 8=natural) for a pure +/-1 semitone error."""
    diff = int(exp_midi) - int(rd_midi)
    if abs(diff) != 1:
        return None
    alters = M.key_alters(key)
    mid_base = M.MIDDLE.get(clef, 34)
    pl_i = int(round(place))
    step_i = (mid_base + pl_i) % 7
    key_alt = alters.get(step_i, 0)
    _, _, _, nat_midi = M.pitch_of(pl_i, clef, 0)
    want_alt = int(exp_midi) - int(nat_midi)
    if want_alt == 1 and key_alt != 1:
        return 6
    if want_alt == -1 and key_alt != -1:
        return 7
    if want_alt == 0 and key_alt != 0:
        return 8
    return None


def _find_ink_blob(bare: np.ndarray, cx_est: float, cy_est: float,
                   rx: float, ry: float, sp: float,
                   bars: list[float], avoid_pts: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Finds a genuine notehead ink centroid near (cx_est, cy_est), clear of barlines and existing heads."""
    h, w = bare.shape
    x0 = max(0, int(round(cx_est - rx)))
    x1 = min(w, int(round(cx_est + rx)) + 1)
    y0 = max(0, int(round(cy_est - ry)))
    y1 = min(h, int(round(cy_est + ry)) + 1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    win = (bare[y0:y1, x0:x1] > 0).astype(np.uint8)
    # Mask out barline columns inside window
    for bx in bars:
        bxl = int(round(bx - 0.25 * sp)) - x0
        bxr = int(round(bx + 0.25 * sp)) - x0 + 1
        if bxr > 0 and bxl < win.shape[1]:
            win[:, max(0, bxl):min(win.shape[1], bxr)] = 0
    if int(win.sum()) < max(6, int(round(0.14 * sp * sp))):
        return None
    # Prefer connected component closest to (cx_est, cy_est)
    nc, _, stats, cents = cv2.connectedComponentsWithStats(win, connectivity=8)
    best = None
    best_d = 1e9
    for k in range(1, nc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw_c = int(stats[k, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < max(5, int(round(0.10 * sp * sp))):
            continue
        # Reject pure thin vertical stem slivers
        if bw_c < 0.30 * sp and bh_c > 1.8 * sp:
            continue
        gx = x0 + float(cents[k][0])
        gy = y0 + float(cents[k][1])
        if abs(gy - cy_est) > 0.62 * sp:
            continue
        if any(abs(gx - ax) <= 0.55 * sp and abs(gy - ay) <= 0.55 * sp for ax, ay in avoid_pts):
            continue
        d = abs(gx - cx_est) + 1.5 * abs(gy - cy_est)
        if d < best_d:
            best_d = d
            best = (gx, gy)
    if best is not None:
        return best
    # Fallback: check local sub-box around (cx_est, cy_est) for hollow oval whose thin rim fragmented
    sx0 = max(0, int(round(cx_est - 0.55 * sp)))
    sx1 = min(w, int(round(cx_est + 0.55 * sp)) + 1)
    sy0 = max(0, int(round(cy_est - 0.55 * sp)))
    sy1 = min(h, int(round(cy_est + 0.55 * sp)) + 1)
    swin = (bare[sy0:sy1, sx0:sx1] > 0)
    if int(swin.sum()) >= max(6, int(round(0.16 * sp * sp))):
        ys_s, xs_s = np.nonzero(swin)
        gx = sx0 + float(xs_s.mean())
        gy = sy0 + float(ys_s.mean())
        if not any(abs(gx - ax) <= 0.55 * sp and abs(gy - ay) <= 0.55 * sp for ax, ay in avoid_pts):
            if not any(abs(gx - bx) <= 0.30 * sp for bx in bars):
                return (gx, gy)
    return None


def _find_acc_blob(bare: np.ndarray, head_cx: float, head_cy: float, sp: float,
                   bars: list[float], avoid_heads: list[tuple[float, float]]) -> tuple[float, float] | None:
    """Finds an unlabeled handwritten accidental immediately left of (head_cx, head_cy)."""
    h, w = bare.shape
    x0 = max(0, int(round(head_cx - 2.35 * sp)))
    x1 = min(w, int(round(head_cx - 0.48 * sp)) + 1)
    y0 = max(0, int(round(head_cy - 1.35 * sp)))
    y1 = min(h, int(round(head_cy + 1.35 * sp)) + 1)
    if x1 - x0 < 4 or y1 - y0 < 6:
        return None
    win = (bare[y0:y1, x0:x1] > 0).astype(np.uint8)
    for bx in bars:
        bxl = int(round(bx - 0.25 * sp)) - x0
        bxr = int(round(bx + 0.25 * sp)) - x0 + 1
        if bxr > 0 and bxl < win.shape[1]:
            win[:, max(0, bxl):min(win.shape[1], bxr)] = 0
    # Close over staff lines vertically
    win = cv2.morphologyEx(win, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    nc, _, stats, cents = cv2.connectedComponentsWithStats(win, connectivity=8)
    best = None
    best_score = -1e9
    for k in range(1, nc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        bw_c = int(stats[k, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[k, cv2.CC_STAT_HEIGHT])
        if area < max(8, int(round(0.18 * sp * sp))) or bh_c < int(round(0.90 * sp)) or bw_c < int(round(0.28 * sp)):
            continue
        if bw_c > int(round(1.60 * sp)) or bh_c > int(round(3.60 * sp)):
            continue
        gx = x0 + float(cents[k][0])
        gy = y0 + float(cents[k][1])
        if abs(gy - head_cy) > 1.05 * sp:
            continue
        if any(abs(gx - ax) <= 0.60 * sp and abs(gy - ay) <= 0.65 * sp for ax, ay in avoid_heads):
            continue
        # Prefer closest accidental to head_cx
        sc = -(head_cx - gx) - 0.8 * abs(gy - head_cy)
        if sc > best_score:
            best_score = sc
            best = (gx, gy)
    return best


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
            sc_case = eval_printed.score_case_audited(tdp, case, truth, None, score_lyrics=False)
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

        note_loc: dict[int, dict[tuple, tuple[int, int, float, float, bool, dict | None, float]]] = {}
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
                        ne = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                        if ne > b_len:
                            b_len = ne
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
                                    best = (si, float(hd['cx']), float(hd['cy']))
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
                                        best = (si, float(hd['cx']), float(hd['cy']))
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
                        k_tok = (g_on, g_len, n_midi)
                        pl_val = float(best_hd.get('place', 0.0)) if best_hd is not None else float(n.get('place') or 0.0)
                        if k_tok not in rmap:
                            rmap[k_tok] = (p_idx, best[0], best[1], best[2],
                                           bool(n.get('tie_start') or n.get('tie_stop')), matched_sign, pl_val)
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

        pos_by_staff: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
        seen_signs: set[tuple[int, int, int, int]] = set()
        tot_exp = tot_miss = mined_heads = mined_accs = 0
        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_loc:
                continue
            rd_tok = actual[idx]
            rmap = note_loc[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            tot_exp += len(exp_tok)

            # Build per-pair matched locations for GT-aligned positive mining
            pair_locs: list[tuple[int, int, float, float, Fraction] | None] = []
            onset_anchors: dict[Fraction, list[tuple[int, int, float, float]]] = {}
            for ei, ri in pairs:
                loc_entry = None
                if ei is not None and ri is None:
                    tot_miss += 1
                elif ei is not None and ri is not None:
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                    loc = rmap.get((rd_on, rd_len, rd_midi))
                    if loc is not None and abs(int(exp_midi) - int(rd_midi)) <= 4:
                        p_idx, st_i, cx, cy, is_tie, m_sign, pl_val = loc
                        if is_tie:
                            ch = 0 if rd_len < 2 else (1 if rd_len < 4 else 2)
                        else:
                            ch = 0 if exp_len < 2 else (1 if exp_len < 4 else 2)
                        pos_by_staff.setdefault((p_idx, st_i), []).append((cx, cy, ch))
                        loc_entry = (p_idx, st_i, cx, cy, exp_on)
                        onset_anchors.setdefault(exp_on, []).append((p_idx, st_i, cx, cy))

                        if m_sign is not None and int(exp_midi) == int(rd_midi):
                            sx_c, sy_c, sg_v = m_sign
                            ach = 6 if sg_v == 1 else (7 if sg_v == -1 else 8)
                            sk_key = (p_idx, st_i, int(round(sx_c / 4.0)), int(round(sy_c / 4.0)))
                            if sk_key not in seen_signs:
                                seen_signs.add(sk_key)
                                pos_by_staff.setdefault((p_idx, st_i), []).append((sx_c, sy_c, ach))
                        elif m_sign is None and abs(int(exp_midi) - int(rd_midi)) == 1 and split_name == 'hand_dev':
                            # GT-aligned missed handwritten accidental mining!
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

            # GT-aligned missed head mining on hand_dev & thick_dev!
            if split_name in ('hand_dev', 'thick_dev'):
                n_p = len(pairs)
                for pi, (ei, ri) in enumerate(pairs):
                    if ei is None or ri is not None:
                        continue
                    exp_on, exp_len, exp_midi = exp_tok[ei]
                    ch_m = 0 if exp_len < 2 else (1 if exp_len < 4 else 2)
                    # Case 1: Same-onset vertical anchor (e.g. D4 whole-note ison under G4 melody!)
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
                            blob = _find_ink_blob(L_m['bare'], acx, y_gt, 0.75 * sp_m, 0.65 * sp_m, sp_m,
                                                  p_out_m['bars'].get(st_i, []), avoid)
                            if blob is not None:
                                pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                                mined_heads += 1
                                break
                        continue
                    # Case 2: Sequential missed note between two matched neighbors on the SAME (p_idx, st_i)
                    prev_loc = next((pair_locs[j] for j in range(pi - 1, max(-1, pi - 6), -1) if pair_locs[j] is not None), None)
                    next_loc = next((pair_locs[j] for j in range(pi + 1, min(n_p, pi + 6)) if pair_locs[j] is not None), None)
                    if prev_loc is None or next_loc is None:
                        continue
                    if prev_loc[0] != next_loc[0] or prev_loc[1] != next_loc[1]:
                        continue
                    p_idx, st_i, xl, _, on_l = prev_loc
                    _, _, xr, _, on_r = next_loc
                    if xr <= xl + 0.8 * 20.0 or on_r <= on_l or not (on_l < exp_on < on_r):
                        continue
                    p_out_m, L_m, _ = page_outs[p_idx]
                    if L_m is None or st_i >= len(L_m['staves']):
                        continue
                    st_m = L_m['staves'][st_i]
                    sp_m = float(st_m.get('space') or L_m['space'])
                    if xr - xl > 18.0 * sp_m:
                        continue
                    pl_gt = _midi_to_place(int(exp_midi), p_out_m['clefs'][st_i], p_out_m['staff_keys'][st_i])
                    if pl_gt is None:
                        continue
                    y_gt = float(st_m['rows'][2]) - 0.5 * sp_m * pl_gt
                    frac = float(exp_on - on_l) / float(on_r - on_l)
                    x_est = xl + (xr - xl) * frac
                    rx_s = min(2.2 * sp_m, max(0.85 * sp_m, 0.45 * (xr - xl)))
                    avoid = [(px, py) for px, py, pc in pos_by_staff.get((p_idx, st_i), ()) if pc <= 2]
                    blob = _find_ink_blob(L_m['bare'], x_est, y_gt, rx_s, 0.65 * sp_m, sp_m,
                                          p_out_m['bars'].get(st_i, []), avoid)
                    if blob is not None and xl + 0.5 * sp_m <= blob[0] <= xr - 0.5 * sp_m:
                        pos_by_staff.setdefault((p_idx, st_i), []).append((blob[0], blob[1], ch_m))
                        mined_heads += 1

        # Add strictly verified detected rests (only when case rest precision is 100%)
        if rest_prec_ok:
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

        # STRICT per-channel-group background trust masks: NEVER train missed heads/rests/accs as 0.0!
        trust_head_bg = int(tot_miss == 0 and tot_exp > 0)
        trust_rest_bg = int(rest_all_ok)
        trust_acc_bg = int(tot_miss == 0 and semitone_errs == 0 and tot_exp > 0)
        trust_vec = np.array([trust_head_bg, trust_rest_bg, trust_acc_bg], dtype=np.uint8)
        is_hard = int(split_name == 'hand_dev' and (tot_miss >= 2 or semitone_errs >= 2 or not rest_all_ok))

        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        records = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None:
                continue
            for st_i in range(len(L['staves'])):
                pts_page = pos_by_staff.get((p_idx, st_i), [])
                if not pts_page:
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
                if not pts_strip:
                    continue
                records.append((
                    strip,
                    np.array(pts_strip, dtype=np.float32),
                    trust_vec,
                    sp_code,
                    is_hard,
                    sid,
                    mined_heads,
                    mined_accs,
                ))
        return records


def main() -> int:
    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    clean_dir = ROOT / 'out/eval/r6_5f1_clean_dev'
    if not clean_dir.exists():
        clean_dir = ROOT / 'out/eval/r6_5f_clean_dev'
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
    print(f'Extracting clean-mask HandDetNet v4 (4x{STRIP_H}xW, 9ch) strips from {len(tasks)} *_dev scores (ZERO holdout)...', flush=True)
    recs = []
    tot_mh = tot_ma = 0
    seen_case_m = set()
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(_extract_case, tasks):
            recs.extend(r)
            if r:
                cid = r[0][5]
                if cid not in seen_case_m:
                    seen_case_m.add(cid)
                    tot_mh += r[0][6]
                    tot_ma += r[0][7]
    flat = np.concatenate([r[0] for r in recs], axis=2)  # (4, 112, sum_W)
    widths = np.array([r[0].shape[2] for r in recs], dtype=np.int32)
    pts_flat = np.concatenate([r[1] for r in recs], axis=0)
    pts_cnts = np.array([len(r[1]) for r in recs], dtype=np.int32)
    trust_bg = np.stack([r[2] for r in recs], axis=0).astype(np.uint8)  # (N, 3)
    split_id = np.array([r[3] for r in recs], dtype=np.uint8)
    is_hard = np.array([r[4] for r in recs], dtype=np.uint8)
    sids = np.array([r[5] for r in recs], dtype=object)

    out_path = Path('/tmp/scorereader_v6/handdet_v4_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path, flat=flat, widths=widths, pts_flat=pts_flat, pts_cnts=pts_cnts,
        trust_bg=trust_bg, split_id=split_id, is_hard=is_hard, sids=sids,
    )
    vals, cnts = np.unique(pts_flat[:, 2].astype(int), return_counts=True)
    print(f'Saved {len(recs)} strips ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | hard={is_hard.sum()}')
    print(f'  Per-group trust_bg: head={trust_bg[:,0].sum()}/{len(recs)}, rest={trust_bg[:,1].sum()}/{len(recs)}, acc={trust_bg[:,2].sum()}/{len(recs)}')
    print(f'  GT-aligned mined positives: +{tot_mh} missed heads, +{tot_ma} missed accidentals')
    print(f'  Channel counts: {dict(zip(vals.tolist(), cnts.tolist()))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
