#!/usr/bin/env python3
"""Extracts normalized (4, 112, W) HandDetNet v3 staff strips and verified 9-channel targets from *_dev splits.

Upgrades over v2 (4x96xW, 6ch):
  - H=112 (14.0 staff spaces vertically, rows[0..4] at y=40,48,56,64,72 -> +/-5.0 spaces outside staff!)
    covering ALL high-Tenor ledger notes (E4/F4/G4 on Bass, place=+8..+10) and high-Tenor rests!
  - 9 positive channels:
      0=filled, 1=hollow_half, 2=whole,
      3=q_rest, 4=e_rest, 5=b_rest,
      6=sharp, 7=flat, 8=natural
  - Rests and accidentals are strictly filtered against truth so false positives are never reinforced.
  - Uses ONLY clean_dev, hand_dev, and thick_dev (strictly ZERO holdout splits!).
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
from scorereader import handdet as HD, reader  # noqa: E402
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

        # Score rests on this case so we only include rest labels when precision is clean!
        try:
            sc_case = eval_printed.score_case_audited(tdp, case, truth, None, score_lyrics=False)
            rs_info = sc_case.get('rests', {})
            rest_prec_ok = (rs_info.get('actual', 0) > 0 and rs_info.get('matched', 0) == rs_info.get('actual', 0))
        except Exception:
            rest_prec_ok = False

        # Build note_loc + accidental sign lookup per (p_idx, staff)
        note_loc: dict[int, dict[tuple, tuple[int, int, float, float, bool, dict | None]]] = {}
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
                        # Find printed accidental sign immediately left of this head if present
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
                        if k_tok not in rmap:
                            rmap[k_tok] = (p_idx, best[0], best[1], best[2],
                                           bool(n.get('tie_start') or n.get('tie_stop')), matched_sign)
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
        tot_exp = tot_miss = 0
        for row_i, (parts, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_loc:
                continue
            rd_tok = actual[idx]
            rmap = note_loc[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            tot_exp += len(exp_tok)
            for ei, ri in pairs:
                if ei is not None and ri is None:
                    tot_miss += 1
                    continue
                if ei is None or ri is None:
                    continue
                exp_on, exp_len, exp_midi = exp_tok[ei]
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                if abs(int(exp_midi) - int(rd_midi)) > 4:
                    continue
                loc = rmap.get((rd_on, rd_len, rd_midi))
                if loc is None:
                    continue
                p_idx, st_i, cx, cy, is_tie, m_sign = loc
                if is_tie:
                    ch = 0 if rd_len < 2 else (1 if rd_len < 4 else 2)
                else:
                    if exp_len < 2:
                        ch = 0
                    elif exp_len < 4:
                        ch = 1
                    else:
                        ch = 2
                pos_by_staff.setdefault((p_idx, st_i), []).append((cx, cy, ch))
                # Only trust accidental sign label when exact MIDI matched truth!
                if m_sign is not None and int(exp_midi) == int(rd_midi):
                    sx_c, sy_c, sg_v = m_sign
                    ach = 6 if sg_v == 1 else (7 if sg_v == -1 else 8)
                    sk_key = (p_idx, st_i, int(round(sx_c / 4.0)), int(round(sy_c / 4.0)))
                    if sk_key not in seen_signs:
                        seen_signs.add(sk_key)
                        pos_by_staff.setdefault((p_idx, st_i), []).append((sx_c, sy_c, ach))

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

        recall = (tot_exp - tot_miss) / max(1, tot_exp)
        trust_bg = int(recall >= 0.965 and (rest_prec_ok or rs_info.get('expected', 0) == 0))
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
                    trust_bg,
                    sp_code,
                    sid,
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
    print(f'Extracting HandDetNet v3 (4x{STRIP_H}xW, 9ch) staff strips from {len(tasks)} *_dev scores (ZERO holdout)...', flush=True)
    recs = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for r in ex.map(_extract_case, tasks):
            recs.extend(r)
    flat = np.concatenate([r[0] for r in recs], axis=2)  # (4, 112, sum_W)
    widths = np.array([r[0].shape[2] for r in recs], dtype=np.int32)
    pts_flat = np.concatenate([r[1] for r in recs], axis=0)
    pts_cnts = np.array([len(r[1]) for r in recs], dtype=np.int32)
    trust_bg = np.array([r[2] for r in recs], dtype=np.uint8)
    split_id = np.array([r[3] for r in recs], dtype=np.uint8)
    sids = np.array([r[4] for r in recs], dtype=object)

    out_path = Path('/tmp/scorereader_v6/handdet_v3_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path, flat=flat, widths=widths, pts_flat=pts_flat, pts_cnts=pts_cnts,
        trust_bg=trust_bg, split_id=split_id, sids=sids,
    )
    vals, cnts = np.unique(pts_flat[:, 2].astype(int), return_counts=True)
    print(f'Saved {len(recs)} strips ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | trust_bg={trust_bg.sum()}/{len(recs)}')
    print(f'  Channel counts: {dict(zip(vals.tolist(), cnts.tolist()))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
