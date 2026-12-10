#!/usr/bin/env python3
"""Extracts exact ground-truth pairwise tie patches (4 x 48 x 96) strictly from *_dev splits.

Labels every candidate same-pitch adjacent pair `(one, two)` using exact rhythm-sum verification
against audited MusicXML ground truth:
  - TP tie (`y_tie=1, is_err=0`): classical tied pair whose merged length matches truth exactly.
  - FP tie (`y_tie=0, is_err=1`): classical tied pair that merged two separate truth notes (`L1`, `L2`).
  - TN pair (`y_tie=0, is_err=0`): untied pair where both `one` and `two` match separate truth notes.
  - FN missed tie (`y_tie=1, is_err=1`): untied pair where one head aligns to a truth note of length
    `L1 + L2` (or 3-note chain sum) and the partner head is an unmatched extra (`ei is None`)!

Always runs with SCOREREADER_TIENET=off so labels reflect true pre-TieNet classical behavior.
STRICT HOLDOUT GUARD: Uses ONLY out/eval/{hand,clean,thick}_dev.json. Zero holdout splits.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

os.environ['SCOREREADER_TIENET'] = 'off'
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
from scorereader import reader, tienet as TN, ties as Tmod  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402
from tools.extract_handdet_v6_data import SKIP_ALL, _in_spans, _pnum  # noqa: E402


def _enumerate_candidates(layers: dict, heads: list[dict], graces: list[dict] | None = None) -> list[tuple[dict, dict, bool]]:
    """Exact same-pitch candidate pair enumerator matching scorereader/ties.py:read_ties()."""
    space = float(layers['space'])
    cands: list[tuple[dict, dict, bool]] = []
    for staff in sorted({int(head['staff']) for head in heads}):
        own = sorted((head for head in heads if int(head['staff']) == staff), key=lambda head: head['cx'])
        voices: dict[int, set[str]] = {}
        for one in own:
            voices[id(one)] = {stem['direction'] for stem in (one.get('stems') or ())}
            if Tmod.TIE_PARTNER and not one.get('stems'):
                beside = [
                    (abs(other['cx'] - one['cx']), other)
                    for other in own
                    if len({stem['direction'] for stem in (other.get('stems') or ())}) == 1
                    and (
                        abs(other['cx'] - one['cx']) <= Tmod.TIE_PARTNER[0] * space
                        or (
                            abs(round(other['place']) - round(one['place'])) <= 1
                            and abs(other['cx'] - one['cx']) <= (Tmod.TIE_PARTNER[1] + (0.85 if other.get('dot') else 0.0)) * space
                        )
                    )
                ]
                if beside:
                    partner = min(beside, key=lambda item: item[0])[1]
                    voices[id(one)] = {'down' if partner['stems'][0]['direction'] == 'up' else 'up'}
        for number, one in enumerate(own):
            place = round(one['place'])
            ways = voices[id(one)]
            two = None
            for other in own[number + 1:]:
                if other['x0'] - one['x1'] > Tmod.TIE_FAR * space:
                    break
                if other['x0'] - one['x1'] < 0.5 * space:
                    continue
                if round(other['place']) == place:
                    two = other
                    break
                if Tmod.TIE_COLUMN and any(
                    round(head['place']) == place and abs(head['cx'] - other['cx']) <= Tmod.TIE_COLUMN * space
                    and (
                        voices[id(head)] == voices[id(other)]
                        or abs(round(other['place']) - place) <= 1
                        or (Tmod.TIE_SHARED and voices[id(other)] and voices[id(other)] < voices[id(head)])
                    )
                    for head in own[number + 1:] if head is not other
                ):
                    continue
                theirs = voices[id(other)]
                if (ways & theirs) or (not ways and not theirs) or (
                    (not ways or not theirs) and abs((round(other['place']) if Tmod.TIE_ROUND else other['place']) - place) < 2
                ):
                    break
            if two is None:
                continue
            if graces and any(int(g['staff']) == staff and one['x1'] < g['cx'] < two['x0'] for g in graces):
                continue
            if Tmod._explicit_sign_conflict(one, two):
                continue
            c_tied = bool(one.get('tie_start') and two.get('tie_stop'))
            cands.append((one, two, c_tied))
    return cands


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

    masked_by_staff: dict[int, list[tuple[Fraction, Fraction]]] = {}
    if audit_rule:
        for key_sp in ('damaged_spans', 'divisi_spans', 'damaged_beat_spans', 'unencoded_divisi_spans'):
            for sp_item in (audit_rule.get(key_sp) or ()):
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
            tx = tdp / p_xml.name
            tx.write_text(p_out['musicxml'], encoding='utf-8')
            page_offsets.append(cur_off)
            try:
                cur_off += eval_f1.read_musicxml(tx, unroll_repeats=unroll_rep)['length']
            except Exception:
                pass

        # Map every head (p_idx, id(hd)) -> (target_row, g_on, g_len, midi, tie_start, tie_stop)
        head_meta: dict[tuple[int, int], tuple[int, Fraction, Fraction, int, bool, bool]] = {}
        page_cands: list[list[tuple[dict, dict, bool]]] = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not L.get('ocr_heads') or not p_out.get('parts'):
                page_cands.append([])
                continue
            hds = L['ocr_heads']
            page_cands.append(_enumerate_candidates(L, hds, graces=p_out.get('graces')))
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            by_st: dict[int, list[dict]] = {}
            for hd in hds:
                by_st.setdefault(int(hd['staff']), []).append(hd)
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
                b_on = p_off
                for bar_i, bar in enumerate(part_bars):
                    b_len = Fraction(0)
                    for n in (*(bar.get('notes') or ()), *(bar.get('rests') or ())):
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
                        best_hd = None
                        best_d = 1e9
                        if dn_m is not None:
                            si = int(dn_m['staff'])
                            ny = float((dn_m.get('mark') or {}).get('y', -1e9))
                            for hd in by_st.get(si, ()):
                                d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                if d < best_d:
                                    best_d = d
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
                                        best_hd = hd
                        if best_hd is None or best_d > 1.5 * sp:
                            continue
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        key_h = (p_idx, id(best_hd))
                        if key_h not in head_meta:
                            head_meta[key_h] = (target_row, g_on, g_len, n_midi,
                                                bool(n.get('tie_start')), bool(n.get('tie_stop')))
                    b_on += b_len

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

        # Build per-actual-row alignment lookup
        row_align: dict[int, tuple[list, list, list, dict[int, tuple[int, int | None]], list[tuple[Fraction, Fraction, int]]]] = {}
        for row_i, exp_tok in enumerate(expected):
            idx = chosen[row_i]
            if idx is None:
                continue
            rd_tok = actual[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            by_ri: dict[int, tuple[int, int | None]] = {}
            for p_k, (ei, ri) in enumerate(pairs):
                if ri is not None:
                    by_ri[ri] = (p_k, ei)
            row_align[idx] = (exp_tok, rd_tok, pairs, by_ri, masked_by_staff.get(row_i, []))

        def _find_rd_idx(rd_tok: list, g_on: Fraction, midi: int) -> int | None:
            for ri, (ron, rlen, rmid, _) in enumerate(rd_tok):
                if int(rmid) == midi and ron <= g_on < ron + rlen:
                    return ri
            return None

        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        samples = []
        for p_idx, ((p_out, L, _), cands) in enumerate(zip(page_outs, page_cands)):
            if L is None or not cands:
                continue
            labeled_pairs: list[tuple[dict, dict]] = []
            labeled_meta: list[tuple[int, int, int]] = []  # (y_tie, is_err, c_tied)
            for one, two, c_tied in cands:
                m1 = head_meta.get((p_idx, id(one)))
                m2 = head_meta.get((p_idx, id(two)))
                if m1 is None or m2 is None:
                    continue
                row1, on1, len1, mid1, _, _ = m1
                row2, on2, len2, mid2, _, _ = m2
                if row1 != row2 or mid1 != mid2 or row1 not in row_align:
                    continue
                exp_tok, rd_tok, pairs, by_ri, row_masked = row_align[row1]
                if row_masked and (_in_spans(on1, row_masked) or _in_spans(on2, row_masked)):
                    continue

                y_tie = -1
                is_err = 0
                if c_tied:
                    ri = _find_rd_idx(rd_tok, on1, mid1)
                    if ri is None or ri not in by_ri:
                        continue
                    ron, rlen, _, _ = rd_tok[ri]
                    if not (ron <= on2 < ron + rlen):
                        continue
                    p_k, ei = by_ri[ri]
                    if ei is None:
                        continue
                    _, elen, emid = exp_tok[ei]
                    if int(emid) != mid1:
                        continue
                    if elen == rlen:
                        y_tie, is_err = 1, 0
                    elif (elen == len1 or elen < rlen) and split_name != 'thick_dev' and not read_m_range:
                        # Check for an immediately-following unmatched truth note of the same pitch
                        # showing classical tie falsely merged two separate notes!
                        for nb in range(p_k + 1, min(len(pairs), p_k + 5)):
                            ei2, ri2 = pairs[nb]
                            if ei2 is not None and ri2 is None:
                                _, elen2, emid2 = exp_tok[ei2]
                                if int(emid2) == mid1 and (elen + elen2 == rlen or (elen == len1 and elen2 == len2)):
                                    y_tie, is_err = 0, 1
                                    break
                else:
                    ri1 = _find_rd_idx(rd_tok, on1, mid1)
                    ri2 = _find_rd_idx(rd_tok, on2, mid2)
                    if ri1 is None or ri2 is None or ri1 == ri2:
                        continue
                    if ri1 not in by_ri or ri2 not in by_ri:
                        continue
                    p1, ei1 = by_ri[ri1]
                    p2, ei2 = by_ri[ri2]
                    rlen1 = rd_tok[ri1][1]
                    rlen2 = rd_tok[ri2][1]
                    if ei1 is not None and ei2 is not None and ei1 != ei2:
                        _, elen1, emid1 = exp_tok[ei1]
                        _, elen2, emid2 = exp_tok[ei2]
                        if int(emid1) == mid1 and int(emid2) == mid2:
                            if elen1 == rlen1 and elen2 == rlen2:
                                # Verify no unmatched extra of same pitch in the immediate run (e.g. EXP=[2,4] vs RD=[2,2,2])
                                has_run_ext = False
                                for nb in range(max(0, p1 - 2), min(len(pairs), p2 + 3)):
                                    e_nb, r_nb = pairs[nb]
                                    if e_nb is None and r_nb is not None and int(rd_tok[r_nb][2]) == mid1:
                                        has_run_ext = True
                                        break
                                if not has_run_ext:
                                    y_tie, is_err = 0, 0
                            elif elen1 == rlen1 + rlen2 and elen2 == rlen2:
                                # Cadence tie followed by same-pitch note (e.g. EXP=[4,2] vs RD=[2,2,2]):
                                # align_notes paired ri2->ei2 and pushed the unmatched extra to ri3!
                                for nb in range(p2 + 1, min(len(pairs), p2 + 5)):
                                    e_nb, r_nb = pairs[nb]
                                    if e_nb is None and r_nb is not None and int(rd_tok[r_nb][2]) == mid1:
                                        y_tie, is_err = 1, 1
                                        break
                    elif ei1 is not None and ei2 is None:
                        _, elen1, emid1 = exp_tok[ei1]
                        if int(emid1) == mid1:
                            if elen1 == rlen1 + rlen2:
                                y_tie, is_err = 1, 1
                            elif elen1 > rlen1 + rlen2:
                                extra_sum = rlen1 + rlen2
                                for nb in range(p2 + 1, min(len(pairs), p2 + 4)):
                                    e_nb, r_nb = pairs[nb]
                                    if e_nb is None and r_nb is not None and int(rd_tok[r_nb][2]) == mid1:
                                        extra_sum += rd_tok[r_nb][1]
                                        if extra_sum == elen1:
                                            y_tie, is_err = 1, 1
                                            break
                    elif ei1 is None and ei2 is not None:
                        _, elen2, emid2 = exp_tok[ei2]
                        if int(emid2) == mid2:
                            if elen2 == rlen1 + rlen2:
                                y_tie, is_err = 1, 1
                            elif elen2 > rlen1 + rlen2:
                                extra_sum = rlen1 + rlen2
                                for nb in range(max(0, p1 - 3), p1):
                                    e_nb, r_nb = pairs[nb]
                                    if e_nb is None and r_nb is not None and int(rd_tok[r_nb][2]) == mid2:
                                        extra_sum += rd_tok[r_nb][1]
                                        if extra_sum == elen2:
                                            y_tie, is_err = 1, 1
                                            break

                if y_tie >= 0:
                    labeled_pairs.append((one, two))
                    labeled_meta.append((y_tie, is_err, int(c_tied)))

            if labeled_pairs:
                patches = TN.extract_pair_patches(L, labeled_pairs)
                for j, (yt, ie, ct) in enumerate(labeled_meta):
                    samples.append((patches[j], yt, ie, ct, sp_code, sid))
        return samples


def main() -> int:
    clean_audit = json.loads((ROOT / 'bench/clean_printed_audit.json').read_text(encoding='utf-8'))['cases']
    hand_audit = json.loads((ROOT / 'bench/hand_printed_audit.json').read_text(encoding='utf-8'))['cases']
    clean_dir = ROOT / 'out/eval/r6_5f1_clean_dev'
    if not clean_dir.exists():
        clean_dir = ROOT / 'out/eval/r6_5f_clean_dev'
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
            tp = td / f"{c['id']}.json"
            if tp.exists():
                tasks.append((sp_name, c, str(res_dir), str(tp), aud_map.get(c['id'])))

    n_workers = int(os.environ.get('EXTRACT_WORKERS', '12'))
    print(f'Extracting TieNet (4x48x96) pair patches from {len(tasks)} *_dev scores (workers={n_workers}, ZERO holdout)...', flush=True)
    all_s = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_extract_case, tasks):
            all_s.extend(res)

    patches = np.stack([s[0] for s in all_s], axis=0)
    y_tie = np.array([s[1] for s in all_s], dtype=np.uint8)
    is_err = np.array([s[2] for s in all_s], dtype=np.uint8)
    c_tied = np.array([s[3] for s in all_s], dtype=np.uint8)
    split_id = np.array([s[4] for s in all_s], dtype=np.uint8)
    sids = np.array([s[5] for s in all_s], dtype=object)

    # Mine real deployed TieNet v2 model hard negatives (y=0, p_tie>=0.25) and hard positives (y=1, p_tie<=0.70)
    # so training has balanced FP + FN error mining instead of FN-only!
    prev_env = os.environ.pop('SCOREREADER_TIENET', None)
    try:
        w_tie = TN.load_weights()
    finally:
        if prev_env is not None:
            os.environ['SCOREREADER_TIENET'] = prev_env
    model_fp_mined = model_fn_mined = 0
    if w_tie is not None and len(patches) > 0:
        w_mine = w_tie['_ensemble'][-1] if (isinstance(w_tie, dict) and '_ensemble' in w_tie) else w_tie
        p_tie_all = np.zeros(len(patches), dtype=np.float32)
        for i0 in range(0, len(patches), 256):
            lg = TN.forward_logits(patches[i0:i0 + 256], w_mine)
            lg = lg - lg.max(axis=1, keepdims=True)
            ex_l = np.exp(lg)
            p_tie_all[i0:i0 + 256] = ex_l[:, 1] / np.maximum(1e-9, ex_l.sum(axis=1))
        m_fp = (y_tie == 0) & (p_tie_all >= 0.25)
        m_fn = (y_tie == 1) & (p_tie_all <= 0.85)
        model_fp_mined = int((m_fp & (is_err == 0)).sum())
        model_fn_mined = int((m_fn & (is_err == 0)).sum())
        is_err = np.where(m_fp | m_fn, 1, is_err).astype(np.uint8)

    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/tmp/scorereader_v7/tienet_v4_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        patches=patches, y_tie=y_tie, is_err=is_err, c_tied=c_tied, split_id=split_id, sids=sids,
    )
    tp = int(((y_tie == 1) & (is_err == 0)).sum())
    tn = int(((y_tie == 0) & (is_err == 0)).sum())
    fn = int(((y_tie == 1) & (is_err == 1)).sum())
    fp = int(((y_tie == 0) & (is_err == 1)).sum())
    print(f'Saved {len(all_s)} tie pairs ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()}')
    print(f'  Balanced confusion: TP={tp}, TN={tn}, hard_FN={fn} (+{model_fn_mined} model), hard_FP={fp} (+{model_fp_mined} model)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
