#!/usr/bin/env python3
"""Extracts aligned (3 x 48 x 64) StemNet v2 training patches strictly from *_dev splits.

Uses ONLY:
  - out/eval/hand_dev.json  (out/eval/h5_hand_dev)
  - out/eval/clean_dev.json (out/eval/r6_5f1_clean_dev or r6_5f_clean_dev)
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
from scorereader import reader  # noqa: E402
from scorereader.classify import extract_stem_patch_v2, page_levels  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402

PATCH_H = 48
PATCH_W = 64

SKIP_ALL = {
    'wedding-service--s2',
    'orthros-doxastikon-t8--s2',
    'orthros-doxastikon-t8--s3',
}


def _pnum(p: Path) -> int:
    stem = p.name.replace('.layout.json', '')
    tail = stem.rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _extract_case(args: tuple) -> list[tuple]:
    cv2.setNumThreads(1)
    split_name, case_raw, res_dir_str, truth_path_str, audit_rule = args
    sid = case_raw['id']
    if sid in SKIP_ALL:
        return []
    res_dir = Path(res_dir_str)
    truth_raw = json.loads(Path(truth_path_str).read_text(encoding='utf-8'))
    if audit_rule:
        case, truth = eval_printed._apply_audit(case_raw, truth_raw, audit_rule)
    else:
        case, truth = case_raw, truth_raw
    unroll_rep = bool((audit_rule or {}).get('unroll_repeats', False))
    merge_clef = bool((audit_rule or {}).get('merge_by_clef', False))

    lps = sorted(res_dir.glob(f'{sid}-p*.layout.json'), key=_pnum)
    if case.get('pages'):
        want = set(int(p) for p in case['pages'])
        lps = [lp for lp in lps if _pnum(lp) in want]
    if not lps:
        return []

    imgs_places = []
    layers_list = []
    starts_all = []
    for lp in lps:
        pp = lp.with_name(lp.name.replace('.layout.json', '.clean.png'))
        if not pp.exists():
            continue
        img = cv2.imread(str(pp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        places = json.loads(lp.read_text(encoding='utf-8')).get('clean_page') or []
        imgs_places.append((img, places, lp.name.replace('.layout.json', '')))
        if places:
            L = read_layers(img, places)
            L['words'] = word_bands(L)
            st = reader.page_starts(img, places, layers=L)
            starts_all.append(st)
            layers_list.append(L)
        else:
            starts_all.append([])
            layers_list.append(None)
    if not imgs_places:
        return []

    k_hymn = hymn_key(starts_all) if len(starts_all) >= 2 else None
    key_before = None
    clefs_before = None
    ties_before = None
    meter_before = None
    page_outs = []
    for (img, places, pstem), L in zip(imgs_places, layers_list):
        if L is None:
            page_outs.append(({}, None, pstem))
            continue
        out = reader.read_page(
            img, places, title=sid,
            key_before=key_before, clefs_before=clefs_before,
            key_hymn=k_hymn, ties_before=ties_before,
            layers=L, meter_before=meter_before,
        )
        page_outs.append((out, L, pstem))
        if out.get('staves'):
            key_before = out.get('key', key_before)
            if out.get('clefs'):
                w = max((s['number'] for s in out['layers']['staves']), default=0) + 1
                clefs_before = [out['clefs'][i] for i in range(min(w, len(out['clefs'])))]
            ties_before = out.get('ties_out') or None
            if out.get('meter'):
                meter_before = out['meter']

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for p_out, _, pstem in page_outs:
            if p_out.get('musicxml'):
                (tdp / f'{pstem}.musicxml').write_text(p_out['musicxml'], encoding='utf-8')
        from scorereader import hymn as Hmod
        from scorereader.music import musicxml
        valid_outs = [p_out for p_out, _, _ in page_outs if p_out.get('parts')]
        if not valid_outs:
            return []
        parts_all, names_all = Hmod.join_pages(valid_outs)
        (tdp / f'{sid}.musicxml').write_text(musicxml(parts_all, sid, names_all), encoding='utf-8')

        page_offsets = []
        off = Fraction(0)
        for p_out, _, _ in page_outs:
            page_offsets.append(off)
            if p_out.get('parts'):
                p_dur = Fraction(0)
                for pbars in p_out['parts']:
                    tot = Fraction(0)
                    for b in pbars:
                        bl = Fraction(0)
                        for n in b['notes']:
                            ne = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                            if ne > bl:
                                bl = ne
                        tot += bl
                    if tot > p_dur:
                        p_dur = tot
                off += p_dur

        page_head_lookup = []
        page_levels_list = []
        for p_out, L, _ in page_outs:
            if L is None or not L.get('ocr_heads'):
                page_head_lookup.append({})
                page_levels_list.append((20.0, 255.0))
                continue
            by_st: dict[int, list[dict]] = {}
            for hd in L['ocr_heads']:
                by_st.setdefault(int(hd['staff']), []).append(hd)
            page_head_lookup.append(by_st)
            page_levels_list.append(page_levels(L['grey']))

        note_meta_by_row: dict[int, dict[tuple, dict]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is None or not (0 <= int(si_dn) < len(staves)):
                    continue
                r_dn = int(staves[int(si_dn)].get('number', 0))
                det_by_key.setdefault((r_dn, int(dn.get('bar', -1))), []).append(dn)
            for row_i, part_bars in enumerate(p_out['parts']):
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
                        ne = eval_f1.frac(n['onset']) + eval_f1.frac(n['length'])
                        if ne > b_len:
                            b_len = ne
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
                        best_hd = None
                        best_d = 1e9
                        if dn_match is not None:
                            si = int(dn_match['staff'])
                            ny = float((dn_match.get('mark') or {}).get('y', -1e9))
                            for hd in page_head_lookup[p_idx].get(si, ()):
                                d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                if d < best_d:
                                    best_d = d
                                    best_hd = (si, hd)
                        elif n_place is not None:
                            for si, st in enumerate(staves):
                                if int(st.get('number', 0)) != row_i:
                                    continue
                                ny_est = float(st['rows'][2]) - float(n_place) * (float(st.get('space') or sp) * 0.5)
                                for hd in page_head_lookup[p_idx].get(si, ()):
                                    d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny_est)
                                    if d < best_d:
                                        best_d = d
                                        best_hd = (si, hd)
                        if best_hd is None or best_d > 1.5 * sp:
                            continue
                        si, hd = best_hd
                        if hd.get('hollow') or not hd.get('stems'):
                            continue
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        voice_str = str(n.get('voice', '1'))
                        want_dir = 'up' if voice_str == '1' else 'down'
                        stems_h = hd['stems']
                        stm = next((s for s in stems_h if s['direction'] == want_dir),
                                   stems_h[0] if len(stems_h) == 1 else None)
                        if stm is None or stm.get('lost'):
                            continue
                        key_tok = (g_on, g_len, n_midi)
                        if key_tok not in row_map:
                            row_map[key_tok] = {
                                'p_idx': p_idx, 'si': si, 'stm': stm,
                                'tie': bool(n.get('tie_start') or n.get('tie_stop')),
                                'triplet': bool(hd.get('triplet')),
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

        sp_code = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)
        seen_stems: set[tuple[int, int, int, int, str]] = set()
        samples = []
        for row_i, (_, exp_tok) in enumerate(zip(layout, expected)):
            idx = chosen[row_i]
            if idx is None or idx not in note_meta_by_row:
                continue
            rd_tok = actual[idx]
            row_map = note_meta_by_row[idx]
            _, pairs = eval_f1.align_notes(exp_tok, rd_tok)
            for ei, ri in pairs:
                if ei is None or ri is None:
                    continue
                rd_on, rd_len, rd_midi, _ = rd_tok[ri]
                exp_on, exp_len, exp_midi = exp_tok[ei]
                if abs(int(exp_midi) - int(rd_midi)) > 2:
                    continue
                meta = row_map.get((rd_on, rd_len, rd_midi))
                if meta is None or meta['tie'] or meta['triplet']:
                    continue
                if exp_len in (Fraction(1), Fraction(3, 2)):
                    y_fl = 0
                elif exp_len in (Fraction(1, 2), Fraction(3, 4)):
                    y_fl = 1
                elif exp_len in (Fraction(1, 4), Fraction(3, 8)):
                    y_fl = 2
                else:
                    continue
                p_idx = meta['p_idx']
                si = meta['si']
                stm = meta['stm']
                sx, send, direction = float(stm['x']), float(stm['end']), str(stm['direction'])
                dedup_k = (p_idx, si, int(round(sx / 2.0)), int(round(send / 2.0)), direction)
                if dedup_k in seen_stems:
                    continue
                seen_stems.add(dedup_k)
                L = page_outs[p_idx][1]
                staff = L['staves'][si]
                p_f32 = extract_stem_patch_v2(
                    L['grey'], L['bare'], staff['rows'], staff['space'], sx, send, direction,
                    levels=page_levels_list[p_idx], patch_h=PATCH_H, patch_w=PATCH_W,
                )
                p_u8 = np.clip(np.round(p_f32 * 255.0), 0, 255).astype(np.uint8)
                is_err = int(exp_len != rd_len)
                samples.append((p_u8, y_fl, sp_code, is_err, sid))
        return samples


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
    print(f'Extracting StemNet v2 (3x48x64) patches from {len(tasks)} *_dev scores (ZERO holdout)...', flush=True)
    all_s = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_extract_case, tasks):
            all_s.extend(res)
    n = len(all_s)
    patches = np.stack([s[0] for s in all_s], axis=0)
    labels = np.array([s[1] for s in all_s], dtype=np.int16)
    sp_arr = np.array([s[2] for s in all_s], dtype=np.uint8)
    err_arr = np.array([s[3] for s in all_s], dtype=np.uint8)
    sids = np.array([s[4] for s in all_s])
    out_p = Path('/tmp/scorereader_v6/stemnet_v2_dev.npz')
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, patches=patches, labels=labels, splits=sp_arr, is_err=err_arr, sids=sids)
    counts = {c: int((labels == c).sum()) for c in (0, 1, 2)}
    print(f'Saved {n} stem patches ({out_p.stat().st_size/1e6:.1f} MB) -> {out_p}', flush=True)
    print(f'  Splits: clean={(sp_arr==0).sum()}, hand={(sp_arr==1).sum()}, thick={(sp_arr==2).sum()} | hard_errs={err_arr.sum()}', flush=True)
    print(f'  Class counts (0/1/2 tails): {counts}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
