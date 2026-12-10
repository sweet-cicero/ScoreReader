#!/usr/bin/env python3
"""Extracts normalized (3, 96, W) HandDetNet staff strips and verified positive targets from *_dev splits.

Uses ONLY clean_dev, hand_dev, and thick_dev (strictly ZERO holdout splits!).
Saves per-staff strip, verified positive peak list (x_strip, y_strip, ch), and a boolean
`trust_bg` flag (True only when the score has near-100% recall so missed handwritten notes
never poison negative focal loss!).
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

from bench import eval_f1  # noqa: E402
from scorereader import handdet as HD, reader  # noqa: E402
from scorereader.layers import read_layers  # noqa: E402
from scorereader.starts import hymn_key  # noqa: E402
from scorereader.words import word_bands  # noqa: E402

SKIP_ALL = {
    'wedding-service--s2',
    'orthros-doxastikon-t8--s2',
    'orthros-doxastikon-t8--s3',
    'trisagion-oldziey',
    'koinonikon-sing-song',
    'koinonikon-sing-song--s2',
    'koinonikon-sing-song--s3',
    'thomas-koinonikon',
    'communion-receive-me-today--s2',
}


def _pnum(p: Path) -> int:
    stem = p.name.replace('.layout.json', '')
    tail = stem.rsplit('-p', 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _extract_case(args):
    split_name, case, res_str, truth_str = args
    sid = case['id']
    if sid in SKIP_ALL:
        return []
    res_dir = Path(res_str)
    truth = json.loads(Path(truth_str).read_text(encoding='utf-8'))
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
                cur_off += eval_f1.read_musicxml(tx, unroll_repeats=False)['length']
            except Exception:
                pass

        # Map each emitted note to (page_idx, staff_idx, cx, cy)
        note_loc: dict[int, dict[tuple, tuple[int, int, float, float, bool]]] = {}
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not p_out.get('parts'):
                continue
            staves = L['staves']
            sp = float(L['space'])
            p_off = page_offsets[p_idx] if p_idx < len(page_offsets) else Fraction(0)
            by_st: dict[int, list[dict]] = {}
            for hd in L.get('ocr_heads') or []:
                by_st.setdefault(int(hd['staff']), []).append(hd)
            det_by_key: dict[tuple[int, int], list[dict]] = {}
            for dn in p_out.get('notes') or []:
                si_dn = dn.get('staff')
                if si_dn is not None and 0 <= int(si_dn) < len(staves):
                    det_by_key.setdefault((int(staves[int(si_dn)].get('number', 0)), int(dn.get('bar', -1))), []).append(dn)
            for row_i, part_bars in enumerate(p_out['parts']):
                rmap = note_loc.setdefault(row_i, {})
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
                        best_d = 1e9
                        if dn_m is not None:
                            si = int(dn_m['staff'])
                            ny = float((dn_m.get('mark') or {}).get('y', -1e9))
                            for hd in by_st.get(si, ()):
                                d = abs(float(hd['cx']) - nx) + abs(float(hd['cy']) - ny)
                                if d < best_d:
                                    best_d = d
                                    best = (si, float(hd['cx']), float(hd['cy']))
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
                        if best is None or best_d > 1.5 * sp:
                            continue
                        g_on = eval_f1.frac(b_on + eval_f1.frac(n['onset']))
                        g_len = eval_f1.frac(n['length'])
                        k_tok = (g_on, g_len, n_midi)
                        if k_tok not in rmap:
                            rmap[k_tok] = (p_idx, best[0], best[1], best[2], bool(n.get('tie_start') or n.get('tie_stop')))
                    b_on += b_len

        out_xml = eval_f1.read_case_outputs(tdp, case, unroll_repeats=False)
        layout = case['layout']
        if layout == [['melody', 'ison']] and len(out_xml['notes']) == 2:
            layout = [['melody'], ['ison']]
        staves_xml = eval_f1.split_by_clef(out_xml['notes'], len(layout))
        actual = [eval_f1.reader_tokens(s) for s in staves_xml]
        expected = [eval_f1.truth_tokens(truth, parts) for parts in layout]
        chosen = eval_f1.match_staves(expected, actual)

        # Collect verified true-positive note centers per (p_idx, st_idx)
        pos_by_staff: dict[tuple[int, int], list[tuple[float, float, int]]] = {}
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
                p_idx, st_i, cx, cy, is_tie = loc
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

        # Also add detected rests from p_out['rests'] (verified rest positions on high-precision rest scores!)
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
                if rk == 'quarter' or rlen == Fraction(1) or rlen == Fraction(3, 2):
                    rch = 3
                elif rk in ('eighth', 'sixteenth') or (rlen is not None and Fraction(rlen) < 1):
                    rch = 4
                else:
                    rch = 5
                pos_by_staff.setdefault((p_idx, st_i), []).append((rx, ry, rch))

        # Background is fully trusted on clean_dev or on high-recall hand/thick scores (missed <= 2% of notes!)
        trust_bg = (split_name == 'clean_dev') or (tot_exp >= 20 and tot_miss <= max(2, int(0.02 * tot_exp)))
        sp_id = 0 if split_name == 'clean_dev' else (1 if split_name == 'hand_dev' else 2)

        items = []
        for p_idx, (p_out, L, _) in enumerate(page_outs):
            if L is None or not L.get('staves'):
                continue
            for st_i in range(len(L['staves'])):
                pts = pos_by_staff.get((p_idx, st_i), [])
                if not pts:
                    continue
                strip, meta = HD.extract_staff_strip(L, st_i)
                scale = float(meta['scale'])
                x0, y0 = float(meta['x_orig']), float(meta['y_orig'])
                w_pad = int(meta['w_pad'])
                norm_pts = []
                for cx, cy, ch in pts:
                    xs = (cx - x0) * scale
                    ys = (cy - y0) * scale
                    if 2.0 <= xs < w_pad - 2.0 and 2.0 <= ys < HD.STRIP_H - 2.0:
                        norm_pts.append((float(xs), float(ys), int(ch)))
                if not norm_pts:
                    continue
                items.append((strip, np.array(norm_pts, dtype=np.float32), int(trust_bg), sp_id, sid))
        return items


def main() -> int:
    splits = [
        ('hand_dev', ROOT / 'out/eval/hand_dev.json', ROOT / 'out/eval/h5_hand_dev'),
        ('clean_dev', ROOT / 'out/eval/clean_dev.json', ROOT / 'out/eval/r6_5f_clean_dev'),
        ('thick_dev', ROOT / 'out/eval/thick_dev.json', ROOT / 'out/eval/r6_5f_thick_dev'),
    ]
    tasks = []
    for sp_name, man_path, res_dir in splits:
        if not man_path.exists() or not res_dir.exists():
            continue
        data = json.loads(man_path.read_text(encoding='utf-8'))
        td = Path(data['truth_dir'])
        for c in data['cases']:
            tp = td / f"{c['id']}.json"
            if tp.exists():
                tasks.append((sp_name, c, str(res_dir), str(tp)))
    print(f'Extracting HandDetNet staff strips from {len(tasks)} *_dev scores (ZERO holdout)...', flush=True)
    all_items = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(_extract_case, tasks):
            all_items.extend(res)

    # Concatenate strips horizontally along W for compact storage
    flat = np.concatenate([it[0] for it in all_items], axis=2)  # (3, 96, sum_W) uint8
    widths = np.array([it[0].shape[2] for it in all_items], dtype=np.int32)
    pts_flat = np.concatenate([it[1] for it in all_items], axis=0)  # (sum_P, 3) float32
    pts_cnts = np.array([len(it[1]) for it in all_items], dtype=np.int32)
    trust_bg = np.array([it[2] for it in all_items], dtype=np.uint8)
    split_id = np.array([it[3] for it in all_items], dtype=np.uint8)
    sids = np.array([it[4] for it in all_items], dtype=object)

    out_path = Path('/tmp/scorereader_v6/handdet_dev.npz')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        flat=flat, widths=widths, pts_flat=pts_flat, pts_cnts=pts_cnts,
        trust_bg=trust_bg, split_id=split_id, sids=sids,
    )
    vals, cnts = np.unique(pts_flat[:, 2].astype(int), return_counts=True)
    print(f'Saved {len(all_items)} staff strips ({out_path.stat().st_size / 1e6:.1f} MB) -> {out_path}')
    print(f'  Splits: clean={(split_id==0).sum()}, hand={(split_id==1).sum()}, thick={(split_id==2).sum()} | trust_bg={trust_bg.sum()}')
    print(f'  Total points={len(pts_flat)}: {dict(zip(vals.tolist(), cnts.tolist()))}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
