#!/usr/bin/env python3
"""Two-witness cross-check: compares scorereader.vector (PDF drawing) against
scorereader.reader (300-DPI image OMR) on diverse Antiochian Western PDFs
spanning every music font family and layout (1-staff chant+ison, 2-staff SATB, 4-staff SATB).

Any disagreement reveals a genuine bug in either vector.py or reader.py.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'bench'))

import eval_f1
from scorereader.cli import prepare
from scorereader.reader import read_page
from scorereader.vector import read_pdf_page

DEFAULT_CASES = [
    ('FinaleMaestro-1s', 'Divine Liturgy/All_creation-Megal-T5-CK-WNBN.pdf', 1),
    ('FinaleMaestro-4s', 'Lenten Triodion/Canon_of_St_Andrew-Full-BB-LCompine.pdf', 1),
    ('EngraverFontSet', 'Akathist to the Theotokos/kazans_akathist-theotokos_canon_1-9.pdf', 1),
    ('Bravura-SATB4', 'Divine Liturgy/01_trisagion_lozowchuk_satb.pdf', 2),
    ('Bravura-2part', 'Divine Liturgy/01_trisagion_lozowchuk_2part_treblebass.pdf', 2),
    ('OpusStd-SATB2', 'Presanctified Liturgy/00-Presanctified_Liturgy_Music_Complete.pdf', 72),
    ('Opus-1s', 'Orthros/amomos-cohlmia.pdf', 1),
    ('Petrucci+Tamburo', 'Presanctified Liturgy/13a-I_will_bless_the_Lord-Let_our_mouths.pdf', 2),
    ('Emmentaler-SATB2', 'Divine Liturgy/Johnson-Anaphora.pdf', 1),
    ('Sonata-Diffs', 'Menaion/12-Dec/doxastikonofstnicholas-olihc-crow-wnbn.pdf', 1),
    ('Maestro-HookSSAA', 'Menaion/12-Dec/nativkontakssaa.pdf', 1),
    ('Maestro-IsonFix', 'Pentecostarion/kont-pentecost-ch-wnbn.pdf', 1),
    ('Maestro-T7Praises', 'Octoechos/Octoechos-T7-Praises-slow-StAM-WNBN.pdf', 8),
    ('CIDFont-PUASonata', 'Divine Liturgy/Divine_Liturgy-American-FrJDF.pdf', 2),
    ('CIDFont-SMuFL', 'Lenten Triodion/behold_the_bridegroom_with_endings-arabic.pdf', 1),
]


def _multiset_f1(a: Counter, b: Counter) -> tuple[float, int, int, int]:
    tp = sum((a & b).values())
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 and nb == 0:
        return 100.0, 0, 0, 0
    f1 = 200.0 * tp / (na + nb) if (na + nb) else 0.0
    return f1, tp, na, nb


def _extract_non_ison_notes(res: dict) -> list[dict]:
    """Extracts melody/choral notes (excluding synthetic Ison part) via MusicXML round-trip + join_ties."""
    with tempfile.NamedTemporaryFile('w', suffix='.musicxml', delete=False) as tmp:
        tmp.write(res['musicxml'])
        tmp_path = Path(tmp.name)
    try:
        parsed = eval_f1.read_musicxml(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    # Drop Ison part if present so we compare the written melody/harmony staves directly
    names = res.get('names') or {}
    keep = []
    for idx, staff_notes in enumerate(parsed['notes']):
        if names.get(idx) == 'Ison':
            continue
        keep.append(eval_f1.join_ties(staff_notes))
    return keep


def check_one(label: str, rel: str, pno: int, root_dir: Path) -> dict:
    pdf_path = root_dir / rel
    vec = read_pdf_page(pdf_path, pno, title=label)
    if vec is None:
        return {'label': label, 'rel': rel, 'page': pno, 'status': 'VEC_NONE'}
    ready = prepare(pdf_path, pno)
    if ready is None or not ready.get('staves'):
        return {'label': label, 'rel': rel, 'page': pno, 'status': 'IMG_NOSTAVES'}
    img = read_page(ready['clean'], ready['places'], title=label)

    vec_staves = _extract_non_ison_notes(vec)
    img_staves = _extract_non_ison_notes(img)

    # Compare per-part multiset of (midi, len) and pitch-only (midi,)
    vec_pd = Counter((s, n['midi'], float(n['len'])) for s, st in enumerate(vec_staves) for n in st)
    img_pd = Counter((s, n['midi'], float(n['len'])) for s, st in enumerate(img_staves) for n in st)
    vec_p = Counter((s, n['midi']) for s, st in enumerate(vec_staves) for n in st)
    img_p = Counter((s, n['midi']) for s, st in enumerate(img_staves) for n in st)

    pd_f1, pd_tp, n_vec, n_img = _multiset_f1(vec_pd, img_pd)
    p_f1, p_tp, _, _ = _multiset_f1(vec_p, img_p)

    # Also compare without part index in case staff/system grouping differs
    vec_flat = Counter((n['midi'], float(n['len'])) for st in vec_staves for n in st)
    img_flat = Counter((n['midi'], float(n['len'])) for st in img_staves for n in st)
    flat_f1, _, _, _ = _multiset_f1(vec_flat, img_flat)

    diffs_vec = sorted((vec_pd - img_pd).elements())[:6]
    diffs_img = sorted((img_pd - vec_pd).elements())[:6]

    return {
        'label': label, 'rel': rel, 'page': pno, 'status': 'OK',
        'vec_staves': vec['staves'], 'img_staves': img['staves'],
        'vec_sys': vec['systems'], 'img_sys': img['systems'],
        'vec_key': vec['key'], 'img_key': img['key'],
        'vec_clefs': vec['clefs'][:4], 'img_clefs': img['clefs'][:4],
        'n_vec': n_vec, 'n_img': n_img,
        'pd_f1': pd_f1, 'p_f1': p_f1, 'flat_f1': flat_f1,
        'only_vec': diffs_vec, 'only_img': diffs_img,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='out/antiochian-music')
    ap.add_argument('--extra-random', type=int, default=0, help='Add N extra random Maestro/Leland/Petrucci/Anastasia PDFs')
    args = ap.parse_args()
    root_dir = Path(args.root)

    cases = list(DEFAULT_CASES)
    if args.extra_random > 0:
        import json, random
        inv = json.load(open(root_dir / 'library_inventory.json'))
        rng = random.Random(42)
        for target_font in ('Maestro', 'Leland', 'Petrucci', 'Anastasia'):
            cands = [r for r in inv['files'] if r['category'] in ('vector_western', 'vector_dual')
                     and any(target_font == f for f in r.get('fonts', []))]
            rng.shuffle(cands)
            for r in cands[:args.extra_random]:
                cases.append((f'Rand-{target_font}', r['rel_path'], 1))

    print(f'Running Two-Witness Audit on {len(cases)} Antiochian Western pages...\n')
    print(f"{'Label':20s} {'Stv':7s} {'Sys':5s} {'Key':6s} {'N_vec':>5s} {'N_img':>5s} {'PD_F1':>7s} {'Pit_F1':>7s} {'FlatF1':>7s}  Clefs (vec vs img)")
    print('-' * 115)
    pds, pits, flats = [], [], []
    for label, rel, pno in cases:
        res = check_one(label, rel, pno, root_dir)
        if res['status'] != 'OK':
            print(f"{label:20s} {res['status']}  ({rel} p{pno})")
            continue
        pds.append(res['pd_f1'])
        pits.append(res['p_f1'])
        flats.append(res['flat_f1'])
        flag = '' if res['pd_f1'] >= 95.0 else '  <-- CHECK'
        print(f"{label:20s} {res['vec_staves']:2d}/{res['img_staves']:<2d}   "
              f"{res['vec_sys']:2d}/{res['img_sys']:<2d} "
              f"{res['vec_key']:+2d}/{res['img_key']:+2d} "
              f"{res['n_vec']:5d} {res['n_img']:5d} "
              f"{res['pd_f1']:6.2f}% {res['p_f1']:6.2f}% {res['flat_f1']:6.2f}%  "
              f"{res['vec_clefs']} vs {res['img_clefs']}{flag}")
        if res['pd_f1'] < 95.0:
            print(f"    only_vec: {res['only_vec']}")
            print(f"    only_img: {res['only_img']}")
    if pds:
        print('-' * 115)
        print(f"MEAN across {len(pds)} pages: Pitch+Dur F1 = {sum(pds)/len(pds):.2f}%, "
              f"Pitch F1 = {sum(pits)/len(pits):.2f}%, Flat F1 = {sum(flats)/len(flats):.2f}%")


if __name__ == '__main__':
    main()
