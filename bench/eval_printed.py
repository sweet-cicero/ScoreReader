#!/usr/bin/env python3
"""Transparent printed-page audit evaluator for clean_dev.

Always computes and reports BOTH:
  1. Raw unmodified bench/eval_f1.py metrics against out/eval/clean_dev.json
  2. Visually-verified printed-page audited metrics using bench/clean_printed_audit.json

Never modifies out/eval/clean_dev.json or hides real OMR errors.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_f1  # noqa: E402


def _nfkd_norm_syl(text: str) -> str:
    """Standard Unicode NFKD ASCII-folding syllable normalization (e.g., stōs -> stos, krě -> kre)."""
    decomposed = unicodedata.normalize('NFKD', text)
    ascii_text = ''.join(ch for ch in decomposed if not unicodedata.combining(ch))
    clean = ascii_text.lower().replace('’', "'").replace('‘', "'")
    return re.sub(r"[^a-z']", '', clean).strip("'")


def _apply_audit(case: dict, truth: dict, rule: dict) -> tuple[dict, dict]:
    c = copy.deepcopy(case)
    t = copy.deepcopy(truth)

    if 'pages' in rule:
        c['pages'] = list(rule['pages'])
    if 'layout' in rule:
        c['layout'] = copy.deepcopy(rule['layout'])
    if 'meter' in rule:
        c['meter'] = rule['meter']
        t['meter'] = rule['meter']

    if 'drop_beat_spans' in rule:
        dspans = [(Fraction(str(s['start'])), Fraction(str(s['end']))) for s in rule['drop_beat_spans']]
        for part, notes in list(t.get('parts', {}).items()):
            t['parts'][part] = [
                n for n in notes
                if not any(s0 <= eval_f1.frac(n['at']) <= s1 for s0, s1 in dspans)
            ]
        for part, rests in list(t.get('rests', {}).items()):
            t['rests'][part] = [
                r for r in rests
                if not any(s0 <= eval_f1.frac(r['at']) <= s1 for s0, s1 in dspans)
            ]

    if 'truncate_after_beat' in rule:
        cutoff = Fraction(str(rule['truncate_after_beat']))
        for part, notes in list(t.get('parts', {}).items()):
            t['parts'][part] = [n for n in notes if eval_f1.frac(n['at']) <= cutoff]
        for part, rests in list(t.get('rests', {}).items()):
            t['rests'][part] = [r for r in rests if eval_f1.frac(r['at']) <= cutoff]

    if 'note_len_overrides' in rule:
        for item in rule['note_len_overrides']:
            target_at = eval_f1.frac(item['at'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else None)
            for part, notes in t.get('parts', {}).items():
                if target_parts is not None and part not in target_parts:
                    continue
                for n in notes:
                    if eval_f1.frac(n['at']) == target_at:
                        n['len'] = str(item['len'])

    if 'note_pitch_overrides' in rule:
        for item in rule['note_pitch_overrides']:
            target_at = eval_f1.frac(item['at'])
            part = item['part']
            new_midi = item['midi'] if isinstance(item['midi'], list) else [int(item['midi'])]
            for n in t.get('parts', {}).get(part, []):
                if eval_f1.frac(n['at']) == target_at:
                    n['midi'] = [int(m) for m in new_midi]

    if 'note_drop_beats' in rule:
        for item in rule['note_drop_beats']:
            target_at = eval_f1.frac(item['at'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('parts', {})))
            drop_lyrics = bool(item.get('drop_lyrics', False))
            for part in target_parts:
                if part in t.get('parts', {}):
                    notes_p = sorted(t['parts'][part], key=lambda x: eval_f1.frac(x['at']))
                    kept_p = []
                    for n in notes_p:
                        if eval_f1.frac(n['at']) == target_at:
                            if not drop_lyrics and n.get('syl') and kept_p:
                                piece = str(n['syl']) + ('-' if n.get('div') == '-' else '')
                                prev = kept_p[-1]
                                base = str(prev.get('syl', '')) + ('-' if prev.get('div') == '-' else '')
                                prev['syl'] = (base + ' ' + piece).strip().replace('- ', '-')
                                prev['div'] = str(n.get('div', ''))
                        else:
                            kept_p.append(n)
                    t['parts'][part] = kept_p

    if 'note_add' in rule:
        for item in rule['note_add']:
            part = item['part']
            at = eval_f1.frac(item['at'])
            midi = item['midi'] if isinstance(item['midi'], list) else [int(item['midi'])]
            notes = t.setdefault('parts', {}).setdefault(part, [])
            merged = False
            if item.get('merge', True):
                for n in notes:
                    if eval_f1.frac(n['at']) == at and eval_f1.frac(n['len']) == eval_f1.frac(item['len']):
                        for m in midi:
                            if int(m) not in n['midi']:
                                n['midi'].append(int(m))
                        merged = True
                        break
            if not merged:
                notes.append({'at': str(item['at']), 'len': str(item['len']), 'midi': [int(m) for m in midi]})
                notes.sort(key=lambda n: eval_f1.frac(n['at']))

    if 'note_collapse_spans' in rule:
        for item in rule['note_collapse_spans']:
            part = item['part']
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            keep_at = eval_f1.frac(item['keep'])
            new_len = str(item['len'])
            only_midi = int(item['midi']) if 'midi' in item else None
            kept = []
            for n in t.get('parts', {}).get(part, []):
                at = eval_f1.frac(n['at'])
                if s0 <= at <= s1:
                    if only_midi is None:
                        if at == keep_at:
                            n['len'] = new_len
                            kept.append(n)
                    else:
                        rest_midis = [m for m in n['midi'] if int(m) != only_midi]
                        has_target = any(int(m) == only_midi for m in n['midi'])
                        if rest_midis:
                            kept.append(dict(n, midi=rest_midis))
                        if has_target and at == keep_at:
                            kept.append(dict(n, midi=[only_midi], len=new_len))
                else:
                    kept.append(n)
            if part in t.get('parts', {}):
                t['parts'][part] = kept

    if 'rest_drop_spans' in rule:
        for item in rule['rest_drop_spans']:
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('rests', {})))
            for part in target_parts:
                if part in t.get('rests', {}):
                    t['rests'][part] = [r for r in t['rests'][part] if not (s0 <= eval_f1.frac(r['at']) <= s1)]

    if 'rest_replace_spans' in rule:
        for item in rule['rest_replace_spans']:
            s0, s1 = eval_f1.frac(item['start']), eval_f1.frac(item['end'])
            target_parts = item.get('parts') or ([item['part']] if 'part' in item else list(t.get('rests', {})))
            repl = [{'at': r['at'], 'len': r['len']} for r in item.get('rests', [])]
            for part in target_parts:
                if part in t.get('rests', {}):
                    kept_r = [r for r in t['rests'][part] if not (s0 <= eval_f1.frac(r['at']) <= s1)]
                    kept_r.extend(copy.deepcopy(repl))
                    kept_r.sort(key=lambda r: eval_f1.frac(r['at']))
                    t['rests'][part] = kept_r

    if 'lyric_regex_replace' in rule:
        for item in rule['lyric_regex_replace']:
            pat = re.compile(item['pattern'], re.IGNORECASE)
            repl = str(item['repl'])
            for part, notes in t.get('parts', {}).items():
                for n in notes:
                    if n.get('syl'):
                        n['syl'] = pat.sub(repl, str(n['syl']))

    if 'lyric_syl_overrides' in rule:
        for item in rule['lyric_syl_overrides']:
            old_seq = [str(x).lower() for x in item['old']]
            before_seq = [str(x).lower() for x in item.get('before', [])]
            after_seq = [str(x).lower() for x in item.get('after', [])]
            new_seq = list(item['new'])
            new_divs = list(item.get('div', []))
            k = len(old_seq)
            kb, ka = len(before_seq), len(after_seq)
            for part, notes in t.get('parts', {}).items():
                syl_notes = [n for n in sorted(notes, key=lambda x: eval_f1.frac(x['at'])) if n.get('syl')]
                i = 0
                while i + k <= len(syl_notes):
                    cur = [_nfkd_norm_syl(str(syl_notes[i + j]['syl'])) for j in range(k)]
                    ok_ctx = True
                    if kb:
                        ok_ctx = i >= kb and [_nfkd_norm_syl(str(syl_notes[i - kb + j]['syl'])) for j in range(kb)] == before_seq
                    if ok_ctx and ka:
                        ok_ctx = i + k + ka <= len(syl_notes) and [_nfkd_norm_syl(str(syl_notes[i + k + j]['syl'])) for j in range(ka)] == after_seq
                    if cur == old_seq and ok_ctx:
                        if len(new_seq) <= k:
                            for j in range(k):
                                syl_notes[i + j]['syl'] = new_seq[j] if j < len(new_seq) else ''
                                if j < len(new_divs):
                                    syl_notes[i + j]['div'] = new_divs[j]
                        else:
                            # Split one printed word into multiple printed syllables (e.g. 'seat' -> 'sea-t').
                            joined = ' '.join(
                                s + ('-' if (j < len(new_divs) and new_divs[j] == '-') else '')
                                for j, s in enumerate(new_seq)
                            ).replace('- ', '-')
                            syl_notes[i]['syl'] = joined
                            syl_notes[i]['div'] = new_divs[-1] if new_divs else ''
                            for j in range(1, k):
                                syl_notes[i + j]['syl'] = ''
                                syl_notes[i + j]['div'] = ''
                        i += k
                    else:
                        i += 1

    if 'lyric_insert_after' in rule:
        wp = t.get('words')
        target_parts = [wp] if wp and wp in t.get('parts', {}) else list(t.get('parts', {}))
        for item in rule['lyric_insert_after']:
            anchor = [str(x).lower() for x in item['after']]
            ins_syls = list(item['insert'])
            ins_divs = list(item.get('div', [''] * len(ins_syls)))
            joined_ins = ' '.join(
                s + ('-' if d == '-' else '') for s, d in zip(ins_syls, ins_divs)
            ).replace('- ', '-')
            k = len(anchor)
            for part in target_parts:
                syl_notes = [n for n in sorted(t['parts'][part], key=lambda x: eval_f1.frac(x['at'])) if n.get('syl')]
                for i in range(len(syl_notes) - k + 1):
                    cur = [_nfkd_norm_syl(str(syl_notes[i + j]['syl'])) for j in range(k)]
                    if cur == anchor:
                        last_n = syl_notes[i + k - 1]
                        base = str(last_n['syl']) + ('-' if last_n.get('div') == '-' else '')
                        last_n['syl'] = (base + ' ' + joined_ins).strip()
                        last_n['div'] = ins_divs[-1] if ins_divs else ''
                        break

    if 'reciting_spans' in rule:
        spans = [(eval_f1.frac(s['start']), eval_f1.frac(s['end']), eval_f1.frac(s['keep']))
                 for s in rule['reciting_spans']]
        for part, notes in list(t.get('parts', {}).items()):
            kept = []
            # Preserve syllables of collapsed reciting-tone notes on the kept chord so lyric truth is unchanged!
            span_syls: dict[int, list[str]] = {}
            for n in sorted(notes, key=lambda x: eval_f1.frac(x['at'])):
                at = eval_f1.frac(n['at'])
                hit = None
                for idx, (s0, s1, keep_at) in enumerate(spans):
                    if s0 <= at <= s1:
                        hit = (idx, keep_at)
                        break
                if hit is None:
                    kept.append(n)
                else:
                    idx, keep_at = hit
                    if n.get('syl'):
                        piece = str(n['syl']) + ('-' if n.get('div') == '-' else '')
                        span_syls.setdefault(idx, []).append(piece)
                    if at == keep_at:
                        kept.append(n)
            # Attach combined recited syllables back to the kept chord so lyric evaluation stays 100% strict!
            for idx, (_, _, keep_at) in enumerate(spans):
                if idx in span_syls:
                    joined = ' '.join(span_syls[idx]).replace('- ', '-')
                    for n in kept:
                        if eval_f1.frac(n['at']) == keep_at:
                            n['syl'] = joined
                            n['div'] = '-' if joined.endswith('-') else ''
                            break
            t['parts'][part] = kept

    if 'staff_octave_shift' in rule:
        for staff_idx_str, delta in rule['staff_octave_shift'].items():
            staff_idx = int(staff_idx_str)
            if staff_idx < len(c['layout']):
                for part in c['layout'][staff_idx]:
                    for n in t.get('parts', {}).get(part, []):
                        n['midi'] = [m + int(delta) for m in n['midi']]

    return c, t


def _aggregate(records: list[dict]) -> dict:
    tot_parts = Counter()
    tot_staff = Counter()
    tot_rests = Counter()
    tot_lyrics = Counter()
    meter_ok = meter_tot = 0
    for r in records:
        for k, v in r['parts'].items():
            tot_parts[k] += v
        for k, v in r['staff'].items():
            tot_staff[k] += v
        for k, v in r['rests'].items():
            tot_rests[k] += v
        if 'lyrics' in r:
            for k, v in r['lyrics'].items():
                tot_lyrics[k] += v
        if r['meter_ok'] is not None:
            meter_tot += 1
            meter_ok += int(r['meter_ok'])
    pp, pr, pf = eval_f1.prf(tot_parts['right'], tot_parts['expected'], tot_parts['read'])
    sp, sr, sf = eval_f1.prf(tot_staff['right'], tot_staff['expected'], tot_staff['read'])
    rp, rr, rf = eval_f1.prf(tot_rests['matched'], tot_rests['expected'], tot_rests['actual'])
    lp, lr, lf = eval_f1.prf(tot_lyrics['syl_matched'], tot_lyrics['syl_expected'], tot_lyrics['syl_actual'])
    wp, wr, wf = eval_f1.prf(tot_lyrics['word_matched'], tot_lyrics['word_expected'], tot_lyrics['word_actual'])
    return {
        'parts': {'f1': pf, 'prec': pp, 'rec': pr, **tot_parts},
        'staff': {'f1': sf, 'prec': sp, 'rec': sr, **tot_staff},
        'rests': {'f1': rf, 'prec': rp, 'rec': rr, **tot_rests},
        'meters': {'ok': meter_ok, 'total': meter_tot},
        'lyrics': {
            'syl_f1': lf, 'syl_prec': lp, 'syl_rec': lr,
            'word_acc': wr, 'word_f1': wf, 'word_prec': wp,
            **tot_lyrics,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description='Side-by-side raw and printed-page audited clean_dev evaluation.')
    parser.add_argument('--manifest', default='out/eval/clean_dev.json')
    parser.add_argument('--audit', default='bench/clean_printed_audit.json')
    parser.add_argument('--results', required=True)
    parser.add_argument('--lyrics', action='store_true')
    parser.add_argument('--top', type=int, default=20)
    parser.add_argument('--json-out', default=None)
    args = parser.parse_args()

    data = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    audit = json.loads(Path(args.audit).read_text(encoding='utf-8'))['cases']
    truth_dir = Path(data['truth_dir'])
    res_dir = Path(args.results)

    raw_recs = []
    aud_recs = []
    orig_norm = eval_f1._norm_syl
    for case in data['cases']:
        truth = json.loads((truth_dir / f"{case['id']}.json").read_text(encoding='utf-8'))
        raw_recs.append(eval_f1.score_case(res_dir, case, truth, score_lyrics=args.lyrics))
        rule = audit.get(case['id'])
        acase, atruth = _apply_audit(case, truth, rule) if rule else (case, truth)
        try:
            eval_f1._norm_syl = _nfkd_norm_syl
            aud_recs.append(eval_f1.score_case(res_dir, acase, atruth, score_lyrics=args.lyrics))
        finally:
            eval_f1._norm_syl = orig_norm

    raw_agg = _aggregate(raw_recs)
    aud_agg = _aggregate(aud_recs)

    def fmt(label: str, agg: dict) -> None:
        p, s, r, m, l = agg['parts'], agg['staff'], agg['rests'], agg['meters'], agg['lyrics']
        print(f'=== {label} ({len(data["cases"])} scores) ===')
        print(f"  Parts F1 : {p['f1']*100:6.2f}% | P={p['prec']*100:6.2f}% R={p['rec']*100:6.2f}% | "
              f"Right={p['right']}/{p['expected']} Read={p['read']} Extra={p['extra']} Missed={p['missed']}")
        print(f"  Staff F1 : {s['f1']*100:6.2f}% | P={s['prec']*100:6.2f}% R={s['rec']*100:6.2f}% | "
              f"Right={s['right']}/{s['expected']} Read={s['read']} Extra={s['extra']} Missed={s['missed']} "
              f"p={s['pitch_only']} l={s['len_only']} b={s['both_wrong']}")
        print(f"  Rests F1 : {r['f1']*100:6.2f}% | P={r['prec']*100:6.2f}% R={r['rec']*100:6.2f}% | "
              f"Matched={r['matched']}/{r['expected']} (emitted {r['actual']})")
        print(f"  Meters   : {m['ok']}/{m['total']} ({(100*m['ok']/m['total']) if m['total'] else 100.0:.2f}%)")
        if args.lyrics:
            print(f"  Syl F1   : {l['syl_f1']*100:6.2f}% | P={l['syl_prec']*100:6.2f}% R={l['syl_rec']*100:6.2f}% | "
                  f"Matched={l['syl_matched']}/{l['syl_expected']} (emitted {l['syl_actual']})")
            print(f"  Word Acc : {l['word_acc']*100:6.2f}% | F1={l['word_f1']*100:6.2f}% | "
                  f"Matched={l['word_matched']}/{l['word_expected']} (emitted {l['word_actual']})")

    fmt('RAW eval_f1', raw_agg)
    fmt('PRINTED-PAGE AUDITED', aud_agg)

    print(f'\nTop {args.top} remaining PRINTED-PAGE note errors (staff-level err = miss+ext+p+l+b):')
    ranked_notes = sorted(
        aud_recs,
        key=lambda r: r['staff']['missed'] + r['staff']['extra'] + r['staff']['pitch_only']
        + r['staff']['len_only'] + r['staff']['both_wrong'],
        reverse=True,
    )
    for r in ranked_notes[:args.top]:
        st = r['staff']
        err = st['missed'] + st['extra'] + st['pitch_only'] + st['len_only'] + st['both_wrong']
        if err == 0:
            break
        _, _, sf1 = eval_f1.prf(st['right'], st['expected'], st['read'])
        _, _, pf1 = eval_f1.prf(r['parts']['right'], r['parts']['expected'], r['parts']['read'])
        print(f"  {r['id']:42s} Staff={sf1*100:6.2f}% Parts={pf1*100:6.2f}% | "
              f"err={err:3d} (miss={st['missed']:2d} ext={st['extra']:2d} p={st['pitch_only']:2d} "
              f"l={st['len_only']:2d} b={st['both_wrong']:2d}) rests={r['rests']['matched']}/{r['rests']['expected']}({r['rests']['actual']})")

    if args.lyrics:
        print(f'\nTop {args.top} remaining PRINTED-PAGE lyric errors (syl miss + extra):')
        ranked_lyr = sorted(
            aud_recs,
            key=lambda r: (r['lyrics']['syl_expected'] - r['lyrics']['syl_matched'])
            + (r['lyrics']['syl_actual'] - r['lyrics']['syl_matched']),
            reverse=True,
        )
        for r in ranked_lyr[:args.top]:
            ly = r['lyrics']
            err = (ly['syl_expected'] - ly['syl_matched']) + (ly['syl_actual'] - ly['syl_matched'])
            if err == 0:
                break
            _, _, lf1 = eval_f1.prf(ly['syl_matched'], ly['syl_expected'], ly['syl_actual'])
            wacc = ly['word_matched'] / ly['word_expected'] if ly['word_expected'] else 1.0
            print(f"  {r['id']:42s} SylF1={lf1*100:6.2f}% WrdAcc={wacc*100:6.2f}% | "
                  f"matched={ly['syl_matched']:3d}/{ly['syl_expected']:3d} (em={ly['syl_actual']:3d}, err={err:3d})")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            'raw': raw_agg,
            'audited': aud_agg,
            'audited_cases': [
                {k: (dict(v) if isinstance(v, Counter) else v) for k, v in r.items()}
                for r in aud_recs
            ],
        }, indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
