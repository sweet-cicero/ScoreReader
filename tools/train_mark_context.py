"""Compare a small neural network with the current event rules on development scans.

This experiment does not load or change any production weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from scorereader.dynamics import HAIRPINS, LEVELS, WORDS


@dataclass(frozen=True)
class Candidate:
    # Staff, voice, bar, beat and side of the staff.
    key: tuple
    features: tuple[float, ...]
    distance: float


def candidates(staves: list[dict], mark: str, symbol: dict, end: bool = False) -> list[Candidate]:
    """Use printed position and nearby events only. The model gets no words, file names or reference fields."""
    x, y = symbol['x2' if end else 'x'], symbol['y']
    choices = {}
    near = sorted((abs(line['center'] - y) / line['space'], i)
                  for i, line in enumerate(staves) if line['space'] > 0 and line['events'])
    for rank, (distance, i) in enumerate(near[:3]):
        line = staves[i]
        space = line['space']
        dy = (y - line['center']) / space
        side = 'above' if dy < 0 else 'below'
        by_voice = defaultdict(list)
        together = defaultdict(set)
        for bar, voice, onset, length, cx, rest in line['events']:
            by_voice[voice].append((bar, onset, length, cx, rest))
            together[bar, onset].add(voice)
        for voice, events in by_voice.items():
            events = sorted(set(events))
            for j, (bar, onset, length, cx, rest) in enumerate(events):
                following = events[j + 1][3] if j + 1 < len(events) else line['right']
                for release in (False, True) if end else (False,):
                    beat = round(onset + length if release else onset, 6)
                    key = (i, voice, bar, beat, side)
                    dx = ((following if release else cx) - x) / space
                    cost = abs(dx) + 0.6 * distance + 0.1 * release
                    if key in choices and choices[key].distance <= cost:
                        continue
                    values = (np.clip(dx / 4, -2, 2), min(abs(dx) / 4, 3), abs(dx) < .75, dx < 0,
                              min(distance / 8, 3), np.clip(dy / 8, -3, 3), dy < 0, rank == 0, rank == 1,
                              i == 0 or staves[i - 1]['system'] != line['system'],
                              i + 1 == len(staves) or staves[i + 1]['system'] != line['system'],
                              voice == 1, len(together[bar, onset]) > 1, rest, onset == 0,
                              j == 0, j + 1 == len(events), min(length / 4, 2), release, end,
                              mark in LEVELS, mark in WORDS, mark in HAIRPINS, mark == 'fermata',
                              mark in ('breath-mark', 'caesura'), mark == 'repeat')
                    choices[key] = Candidate(key, tuple(map(float, values)), cost)
    return sorted(choices.values(), key=lambda c: (c.distance, c.key))[:24]


def pair(start: Candidate, end: Candidate) -> bool:
    return start.key[:2] == end.key[:2] and start.key[2:4] < end.key[2:4]


def target_keys(item: dict, name: str) -> list[tuple]:
    data = item[name]
    prefixes = ('', 'end_') if item['mark'] in HAIRPINS else ('',)
    return [(data.get('staff'), data.get('voice'), data.get(prefix + 'bar'),
             round(data.get(prefix + 'onset', -1), 6), data.get('placement')) for prefix in prefixes]


def score(weights, x):
    return np.tanh(x @ weights['input'] + weights['bias']) @ weights['output']


def fit(tasks, epochs: int = 100):
    """Use one softmax per event list. Train all event lists together with Adam."""
    if not tasks:
        raise ValueError('No training events match the candidate lists.')
    x = np.concatenate([rows for rows, _ in tasks]).astype(np.float32)
    lengths = np.array([len(rows) for rows, _ in tasks])
    first = lengths.cumsum() - lengths
    group = np.repeat(np.arange(len(tasks)), lengths)
    correct = first + [index for _, index in tasks]
    rng = np.random.default_rng(42)
    width = 24
    params = dict(input=rng.normal(0, .2, (x.shape[1], width)).astype(np.float32),
                  bias=np.zeros(width, np.float32), output=rng.normal(0, .2, width).astype(np.float32))
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(w) for k, w in params.items()}
    for t in range(1, epochs + 1):
        hidden = np.tanh(x @ params['input'] + params['bias'])
        logits = hidden @ params['output']
        delta = np.exp(logits - np.maximum.reduceat(logits, first)[group])
        delta /= np.add.reduceat(delta, first)[group]
        delta[correct] -= 1
        delta /= len(tasks)
        dh = (1 - hidden**2) * delta[:, None] * params['output']
        gradients = dict(input=x.T @ dh, bias=dh.sum(axis=0), output=hidden.T @ delta)
        for key, grad in gradients.items():
            m[key] = .9 * m[key] + .1 * grad
            v[key] = .999 * v[key] + .001 * grad**2
            params[key] -= .025 * (m[key] / (1 - .9**t)) / (np.sqrt(v[key] / (1 - .999**t)) + 1e-8)
    return params


def folds(records, count):
    groups = sorted({r['group'] for r in records})
    if not 2 <= count <= len(groups):
        raise ValueError('Use at least two folds and at least one hymn group per fold.')
    np.random.default_rng(42).shuffle(groups)
    return [set(groups[i::count]) for i in range(count)]


def rule_features(event, proposal):
    """Use only the reader proposal to describe agreement with an event."""
    staff, voice, bar, beat, side = event
    return (staff == proposal[0], voice == proposal[1], bar == proposal[2],
            beat == proposal[3], side == proposal[4], event == proposal)


def prepare(records, *, with_rules=False):
    for page in records:
        for item in page['labels']:
            lists = []
            if item['status'] == 'matched':
                for end in ([False, True] if item['mark'] in HAIRPINS else [False]):
                    events = candidates(page['staves'], item['mark'], item['symbol'], end)
                    features = [c.features for c in events]
                    if with_rules:
                        proposal = target_keys(item, 'rule')[int(end)]
                        features = [c.features + rule_features(c.key, proposal) for c in events]
                    x = np.asarray(features, dtype=np.float32)
                    lists.append((events, x))
            yield page['group'], item, lists


def training(examples, exclude):
    for group, item, lists in examples:
        if group in exclude or not lists:
            continue
        for (events, x), target in zip(lists, target_keys(item, 'target')):
            for index, event in enumerate(events):
                if event.key == target:
                    yield x, index
                    break


def predict(lists, network=None):
    def values(events, x):
        return score(network, x) if network is not None else [-e.distance for e in events]

    if not lists or any(not events for events, _ in lists):
        return []
    starts = lists[0][0]
    scores = values(*lists[0])
    if len(lists) == 1:
        return [starts[int(np.argmax(scores))].key]
    ends = lists[1][0]
    tips = values(*lists[1])
    options = ((scores[i] + tips[j], [s.key, e.key]) for i, s in enumerate(starts)
               for j, e in enumerate(ends) if pair(s, e))
    return max(options, default=(0, []), key=lambda p: p[0])[1]


def covers(lists, keys):
    return (len(lists) == len(keys)
            and all(any(e.key == k for e in events) for (events, _), k in zip(lists, keys)))


def check(item, lists, network, *, with_rules=False):
    if item['status'] == 'incomplete':
        return Counter(incomplete=1)
    if item['status'] == 'unmatched':
        return Counter(timed=1, unmatched=1)
    if item['status'] != 'matched':
        raise ValueError('Unknown reference status.')
    target = target_keys(item, 'target')
    available = covers(lists, target)
    proposal = target_keys(item, 'rule')
    rule = proposal == target
    fallback = with_rules and not covers(lists, proposal)
    predicted = rule if fallback else predict(lists, network) == target
    return Counter(timed=1, matched=1, available=int(available), rule=int(rule), fallback=int(fallback),
                   nearest=int(predict(lists) == target), network=int(predicted),
                   gains=int(predicted and not rule), losses=int(rule and not predicted))


def evaluate(records, count=5, epochs=100, *, weights=None, with_rules=False):
    """Score all complete labels. Keep misses and events outside the candidate lists in the denominator."""
    examples = list(prepare(records, with_rules=with_rules))
    totals = Counter()
    by_mark = defaultdict(Counter)
    results = []
    for excluded in folds(records, count):
        network = fit(list(training(examples, excluded)), epochs)
        stats = Counter()
        for group, item, lists in examples:
            if group in excluded:
                row = check(item, lists, network, with_rules=with_rules)
                stats.update(row)
                by_mark[item['mark']].update(row)
        results.append(dict(stats, groups=len(excluded)))
        totals.update(stats)
    if weights is not None:
        final = fit(list(training(examples, set())), epochs)
        with weights.open('xb') as stream:
            np.savez_compressed(stream, **final)
    return dict(all=totals, with_rules=with_rules, folds=results, by_mark=by_mark, pages=len(records),
                parameter_bytes=sum(v.nbytes for v in network.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', type=Path)
    parser.add_argument('--weights', type=Path, help='Save development weights after cross-validation.')
    parser.add_argument('--with-rules', action='store_true', help='Compare each candidate with the reader proposal.')
    args = parser.parse_args()
    with args.records.open(encoding='utf-8') as stream:
        records = list(map(json.loads, stream))
    report = evaluate(records, weights=args.weights, with_rules=args.with_rules)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
