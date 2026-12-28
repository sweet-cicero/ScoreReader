"""Prevent training on a test hymn or using an assignment as a visual feature."""
from pathlib import Path

from tools import extract_mark_context as data


def test_group_all_copies_and_exclude_kit(tmp_path: Path):
    a, b, c, d = [tmp_path / f'{v}.pdf' for v in 'abcd']
    for path in (a, b, c, d):
        path.write_bytes(path.name.encode())

    def case(path, family, kit=False):
        return {'pdf': str(path), 'pages': [1], 'base_id': family, 'in_kit': kit}

    cases = [case(a, 'one'), case(b, 'one'), case(c, 'two', True), case(d, 'two')]
    pages = data.development_pages(cases)
    assert set(pages) == {(a, 1), (b, 1)}
    assert pages[a, 1] == pages[b, 1]
    assert not data.development_pages(cases + [case(b, 'two')])


def test_group_identical_files_and_separate_different_hymns(tmp_path):
    cases = []
    for family, content in [('a', b'x'), ('b', b'y'), ('c', b'x')]:
        pdf = tmp_path / (family + '.pdf')
        pdf.write_bytes(content)
        cases.append({'pdf': str(pdf), 'pages': [1], 'base_id': family, 'in_kit': False})
    pages = data.development_pages(cases)
    assert pages[tmp_path / 'a.pdf', 1] == pages[tmp_path / 'c.pdf', 1]
    assert pages[tmp_path / 'a.pdf', 1] != pages[tmp_path / 'b.pdf', 1]
    assert pages == data.development_pages(list(reversed(cases)))


def test_match_with_only_printed_position():
    truth = dict(mark='p', x=77.0, y=18.0, staff=1, bar=1, voice=1, onset=2, placement='above')
    detections = [dict(truth, voice=2, x=77.5), dict(truth, x=81)]
    assert data.matches([truth], detections) == {0: 0}
    assert data.matches([truth], detections * 2) == {}
    assert data.matches([truth, truth], detections) == {}
    assert data.matches([truth], [dict(truth, x=127)]) == {}
    assert data.matches([truth], [dict(truth, mark='f')]) == {}
    assert data.matches([truth, dict(truth, x=81)], detections) == {0: 0, 1: 1}


def _page():
    top = dict(center=30.0, space=10.0, left=0, right=120, system=0,
               events=[[0, 1, 0, 2, 20, False], [0, 2, 0, 2, 20, False],
                       [0, 1, 2, 2, 85, False], [0, 1, 2, 2, 85, False]])
    return [top, dict(top, center=110.0)]


def test_candidates_do_not_use_the_assignment():
    from tools import train_mark_context as train

    label = dict(mark='p', symbol={'x': 22.0, 'y': 64.0})
    candidates = train.candidates(_page(), **label)
    assert len(candidates) == 6
    for event in candidates:
        assert all(isinstance(x, (int, float)) for x in event.features)
    assert candidates[0].key == (0, 1, 0, 0, 'below')
    assert (1, 2, 0, 0, 'above') in {c.key for c in candidates}
    assert train.candidates(_page(), 'p', dict(label['symbol'], voice=4, staff=8, onset=6)) == candidates


def test_endpoints_cannot_switch_singers_or_go_backward():
    from tools import train_mark_context as train

    s = dict(x=20.0, y=64.0, x2=85.0)
    starts = train.candidates(_page(), 'crescendo', s)
    ends = train.candidates(_page(), 'crescendo', s, end=True)
    first = starts[0]
    assert train.pair(first, next(c for c in ends if c.key == (0, 1, 0, 4, 'below')))
    assert not train.pair(first, next(c for c in ends if c.key == (0, 2, 0, 2, 'below')))
    assert not train.pair(first, next(c for c in ends if c.key == (1, 1, 0, 2, 'above')))
    assert not train.pair(first, first)
    assert not train.pair(ends[0], first)


def test_grouped_splits_and_misses():
    from tools import train_mark_context as train

    records = []
    target = dict(staff=0, bar=0, voice=1, onset=0, placement='below')
    for group in (6, 2, 6, 1, 12, 3):
        records.append(dict(group=group, staves=_page(), labels=[
            dict(status='matched', mark='f', symbol={'x': 20.0, 'y': 58.0}, target=target, rule=target),
            dict(status='incomplete', mark='p'), dict(status='unmatched', mark='f'),
            dict(status='matched', mark='ff', symbol={'x': 20.0, 'y': 58.0},
                 target=dict(target, voice=9), rule=target)]))
    splits = list(train.folds(records, 5))
    assert len(splits) == 5
    assert sorted(g for split in splits for g in split) == [1, 2, 3, 6, 12]
    metrics = train.evaluate(records, 5, epochs=10)
    total = metrics['all']
    assert total['timed'] == 18 and total['incomplete'] == 6 and total['unmatched'] == 6
    assert total['available'] == total['rule'] == total['nearest'] == 6
    assert total['network'] <= 6
    assert sum(row['timed'] for row in metrics['folds']) == 18


def test_learner_and_portable_weights(tmp_path):
    import numpy as np
    from tools import train_mark_context as train

    x = np.array([[1., 0.], [0., 1.], [0., 0.]])
    tasks = [(x, 0), (x[::-1], 2), (x[:2], 0)]
    network = train.fit(tasks, epochs=60)
    output = train.score(network, x)
    assert output.argmax() == 0 and np.isfinite(output).all()
    path = tmp_path / 'parameters.npz'
    np.savez_compressed(path, **network)
    with np.load(path, allow_pickle=False) as stored:
        np.testing.assert_array_equal(train.score(stored, x), output)
    assert path.stat().st_size < 16000


def test_exclude_reserved_pages_before_opening_a_score(tmp_path, monkeypatch):
    import pytest
    from bench import reserved_pages

    source = tmp_path / 'reserved.pdf'
    monkeypatch.setattr(reserved_pages, 'index', lambda: {source: frozenset({2})})
    case = dict(pdf=str(source), pages=[1, 2], base_id='one', in_kit=False)
    with pytest.raises(ValueError, match='reserved page'):
        data.development_pages([case])


def test_add_the_rule_proposal_without_the_reference():
    import numpy as np
    from tools import train_mark_context as train

    def features(voice):
        rule = dict(staff=0, bar=0, voice=1, onset=0, placement='below')
        item = dict(status='matched', mark='f', symbol={'x': 20.0, 'y': 58.0}, rule=rule,
                    target=dict(rule, voice=voice))
        page = dict(group=0, staves=_page(), labels=[item])
        _, _, lists = next(train.prepare([page], with_rules=True))
        events, values = lists[0]
        assert sum(values[:, -1]) == 1
        assert events[values[:, -1].argmax()].key == train.target_keys(item, 'rule')[0]
        return values

    np.testing.assert_array_equal(features(1), features(2))


def test_keep_the_rule_when_the_candidate_list_misses_its_event():
    from tools import train_mark_context as train

    rule = dict(staff=0, bar=0, voice=1, onset=4, placement='below')
    item = dict(status='matched', mark='repeat', symbol={'x': 118.0, 'y': 58.0}, rule=rule, target=rule)
    _, _, lists = next(train.prepare([dict(group=0, staves=_page(), labels=[item])], with_rules=True))
    counts = train.check(item, lists, None, with_rules=True)
    assert counts['available'] == counts['losses'] == 0
    assert counts['rule'] == counts['network'] == counts['fallback'] == 1
