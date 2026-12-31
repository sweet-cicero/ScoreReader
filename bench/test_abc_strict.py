"""Measure ABC meter and written durations separately when a note needs a tie."""
from fractions import Fraction

import pytest

from bench.test_abc_e2e import RunnerStats, validate_abc_outputs
from scorereader.abc_export import to_abc
from scorereader.music import musicxml


def _score(folder, duration):
    note = dict(step='G', octave=4, alter=0, midi=67, voice=1, onset=0, length=duration)
    piano = dict(mark='p', voice=1, onset=0, placement='above')
    parts = [[dict(clef='G', key=0, time=(4, 4, None), notes=[note], dynamics=[piano])]]
    abc = folder / 'single.abc'
    xml = folder / 'single.musicxml'
    abc.write_text(to_abc(parts), encoding='utf-8')
    xml.write_text(musicxml(parts), encoding='utf-8')
    return abc, xml


@pytest.mark.parametrize('duration', [Fraction(5, 2), Fraction(5)])
def test_tie_preserves_valid_written_durations_in_an_irregular_bar(tmp_path, duration):
    abc, xml = _score(tmp_path, duration)
    stats = RunnerStats()
    parsed, meter, durations = validate_abc_outputs(abc, xml, use_external=False, stats=stats)
    assert not meter and durations
    assert (stats.strict_meter_ok, stats.strict_meter_relaxed) == (0, 1)
    assert (stats.strict_durs_ok, stats.strict_durs_relaxed) == (1, 0)
    bar, = parsed['voices']['P1']['bars']
    assert bar['duration'] == duration
    assert [d['mark'] for d in bar['dynamics']] == ['p']


def test_required_meter_still_rejects_an_irregular_bar(tmp_path):
    abc, xml = _score(tmp_path, Fraction(5, 2))
    with pytest.raises(AssertionError, match='meter'):
        validate_abc_outputs(abc, xml, use_external=False, force_strict=True)
