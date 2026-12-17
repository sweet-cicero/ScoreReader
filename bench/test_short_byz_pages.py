"""Check the notation on a final syllable that occupies a separate page."""
from scorereader.byzantine import _detect_family


def _family(font, text):
    return _detect_family([dict(fontname=font, text=char) for char in text])


def test_short_byzantine_endings():
    assert _family('Neanes', '\ue000\ue001\ue0d0\ue135') == 'Neanes'
    assert _family('EZPsaltica', '01ac') == 'EZ'
    assert _family('EZPsaltica', '\uf030\uf031\uf061\uf063') == 'EZ'


def test_short_examples_need_all_three_sign_types():
    for text in ('01aa', '01cc', 'acac', '0ac'):
        assert _family('EZPsaltica', text) is None
    assert _family('Times', '01ac') is None
    assert _family('Neanes', '\ue000\ue001\ue0d0\ue0d0') is None
