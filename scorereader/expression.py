"""Read tempo, expression, and navigation instructions near a staff."""
from __future__ import annotations

import re
from functools import lru_cache

from .markings import (BYZANTINE_DIRECTIONS, DIRECTIONS, ENGLISH_DIRECTIONS, ENSEMBLE_CUES,
                       SINGER_CUES, _ITALIAN_TEMPOS, _TEMPO_CHANGES)

_ENSEMBLE_START = re.compile(r"[1-9]\.|#[1-9]|(?:choir|clergy|trio):?|(?:people|chorus):|female|male|women[’']s|first|second", re.I)
_ENSEMBLE = re.compile(
    r'(?:(?:[1-9]\. |#[1-9] [-–] )?(?:(?:female |male )?(trio)|(clergy)|(choir)(?: to end)?)'
    r'|(people)|(?:first|second) (choir):|women[’\']s (trio):)', re.I)
_SINGER_LABEL = re.compile(r'(?:[1-9]\. )?(?:(choir)(?: and People)?|(clergy|trio|people|chorus)):(?: \(refrain\))?', re.I)
_PASS_NUMBER = r'(?:1st|2nd|3rd|[4-9]th)'
_SINGER_PASSES = re.compile(
    rf'(?:choir|clergy): {_PASS_NUMBER}(?:(?:, {_PASS_NUMBER})+,?)? (?:&|and) {_PASS_NUMBER} times?', re.I)
_NAMES = {text.lower().replace('.', ''): mark for mark, text in DIRECTIONS.items() if mark not in ENSEMBLE_CUES}
_NAMES.update({
    'with vigor; rhythm strongly marked (but not too fast!)': 'with-vigor-rhythm-strongly-marked',
    'legato sempre': 'legato', 'più lento': 'lento', 'piu lento': 'lento',
    'andant': 'andante',
    'andante, ma con giubilo': 'andante', 'andante con moto': 'andante',
    'maestoso e jubiloso': 'maestoso', 'vivace e leggiero possibile': 'vivace',
    'majestically (beat quarters)': 'majestically', 'gently flowing (in 2)': 'gently-flowing',
    'slowly (in 4)': 'slowly', 'not too fast (beat quarters)': 'not-too-fast',
    'joyfully (in one)': 'joyfully', 'majestic, with marked rhythm': 'majestic',
    'full choir': 'tutti',
    'optional solo': 'solo', 'may be sung as a solo': 'solo', 'chanter (solo)': 'solo',
    'rit': 'ritardando', 'ritard': 'ritardando', 'accel': 'accelerando',
    'modᵗᵒ': 'moderato', 'modto': 'moderato', 'sl slower': 'slightly-slower',
    'acceler': 'accelerando', 'rall': 'rallentando', 'riten': 'ritenuto',
    'espr': 'espressivo', 'espress': 'espressivo', 'cantab': 'cantabile',
    'tempo io': 'tempo-primo', 'allarg': 'allargando', 'con motto': 'con-moto',
    'e poco allarg': 'allargando', 'e poco allargando': 'allargando',
    'tempo 1': 'tempo-primo', 'tempo i': 'tempo-primo', 'piu mosso': 'piu-mosso', 'atempo': 'a-tempo',
    'da capo': 'da-capo', 'dal segno': 'dal-segno',
    'da capo al fine': 'da-capo-al-fine', 'da capo al coda': 'da-capo-al-coda',
    'dal segno al fine': 'dal-segno-al-fine', 'dal segno al coda': 'dal-segno-al-coda',
})
_ENDING_STARTS = {
    '1st', '2nd', '3rd', 'alternate', 'alternative', 'at', 'choir', 'clergy', 'final', 'finale', 'first',
    'for', 'if', 'ikos', 'intermediate', 'last', 'oikos', 'optional', 'original', 'prior', 'second', 'the',
    'third', 'typical',
}
_COUNT_WORDS = {'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'}
_PASS_SINGER = re.compile(r'third time \((?:clergy|choir|people|cantor)\):', re.I)
_PASS_CONDITION = re.compile(
    r'(?:' + '|'.join(sorted(_COUNT_WORDS)) + r') times \((?:within|during) [\w .,-]+\)'
    r'|\*(?: )?repeat (?:v\.|verse) [1-9]\d{0,2} while [\w .’,-]+'
    r'|(?P<verse>\(sung only when the (?:[\w-]+ ){1,4}is (?:to be sung again|repeated)\.\)'
    r'|\(this (?:verse|refrain) is (?:chanted|sung) before each of the following [\w-]+'
    r'(?:, as we prostrate once)?\.\))'
    r'|\((?:last|final) time, for (?:“[^”]+”|"[^"]+"), if [\w -]+ (?:is|are) sung\)', re.I)
_NAMED_SECTION = re.compile(
    r'(\()?repeat (?:sticheron|prosomion|idiomelon|hymn|verse|refrain) '
    r'(?:one|two|three|four|five|six|seven|eight|nine|ten|[1-9]\d?): (?:"[^"]+"|“[^”]+”)(?(1)\))', re.I)
_READ_ALOUD = re.compile(
    r'(?:READ|Read): (?:"[A-Z][\w .,;!’-]+[.!?…]"|“[A-Z][\w .,;!’-]+[.!?…]”|[A-Z][\w .,;!’-]+[.!?…])')
_RETURN_WORDS = re.compile(r"[A-Z][a-z’'-]* [A-Z][a-z’'-]+(?:\.{3}|…)")
_RETURN_TITLE = re.compile(r'repeat (?:"[^"]+(?:\.\.\.|…)"|“[^”]+(?:\.\.\.|…)”)', re.I)
_VERSE_RETURN = re.compile(
    r'\(repeat the [\w -]+ after (?:chanting|singing) each of the following verses, '
    r'and conclude with [\w -]+ below\.\)', re.I)
_MARGIN_PASSES = re.compile(r'first (?:' + '|'.join(sorted(_COUNT_WORDS)) + r') times|final time', re.I)
_WRITTEN_COUNT = re.compile(r'[*]?(?:' + '|'.join(sorted(_COUNT_WORDS)) + r') times', re.I)
_REPEAT_STARTS = {*_COUNT_WORDS, 'repeat', 'twice', 'thrice', 'when', 'final', 'intermediate', '3rd'}
_STARTS = {s.split()[0].rstrip(',;') for s in _NAMES} | _REPEAT_STARTS | _ENDING_STARTS | set(SINGER_CUES) | {
    'unis', 'div', 'continue',
    'ten', 'poco', 'molto', 'sempre', 'd', 'dcal', 'dsal', 'gradual', 'sing', 'sung', 'third', 'alleluia',
}
_MULTIPLIER = r'(?:[1-9][0-9]? ?[xX×]|[xX×] ?[1-9][0-9]?)'
_COUNT = re.compile(
    rf'{_MULTIPLIER}|\({_MULTIPLIER}\)|'
    r'(?:TWICE|THRICE|Thrice|(?i:(?:twice|thrice|[1-9][0-9]? times):'
    r'|\((?:twice|thrice)(?: with(?:out)? (?:a|the) (?:verse|refrain|response)(?: in between)?)?\)))'
)
_RESPONSE = re.compile(
    r"[A-Z][a-z'’]+,?(?: [A-Za-z'’]+,?){1,7}[.!?] \((?i:twice|thrice|[1-9][0-9]? times)\)")
_CHANGE_SUFFIX = re.compile(
    r' (?:more and more|to the end|molto al fine!?|(?:final|last) time|'
    r'\(repeat and (?:ritard|ritardando|rit\.) (?:very )?(?:last|final) verse only[!.]?\))$', re.I)
_MODIFIERS = ('poco a poco ', 'poco ', 'molto ', 'sempre ', 'gradual ')
_REPEAT = re.compile(
    r'repeat (?:(?:[a-z]+ ){0,4}'
    r'(?:hymn|verse|chorus|refrain|section|idiomelon|sticheron|stichera|troparion|kathisma|antiphon|apolytikion|above)'
    r'|(?:verse|section|hymn|idiomelon|sticheron|prosomion) \d{1,3}'
    r'|(?:1st|2nd|3rd|[4-9]th) section'
    r'|once|twice|(?:two|three|four|five|six|\d{1,2})(?: more)? times|as (?:needed|necessary)'
    r'|after (?:each|the) (?:[a-z]+ ){0,5}(?:petition|verse|response|refrain)s?)'
    r'(?: after [a-z ,]+|: [a-z ,]+|,? then (?:continue|sing|return) [a-z ,]+)?'
)
_LATER_PASS = re.compile(
    r'sing (?:the )?(?:fourth|fifth|sixth|[4-9]th) time(?: only)?|'
    r'(?:sing (?:the )?)?(?:third|3rd) time(?: only| with final ending|:)?|\(third time(?:\)|:)', re.I)
_FINAL_PASS = re.compile(r'\d{1,2} times \(final time [a-z ,.-]+\)', re.I)
_TIMES = re.compile(
    r'(?:(?:sing|sung)(?: first part)? (?:two|three|four|five|six|seven|eight|nine|ten|[1-9][0-9]?)'
    r'|[1-9][0-9]?) times(?: on the feast)?|(?:sing|sung) (?:twice|thrice)', re.I)
_CLOSING_COUNT = re.compile(r'\([1-9][0-9]? times\)\.?', re.I)
_FIRST_PASSES = re.compile(r'(?:first and second|1st and 2nd) times|\(1\)? & \(2\)', re.I)
_PSALM_VERSE = re.compile(r'Psalm [1-9]\d{0,2}:[1-9]\d{0,2}')
_REFRAIN_CHANGE = re.compile(r'refrain:? \((?:louder|softer)(?: and (?:more|less) [a-z-]+)? each time[!.]?\)', re.I)
_REFRAIN_TITLE = re.compile(
    r'(?:(?:alternate|traditional|intercessory) |ode [1-9](?:,| [-–]) |(?:first|second|third) antiphon [-–] )?'
    r'refrains?(?: [1-9]\d*)?[:.]?(?: [-–] tone [1-8]| of the (?:first|second|third) antiphon'
    r'| to (?:the )?(?:theotokion|theotokos|katavasia)\.?| & (?:heirmos|hiermos) of the \d(?:st|nd|rd|th) ode'
    r'| before the katavasia(?: of the \d(?:st|nd|rd|th) ode\.?| \(if the \d(?:st|nd|rd|th) kanon alone is sung as the katavasia\))?'
    r'| on verses from psalm \d{1,3}:?| \(odes? \d(?:[-–]\d)?\)| \(ps\. \d+:\d+(?: / \d+:\d+)?\)'
    r"| \(sung after each verse\):?| \(the '[a-g]'s may be (?:flatted|sharped)\.\))?", re.I)
_REFRAIN_COUNT = re.compile(r'Alleluia [1-9][0-9]?[xX]')
_REPEAT_TEMPO = re.compile(r'repeat \d{1,2} times, (?:quickly|slowly), when singing \d{1,3} [a-z. ]+', re.I)
_TITLE = re.compile(r'“[\w .,…!?‘’\'-]+”,?(?: above)?\)?', re.I)
_REPEAT_PREFIX = re.compile(r'(?:after (?:[a-z]+ ){0,5}(?:[a-z]+|\d+),|now|\(?then|clergy|choir|people|cantor) ', re.I)
_TITLE_END = re.compile(r'[.,…]+["”ʺ\x94],?\)?')
_REPEAT_SUFFIX = re.compile(
    r'(?:after each (?:of the (?:next|following) \d+ )?verses?\.?\)?:?'
    r'|on the previous page\.?'
    r'|(?:and )?then,? (?:sing |continue |(?=“))[\w .,‘’“”…\'-]+\)?)', re.I,
)
_TEMPOS = _ITALIAN_TEMPOS.union(ENGLISH_DIRECTIONS)


_ASSIGNMENT = re.compile(r'\[once by the [a-z]+, and twice by the [a-z]+\]', re.I)
_SHORT_COUNT = re.compile(r'\((?:two|three|four|five) times\)|\[(?:twice|thrice)\]', re.I)
_PASS_ENDING = re.compile(r'for the ending[-–](?:first|second|third) time', re.I)
_ENDING_LABEL = re.compile(
    r'(?:(?:intermediate|final|original|alternate|alternative|typical|optional|o?ikos|for the|prior to final|'
    r'optional third|final refrain|alternate first|third|final & third|for the final|1st|2nd|3rd) ending|'
    r'final (?:time|refrain|phrase|cadence|response)|finale|first time endings|'
    r'alternate melody [(]for the third time[)]|alternat(?:e|ive) ending (?:- sticheron [1-9]|'
    r'[1-9] [(][a-z .’‘-]+[)]|by [a-z .’‘-]+)|'
    r'(?:last|first) time only|last time|(?:second|third) and final time|(?:at )?the third time, end with the following|'
    r'if repeated|third time: (?:clergy|choir|people)|choir: first and third time|clergy: second and fourth time|'
    r'1st ending (?:sunday|monday|tuesday|wednesday|thursday|friday|saturday)):?', re.I)


def ending_label(text: str) -> bool:
    """Identify a direction above the start of a repeated passage or its alternate ending."""
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1].strip()
    if text.startswith('*'):
        text = text[1:].removeprefix(')').strip()
        if text.startswith('(') and text.endswith(')'):
            text = text[1:-1].strip()
    return text in ('Final', 'Final:', 'FINAL:') or bool(
        _ENDING_LABEL.fullmatch(text) or _PASS_ENDING.fullmatch(text))


_QUOTED_CUE = r'(?:"[^"]+"|“[^”]+”)'
_PERFORMANCE_NOTE = re.compile(r'Performance note: \S[^\r\n]*[.!?]["”)]?', re.I)
_SECTION_NOTE = re.compile(
    rf'(?:\* )?Note: {_QUOTED_CUE} and/or {_QUOTED_CUE} is sung in the tone and melody that (?:follows|is to follow)\.?', re.I)
_VERSION_PAGES = re.compile(r'Byzantine notation on page \d+ Alternate melody on page \d+(?: & \d+)?', re.I)
_VERSION_TITLE = re.compile(
    r'(?:alternate (?:amens|beginning|setting in tone [1-8]|text)|variations|'
    r'alternat(?:e|ive) (?:(?:popularized|beginning|fancy) )?'
    r'(?:version|troparion(?: [-–] tone [1-8])?|voicing(?: \(melody in (?:alto|soprano|tenor|bass)\))?|'
    r'melodies|melody(?:-for the th(?:ir|ri)d time| by [\w .’–-]+ \([\w .’–-]+\))?))', re.I)


def version_title(text: str) -> bool:
    """Identify a label for an alternate melody, voicing, or text."""
    token = text.strip('*: ')
    if token.startswith('(') and token.endswith(')'):
        token = token[1:-1].strip('*: ')
    return token == 'Alternate' or bool(_VERSION_TITLE.fullmatch(token) or _VERSION_PAGES.fullmatch(text))


_SERVICE_NOTE = re.compile(
    r'\(When (?:one priest is serving|two or more priests are serving\. If there are many priests, sing slowly\.)\)', re.I)
_PERFORMANCE_FOOTNOTE = re.compile(
    r'(?:\* )?\(By the law of attraction, the [A-G] in these places is only slightly (?:sharped|flatted)\.\)'
    r'|\* alternate words|\(Irregular melody\)'
    r'|The easiest way to sing this [^.!?]{1,55} steady ison on a [A-G] throughout[^.!?]{0,70}\. '
    r'Alternatively, the indicated moving ison can be sung [^.!?]{1,74} as a 2nd drone\.', re.I)
_ALTERNATING_REFRAINS = re.compile(r'Alternate the two [“"][^"”]+[”"] refrains throughout the litany\.?', re.I)
_RESPONSE_NOTE = re.compile(
    r'After singing each of the [a-z]+ \([1-9]\d*\) verses, sing the following refrain\.'
    r'|After each of the following stich(?:os|oi), which can be (?:chanted or read|read or chanted) ?, '
    r'sing the refrain of the troparion below:'
    r'|Sing the proper response for each petition given:'
    r'|We respond to this last verse with the following refrain:'
    r'|Or, according to some traditions, this refrain is used\.'
    r'|\(Use this as an alternate for #\d+, or extra response, if needed\.\)'
    r'|\(On the feast, sing refrain [A-Z]\. On a Sunday, before leave-taking, sing refrain [A-Z] on the next page\.\)'
    r'|\(Psalm verses may be done before each refrain, ending with Glory/Both Now combined before the last time\. '
    r'Otherwise, sing it as it is written\.\)'
    rf'|\(Note: The choir responds {_QUOTED_CUE} after each of the following verses of Psalm \d+ '
    r'is chanted by the priest\. Following verse \d+, do the (?:ritard|ritardando) at the end of the refrain\.\)', re.I)
_SECTION_CHOICE = re.compile(
    rf'[12]\. {_QUOTED_CUE}(?: alone\.?)?'
    rf'|3\. {_QUOTED_CUE} (?:and|&) {_QUOTED_CUE} together'
    r'(?:\.{1,2}|(?P<sequence>\.?: sing #1 (?:followed by|plus) #2\.))', re.I)
_ARROW = r'(?:-{1,3}(?:»|>>?)|[→⇒])'
_DESTINATION_ARROW = re.compile(
    rf'to (?:page|pg\.) (?:{_ARROW} [1-9]\d*|[1-9]\d* {_ARROW})'
    rf'|(?:to (?!page\b|pg\.)(?:[\w.’\'-]+(?: [\w.’\'-]+){{0,7}}|{_QUOTED_CUE})'
    rf'|continue with {_QUOTED_CUE}) {_ARROW}(?: (?:pg\.|page) [1-9]\d*)?', re.I)
_DOXOLOGY_START = re.compile(r'Now sing the (?:Great )?Doxology in tone [1-8]\b', re.I)
_DOXOLOGY = re.compile(_DOXOLOGY_START.pattern + r'.{0,218}\.["”]?', re.I)
_NEXT_VERSE = re.compile(
    r'now sing the (?:first|second|third|fourth) (?:sticheron|troparion|hymn) for the saint, then '
    rf'(?:verse [1-9]\d*\.|{_QUOTED_CUE}\.?)', re.I)
_REPEAT_AND_CONTINUE = re.compile(
    r'(?:now )?repeat (?:the (?:first|second|third|previous|preceding) (?:idiomelon|sticheron|troparion|hymn)'
    r'(?: on page [1-9]\d*)?|(?:prosomion|prosomia|stichera) [1-9]\d*), (?:and )?then continue with '
    rf'(?:the )?(?:(?:following|glory(?:/both now)?)[.:]|{_QUOTED_CUE}\.?)'
    r'|(?:now )?repeat (?:stichera|troparion|verse) [1-9]\d* on (?:the )?previous page, (?:and )?then '
    r'(?:sing|chant) verse [1-9]\d* below\.', re.I)
_SPOKEN_CALL = re.compile(
    r'(?:deacon|priest): (?:dh?[iy]namis(?:! or with strength!| \(with strength\)!|!)'
    r'|with strength(?:!? or dh?[iy]namis!|! \[dh?[iy]namis!\]|! \(dh?[iy]namis!\)|!))', re.I)
_SING_AGAIN = re.compile(
    r'after (?:dh?[iy]namis|the (?:refrain|verse|response)), (?:sing|chant) '
    r'(?:one more time|again) from the beginning\.?', re.I)
_PREVIOUS_TITLE = re.compile(
    r'\(repeat (?:troparion|sticheron|verse) (?:[a-z]|[1-9]\d*) on (?:the )?previous page: '
    r'["“][^"”]{1,96}?(?:…|(?: ?\.){3,4})["”]?\)', re.I)
_VERSE_DESTINATION = re.compile(rf'\(then continue with {_QUOTED_CUE}\)?', re.I)
_SUNG_SEQUENCE = re.compile(
    rf'sing twice, then {_QUOTED_CUE},? and (?:repeat again|sing a third time); then {_QUOTED_CUE}'
    rf'(?:, and continue with {_QUOTED_CUE})?', re.I)
_NUMBERED_RETURN = re.compile(r'([2-9])\. (?:choir|clergy|trio|people): repeats no\. ([1-9])\.', re.I)
_SECTION_REPEAT = re.compile(
    r'(?:clergy|choir|cantor|people): repeat no\. [1-9]\d?'
    r'|\[repeat [\w ]+(?:…|\.{3})\]'
    r'|\(repeat “[^”]+” on (?:the )?previous page\)|\(and repeat\)', re.I)
_CLOSING_REPEAT = re.compile(
    r'\(repeat the (?:previous|preceding) (?:hymn|verse|refrain|sticheron|idiomelon)\)'
    r'|\(repeat the same (?:hymn|verse|refrain|sticheron|idiomelon), ?(?:"[^"]+"|“[^”]+”)\)?'
    r'|\((?:twice|thrice), without a verse in between\.?\)|sing (?:twice|thrice)', re.I)
_MARGIN_REPEAT = re.compile(
    r'repeat, except last time move on|repeat twice, then the third time with the 3rd ending:', re.I)
_PREVIOUS_PAGE = re.compile(r'go to (?:the )?previous page\.?', re.I)
_NEXT_ENDING = re.compile(r'[*]?alternat(?:e|ive) ending (?:on )?next page', re.I)
_RUBRIC = re.compile(
    r'\[repeat (?:the above|[\w .,…’\'-]+ with the refrain|\w+ times for a total of \w+\.)\]'
    r'|\(twice, without a verse in between\)'
    r'|\(then,? repeat the above(?: \w+)?\.?\)\.?'
    r'|after completing verse \d+, repeat \w+ \d+, “[^”]+” (?:and )?then sing verse \d+ '
    r'(?:below and continue with|on the following page, and) \w+ \d+\.'
    r"|following [\w .’'-]+ prayers?, sing the [\w .’'-]+, as on the (?:next|following) page, "
    r'(?:twice|(?:two|three|four|five) times)\.'
    r'|[(]with final ending[.]?[)]'
    r'|then,? repeat the above\.'
    r'|when repeated immediately|last time|(?:intermediate|final) ending'
    r'|\((?:3rd|final) time\)|(?:1st|2nd|3rd|[4-9]th|third) time:'
    r'|third time: (?:clergy|choir|people|the clergy sing “[^”]+” and repeat “[^”]+”)'
    r'|\(sung (?:twice|thrice)\)|\(repeat if (?:needed|necessary)\)'
    r'|\(repeat this refrain after each verse of the [a-z]+\.\)'
    r'|\(sing the first set (?:twice|thrice), then sing the second set once, for a total of \d+\.'
    r"(?: other versions may also be sung at the [a-z]+['’]s discretion\.)?\)"
    r'|\(repeat (?:stichera|sticheron|troparion) [a-z](?: “[^”]+”)?\)'
    r'|\(at this point the \w+ of the [\w ]+ is chanted \w+ times with its verse after the \w+ time\.\)'
    r'|\(repeat the \w+ above\)\.'
    r'|\(on [\w -]+, the above is repeated\.\)'
    r'|repeat (?:twice, then the third time|“[^”]+”) with the (?:following )?final ending:'
    r'|repeat the same \w+ above, then continue with [\w ]+ on the next page\.'
    r'|repeat the \w+ above \([^)]+…\)'
    r'|\(repeat \w+ [a-z] on (?:the )?previous page: “[^”]+”\)'
    r'|\(?repeat, but (?:instead of “[^”]+”,? we )?end with “[^”]+(?:\.”|”,? have mercy on us\.)\)?'
    r'|and repeat: “[^”]+”', re.I,
)


_CONTINUE = re.compile(
    rf'(?i:continue with {_QUOTED_CUE} {_ARROW})'
    r'|(?i:(\()?continue (?:to|with) (?:"[\w .,…!?‘’\'-]+"|“[\w .,…!?‘’\'-]+”)(?: etc)?[.]?(?(1)\)))'
    r'|(?i:proceed to (?:"[^"]+"|“[^”]+”) in tone [1-8]\.?)'
    r'|(?i:proceed immediately (?:to|with)) [A-Z][\w-]+(?: [A-Z][\w-]+)*[.]?')
_DAY_DESTINATION = re.compile(
    r'on (?:mon|tues|wednes|thurs|fri|satur|sun)days, continue with (?:slow )?(?:stichera|verses) on page [1-9]\d*'
    r'(?: or with brief (?:stichera|verses) on page [1-9]\d*)?\. on other days continue on (?:the )?'
    r'(?:following|next) page\.', re.I)
# A printer can omit the final bracket or substitute a brace.
_CATCHWORD = re.compile(r'\[(?!repeat\b)(?=[^\[\]]*[^\W_\d])[^\[\]]{1,96}?(?:…|\.{3})[ ._”"]*[\]}]?', re.I)
# Some Windows fonts return control codes for typographic punctuation.
_FOOTER_PUNCTUATION = str.maketrans('\x91\x92\x93\x94', '‘’“”')
_FOOTER_LABEL = re.compile(
    r'\s*(?:repeat|refrain|verse|psalm|alternative ending|some text|page|stanza|ending)\b', re.I)


def _continuation(text):
    """A catchword can end with punctuation from the first line of the next page."""
    if not text.startswith('[') or len(text) > 100:
        return False
    if text.endswith((']', '}', '[')):
        phrase = text[1:-1]
    elif text.endswith((',', '.', '//')):
        phrase = text[1:]
    else:
        return False
    if '[' in phrase or ']' in phrase or '*' in phrase or _FOOTER_LABEL.match(phrase):
        return False
    if re.match(r'\s*ps\.\s*\d', phrase, re.I) or sum(c.isalpha() for c in phrase) < 2:
        return False
    return True


_PAGE_TURN = re.compile(
    r'(\()?continue on (?:the )?next page(?: with (?:verse [1-9]\d*|the (?:kathisma|refrain|chorus)))?\.?(?(1)\))'
    r'|\(continue with the (?:prokeimenon|kathisma|refrain|chorus) on the next page\.?\)'
    r'|(?P<section>\(continue with the following (?:stichoi \(verses\)|verses) and '
    r'(?:troparia|katavasiae) of the (?:[\w&-]+ ){1,12}(?:odes?|canon)\.?\))'
    rf'|after (?:singing|chanting) {_QUOTED_CUE},? continue (?:to|on) (?:the )?next page\.?'
    rf'|now (?:sing|chant) (?:the )?{_QUOTED_CUE}(?: and (?:the )?{_QUOTED_CUE})? in tone [1-8] '
    r'as in (?:the )?(?:[\w-]+ ){1,5}book\.(?: conclude (?:the )?(?:[\w-]+ ){0,3}[\w-]+\.)?'
    r'|now turn to page [1-9]\d* and (?:sing|chant) the (?:great doxology|refrain|troparion) in tone [1-8]\.?'
    r'|\(pause at this point for the entrance\. then continue on (?:the )?next page\.?\)'
    r'|proceed to one of the (?:two|three) refrains on the (?:following|next) page\.?'
    r'|continue on to either page [1-9]\d* \(long version\) or page [1-9]\d* \(short version\)\.?', re.I)
_REFRAIN_INSTRUCTION = re.compile(
    r'sing (?:the )?(?:alleluia|refrain|chorus) only at (?:the )?(?:very )?end'
    r'|s[ui]ng (?:after each (?:psalm )?verse|before and after the (?:gospel reading|reading of the gospel))'
    r'|repeat as (?:needed|necessary) alternating with (?:the )?verses(?: below)?'
    r'|repeat (?:\d+|two|three|four|five|six|seven|eight|nine|ten) times for a total of (?:\d+|[a-z]+)', re.I)
_ENTRY_CUE = re.compile(
    r'(\[)?sung after the (?:1st|2nd|3rd|[4-9]th|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth) ode(?(1)\])'
    r'|\(sung after (?:glory(?:, (?:both )?now and ever)?|(?:both )?now and ever)\)', re.I)
_VERSE_END = re.compile(r'End here after [Vv]erse [1-9][0-9]?\.?')


_PITCH_INSTRUCTION = re.compile(
    r'(?:tone \d+, (?:first|second|third|fourth) mode - )?'
    r'(?:(?:may be |typically )?sung (?:(?:in|as) soft chromatic )?'
    r'|soft chromatic(?:[,:]? | ?- ?)(?:(?:is )?sung )?)'
    r'with (?:[A-G][- ]|"[A-G]" |“[A-G]” )(?:flat|sharp|natural)\.?', re.I)


def _pitch_instruction(text: str) -> bool:
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1]
    return bool(_PITCH_INSTRUCTION.fullmatch(text))


def page_destination(item: dict) -> dict | None:
    """Keep the complete destination at the position of its first printed line."""
    text = item['contents']
    phrase = ' '.join(text.split())
    if not _PAGE_TURN.fullmatch(phrase):
        return None
    # Include blank lines in the line height.
    lines = text.splitlines()
    height = (item['bottom'] - item['top']) / len(lines)
    top = item['top'] + next(i for i, line in enumerate(lines) if line.strip()) * height
    return dict(text=phrase, x0=item['x0'], x1=item['x1'], top=top, bottom=top + height, page_turn=True)


def printed_instructions(page) -> list[dict]:
    """Read printed score instructions from PDF text annotations."""
    try:
        annotations = getattr(page, 'annots', ())
    except (AttributeError, KeyError, TypeError, ValueError):
        # A damaged annotation must not prevent recognition of the score.
        return []
    words = []
    for item in annotations:
        data = item.get('data', {})
        text = item.get('contents')
        # Require the print flag. Ignore invisible, hidden, and no-view annotations.
        flags = data.get('F', 0)
        if (getattr(data.get('Subtype'), 'name', '') != 'FreeText'
                or not isinstance(flags, int) or not flags & 4 or flags & (1 | 2 | 32)
                or data.get('CA') == 0 or not isinstance(text, str) or len(text) > 256):
            continue
        left, top, right, bottom = (item.get(k) for k in ('x0', 'top', 'x1', 'bottom'))
        if not (all(isinstance(v, (int, float)) for v in (left, top, right, bottom))
                and left < right and top < bottom):
            continue
        phrase = ' '.join(text.split())
        if destination := page_destination(item):
            words.append(destination)
        elif _pitch_instruction(phrase) or _VERSION_PAGES.fullmatch(phrase):
            words.append(dict(text=phrase, x0=left, x1=right, top=top, bottom=bottom))
        elif 'and repeat:' in text.lower():
            from .byz_repeats import annotation_lines

            words.extend(w for w in annotation_lines(item) if w['text'].lower().startswith('and repeat:'))
    return words


def optional_sharp(text: str) -> str | None:
    """Return the pitch letter only when the complete instruction names the same pitch each time."""
    if '♯' not in text or len(text) > 256:
        return None
    choice = re.search(r'\buse of (?:an? )?([A-G])♯ (?:in the places |where )marked with ♯ is optional\.?$', text, re.I)
    if not choice:
        return None
    letter = choice[1].upper()
    # If a pitch lacks its sign, leave the chord unchanged.
    pitches = re.findall(r'\b[A-G]\b♯?', text)
    return letter if set(pitches) == {letter + '♯'} else None


def _numbered_return(text):
    match = _NUMBERED_RETURN.fullmatch(text)
    return bool(match and int(match[2]) < int(match[1]))


def repeat_rubric(text: str) -> bool:
    if _numbered_return(text):
        return True
    return bool(ending_label(text) or _MARGIN_REPEAT.fullmatch(text) or _NEXT_ENDING.fullmatch(text)
                or _SHORT_COUNT.fullmatch(text) or _ASSIGNMENT.fullmatch(text) or _RUBRIC.fullmatch(text)
                or _SECTION_REPEAT.fullmatch(text) or text.lower() == '(repeat).')


@lru_cache(maxsize=512)
def normalize(text: str, *, direction: bool = False) -> str | None:
    """Return the direction name only if the complete phrase is a score instruction."""
    # A pronunciation guide can span several lines. Keep the shorter limit for other phrases.
    if direction and text and _LANGUAGE_GUIDE.fullmatch(text):
        return 'performance-note'
    if not text or len(text) > 256:
        return None
    if direction and re.fullmatch('❉+', text):
        return 'performance-note'
    if direction and _CATCHWORD.fullmatch(text):
        return 'proceed'
    if direction and re.fullmatch('➔+', text):
        return 'proceed'
    # A speed in beats per minute can omit the beat symbol.
    if re.fullmatch(r'[1-9]\d{1,2} bpm', text, re.I):
        return 'tempo'
    if text.lower() == '(optional)':
        return 'optional' if direction else None
    if direction and text in ('Women (unison)', 'Men (unison)'):
        return 'unison'
    if direction and text in ('All:', 'Women:', 'Men:'):
        return 'verse-singers'
    if (text == ENSEMBLE_CUES['verse-singers']
            or direction and re.fullmatch(r'(?:all|women|men): [1-9]\.?', text, re.I)):
        return 'verse-singers'
    if direction and (_REFRAIN_TITLE.fullmatch(text) or _REFRAIN_CHANGE.fullmatch(text)
                      or re.fullmatch(r'refrain(?: [1-9]\d*)?:? \((?:choir|people|all)\)', text, re.I)):
        return 'refrain'
    if direction and (_PSALM_VERSE.fullmatch(text) or _SPOKEN_CALL.fullmatch(text)
                      or _SECTION_NOTE.fullmatch(text) or _RESPONSE_NOTE.fullmatch(text)
                      or _SERVICE_NOTE.fullmatch(text) or _PERFORMANCE_FOOTNOTE.fullmatch(text) or _ALTERNATING_REFRAINS.fullmatch(text)
                      or _PERFORMANCE_NOTE.fullmatch(text) or optional_sharp(text) or _EDITORIAL_NOTE.fullmatch(text)
                      or _SINGING_ENTRY.fullmatch(text) or _SINGING_NOTE.fullmatch(text)
                      or _VOCAL_FOOTNOTE.fullmatch(text) or _PHONETIC_HINT.fullmatch(text)):
        return 'performance-note'
    if direction and version_title(text):
        return 'section-choice'
    if direction and (choice := _SECTION_CHOICE.fullmatch(text)):
        return 'repeat' if choice['sequence'] else 'section-choice'
    if direction and _READ_ALOUD.fullmatch(text):
        return 'read-aloud'
    if direction and (_pitch_instruction(text) or _TONE_PITCH.fullmatch(text)
                      or re.fullmatch(r'pitch (?:[A-G][♯♮♭]?|w/Deacon)', text, re.I)):
        return 'pitch-cue'
    if direction and (text.lower() == 'keep going' or _PAGE_TURN.fullmatch(text) or _ENDING_PAGE.fullmatch(text)
                      or _VERSE_DESTINATION.fullmatch(text) or _PREVIOUS_PAGE.fullmatch(text)
                      or _DAY_DESTINATION.fullmatch(text) or _NEXT_VERSE.fullmatch(text)
                      or _DOXOLOGY.fullmatch(text) or _DESTINATION_ARROW.fullmatch(text)):
        return 'proceed'
    if direction and (text.lower() in ('repeat here', 'twice', 'thrice', 'twice.', 'thrice.') or _WRITTEN_COUNT.fullmatch(text)
                      or _MARGIN_PASSES.fullmatch(text) or _CLOSING_REPEAT.fullmatch(text)
                      or _PASS_CONDITION.fullmatch(text) or _PASS_SINGER.fullmatch(text)
                      or _NAMED_SECTION.fullmatch(text) or _SUNG_SEQUENCE.fullmatch(text)
                      or _REPEAT_AND_CONTINUE.fullmatch(text)
                      or _RETURN_TITLE.fullmatch(text) or _PREVIOUS_TITLE.fullmatch(text) or _VERSE_RETURN.fullmatch(text)
                      or _RETURN_WORDS.fullmatch(text) or _SING_AGAIN.fullmatch(text)):
        return 'repeat'
    if direction and text in ('NB', 'N.B.'):
        return 'no-breath'
    # A number in parentheses needs a confirmed direction. The lyrics can contain verse numbers.
    if direction and re.fullmatch(r'\([2-9]\)', text):
        return 'repeat'
    if text.count('"') == 2 and 'repeat' in text.lower():
        # Keep the source title and spacing for export. Use standard quotation marks only for the lookup.
        text = _quotes(re.sub(' +', ' ', text))
    if _CONTINUE.fullmatch(text) or _ENTRY_CUE.fullmatch(text):
        return 'proceed'
    if _VERSE_END.fullmatch(text):
        return 'fine'
    if repeat_rubric(text):
        return 'repeat'
    if re.fullmatch(r'[1-9](?:, [1-9])*:', text):
        numbers = text[:-1].split(', ')
        return 'repeat' if numbers == sorted(set(numbers)) else None
    if re.fullmatch(r'proceed to the (?:first|second|third|fourth|next) (?:hymn|verse|refrain)(?: of [a-z ]+)?\.', text, re.I):
        return 'proceed'
    if len(text) > 128:
        return None
    if suffix := _CHANGE_SUFFIX.search(text):
        mark = normalize(text[:suffix.start()])
        return mark if mark in _TEMPO_CHANGES else None
    if text.lower().rstrip('.') == 'allᵒ':
        return 'allegro'
    if text.lower().rstrip('.') == 'modᵗᵒ':
        return 'moderato'
    if re.fullmatch(r'(?:soprano|alto|tenor|bass) \(ad lib\.?\)', text, re.I):
        return 'ad-lib'
    if direction and _SINGER_PASSES.fullmatch(text):
        return 'repeat'
    if direction and (label := _SINGER_LABEL.fullmatch(text)):
        role = label[label.lastindex].lower()
        return 'choir' if role == 'chorus' else role
    if group := _ENSEMBLE.fullmatch(text):
        return group[group.lastindex].lower()
    if text == 'ATTOS*':
        return 'at-the-tempo-of-speech'
    if text.lower() == 'ten.':
        return 'tenuto-text'
    if text.lower() == 'rit:':
        return 'ritardando'
    if re.fullmatch(r'unison,? ison *= *[a-g][♯♮♭]?', text, re.I):
        return 'unison'
    if speed := re.fullmatch(r'(slower|faster) by 1/[2-9]', text, re.I):
        return speed[1].lower()
    if text.lower() == '(echo)':
        return 'echo'
    if re.search(r'\beither [A-G][♯♮♭] or [A-G][♯♮♭]', text, re.I):
        return 'pitch-options'
    if re.fullmatch(r'maestoso \(broad (?:&|and) majestic\)', text, re.I):
        return 'maestoso'
    if re.fullmatch(r'\(Optional; if the (?:soprano|alto|tenor|bass) part is sung as a solo, may be hummed\.\)', text, re.I):
        return 'may-be-hummed'
    if _NAMES.get(text) in BYZANTINE_DIRECTIONS:
        return _NAMES[text]
    # A beat unit can complete a direction. Keep the closing parenthesis in the lookup.
    phrase = text[1:-1].strip() if text.startswith('(') and text.endswith(')') else text
    if _REFRAIN_INSTRUCTION.fullmatch(phrase.rstrip('.')):
        return 'repeat'
    if phrase.lower() == 'unis.':
        return 'unison'
    if phrase.lower() == 'div.':
        return 'divisi'
    english = _NAMES.get(phrase.lower().rstrip('.!;'))
    if english in SINGER_CUES or english in ENGLISH_DIRECTIONS:
        return english
    if text.lower() == 'slowly if one priest and no deacon':
        return 'slowly'
    if re.fullmatch(r"\(Sung slowly to [\w ',.-]+\)", text, re.I):
        return 'sung-slowly'
    if (_COUNT.fullmatch(text) or _FINAL_PASS.fullmatch(text) or _REPEAT_TEMPO.fullmatch(text)
            or _TIMES.fullmatch(phrase) or _REFRAIN_COUNT.fullmatch(text) or text == 'Twice'
            or _RESPONSE.fullmatch(text)
            or _FIRST_PASSES.fullmatch(text) or _LATER_PASS.fullmatch(text) or _CLOSING_COUNT.fullmatch(text)):
        return 'repeat'
    if prefix := _REPEAT_PREFIX.match(text):
        command = text[prefix.end():]
        return 'repeat' if command.lower().startswith('repeat') and normalize(command) == 'repeat' else None
    if direction and text.startswith('[') and not text.endswith(']') and _continuation(text):
        return 'proceed'
    if text.startswith('[') and text.endswith(']'):
        command = text[1:-1].strip()
        if direction and _ALTERNATING_REFRAINS.fullmatch(command):
            return 'performance-note'
        if '[' not in command and ']' not in command:
            inner = normalize(command)
            if inner in _TEMPO_CHANGES or inner == 'tempo-primo':
                return inner
            if inner in _TEMPOS and not (direction and command.endswith((',', '.')) and command.islower()):
                return inner
            if direction and _continuation(text):
                return 'proceed'
        if re.fullmatch(r'repeat [\w .,…’\'-]+ with the refrain(?: but the following ending)?', command, re.I):
            return 'repeat'
        return 'repeat' if command.lower().startswith('repeat') and normalize(command) == 'repeat' else None
    if ' “' in text:
        instruction, title = text.split(' “', 1)
        quoted = '“' + title
        if (match := _TITLE.match(quoted)) and normalize(instruction) == 'repeat':
            suffix = quoted[match.end():]
            if not suffix or (suffix.startswith(' ') and _REPEAT_SUFFIX.fullmatch(suffix[1:])
                              and suffix.count('“') == suffix.count('”')):
                return 'repeat'
        return None
    if re.search(r'[^a-zA-ZùÙ0-9 .(),*&:]', text):
        return None
    key = ' '.join(text.lower().strip('() *,').replace('.', '').split())
    if re.fullmatch(r'attacca (?:mvt|movement) (?:[ivxl]+|[1-9]\d{0,2})', key):
        return 'attacca'
    # Two separate pitch letters above consecutive notes can specify an ison.
    if key == 'd c' and '.' not in text:
        return None
    key = re.sub(r'^d ([cs])\b', r'd\1', key)
    key = re.sub(r'^d([cs])al\b', r'd\1 al', key)
    if _REPEAT.fullmatch(key.rstrip(':')) or re.fullmatch(r'repeat:(?: [a-z ,]+)?', key):
        return 'repeat'
    for prefix in _MODIFIERS:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    if _NAMES.get(key) in SINGER_CUES and text.count('(') != text.count(')'):
        return None
    return _NAMES.get(key)


def _key(text: str) -> str:
    return text.lower().strip('()[] ,*:;!').replace('.', '')


def _numeric_start(text: str, row: list[dict], i: int) -> bool:
    if _COUNT.fullmatch(text):
        return True
    if i + 1 == len(row):
        return False
    # The PDF can put the multiplier and the number in separate words.
    first = _key(text)
    if first.isdigit():
        return _key(row[i + 1]['text']) in ('times', 'x', '×')
    return first in ('x', '×') and _key(row[i + 1]['text']).isdigit()


def _quotes(text: str) -> str:
    """Use visible quotation marks because a straight double quote ends an ABC annotation."""
    text = text.replace('\x93', '“').replace('\x94', '”').replace('ʺ', '"')
    if text.count('"') == 2:
        text = text.replace('"', '“', 1).replace('"', '”', 1)
    return text.replace('“ ', '“').replace(' ”', '”')


def _phrase(row: list[dict], start: int) -> tuple[int, str, str] | None:
    """Prefer a complete navigation instruction over separate D.C. and Fine marks."""
    words = []
    match = None
    first = row[start]
    height = first['bottom'] - first['top']
    key = _key(first['text']).split(' ')[0]
    repeat = (key in _REPEAT_STARTS or key in _ENDING_STARTS or key in ('sing', 'sung')
              or _numeric_start(first['text'], row, start))
    limit = 20 if repeat or key in ('continue', 'proceed', 'sung', 'optional') else 6
    for j in range(start, min(start + limit, len(row))):
        word = row[j]
        # A printer can leave a wider gap before the beat unit.
        reach = 2 if word['text'].lower() in ('(beat', '(in') else 1.1
        if j > start and word['x0'] - row[j - 1]['x1'] > reach * height:
            break
        token = word['text'].strip()
        if (repeat and match and '”' in match[2]
                and _key(token) in ('and', 'then', 'after', 'on')):
            break
        if not repeat and normalize(token) not in ENGLISH_DIRECTIONS:
            # Keep the colon in an isolated heading. A role can follow the same words.
            if key != 'third' or (j + 1 < len(row) and row[j + 1]['x0'] - word['x1'] < 2 * height):
                token = token.rstrip(':')
            if (token.startswith('[') and normalize(token[1:]) in _TEMPOS
                    and not any(w['text'].endswith(']') and any(c.isalpha() for c in w['text'])
                                for w in row[j:j + 6])):
                token = token[1:]
        if repeat and words and (token in ('.', '...', '…', ',', ')', ']', ':', '")', '”)', 'ʺ)', '\x94)')
                                 or _TITLE_END.fullmatch(token)):
            words[-1] += token
        elif not token or (j > start and not any(c.isalpha() for c in token)
                           and not (repeat and token.rstrip('.,)').isdigit())
                           and not (key == 'continue' and (_TITLE_END.fullmatch(token) or re.fullmatch(_ARROW, token)))
                           and not (key == 'proceed' and words[-1].lower() == 'tone' and re.fullmatch(r'[1-8]\.?', token))
                           and not (repeat and token == '×')
                           and not (words[-1].lower().rstrip('.') in ('mvt', 'movement') and token.isdigit())
                           and not (repeat and token in ('"', '“', '”', 'ʺ', '\x93', '\x94'))
                           and not (key == 'unison' and token == '=' and words[-1].lower() == 'ison')
                           and token != '&'
                           and not (token == '-' and words[0].lower() in ('jubilantly', 'meditatively'))
                           and not (token == '-' and ending_label(' '.join(words)))
                           and not (key in ('slower', 'faster') and re.fullmatch(r'1/[2-9]', token))
                           and not (words[-1].lower() == 'tempo' and token == '1')
                           and not (words[-1].lower() == 'brisk' and token == '4)')
                           and not (words[-1].lower() == '(in' and token.endswith(')'))):
            break
        else:
            words.append(token)
        text = ' '.join(words)
        if repeat:
            text = _quotes(text)
        left = row[start - 1]['text'] if start else ''
        mark = normalize(left + text if (left, token) in (('[', ']'), ('(', ')')) else text)
        if (not mark and key in _COUNT_WORDS and _WRITTEN_COUNT.fullmatch(text)
                and re.search('italic|oblique', first.get('fontname', ''), re.I)):
            mark = 'repeat'
        if not mark and text.endswith(';'):
            text = text[:-1]
            mark = normalize(text)
        if mark:
            match = j + 1, mark, text
            # The suffix can extend over several notes. Keep the anchor on the tempo change.
            if mark in _TEMPO_CHANGES:
                break
    return match


def _cue_lyric(word: dict, after: dict | None) -> bool:
    """A small cue in parentheses can precede the first syllable on the same line."""
    if not after or word['text'].lower() not in ('(solo)', '(tutti)'):
        return False
    height = word['bottom'] - word['top']
    return (0 <= after['x0'] - word['x1'] <= height and after['text'][:1].isalpha()
            and after['bottom'] - after['top'] > 1.1 * height)


def _ison_before_count(row: list[dict], start: int) -> bool:
    """An ison pitch can precede a repeat count over the first note of a section."""
    return (start == 1 and bool(re.fullmatch(r'[A-G][♯♭♮]?', row[0]['text']))
            and row[start]['text'].lower() in ('(sing', '(sung'))


def _in_lyrics(row: list[dict], i: int, end: int, mark: str, height: float) -> bool:
    word = row[i]
    before = row[i - 1] if i > 0 else None
    after = row[end] if end < len(row) else None
    if mark == 'ad-lib' and not word['text'].startswith('('):
        if any(n and re.search('[A-Za-z]{2}', n['text']) for n in (before, after)):
            return True
    if mark == 'tempo':
        # The first syllable of "temporal" can precede a long melisma.
        if any(n and not n['text'].isdigit() and abs(n['x0'] - word['x0']) < 12 * height
               for n in (before, after)):
            return True
        if word.get('fontname') and not re.search('italic|oblique', word['fontname'], re.I):
            return True
    if mark in ('tenuto-text', 'no-breath', 'strongly', 'cascading'):
        # The last syllable of a word such as "written" can look like an abbreviation.
        for neighbor in (before, after):
            if (neighbor and abs(neighbor['x0'] - word['x0']) < 9 * height
                    and neighbor.get('fontname') == word.get('fontname')
                    and (neighbor['text'] in ('-', '‐', '–') or re.search('[a-zA-Z]{2}', neighbor['text']))):
                return True
    # A footnote can define a tempo that has an asterisk in the heading.
    if mark in _TEMPOS and after and word['text'].startswith('*') and word['text'].endswith(':'):
        return True
    if mark in SINGER_CUES:
        # A staff name such as "Soprano solo" or a verse heading can include a cue word.
        if row[end - 1]['text'].endswith(':'):
            return True
        for neighbor, gap in ((before, word['x0'] - before['x1'] if before else 0),
                              (after, after['x0'] - row[end - 1]['x1'] if after else 0)):
            if not neighbor or gap > 2 * height or neighbor['text'].lower() == 'div.':
                continue
            if mark == 'divisi' and neighbor is before and neighbor['text'].lower() == 'tutti':
                continue
            if neighbor is after and _cue_lyric(word, after):
                continue
            if re.fullmatch(r'[mpfsz]+', neighbor['text'].strip('’'), re.I):
                continue
            if neighbor['text'] in ('-', '–', 'S.', 'A.', 'T.', 'B.') or re.search('[A-Za-z]{2}', neighbor['text']):
                return True
    if mark in ENGLISH_DIRECTIONS:
        # A numbered intonation refers to a separate chant melody.
        if mark == 'intonation' and (word['text'].endswith(':') or after and after['text'].lower() == 'no.'):
            return True
        # A title or an arranger credit can share the baseline and font of the tempo phrase.
        if word.get('metronome_phrase'):
            return False
        # A quoted incipit can follow the tempo on the same line above the staff.
        if (not before and after and after['x0'] - row[end - 1]['x1'] > height
                and after['text'].startswith(('"', '“')) and row[-1]['text'].endswith(('"', '”'))):
            return False
        if word['text'].startswith('(') and row[end - 1]['text'].endswith(')'):
            return False
        if mark in ('fast', 'very-fast', 'slow', 'very-slow', 'quicker', 'quickly', 'slower'):
            # A verse number and a dash can precede a single tempo word.
            prefix = ' '.join(w['text'] for w in row[:i])
            if re.search(r'\b(?:verse|stichos|psalm|tone|now|glory|prosomion|idiomelon)\b(?:\s*\d+)?(?:\s*\(\d+\)| & \d+)?'
                         r'(?:\s*-\s*tone \d+)?\s*[-,]?$', prefix, re.I):
                return False
        if after and after['text'].lower() in ('troparion', 'priest:', 'choir:', 'people:'):
            return False
        if after and after['text'].lower() in ('(soprano', '(alto', '(tenor', '(bass'):
            return False
        if after and ' '.join(w['text'] for w in row[end:end + 3]).lower() == 'no faster than':
            return False
        if after and after['text'] == '-' and end + 1 < len(row) and row[end + 1]['text'].lower() == 'tone':
            return False
        if mark in ('fast', 'slow', 'with-joy', 'joyous', 'joyfully', 'joyously',
                    'reverently', 'quietly', 'gently', 'flowing', 'quickly', 'brightly',
                    'tenderly', 'tranquil', 'simply', 'stately', 'fervently', 'more-fervently', 'gentle', 'with-life',
                    'moving', 'sustained', 'with-animation', 'with-dignity', 'with-majesty'):
            # A long melisma can put the hyphen several notes after the lyric.
            if any(w and w['text'] in ('-', '‐', '–') for w in (before, after)):
                return True
            neighbors = [w for w in row[:i] + row[end:] if w.get('fontname') == word.get('fontname')
                         and re.search('[a-z]{2}', w['text']) and _key(w['text']) not in _NAMES]
            if len(neighbors) >= 3:
                # A name in a distant credit can share the font and baseline of the opening tempo.
                if (not before and after and word['text'][0].isupper()
                        and after['x0'] - row[end - 1]['x1'] > 6 * height
                        and all(w['text'].istitle() for w in row[end + (after['text'].lower() == 'by'):])
                        and all(b['x0'] - a['x1'] < height for a, b in zip(row[end:], row[end + 1:]))):
                    return False
                return True
        # A lyric such as "gently flowing" can have the same words as a tempo instruction.
        for neighbor, gap in ((before, word['x0'] - before['x1'] if before else 0),
                              (after, after['x0'] - row[end - 1]['x1'] if after else 0)):
            if not neighbor or gap > 1.5 * height or neighbor['text'] == 'Un.':
                continue
            if neighbor['text'] in ('-', '‐', '–') or re.search(r'[A-Za-z]{2}', neighbor['text']):
                return True
    if mark == 'repeat':
        if before and after and before['text'] == '[' and after['text'] == ']':
            if _NEXT_ENDING.fullmatch(' '.join(w['text'] for w in row[i:end])):
                return False
        # A modifier of a tempo change must not start another instruction.
        if (word['text'].lower() in ('last', 'final') and row[end - 1]['text'].lower() == 'time'
                and any(normalize(w['text']) in _TEMPO_CHANGES for w in row[:i])):
            return True
        # A drone pitch, reference star, or pass number can sit beside an ending label.
        if (ending_label(' '.join(w['text'] for w in row[i:end]))
                and all(not w or normalize(w['text']) in _TEMPO_CHANGES or re.fullmatch(
                    r'[A-G][♯♭♮]?|Un[.]|[*][)]?|[1-9][.]', w['text']) for w in (before, after))):
            return False
        # A direction to read a verse can end with a separate repeat command.
        if (before and before['text'].endswith(('"', '”')) and not after
                and _key(word['text']) == 'repeat' and end > i + 1
                and any(_key(w['text']) in ('read', 'intone') for w in row[:i])):
            return False
        if (_key(word['text']) in ('sing', 'sung', 'and') and before
                and (not after or after['x0'] - row[end - 1]['x1'] > 2 * height)):
            if before['text'].lower() == 'refrain:' or i == 1 and before['text'].lower() == 'prokeimenon,':
                return False
            if _ison_before_count(row, i):
                return False
            # An italic measure number can sit immediately before the command.
            if (before['text'].isdigit() and before.get('fontname') != word.get('fontname')
                    and re.search('italic|oblique', before.get('fontname', ''), re.I)):
                return False
            # A tempo or verse heading can precede the count on the same baseline.
            if (before['text'] in ('-', '–') or (i >= 2 and _key(row[i - 2]['text']) in ('tone', 'verse')
                    and before['text'].rstrip(',:').isdigit())):
                return False
            if word['text'].startswith('(') and before['text'].endswith(('.', '!', '?')):
                return False
        if _COUNT.fullmatch(word['text']):
            # The notes can put several letter widths between the words of “the thrice holy hymn.”
            if word['text'].lower() == 'thrice' and (
                    (before and _key(before['text']) == 'the' and word['x0'] - before['x1'] < 5 * height)
                    or (after and _key(after['text']) in ('ho', 'holy') and after['x0'] - word['x1'] < 5 * height)):
                return True
            # An ison pitch can touch the count on either side of a repeat barline.
            if all(not w or re.fullmatch(r'[A-G][♯♭♮]?', w['text']) for w in (before, after)):
                return False
            if after and after['text'].lower() in ('third', 'fourth') and word['text'].endswith(':'):
                return False
            # A repeat count can follow the final lyric without a gap.
            if before and before['text'].endswith(('.', '!', '?')) and not after and not any(
                    c.isdigit() for c in word['text']):
                return False
            if after and after['text'].startswith(('-', '‐', '–')):
                return True
        # Do not turn a word in prose into a command to repeat the music.
        return bool((before and word['x0'] - before['x1'] < height)
                    or (after and after['x0'] - row[end - 1]['x1'] < height))
    if mark == 'fine':
        # A lyric can contain "fine linen". A standalone Fine usually has a capital F.
        if not word['text'].strip('(').startswith('F'):
            return True
        if before and word['x0'] - before['x1'] < 2 * height:
            return True
        if after and after['x0'] - word['x1'] < 2 * height:
            return True
    if mark == 'ritardando' and _key(word['text']) == 'rit':
        # In a chant, a colon can end the syllable "rit:" even when "Spi-" was on the previous system.
        if word['text'].strip().lower() in ('rit:', 'rit;'):
            return True
        # The last syllable of "spi-rit" can have a period at the end of a verse.
        if before:
            # A melisma can put several separate hyphens between the two syllables.
            j = i - 1
            while j > 0 and not row[j]['text'].strip('-‐–'):
                j -= 1
            syllable = row[j]
            previous = syllable['text'].lower().rstrip('-‐–')
            gap = (word['x0'] - syllable['x1']) / max(height, 1)
            if (previous in ('spi', 'spí', 'me', 'inhe') and gap < 16
                    and syllable.get('fontname') == word.get('fontname')):
                return True
            if word['x0'] - before['x1'] < 5 * height and before['text'].endswith(('-', '‐', '–')):
                return True
        if after and after['text'].startswith(('-', '‐', '–')) and after['x0'] - word['x1'] < height:
            return True
    return False


def _opening(x0: float, x1: float, y: float, staff: dict, space: float) -> bool:
    # An opening tempo can precede a long introduction or start above an indented staff.
    top = (staff['lines'] if 'lines' in staff else staff['rows'])[0]
    return y < top and x0 <= staff['x0'] + 4 * space and x1 >= staff['x0'] - space


def _count_heading(staves: list[dict], location: dict, rows: list[list[dict]], box: list) -> dict:
    """A title next to a short system can give the repeat count for the next hymn."""
    left, top, _, bottom = box
    staff = staves[location['staff']]
    if left <= staff['x1'] or 'system' not in staff:
        return location
    height = bottom - top
    # A lyric on the left can have a baseline between the title and its count.
    heading = [w for row in rows for w in row if 0 < top - w['top'] < 2 * height
               and left - height <= w['x0'] <= left + 16 * height]
    if (not heading or abs(heading[0]['x0'] - left) > height
            or not re.search(r'\b(?:hymn|troparion|kontakion|antiphon|refrain|response|verse)\b',
                             ' '.join(w['text'] for w in heading), re.I)):
        return location
    for i in range(location['staff'] + 1, len(staves)):
        next_staff = staves[i]
        if next_staff.get('system') == staff['system']:
            continue
        lines = next_staff.get('lines') or next_staff['rows']
        space = (lines[4] - lines[0]) / 4
        if next_staff['x0'] < left < next_staff['x1'] and 0 < lines[0] - bottom < 20 * space:
            return dict(staff=i, target_x=next_staff['x0'], section_repeat=True)
        break
    return location


def _repeat_target(staves: list[dict], text: str, box: list, heading_x: float | None = None) -> dict | None:
    """Prefer the preceding system for a named section between blocks of verses."""
    x0, top, x1, bottom = box
    y = (top + bottom) / 2
    closing = text.lower().startswith('and repeat:')
    numbered = _numbered_return(text)
    if closing or numbered or _SECTION_REPEAT.fullmatch(text):
        for i in reversed(range(len(staves))):
            staff = staves[i]
            lines = staff.get('lines', staff.get('rows'))
            space = (lines[4] - lines[0]) / 4
            # A numbered instruction can follow a short system in the right margin.
            margin = 7 * space if numbered else 0
            if not staff['x0'] - space <= x0 < staff['x1'] + margin:
                continue
            if lines[4] < y <= lines[4] + 15 * space:
                return dict(target_x=staff['x1'], staff=i, section_repeat=True)
            if not i and not closing and not numbered and text.lower() != '(and repeat)' and lines[0] - 14 * space <= y < lines[0]:
                return dict(target_x=staff['x0'], staff=i, section_repeat=True)
        return None
    if _NEXT_ENDING.fullmatch(text):
        for i in reversed(range(len(staves))):
            staff = staves[i]
            lines = staff.get('lines', staff.get('rows'))
            space = (lines[4] - lines[0]) / 4
            if (lines[4] < y < lines[4] + 10 * space and staff['x0'] - space <= x0 < staff['x1']):
                return dict(target_x=staff['x1'], staff=i, section_repeat=True)
        return None
    section = bool(re.search(r'\brepeat (?:\w+ \d+\b|the (?:previous|preceding) '
                             r'|(?:the )?(?:first|second|third|fourth) (?:sticheron|idiomelon)\b)'
                             r'|with the refrain\]', text, re.I))
    refers_back = section or 'above' in text.lower().split(':')[0].split() or text.lstrip('(').lower().startswith(
        ('repeat after ', 'after '))
    choices = []
    quoted = ' “' in text and not refers_back
    inner = text.strip('()').strip()
    written = _WRITTEN_COUNT.fullmatch(inner)
    count = written or _COUNT.fullmatch(text) or _TIMES.fullmatch(inner)
    sung = count and inner.lower().startswith(('sing ', 'sung '))
    refrain = _REFRAIN_COUNT.fullmatch(text)
    pass_heading = _LATER_PASS.fullmatch(text) or _FIRST_PASSES.fullmatch(text) or _PASS_ENDING.fullmatch(inner)
    ending = ending_label(text)
    center = (x0 + x1) / 2
    # A row of capitals has no descenders. Its ink center sits above the PDF font box center.
    if count and text.isupper() and 'lines' in staves[0]:
        y -= 0.09 * (bottom - top)
    previous = []
    for index, staff in enumerate(staves):
        lines = staff['lines'] if 'lines' in staff else staff['rows']
        space = (lines[4] - lines[0]) / 4
        if space <= 0 or not (0.38 * space <= bottom - top <= 4.5 * space):
            continue
        if x0 > staff['x1'] + 9 * space or x1 < staff['x0'] - (4 * space if count else 0):
            continue
        if refrain and y < lines[4]:
            continue
        distance = abs(y - lines[2]) / space
        if quoted and y > lines[4] and 6 <= distance <= 18 and staff['x0'] <= center <= staff['x1']:
            previous.append((distance, index))
        # A repeat on the previous page must precede the first note on the current page.
        if refers_back and y < lines[0]:
            if section and index == 0:
                choices.append((distance, index, staff['x0']))
            continue
        if not section and distance > (18 if refers_back else 12):
            continue
        # A count can lie closer to the staff above than to the opening repeat below.
        if sung and y < lines[0] and distance <= 8:
            for x, kind in staff.get('repeat_edges', ()):
                if kind == 'repeat_forward' and x0 <= x <= x1:
                    return dict(target_x=x, staff=index, before_note=True)
        # A short label can sit over the last note, several spaces before the barline.
        reach = 5 if text.lower() == '(repeat)' or count and any(c.isdigit() for c in text) else 2
        # A sung count above the last note can end one staff space before the final barline.
        if sung and 'lines' in staff and y < lines[0] and text.lower().endswith(('twice', 'thrice')):
            reach = 1
        footer = (index == len(staves) - 1 and y >= lines[4] + 3 * space
                  and text.lower().startswith('repeat '))
        if ending and not (lines[0] - 9 * space <= y < lines[0]):
            continue
        # At the clef, "Last time" qualifies the tempo on the next line.
        if text.lower() == 'last time' and x0 < staff['x0'] + 2 * space:
            continue
        if text.lower() in ('2nd ending', '3rd ending') and x0 > staff['x0'] + 14 * space:
            continue
        if pass_heading:
            # A pass starts at the first event of the next staff or at an interior ending.
            if not 0 < lines[0] - y <= 9 * space:
                continue
            if _FIRST_PASSES.fullmatch(text):
                for x, kind in staff.get('repeat_edges', ()):
                    if kind == 'repeat_forward' and x0 - 3 * space <= x <= x1:
                        return dict(target_x=x, staff=index, before_note=True)
            target = staff['x0'] if x0 <= staff['x0'] + 14 * space else x0 + space
        elif ending or text.lower() == 'when repeated immediately':
            # The bracket starts at the first note of the optional ending.
            target = x0 + space
        elif quoted and text.lower().startswith('repeat:') and x1 >= staff['x1'] - 4 * space:
            # A quoted refrain between systems follows the last note of the previous system.
            if (y < lines[0] and index and 'system' in staff
                    and staves[index - 1].get('system') != staff['system']):
                continue
            target = staff['x1']
        elif x1 >= staff['x1'] - reach * space or refers_back or refrain or footer:
            target = staff['x1']
        elif x1 <= staff['x0'] or (written and x0 <= staff['x0']):
            target = staff['x0']
        elif _COUNT.fullmatch(text):
            target = (x0 + x1) / 2
        elif text in ('Twice', 'Third time'):
            target = x0 + space
        elif ' ' in text:
            target = max(staff['x0'], min((x0 + x1) / 2, x0 + space))
        else:
            continue
        choices.append((distance, index, target))
    if choices:
        distance, index, target = min(choices)
        # A centered repeat between systems follows the preceding release. A cue next to the
        # notes or beside a short staff belongs at its printed position.
        if previous and distance >= 6:
            staff = staves[index]
            quarter = (staff['x1'] - staff['x0']) / 4
            if staff['x0'] + quarter <= center <= staff['x1'] - quarter:
                _, prior = min(previous)
                return dict(target_x=staves[prior]['x1'], staff=prior, section_repeat=True)
        staff = staves[index]
        if ending:
            # The printed bracket can start before the text over a group of eighth notes.
            lines = staff['lines'] if 'lines' in staff else staff['rows']
            space = (lines[4] - lines[0]) / 4
            ends = [x for x, kind in staff.get('repeat_edges', ())
                    if kind == 'repeat_backward' and 0 <= x0 - x <= 8 * space]
            if ends:
                return dict(target_x=max(ends), staff=index, before_note=True)
        if count and staff['x0'] < target < staff['x1']:
            # A count can sit over either side of a double repeat barline.
            lines = staff['lines'] if 'lines' in staff else staff['rows']
            space = (lines[4] - lines[0]) / 4
            # A multiplier centered over both sets of dots describes the passage that just ended.
            edges = staff.get('repeat_edges', ())
            # A written count above the final chord can end before the closing repeat dots.
            if written and any(kind == 'repeat_backward' and staff['x1'] - 2 * space <= x <= x1 + 8 * space
                               for x, kind in edges):
                return dict(target_x=staff['x1'], staff=index)
            if _COUNT.fullmatch(text):
                closing = [x for x, kind in edges if kind == 'repeat_backward' and x0 <= x <= x1]
                if closing:
                    return dict(target_x=min(closing, key=lambda x: abs(x - center)), staff=index, after_note=True)
            # A segno or verse heading can separate the opening dots from the count.
            edge = min(((abs(x - center), x, kind) for x, kind in edges
                        if x0 - (18 if sung and kind == 'repeat_forward' else 4) * space <= x <= x1 + 4 * space),
                       default=None)
            if edge:
                return dict(target_x=edge[1], staff=index, after_note=edge[2] == 'repeat_backward',
                            before_note=edge[2] == 'repeat_forward')
            if _COUNT.fullmatch(text):
                return dict(target_x=target, staff=index, after_note=True)
            if sung and heading_x is not None and abs(heading_x - staff['x0']) <= 10 * space:
                target = staff['x0']
            elif sung and index == 0 and text.startswith('(') and y < lines[0] and x0 <= staff['x0'] + 12 * space:
                # A count in parentheses below a melody title applies from the first beat.
                target = staff['x0']
        return dict(target_x=target, staff=index, section_repeat=section)
    return None


def _continue_repeat(text: str, box: list, row: list[dict]) -> tuple[str, list]:
    """Join a second line or a quoted title. Keep the first line as the musical anchor."""
    left, top, right, bottom = box
    following = sorted(row, key=lambda w: w['x0'])
    if (following[0]['bottom'] - bottom > 1.6 * (bottom - top)
            or following[0]['x0'] >= right or following[-1]['x1'] <= left):
        return text, box
    tail = _quotes(' '.join(w['text'] for w in following))
    combined = text + ' ' + tail
    closes_title = '“' in text and '”' not in text and '”' in tail
    if not (closes_title or tail.lower().startswith('then ') or _TITLE.fullmatch(tail)):
        return text, box
    if normalize(combined) != 'repeat':
        return text, box
    return combined, [min(left, following[0]['x0']), top, max(right, following[-1]['x1']),
                      max(w['bottom'] for w in following)]


def _repeat_suffix(text: str, box: list, tail: list[dict]) -> tuple[str, list]:
    """Keep the verse count or the next action after a quoted repeat title."""
    if not tail or '”' not in text or tail[0]['x0'] - box[2] > box[3] - box[1]:
        return text, box
    suffix = _quotes(' '.join(w['text'] for w in tail))
    if normalize(text + ' ' + suffix) != 'repeat':
        return text, box
    return text + ' ' + suffix, [box[0], box[1], tail[-1]['x1'], max(box[3], *(w['bottom'] for w in tail))]


def _tempo_translation(text: str, box: list, rows: list[list[dict]]) -> str:
    """Keep a centered translation with the tempo. Use the first line for the musical time."""
    left, top, right, bottom = box
    height = bottom - top
    for row in rows:
        row.sort(key=lambda w: w['x0'])
        for i, start in enumerate(row):
            if not start['text'].startswith('(') or not 0 < start['bottom'] - bottom < 2 * height:
                continue
            for j in range(i, min(i + 6, len(row))):
                last = row[j]
                if not last['text'].endswith(')'):
                    continue
                if (abs(start['x0'] + last['x1'] - left - right) > 2 * height
                        and abs(start['x0'] - left) > height):
                    break
                full = ' '.join([text, *(w['text'] for w in row[i:j + 1])])
                if normalize(full) == normalize(text):
                    box[:] = [min(left, start['x0']), top, max(right, last['x1']), last['bottom']]
                    del row[i:j + 1]
                    return full
                break
    return text


def _version_headings(rows, staves):
    """Locate a choice above a staff, at a double bar, or beside a short line."""
    if 'lines' not in staves[0]:
        return
    for j, row in enumerate(rows):
        if not any('alternat' in w['text'].lower() or w['text'].lower() == '(variations)' for w in row):
            continue
        line = sorted(row, key=lambda w: w['x0'])
        for i, first in enumerate(line):
            if not first['text'].lower().lstrip('*(').startswith(('alternat', 'variation', 'byzantine notation')):
                continue
            height = first['bottom'] - first['top']
            phrase = [first]
            for w in line[i + 1:]:
                if w['x0'] - phrase[-1]['x1'] > 1.25 * height:
                    break
                phrase.append(w)
            if len(phrase) == 1 and first['text'] == 'Alternate' and j + 1 < len(rows):
                # A narrow margin can put the second word on its own line.
                phrase.extend(w for w in rows[j + 1] if w['text'].lower() == 'version:'
                              and abs(w['x0'] - first['x0']) < height and w['bottom'] - first['bottom'] < 2 * height)
            text = ' '.join(w['text'] for w in phrase)
            if not version_title(text):
                continue
            left, right = min(w['x0'] for w in phrase), max(w['x1'] for w in phrase)
            top, bottom = min(w['top'] for w in phrase), max(w['bottom'] for w in phrase)
            x, y = (left + right) / 2, (top + bottom) / 2
            for k, staff in enumerate(staves):
                lines = staff['lines']
                gap = (lines[4] - lines[0]) / 4
                margin = 0 < staff['x0'] - right < 8 * gap and lines[0] - gap < y < lines[4]
                above = staff['x0'] <= x <= staff['x1'] and 0 < lines[0] - y < (24 if not k else 12) * gap
                # A single word in the left margin can start a separate ending instruction.
                if not (above or margin) or (margin and text == 'Alternate'):
                    continue
                inline = text == 'Alternate' and left > staff['x0'] + 18 * gap
                yield dict(mark='section-choice', text=text, x=x, y=y, box=[left, top, right, bottom], staff=k,
                           target_x=left if inline else staff['x0'], before_staff=margin,
                           target_y=(first['top'] + first['bottom']) / 2 if margin else y,
                           before_note=inline and right < staff['x1'] - 2 * gap,
                           opening=not k and not inline)
                break


_TONE_PITCH = re.compile(
    r'tone [1-8] \(may be (?:pitched in [A-G][♭♯]? (?:major|minor)|transposed (?:up|down))[^()]{0,150}\)', re.I)
_LANGUAGE_HEADING = re.compile(r'In [^:!?\n.]{1,54} language:', re.I)
_LANGUAGE_GUIDE = re.compile(_LANGUAGE_HEADING.pattern + r' [^.!?\n]{1,100} is pronounced [^\r\n]{1,800}\.', re.I)
_VOCAL_FOOTNOTE = re.compile(
    r'pronounced:? [“"]?(?-i:[A-Z]{2,})(?:-[a-z]+)+[”"]?\.?|'
    r"(?:\(?\*(?: ?\*)?\)? *(?:[^*\[\]]{0,60}\bpronounced\b.+|sometimes referred to as .+"
    r"|some sources place .+|in .+ practice .+|also (?:sung (?:on|after)|the .+ of the) .+"
    r"|at the tempo of .+|optional: both voices? sing .+|this melody is always sung .+)"
    r"|note: this setting is used to sing .+\.)", re.I)
_PHONETIC_HINT = re.compile(r'\*[A-Z]{2,}(?:-[a-z]+)+')


_EDITORIAL_NOTE = re.compile(
    r"(?:(?:(?:editor|arranger)['’ʼ]s |performance )?note: |N\.B\. )"
    r'(?:.*\b(?:may be (?:pitched|transposed)|can also be sung|tempo marking)\b'
    r'|(?:if needed, this setting )?may be sung (?:a |half |up to |as much as )|this setting may be sung ).*\.'
    r'|this arrangement may be (?:sung|transposed) [^.]+\.'
    r'|accidentals in parentheses are optional[^.]*\.(?: they are cancel(?:l)?ed [^.]+\.)?'
    r'|\(notes or accidentals in parentheses [^()]+\)'
    r'|note to director: [^.]*\bpitch\b[^.]+\.'
    r'|if there are enough singers, [^.]+\bbreathing\b[^.]+\.', re.I)


_ENDING_PAGE = re.compile(r'at the end we sing [^.,]+,? on the following page\.', re.I)
_SINGING_ENTRY = re.compile(
    r'at the end we sing:'
    r"|\(other versions may be sung at [^()]+ discretion\.\)"
    r"|editor['’]s note: the refrains below .+?see p\. \d+\."
    r'|note: [^.]+may be sung instead of this [^.]+version\.', re.I)
_SINGING_NOTE = re.compile(
    r'(\()?(?:note: )?(?:the above )?may be sung as a refrain (?:to|with) [^()]*'
    r'(?:\(suggested verses [\d: ,–-]+\)[^()]*)?\.(?(1)\))'
    r'|note: may be sung phrase by phrase [^.]+\.'
    r'|note: in the absence of [^,]+, [^.]+may be sung by [^.]+\.'
    r'|\* .+ may be sung in two different ways: 1\. .+ 2\. .+\.', re.I)
_EDITORIAL_START = re.compile(
    r'(?:tone|editor|arranger|performance|note|N\.B\.|this|accidentals|\(notes|if|the above|at the end'
    r'|may be sung|\(other versions|\( ?note|\* the)(?![a-z])', re.I)


def _singing_instruction(text, box, staves):
    """Keep an entry over the new music. Place a refrain instruction at the previous release."""
    left, top, right, bottom = box
    cue = dict(mark='performance-note', text=text, x=(left + right) / 2, y=(top + bottom) / 2, box=box)
    if _SINGING_ENTRY.fullmatch(text):
        for i, staff in enumerate(staves):
            lines = staff['lines']
            if 0 < lines[0] - bottom < 3 * (lines[4] - lines[0]) and left < staff['x1']:
                # A choice can start after a double barline within a system.
                interior = 'instead of this' in text.lower() and left > staff['x0']
                return dict(cue, staff=i, target_x=left if interior else staff['x0'],
                            placement='above', before_note=interior)
    elif _ENDING_PAGE.fullmatch(text) and top > staves[-1]['lines'][4]:
        return dict(cue, mark='proceed', staff=len(staves) - 1, target_x=staves[-1]['x1'],
                    placement='below', page_turn=True, after_note=True)
    elif _EDITORIAL_NOTE.fullmatch(text) or _SINGING_NOTE.fullmatch(text):
        for i in reversed(range(len(staves))):
            staff = staves[i]
            # A note can start just to the right of a short system, beside the lyrics.
            if top > staff['lines'][4] and left < staff['x1'] + 2 * (bottom - top) and right > staff['x0']:
                return dict(cue, staff=i, target_x=staff['x1'], placement='below', after_note=True)


def tone_pitch(text, box, staves):
    """Attach a printed pitch option to the start of the next staff."""
    if not _TONE_PITCH.fullmatch(text):
        return None
    left, top, right, bottom = box
    for i, staff in enumerate(staves):
        lines = staff.get('lines') or staff['rows']
        if (0 < lines[0] - bottom < lines[4] - lines[0]
                and left < staff['x1'] and right > staff['x0']):
            return dict(mark='pitch-cue', text=text, x=(left + right) / 2, y=(top + bottom) / 2,
                        box=box, staff=i, target_x=staff['x0'], placement='above')


def _editorial_notes(rows, staves):
    """Read a complete instruction. Keep nearby credits and page numbers separate."""
    if 'lines' not in staves[0]:
        return
    for j, row in enumerate(rows):
        right_edge = None
        ordered = sorted(row, key=lambda w: w['x0'])
        for index, first in enumerate(ordered):
            if right_edge is not None and first['x0'] < right_edge:
                continue
            start = first['text']
            if start.lower() in ('at', 'the', 'may', '(', '(other', '*'):
                start = ' '.join(w['text'] for w in ordered[index:index + 3])
            if not _EDITORIAL_START.match(start):
                continue
            height = first['bottom'] - first['top']
            block = []
            result = None
            for line in rows[j:j + 5]:
                if block and line[0]['bottom'] - block[-1]['bottom'] > 2.5 * height:
                    break
                # A lyric or another column can share the baseline of a note.
                column = sorted((w for w in line if w['x0'] >= first['x0'] - (height if block else 0)),
                                key=lambda w: w['x0'])
                if block and not column:
                    continue
                if not column or (not block and column[0] is not first):
                    break
                for n, word in enumerate(column):
                    if n and word['x0'] - column[n - 1]['x1'] > 1.5 * height:
                        break
                    block.append(word)
                text = ' '.join(w['text'] for w in block).replace(' :', ':').replace(' ,', ',')
                text = re.sub(r'(?<=\d) ‐ (?=\d)', '‐', text.replace('( NOTE:', '(NOTE:'))
                if len(text) > 256:
                    break
                left, right = min(w['x0'] for w in block), max(w['x1'] for w in block)
                top, bottom = min(w['top'] for w in block), max(w['bottom'] for w in block)
                box = [left, top, right, bottom]
                if cue := tone_pitch(text, box, staves):
                    result = cue
                    break
                if not (instruction := _singing_instruction(text, box, staves)):
                    continue
                result = instruction
                if not text.lower().startswith('accidentals'):
                    break
            if result:
                right_edge = result['box'][2]
                yield result


def _performance_advice(rows, staves):
    """Attach a condition to the first note and a footnote to the final release."""
    if 'lines' not in staves[0]:
        return
    for j, row in enumerate(rows):
        if not any(w['text'].lower().startswith(('(when', '(by', '(irregular', 'alternate', '*', 'the')) for w in row):
            continue
        block = []
        for line in rows[j:j + 2]:
            line = sorted(line, key=lambda w: w['x0'])
            if block and line[0]['bottom'] - block[0]['bottom'] > 2 * (block[0]['bottom'] - block[0]['top']):
                break
            # A measure number can share the second line of a condition.
            if line and line[0]['text'].isdigit() and line[0]['x0'] < staves[0]['x0'] + 2 * (line[0]['bottom'] - line[0]['top']):
                line = line[1:]
            block.extend(line)
            if not block:
                break
            text = ' '.join(w['text'] for w in block).strip().replace('2 nd drone.', '2nd drone.')
            if not (_SERVICE_NOTE.fullmatch(text) or _PERFORMANCE_FOOTNOTE.fullmatch(text) or _ALTERNATING_REFRAINS.fullmatch(text)):
                continue
            left, right = min(w['x0'] for w in block), max(w['x1'] for w in block)
            top, bottom = min(w['top'] for w in block), max(w['bottom'] for w in block)
            x, y = (left + right) / 2, (top + bottom) / 2
            mark = dict(mark='performance-note', text=text, x=x, y=y, box=[left, top, right, bottom])
            if _SERVICE_NOTE.fullmatch(text):
                for i, staff in enumerate(staves):
                    if staff['x0'] <= x <= staff['x1'] and 0 < staff['lines'][0] - bottom < 2 * (bottom - top):
                        yield dict(mark, staff=i, target_x=staff['x0'], placement='above')
                        break
            elif _ALTERNATING_REFRAINS.fullmatch(text):
                for i, staff in enumerate(staves):
                    if left > staff['x1'] and staff['lines'][0] <= y <= staff['lines'][4]:
                        yield dict(mark, staff=i, target_x=staff['x1'], after_note=True)
                        break
            elif top > staves[-1]['lines'][4]:
                yield dict(mark, staff=len(staves) - 1, target_x=staves[-1]['x1'], after_note=True)
            break


def _response_note(rows, start, staves):
    """Attach the complete instruction to the next response, even when spoken verses fill the gap."""
    row = rows[start]
    if not row or row[0]['text'].split(' ', 1)[0].lower() not in (
            'after', 'sing', 'we', 'or,', '(use', '(on', '(psalm', '(note:'):
        return None
    height = row[0]['bottom'] - row[0]['top']
    block = []
    text = ''
    for index in range(start, min(start + 2, len(rows))):
        line = sorted(rows[index], key=lambda w: w['x0'])
        if index > start and not .5 * height < line[0]['bottom'] - row[0]['bottom'] < 1.8 * height:
            break
        for w in line:
            # Some PDF fonts put a comma in a separate text object.
            joined = block and w['text'] == ',' and abs(w['x0'] - block[-1]['x1']) < .1 * height
            text += (' ' if block and not joined else '') + w['text']
            block.append(w)
        if not _RESPONSE_NOTE.fullmatch(text):
            continue
        left, right = min(w['x0'] for w in block), max(w['x1'] for w in block)
        top, bottom = min(w['top'] for w in block), max(w['bottom'] for w in block)
        x, y = (left + right) / 2, (top + bottom) / 2
        for i, staff in enumerate(staves):
            if 'lines' not in staff or staff['lines'][4] < top:
                continue
            if (not staff.get('number', 0) and staff['x0'] <= x <= staff['x1']
                    and 0 < staff['lines'][0] - bottom < 23 * height):
                return index, dict(mark='performance-note', text=text, x=x, y=y, box=[left, top, right, bottom],
                                   staff=i, placement='above', target_x=staff['x0'])
            break
    return None


def _psalm_verse(row, staves, words):
    """Keep a verse reference beside an opening ison letter out of the lyrics."""
    for i, word in enumerate(row):
        if word['text'] != 'Psalm' or i + 1 == len(row):
            continue
        number = row[i + 1]
        text = 'Psalm ' + number['text']
        if not _PSALM_VERSE.fullmatch(text):
            continue
        left, right = word['x0'], number['x1']
        top, bottom = min(word['top'], number['top']), max(word['bottom'], number['bottom'])
        # A verse number can split one line of text into two rows.
        letter = max((w for w in words if w['x1'] < left and re.fullmatch('[A-G]', w['text'])
                      and abs(w['bottom'] - bottom) < .5 * (bottom - top)),
                     key=lambda w: w['x1'], default=None)
        if not letter:
            continue
        pitch = (letter['x0'] + letter['x1']) / 2
        for index, staff in enumerate(staves):
            if 'lines' not in staff or staff.get('number', 0):
                continue
            space = (staff['lines'][4] - staff['lines'][0]) / 4
            if (0 < staff['lines'][0] - bottom < 3 * space and 0 < pitch - staff['x0'] < 18 * space
                    and 0 < left - letter['x1'] < 6 * space and 0 <= number['x0'] - word['x1'] < 2 * space):
                return dict(mark='performance-note', text=text, x=(left + right) / 2, y=(top + bottom) / 2,
                            box=[left, top, right, bottom], staff=index, placement='above', target_x=pitch)
    return None


def _refrain_heading(row, staves):
    """Locate a refrain at the opening of a system or at an entry within it."""
    for i, word in enumerate(row):
        if word['text'] not in ('Refrain', 'Refrain:', 'REFRAIN', 'REFRAIN:', 'Refrains', 'Refrain.',
                                'Alternate', 'Traditional', 'Intercessory', 'Ode', 'First', 'Second', 'Third'):
            continue
        left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
        height = bottom - top
        if i and left - row[i - 1]['x1'] < 1.5 * height and not re.fullmatch('[A-G1-9]', row[i - 1]['text']):
            continue
        end = i + 1
        while end < len(row) and row[end]['x0'] - right < 1.5 * height:
            # Keep a following pitch, pass number, or repeat instruction separate.
            token = row[end]['text']
            if (re.fullmatch(r'[A-G]|\(1st|\(Sung|Sing', token)
                    or token in ('-', '–') and end + 1 < len(row) and row[end + 1]['text'] == 'Sing'):
                break
            right = row[end]['x1']
            end += 1
        text = ' '.join(w['text'] for w in row[i:end])
        change = _REFRAIN_CHANGE.fullmatch(text)
        if not change and not _REFRAIN_TITLE.fullmatch(text):
            continue
        x, y = (left + right) / 2, (top + bottom) / 2
        for index, staff in enumerate(staves):
            if 'lines' not in staff or staff.get('number', 0):
                continue
            lines = staff['lines']
            space = (lines[4] - lines[0]) / 4
            if space <= 0 or x >= staff['x1']:
                continue
            heading = dict(mark='refrain', text=text, staff=index, placement='above',
                           x=x, y=y, box=[left, top, right, bottom])
            if (text == 'Refrain:' and space < height < 3.5 * space and lines[0] <= y <= lines[4]
                    and 0 <= staff['x0'] - right <= 2 * space):
                return dict(heading, target_x=staff['x0'], target_y=lines[0])
            gap = (lines[0] - y) / space
            if not .75 < gap < 8:
                continue
            if (text == 'Intercessory Refrain' and not index and 1.5 * space < height < 5 * space
                    and abs(x - (staff['x0'] + staff['x1']) / 2) < 10 * space):
                return dict(heading, target_x=staff['x0'])
            if not space < height < 3.5 * space:
                continue
            if change and staff['x0'] <= left:
                return dict(heading, target_x=left)
            if not change and -7 * space < left - staff['x0'] < 13 * space:
                return dict(heading, target_x=staff['x0'])
            if (text in ('Refrain', 'Refrain:') and gap < 3.5 and left >= staff['x0'] + 13 * space
                    and right - left > 3 * space and right < staff['x1'] - 8 * space):
                # A double bar can put the last note of the verse closer than the refrain entry.
                return dict(heading, target_x=left, before_note=True)
    return None


def _refrain_below(row, staves):
    """Locate a refrain in a break between verses or below the start of a closing phrase."""
    for word in row:
        if word['text'] != 'Refrain':
            continue
        left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
        x, y = (left + right) / 2, (top + bottom) / 2
        for i, staff in enumerate(staves):
            if 'lines' not in staff or staff.get('number', 0):
                continue
            lines = staff['lines']
            space = (lines[4] - lines[0]) / 4
            if not (space < bottom - top < 3.5 * space and 3 * space < y - lines[4] < 7 * space):
                continue
            edges = sorted(staff.get('barlines', ()))
            before = [v for v in edges if v < left]
            after = [v for v in edges if v > right]
            if not before or len(after) < 2 or not 0 < after[1] - after[0] < 2 * space:
                continue
            cue = dict(mark='refrain', text=word['text'], staff=i, placement='below',
                       x=x, y=y, box=[left, top, right, bottom])
            # A pair of double bars can separate the end of one verse from the next verse.
            if (len(before) >= 2 and 0 < before[-1] - before[-2] < 2 * space
                    and left - before[-1] < 4 * space and after[0] - right < 5 * space):
                return dict(cue, target_x=before[-1], after_note=True)
            if (len(row) == 1 and len(after) == 2 and left - before[-1] < 2 * space
                    and after[0] - right > 5 * space and abs(after[1] - staff['x1']) < 2 * space):
                return dict(cue, target_x=before[-1], before_note=True)
    return None


def _refrain_return(row, staves):
    """Read a return to the refrain after the last sung syllable of a system."""
    word = row[-1]
    if word['text'] not in ('Refrain', 'Refrain:', 'REFRAIN', 'REFRAIN:'):
        return None
    left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
    height = bottom - top
    if len(row) > 1 and left - row[-2]['x1'] < .5 * height:
        return None
    x, y = (left + right) / 2, (top + bottom) / 2
    for i in reversed(range(len(staves))):
        staff = staves[i]
        if 'lines' not in staff:
            continue
        lines = staff['lines']
        space = (lines[4] - lines[0]) / 4
        edge = staff['x1']
        if y < lines[0] - 3 * space:
            continue
        if not space < height < 3.5 * space:
            break
        cue = dict(mark='refrain', text=word['text'], x=x, y=y, box=[left, top, right, bottom], staff=i)
        if y < lines[0]:
            # A cue over the final note or rest of a verse belongs to that event.
            if (y < lines[0] - .5 * space and edge - 3 * space < right < edge + 2 * space
                    and left > staff['x0'] + 13 * space):
                return dict(cue, target_x=edge, placement='above')
            break
        if y >= lines[4] + 8 * space or (left < edge and top <= lines[4]):
            break
        # A score can hide the end of the staff behind an italic cue.
        inset = 8 if re.search('italic|oblique', word.get('fontname', ''), re.I) else 5
        if right > edge - inset * space and left <= edge + 6 * space:
            return dict(cue, target_x=edge, target_y=lines[4], placement='below', final_release=True)
        # Two double bars can enclose a measure rest where the choir returns to the refrain.
        lines_x = sorted(staff.get('barlines', ()))
        if (i + 1 < len(staves) and staves[i + 1].get('number', 0) and len(lines_x) >= 4
                and edge - lines_x[-2] < 2 * space and lines_x[-3] - lines_x[-4] < 2 * space
                and lines_x[-3] < left and abs((lines_x[-3] + edge) / 2 - x) < 2 * space):
            return dict(cue, target_x=x, placement='below')
        break
    return None


def _refrain_passes(row: list[dict], staves: list[dict]) -> list[dict]:
    """Read a sequence of numbered levels above the first staff of a refrain."""
    if len(row) < 5:
        return []
    # A heading can give only the pass numbers. The music font supplies the levels between them.
    heading = [w['text'].lower() for w in row[:9]]
    if heading == ['(sing', 'three', 'times,', '1', ',', '2', ',', '3', ')']:
        labels = []
        for n, suffix in enumerate(('st', 'nd', 'rd'), 1):
            number, end = row[2 * n + 1:2 * n + 3]
            if end['x0'] - number['x1'] < 0.5 * (number['bottom'] - number['top']):
                return []
            labels.append((number, number, f'{n}{suffix} time:'))
    elif heading[0] == 'refrain':
        pairs = row[1:-1] if row[-1]['text'] == ')' else row[1:]
        if len(pairs) % 2:
            return []
        labels = [(a, b, a['text'].lstrip('(') + ' ' + b['text']) for a, b in zip(pairs[::2], pairs[1::2])]
    else:
        return []
    bottom = max(w['bottom'] for w in row)
    for i, staff in enumerate(staves):
        if staff.get('number', 0) != 0:
            continue
        lines = staff.get('lines', staff.get('rows'))
        if 0 < lines[0] - bottom < 3 * (lines[4] - lines[0]) and staff['x0'] <= row[1]['x0'] < staff['x1']:
            break
    else:
        return []
    marks = []
    for n, (ordinal, time, text) in enumerate(labels, 1):
        if not text.startswith(str(n)) or not text.lower().endswith(' time:') or normalize(text) != 'repeat':
            return []
        left, right = ordinal['x0'], time['x1']
        top, base = min(ordinal['top'], time['top']), max(ordinal['bottom'], time['bottom'])
        marks.append(dict(mark='repeat', text=text, staff=i, target_x=staff['x0'], pass_number=n,
                          x=(left + right) / 2, y=(top + base) / 2, box=[left, top, right, base]))
    return marks


def day_destination(words: list[dict], staff: int, bottom: float, right: float | None = None) -> dict | None:
    """Keep the page numbers and the alternative for other days in one direction."""
    for first in words:
        if first['text'].lower() != 'on':
            continue
        left, top = first['x0'], first['top']
        height = first['bottom'] - top
        if height <= 0 or top - bottom > 14 * height:
            continue
        # A short last staff can leave room for the instruction beside the notes.
        beside = right is not None and right < left <= right + 12 * height
        if top < bottom + height and not (beside and top > bottom - 3 * height):
            continue
        rows = []
        for word in sorted((w for w in words if top - .3 * height < w['top'] < top + 3.1 * height
                            and w['x1'] > left - 3 * height and (not beside or w['x0'] > right)),
                           key=lambda w: w['top']):
            if not rows or word['top'] - rows[-1][0]['top'] > .32 * height:
                rows.append([])
            rows[-1].append(word)
        for count in (2, 3):
            if len(rows) < count:
                break
            group = [w for row in rows[:count] for w in sorted(row, key=lambda item: item['x0'])]
            if group[0] is not first:
                break
            text = ' '.join(w['text'] for w in group)
            if _DAY_DESTINATION.fullmatch(text):
                x0, x1 = min(w['x0'] for w in group), max(w['x1'] for w in group)
                base = max(w['bottom'] for w in group)
                return dict(mark='proceed', text=text, staff=staff, x=(x0 + x1) / 2, y=(top + base) / 2,
                            box=[x0, top, x1, base])


def _footer_text(group, height):
    """Keep a word together across a change of font."""
    text = group[0]['text']
    for prior, word in zip(group, group[1:]):
        if word['x0'] - prior['x1'] > 0.08 * height:
            text += ' '
        text += word['text']
    return text.translate(_FOOTER_PUNCTUATION)


def _catchword(row, staves, following):
    """Attach the first words of the next page to the last release on this page."""
    last = staves[-1]
    lines = last.get('lines') or last['rows']
    for index, first in enumerate(row):
        if not first['text'].startswith('['):
            continue
        if first['x0'] < (last['x0'] + last['x1']) / 2 or first['top'] < lines[4]:
            continue
        height = first['bottom'] - first['top']
        group = [first]
        for word in row[index + 1:]:
            if not word['text'].strip('_'):
                continue
            if word['x0'] - group[-1]['x1'] > 1.8 * height:
                break
            group.append(word)
        # An underline can overlap individual letters of a word.
        text = re.sub(r'(?<=[^\W\d_])_+(?=[^\W\d_])', '', _footer_text(group, height))
        left, right = first['x0'], group[-1]['x1']
        if not _CATCHWORD.fullmatch(text):
            space = (lines[4] - lines[0]) / 4
            if (right < last['x1'] - 5 * space or first['top'] - lines[4] > 20 * space
                    or not _continuation(text) or normalize(text, direction=True) != 'proceed'):
                continue
        top, bottom = min(w['top'] for w in group), max(w['bottom'] for w in group)
        # Preserve a pair of alternatives printed one above the other.
        for alt in following:
            if not alt['text'].isalpha() or not 0.4 * height < alt['bottom'] - bottom < height:
                continue
            match = next((w for w in group if w['text'].isalpha() and top == w['top']
                          and abs(w['x0'] + w['x1'] - alt['x0'] - alt['x1']) < height
                          and abs(w['bottom'] - alt['top']) < 0.18 * height), None)
            if match:
                text = text.replace(' ' + match['text'] + ' ', ' ' + match['text'] + '/' + alt['text'] + ' ', 1)
                bottom = alt['bottom']
                break
        return dict(mark='proceed', text=text, x=(left + right) / 2, y=(top + bottom) / 2,
                    box=[left, top, right, bottom], staff=len(staves) - 1, target_x=last['x1'],
                    placement='below', page_turn=True, after_note=True)


def _vocal_line(words, height):
    """Keep an instruction separate from the next column or the page cue."""
    group = []
    for word in words:
        if word['text'].startswith('['):
            break
        if group and (word['x0'] - group[-1]['x1'] > 2 * height
                      or word['text'] in ('NOTE', 'NOTE:', 'Note:')
                      or word['text'].startswith('**')):
            break
        # This dictionary font prints i with a caron at the position of the cent sign.
        if word['text'] == '¢' and (word.get('fontname') or '').endswith('MerriamWebsterItalic'):
            word = dict(word, text='ǐ', x0=group[-1]['x1'] if group else word['x0'])
        group.append(word)
    return group


def _vocal_footnotes(rows, staves):
    """Read usage and pronunciation notes below or beside the last staff."""
    staff = staves[-1]
    if 'lines' not in staff:
        return
    top, bottom = staff['lines'][0], staff['lines'][4]
    for i, row in enumerate(rows):
        used = 0
        for j, first in enumerate(row):
            start = first['text'].lower()
            if j < used or not (start == 'in' or start.startswith(('*', '(*', 'note', 'pronounced', 'in '))):
                continue
            x = first['x0']
            if first['top'] < bottom and (x <= staff['x1'] or first['top'] < top - 4 * (bottom - top)):
                continue
            height = first['bottom'] - first['top']
            group = _vocal_line(row[j:], height)
            text = re.sub(r' +([:,.)])', r'\1', _footer_text(group, height))
            guide = _LANGUAGE_HEADING.fullmatch(text)
            if not guide and (start == 'in' or start.startswith('in ')):
                continue
            stop = j + len(group)
            # A narrow column can place each pronunciation on its own line.
            for following in rows[i + 1:i + 8]:
                line = [w for w in following if w['x0'] >= x - 0.5 * height]
                if not line or line[0]['bottom'] - group[-1]['bottom'] < 0.55 * height:
                    continue
                if line[0]['bottom'] - group[-1]['bottom'] > (3 if guide else 2) * height:
                    break
                if line[0]['x0'] > max(w['x1'] for w in group) + height:
                    continue
                extra = _vocal_line(line, height)
                if not extra or extra[0]['text'].startswith(('*', '©')):
                    break
                tail = _footer_text(extra, height)
                if guide:
                    # Keep an explanation with the pronunciation. Stop at a separate credit or caption.
                    if abs(line[0]['x0'] - x) > height:
                        break
                    if text.endswith('.') and ' is pronounced ' not in tail and not tail.startswith('The letter '):
                        break
                elif not (text.endswith((' to', 'used', 'to sing', 'either', 'the song', ':', ','))
                        or ' - ' in text and ' - ' in tail and '*' not in tail):
                    break
                text += ' ' + tail
                group.extend(extra)
            if not (_VOCAL_FOOTNOTE.fullmatch(text) or _PHONETIC_HINT.fullmatch(text)
                    or _LANGUAGE_GUIDE.fullmatch(text)):
                continue
            used = stop
            left, right = min(w['x0'] for w in group), max(w['x1'] for w in group)
            high, low = min(w['top'] for w in group), max(w['bottom'] for w in group)
            yield dict(mark='performance-note', text=text, box=[left, high, right, low],
                       x=(left + right) / 2, y=(high + low) / 2, staff=len(staves) - 1,
                       target_x=staff['x1'], target_y=bottom, placement='below', after_note=True,
                       final_release=True)


def _page_turn(rows, index, staves):
    """Keep a one-line or two-line destination below the final staff."""
    row = rows[index]
    if not row:
        return None
    if any(w['text'].startswith('[') for w in row):
        following = [w for line in rows[index + 1:index + 3] for w in line]
        if cue := _catchword(row, staves, following):
            return cue
    # Publisher credits can share the baseline of a destination arrow.
    if any(w['text'].endswith(('»', '>', '→', '⇒')) for w in row):
        for j, word in enumerate(row[1:], 1):
            if (word['text'].lower() in ('to', 'continue')
                    and word['x0'] - row[j - 1]['x1'] > 2 * (word['bottom'] - word['top'])):
                row = row[j:]
                break
    start = row[0]['text'].lower().lstrip('(').partition(' ')[0]
    if start == 'go' and len(staves) > 1:
        # A short instruction can sit just above the final bass staff. OCR can include the closing bar.
        last, upper = staves[-1], staves[-2]
        if last.get('system') != upper.get('system') or not last.get('number'):
            return None
        lines = last.get('lines') or last['rows']
        space = (lines[4] - lines[0]) / 4
        if row[-1]['text'] == '|' and abs(row[-1]['x0'] - last['x1']) < space:
            row = row[:-1]
        text = ' '.join(w['text'] for w in row)
        if not _PREVIOUS_PAGE.fullmatch(text):
            return None
        top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
        left, right = row[0]['x0'], row[-1]['x1']
        if (not (upper.get('lines') or upper['rows'])[4] < top < bottom < lines[0]
                or lines[0] - bottom > 3 * space or not -space < last['x1'] - right < 4 * space):
            return None
        return dict(mark='proceed', text=text, x=(left + right) / 2, y=(top + bottom) / 2,
                    box=[left, top, right, bottom], staff=len(staves) - 1, target_x=last['x1'], page_turn=True)
    if start not in ('continue', 'then', 'after', 'now', 'pause', 'to'):
        return None
    # Descenders can put the words of a scanned instruction in two overlapping rows.
    if start == 'after' and index + 1 < len(rows) and rows[index + 1]:
        top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
        if max(w['top'] for w in rows[index + 1]) < (top + bottom) / 2:
            row = sorted(row + rows[index + 1], key=lambda w: w['x0'])
    staff = staves[-1]
    lines = staff.get('lines') or staff['rows']
    space = (lines[4] - lines[0]) / 4
    top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
    y = (top + bottom) / 2
    if start in ('to', 'continue') and y > lines[4] + 2 * space:
        text = ' '.join(w['text'] for w in row)
        left, right = row[0]['x0'], row[-1]['x1']
        if right > staff['x0'] and _DESTINATION_ARROW.fullmatch(text):
            return dict(mark='proceed', text=text, x=(left + right) / 2, y=y, box=[left, top, right, bottom],
                        staff=len(staves) - 1, target_x=staff['x1'], page_turn=True, after_note=True,
                        destination_arrow=True)
    if start == 'to':
        return None
    # The verse block can extend below the final staff. Keep the closing instruction at the release.
    if start == 'then':
        text = ' '.join(w['text'] for w in row)
        prior = rows[index - 1] if index else []
        if (len(prior) < 2 or prior[0]['text'].lower() not in ('v.', 'verse')
                or not re.fullmatch(r'[1-9]\d*[:.]', prior[1]['text'])
                or not 0 < bottom - prior[0]['bottom'] < 2 * (bottom - top)
                or not 2 * space < y - lines[4] <= 44 * space
                or not _VERSE_DESTINATION.fullmatch(text)):
            return None
        left, right = row[0]['x0'], row[-1]['x1']
        if staff['x0'] <= left < right <= staff['x1']:
            return dict(mark='proceed', text=text, x=(left + right) / 2, y=y, box=[left, top, right, bottom],
                        staff=len(staves) - 1, target_x=staff['x1'], page_turn=True, after_note=True)
        return None
    if not 2 * space < y - lines[4] <= 32 * space:
        return None
    left, right = row[0]['x0'], row[-1]['x1']
    x = (left + right) / 2
    if right < staff['x0'] or left > staff['x1']:
        return None
    text = ' '.join(w['text'] for w in row)
    if not _PAGE_TURN.fullmatch(text):
        if index + 1 == len(rows) or not rows[index + 1]:
            return None
        tail = sorted(rows[index + 1], key=lambda w: w['x0'])
        if (tail[0]['bottom'] - bottom > 1.8 * (bottom - top)
                or tail[0]['x0'] > right or tail[-1]['x1'] < left):
            return None
        text += ' ' + ' '.join(w['text'] for w in tail)
        if not _PAGE_TURN.fullmatch(text):
            return None
        left, right = min(left, tail[0]['x0']), max(right, tail[-1]['x1'])
        bottom = max(w['bottom'] for w in tail)
    return dict(mark='proceed', text=text, x=x, y=y, box=[left, top, right, bottom], page_turn=True,
                staff=len(staves) - 1, target_x=staff['x1'])


def _sung_sequence(rows, index, staves):
    """Keep a count and its quoted instructions together at the repeat sign."""
    row = rows[index]
    if not row or row[0]['text'].lower() != 'sing':
        return None
    first = row[0]
    height = first['bottom'] - first['top']
    # A separate credit can share the first baseline.
    for j in range(1, len(row)):
        if row[j]['x0'] - row[j - 1]['x1'] > 2 * height:
            row = row[:j]
            break
    text = ' '.join(w['text'] for w in row)
    last = row[-1]
    box = [first['x0'], first['top'], last['x1'], first['bottom']]
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    if text.endswith(',') and index + 1 < len(rows) and rows[index + 1]:
        tail = sorted(rows[index + 1], key=lambda w: w['x0'])
        if (not 0 < tail[0]['bottom'] - box[3] < 1.8 * height
                or tail[-1]['x1'] < box[0] or tail[0]['x0'] > box[2]):
            return None
        text += ' ' + ' '.join(w['text'] for w in tail)
        box = [min(box[0], tail[0]['x0']), box[1], max(box[2], tail[-1]['x1']), tail[0]['bottom']]
        index += 1
    if not _SUNG_SEQUENCE.fullmatch(text):
        return None
    for i, staff in enumerate(staves):
        if 'lines' not in staff or not staff['x0'] <= x <= staff['x1']:
            continue
        lines = staff['lines']
        space = (lines[4] - lines[0]) / 4
        for edge, kind in staff.get('repeat_edges', ()):
            if kind == 'repeat_forward' and 0 < lines[0] - y < 8 * space and abs(edge - first['x0']) < 4 * space:
                target = dict(target_x=edge, before_note=True)
            elif (kind == 'repeat_backward' and 3 * space < y - lines[4] <= 12 * space
                  and abs(staff['x1'] - edge) < 3 * space):
                target = dict(target_x=staff['x1'], after_note=True)
            else:
                continue
            return dict(mark='repeat', text=text, x=x, y=y, box=box, staff=i, **target), index
    return None


def _doxology(rows, index, staves):
    """Read the destination and the instructions for the hymn that follows it."""
    row = rows[index]
    if not row or not row[0]['text'].lower().startswith('now'):
        return None
    text = ' '.join(w['text'] for w in row)
    if not _DOXOLOGY_START.match(text):
        return None
    left, right = row[0]['x0'], row[-1]['x1']
    top, bottom = row[0]['top'], row[0]['bottom']
    height = bottom - top
    for tail in rows[index + 1:index + 3]:
        tail = sorted(tail, key=lambda w: w['x0'])
        if (not tail or not 0 < tail[0]['bottom'] - bottom <= 2.5 * height
                or tail[0]['x0'] > right or tail[-1]['x1'] < left):
            break
        line = ' '.join(w['text'] for w in tail)
        if _DOXOLOGY.fullmatch(text) and not re.match(r'(?:Then|After|Instead)\b', line, re.I):
            break
        text += ' ' + line
        left, right = min(left, tail[0]['x0']), max(right, tail[-1]['x1'])
        bottom = tail[0]['bottom']
        index += 1
    if not _DOXOLOGY.fullmatch(text):
        return None
    # The destination can start a page. Otherwise it follows the preceding staff.
    before = top < staves[0].get('lines', [top])[0]
    owner = max((i for i, s in enumerate(staves) if 'lines' in s and s['lines'][4] < top), default=0)
    staff = staves[owner]
    if 'lines' not in staff or left > staff['x1'] or right < staff['x0']:
        return None
    y0, y1 = staff['lines'][0], staff['lines'][4]
    distance = y0 - bottom if before else top - y1
    if not 0 < distance < 6 * (y1 - y0):
        return None
    return dict(mark='proceed', text=text, box=[left, top, right, bottom], x=(left + right) / 2,
                y=(top + bottom) / 2, staff=owner, target_x=staff['x0'] if before else staff['x1'],
                before_note=before, after_note=not before, page_turn=not before and owner == len(staves) - 1), index


def _section_return(rows: list[list[dict]], index: int, staves: list[dict]) -> dict | None:
    """Place a return instruction under the preceding system. Preserve the printed quotation marks."""
    row = rows[index]
    if not row or _key(row[0]['text']) not in ('repeat', 'now', 'after'):
        return None
    line = ' '.join(w['text'] for w in row)
    text = line
    first = row[0]
    bottom = first['bottom']
    box = [first['x0'], first['top'], row[-1]['x1'], bottom]
    bare = _RETURN_TITLE.fullmatch(line)
    route = _REPEAT_AND_CONTINUE.fullmatch(line)
    next_verse = _NEXT_VERSE.fullmatch(line)
    if not bare and not route and not next_verse and not _NAMED_SECTION.fullmatch(line):
        if not _SING_AGAIN.fullmatch(line):
            if index + 1 == len(rows) or not rows[index + 1]:
                return None
            tail = sorted(rows[index + 1], key=lambda w: w['x0'])
            if not 0 < tail[0]['bottom'] - bottom <= 1.8 * (bottom - first['top']):
                return None
            text = line.replace(' :', ':') + ' ' + ' '.join(w['text'] for w in tail)
            box = [min(box[0], tail[0]['x0']), box[1], max(box[2], tail[-1]['x1']), tail[0]['bottom']]
        next_verse = _NEXT_VERSE.fullmatch(text)
        if next_verse or _PREVIOUS_TITLE.fullmatch(text) or _SING_AGAIN.fullmatch(text):
            # A return beside a short staff goes at the end of that staff.
            y = (first['top'] + bottom) / 2
            for i, staff in enumerate(staves):
                if not (lines := staff.get('lines')):
                    continue
                space = (lines[4] - lines[0]) / 4
                if lines[0] - space < y < lines[4] + space and 0 < box[0] - staff['x1'] < 8 * space:
                    return dict(mark='proceed' if next_verse else 'repeat', text=text,
                                x=(box[0] + box[2]) / 2, y=(box[1] + box[3]) / 2,
                                box=box, staff=i, target_x=staff['x1'], target_y=y, after_note=bool(next_verse))
            return None
        if not _VERSE_RETURN.fullmatch(text):
            return None
    x, y = (first['x0'] + row[-1]['x1']) / 2, (first['top'] + bottom) / 2
    for i in reversed(range(len(staves))):
        staff = staves[i]
        if 'lines' not in staff:
            continue
        lines = staff['lines']
        gap = (lines[4] - lines[0]) / 4
        # A long destination can extend past the last barline of a short system.
        limit = 14 if route or next_verse else 12
        anchor = first['x0'] if route or next_verse else x
        if not (3 * gap < y - lines[4] <= limit * gap and staff['x0'] <= anchor <= staff['x1']):
            continue
        if bare and (i != len(staves) - 1 or first['x0'] > staff['x0'] + 5 * gap or y - lines[4] < 8 * gap):
            return None
        return dict(mark='proceed' if next_verse else 'repeat', text=text, x=x, y=y, box=box,
                    staff=i, target_x=staff['x1'], after_note=True)
    return None


def _pass_condition(row: list[dict], staves: list[dict]) -> dict | None:
    """Keep a condition with the count. A last pass starts after the closing repeat."""
    # A boxed measure number can share this baseline.
    if (len(row) > 1 and row[0]['text'].isdigit()
            and row[1]['x0'] - row[0]['x1'] > 2 * (row[0]['bottom'] - row[0]['top'])):
        row = row[1:]
    # A chord letter can precede a condition for the entire verse.
    if len(row) > 1 and re.fullmatch(r'[A-G][#b]?', row[0]['text']) and _key(row[1]['text']) in ('this', 'sung'):
        row = row[1:]
    first = row[0]
    if _key(first['text']) == 'third' and len(row) >= 3:
        # The singer label ends at the colon. Keep the following words in the lyrics.
        text = ' '.join(w['text'] for w in row[:3])
        if _PASS_SINGER.fullmatch(text):
            for i in reversed(range(len(staves))):
                staff = staves[i]
                if 'lines' not in staff:
                    continue
                lines = staff['lines']
                space = (lines[4] - lines[0]) / 4
                y = (first['top'] + first['bottom']) / 2
                if (3 * space < y - lines[4] < 12 * space and abs(first['x0'] - staff['x0']) < 3 * space
                        and any(kind == 'repeat_backward' and abs(staff['x1'] - x) < 3 * space
                                for x, kind in staff.get('repeat_edges', ()))):
                    box = [first['x0'], first['top'], row[2]['x1'], row[2]['bottom']]
                    return dict(mark='repeat', text=text, x=(box[0] + box[2]) / 2, y=y,
                                box=box, staff=i, target_x=staff['x1'], after_note=True)
            return None
    if _key(first['text']) not in _COUNT_WORDS | {'last', 'final', 'this', 'sung'} and not first['text'].startswith('*'):
        return None
    words = [first]
    for word in row[1:]:
        if word['x0'] - words[-1]['x1'] > 1.5 * (first['bottom'] - first['top']):
            break
        words.append(word)
    text = ' '.join(w['text'] for w in words)
    condition = _PASS_CONDITION.fullmatch(text)
    if not condition:
        return None
    left, right = first['x0'], words[-1]['x1']
    top, bottom = min(w['top'] for w in words), max(w['bottom'] for w in words)
    y = (top + bottom) / 2
    for i, staff in enumerate(staves):
        if 'lines' not in staff:
            continue
        lines = staff['lines']
        gap = (lines[4] - lines[0]) / 4
        if not 0 < lines[0] - y < 6 * gap:
            continue
        target = staff['x0']
        if condition['verse']:
            if staff.get('number', 0) or not target <= (left + right) / 2 <= staff['x1']:
                continue
        elif text.startswith('('):
            ends = [edge for edge, kind in staff.get('repeat_edges', ())
                    if kind == 'repeat_backward' and 0 < left - edge <= 8 * gap]
            if not ends:
                continue
            target = max(ends)
        elif abs(left - target) > 6 * gap:
            continue
        return dict(mark='repeat', text=text, x=(left + right) / 2, y=y, box=[left, top, right, bottom],
                    staff=i, target_x=target, before_note=True)
    return None


def _isolated_count(word: dict, staves: list[dict]) -> dict | None:
    """Require an opening repeat or a count at the right edge. Exclude ordinary lyrics."""
    text = word['text']
    if text not in ('twice', 'thrice', 'TWICE.', 'THRICE.') or not re.search(
            'italic|oblique', word.get('fontname', ''), re.I):
        return None
    box = [word[k] for k in ('x0', 'top', 'x1', 'bottom')]
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for i, staff in enumerate(staves):
        if 'lines' not in staff:
            continue
        lines = staff['lines']
        gap = (lines[4] - lines[0]) / 4
        if text.islower() and 0 < lines[0] - y <= 4 * gap:
            for edge, kind in staff.get('repeat_edges', ()):
                if kind == 'repeat_forward' and 0 < box[0] - edge < 3 * gap:
                    return dict(mark='repeat', text=text, x=x, y=y, box=box, staff=i, target_x=edge, before_note=True)
        if (text.isupper() and 0 < y - lines[4] <= 4 * gap and abs(box[2] - staff['x1']) <= gap):
            return dict(mark='repeat', text=text, x=x, y=y, box=box, staff=i, target_x=staff['x1'], after_note=True)
    return None


def _margin_instruction(rows: list[list[dict]], start: int, word: dict, staves: list[dict]) -> dict | None:
    """Check up to three lines of instructions beside a short staff."""
    opening = word['text'].lower()
    proceed = opening == 'proceed'
    passes = opening in ('first', 'final')
    closing = opening in ('(repeat', '(twice,', '(thrice,', 'sing')
    if not proceed and not passes and not closing and opening not in ('alternate', 'alternative', 'repeat', 'repeat,'):
        return None
    left, top = word['x0'], word['top']
    height = word['bottom'] - top
    for i, staff in enumerate(staves):
        if 'lines' not in staff:
            continue
        lines = staff['lines']
        space = (lines[4] - lines[0]) / 4
        if not (lines[0] - 3 * space <= top <= lines[4] + 6 * space):
            continue
        at_end = proceed or closing or opening.startswith('repeat')
        if proceed:
            if not (staff['x1'] < left <= staff['x1'] + 10 * space and lines[0] - space <= top <= lines[4]):
                continue
        elif at_end:
            if not staff['x1'] - 6 * space <= left <= staff['x1'] + 6 * space:
                continue
        elif not 0 < staff['x0'] - word['x1'] <= 8 * space:
            continue
        if (passes or closing) and not lines[0] - space <= top <= lines[4]:
            continue
        right = staff['x0'] if passes else left + (32 if proceed else 12) * height
        block = []
        baseline = word['bottom']
        for row in rows[start:start + 3]:
            line = sorted((w for w in row if left - height <= w['x0'] < right),
                          key=lambda w: w['x0'])
            if not line:
                continue
            if (abs(line[0]['x0'] - left) > (2 if proceed else 1) * height or line[0]['bottom'] - baseline > 1.6 * height
                    or (not block and line[0] is not word)):
                break
            baseline = line[0]['bottom']
            block.extend(line)
            if len(block) == len(line):
                first_line = line
                if not passes and not proceed:
                    continue
            text = ' '.join(w['text'] for w in block)
            if proceed:
                if not _PAGE_TURN.fullmatch(text):
                    continue
            elif passes:
                if not _MARGIN_PASSES.fullmatch(text):
                    continue
            elif closing:
                if not _CLOSING_REPEAT.fullmatch(text):
                    continue
            elif not (_MARGIN_REPEAT.fullmatch(text) if at_end else ending_label(text)):
                continue
            x0, x1 = min(w['x0'] for w in block), max(w['x1'] for w in block)
            if (at_end and x1 < staff['x1']) or (not at_end and x1 > staff['x0']):
                continue
            # Keep the anchor on the command. The box must include all lines for lyric removal.
            x = (left + first_line[-1]['x1']) / 2 if at_end else (x0 + x1) / 2
            y = (top + (word['bottom'] if at_end else baseline)) / 2
            return dict(mark='proceed' if proceed else 'repeat', text=text, x=x, y=y, staff=i,
                        target_x=staff['x1'] if at_end else staff['x0'], box=[x0, top, x1, baseline],
                        **({'after_note': True} if closing else {}))
    return None


def _verse_end(rows: list[list[dict]], index: int, staves: list[dict]) -> dict | None:
    """Keep the verse number with the end instruction, even on a second line."""
    row = rows[index]
    if not row or not row[0]['text'].startswith('End'):
        return None
    height = row[0]['bottom'] - row[0]['top']
    text = ' '.join(w['text'] for w in row)
    if text in ('End here', 'End here after') and index + 1 < len(rows):
        tail = sorted(rows[index + 1], key=lambda w: w['x0'])
        if (not tail or abs(tail[0]['x0'] - row[0]['x0']) > 1.5 * height
                or not 0.6 * height < tail[0]['bottom'] - row[0]['bottom'] < 1.9 * height):
            return None
        row = row + tail
        text += ' ' + ' '.join(w['text'] for w in tail)
    if not _VERSE_END.fullmatch(text) or any(
            b['x0'] - a['x1'] > 1.5 * height for a, b in zip(row, row[1:])):
        return None
    left, right = min(w['x0'] for w in row), max(w['x1'] for w in row)
    top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
    x, y = (left + right) / 2, (top + bottom) / 2
    for i, staff in enumerate(staves):
        lines = staff.get('lines') or staff['rows']
        space = (lines[4] - lines[0]) / 4
        if (staff['x0'] <= x <= staff['x1'] and 0.4 * space <= height <= 3 * space
                and 0 <= lines[0] - bottom <= 5 * space):
            return dict(mark='fine', text=text, x=x, y=y, staff=i, target_x=x, box=[left, top, right, bottom])
    return None


def _margin_fine(word: dict, staves: list[dict]) -> dict | None:
    """Check for a lowercase Fine in the margin between two choral staves."""
    if word['text'] != 'fine' or not re.search('italic|oblique', word.get('fontname', ''), re.I):
        return None
    left, top, right, bottom = (word[k] for k in ('x0', 'top', 'x1', 'bottom'))
    for i, (upper, lower) in enumerate(zip(staves, staves[1:])):
        if ('lines' not in upper or 'lines' not in lower or 'system' not in upper
                or upper['system'] != lower.get('system')):
            continue
        space = (upper['lines'][4] - upper['lines'][0]) / 4
        if (0 < left - upper['x1'] <= 4 * space and abs(upper['x1'] - lower['x1']) < space
                and upper['lines'][4] < top < bottom < lower['lines'][0]):
            return dict(mark='fine', text=word['text'], x=(left + right) / 2, y=(top + bottom) / 2,
                        target_x=upper['x1'], staff=i, box=[left, top, right, bottom])
    return None


def _verse_tempos(staves: list[dict], marks: list[dict]) -> None:
    """Keep the previous verse's final tempo below its lyrics."""
    for mark in marks:
        index = mark['staff']
        if mark['mark'] != 'slow' or not index or 'lines' not in staves[index]:
            continue
        prior, staff = staves[index - 1], staves[index]
        if 'lines' not in prior or prior.get('system') == staff.get('system'):
            continue
        x, y = mark['x'], mark['y']
        space = (prior['lines'][4] - prior['lines'][0]) / 4
        if not (prior['x0'] < x < prior['x1'] and prior['lines'][4] < y < staff['lines'][0]):
            continue
        if y - prior['lines'][2] >= min(staff['lines'][2] - y, 10 * space):
            continue
        # The next verse has its own fast opening and slow ending on one line.
        lower = [m for m in marks if m['staff'] == index and y + space < m['y'] < staff['lines'][0]]
        if any(a['mark'] in ('fast', 'very-fast') and z['mark'] == 'slow'
               and a['x'] < x < z['x'] and abs(a['y'] - z['y']) < space for a in lower for z in lower):
            mark.update(staff=index - 1, target_x=x)


def _optional_note(word, staves, words):
    """Check the position of a separate label below a lower part."""
    left, right = word['x0'], word['x1']
    top, bottom = word['top'], word['bottom']
    x, y = (left + right) / 2, word.get('ink_y', (top + bottom) / 2)
    for i, staff in enumerate(staves):
        if not i or not staff.get('number') or staff.get('system') != staves[i - 1].get('system'):
            continue
        lines = staff.get('lines') or staff['rows']
        space = (lines[-1] - lines[0]) / 4
        if not 0.7 * space < bottom - top < 3 * space:
            continue
        # A label under the part name applies from the start of that part.
        if (0 < staff['x0'] - right < 4 * space and lines[2] <= y <= lines[-1] + space
                and any(w['text'].lower() == 'ison' and left <= w['x0'] < w['x1'] <= right
                        and 0 < top - w['bottom'] < 2 * space for w in words)):
            return dict(mark='optional', staff=i, text=word['text'], x=x, y=y, box=[left, top, right, bottom],
                        before_staff=True, target_x=staff['x0'])
        if (staff['x0'] + 2 * space < left < right <= staff['x1'] and 0.5 * space < y - lines[-1] < 4 * space
                and 4 * space < right - left < 16 * space):
            return dict(mark='optional', staff=i, text=word['text'], x=x, y=y, box=[left, top, right, bottom])
    return None


def _spoken_call(rows, index, staves):
    """Keep the speaker and any translation together. Leave the sung response in the lyrics."""
    for j, first in enumerate(rows[index]):
        if first['text'].lower() not in ('deacon:', 'priest:'):
            continue
        height = first['bottom'] - first['top']
        left = first['x0']
        group = []
        for word in rows[index][j:]:
            if group and word['x0'] - group[-1]['x1'] > 2 * height:
                break
            group.append(word)
        text = ' '.join(w['text'] for w in group)
        if index + 1 < len(rows):
            tail = sorted((w for w in rows[index + 1] if w['x0'] >= left - height), key=lambda w: w['x0'])
            if (tail and tail[0]['x0'] <= group[-1]['x1'] + height
                    and 0.5 * height < tail[0]['bottom'] - first['bottom'] <= 1.8 * height):
                pair = text + ' ' + ' '.join(w['text'] for w in tail)
                if _SPOKEN_CALL.fullmatch(pair):
                    text = pair
                    group.extend(tail)
        if not _SPOKEN_CALL.fullmatch(text):
            continue
        top, bottom = min(w['top'] for w in group), max(w['bottom'] for w in group)
        right = max(w['x1'] for w in group)
        x, y = (left + right) / 2, (top + bottom) / 2
        for i, staff in enumerate(staves):
            if not (lines := staff.get('lines')):
                continue
            beside = 0 < left - staff['x1'] < 4 * height and lines[0] - height < y < lines[4] + height
            above = staff['x0'] - 2 * height < left < staff['x1'] and 0 < lines[0] - y < 8 * height
            if not (beside or above):
                continue
            # A translation over the closing barline follows the last note.
            closing = beside or (text.endswith(']') and abs(right - staff['x1']) < 2 * height)
            cue = dict(mark='performance-note', text=text, staff=i, x=x, y=y, box=[left, top, right, bottom],
                       target_x=staff['x1'] if closing else max(staff['x0'], left), final_release=closing)
            if not closing:
                # A double bar under the speaker name separates the response from the preceding chord.
                space = (lines[4] - lines[0]) / 4
                edges = sorted(e for e in staff.get('barlines', ()) if left < e <= first['x1'])
                for a, b in zip(edges, edges[1:]):
                    if 0 < b - a < 2 * space and b < staff['x1'] - space:
                        cue.update(target_x=b, before_note=True)
                        break
            return cue
    return None


def _spoken_heading(rows, index, staff):
    """Keep a reading instruction above the score with the initial note or rest."""
    row = rows[index]
    if len(row) < 3 or row[0]['text'] not in ('Read:', 'READ:'):
        return None
    lines = staff.get('lines') or staff['rows']
    space = (lines[-1] - lines[0]) / 4
    first = row[0]
    height = first['bottom'] - first['top']
    if not (0.7 * space < height < 3.5 * space and 0 < lines[0] - first['bottom'] < 12 * space):
        return None
    text = ' '.join(w['text'] for w in row)
    if not _READ_ALOUD.fullmatch(text) and index + 1 < len(rows):
        tail = sorted(rows[index + 1], key=lambda w: w['x0'])
        if (abs(tail[0]['x0'] - row[1]['x0']) > height or tail[0]['bottom'] - first['bottom'] > 1.6 * height
                or tail[0]['bottom'] >= lines[0]):
            return None
        row = row + tail
        text += ' ' + ' '.join(w['text'] for w in tail)
        index += 1
    if normalize(text, direction=True) != 'read-aloud':
        return None
    left, right = first['x0'], max(w['x1'] for w in row)
    if left < staff['x0'] - space or right > staff['x1'] + space:
        return None
    top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
    return dict(mark='read-aloud', text=text, staff=0, x=(left + right) / 2, y=(top + bottom) / 2,
                target_x=staff['x0'], box=[left, top, right, bottom]), index


def _performance_heading(row, i, staves):
    """Attach an entry instruction above the staff or a return below it."""
    first = row[i]
    # A change of font can separate the opening parenthesis from the instruction.
    separate = (first['text'] == '(' and i + 1 < len(row)
                and abs(row[i + 1]['x0'] - first['x1']) <= 0.25 * (first['bottom'] - first['top']))
    start = row[i + 1] if separate else first
    if not re.match(r'[(\[]?(?:soft|sung|tone|typically|may|and repeat:)', start['text'], re.I):
        return None
    height = first['bottom'] - first['top']
    if i and not first['text'].startswith('[') and first['x0'] - row[i - 1]['x1'] <= height:
        return None
    end = i + 1
    while end < len(row) and row[end]['x0'] - row[end - 1]['x1'] <= height:
        end += 1
    group = row[i:end]
    text = ' '.join(w['text'] for w in group)
    if separate:
        text = text.replace('( ', '(', 1)
    closing = text.lower().startswith('and repeat:') and normalize(text) == 'repeat'
    if not closing and not _pitch_instruction(text) and not _ENTRY_CUE.fullmatch(text):
        return None
    left, right = first['x0'], group[-1]['x1']
    top, bottom = min(w['top'] for w in group), max(w['bottom'] for w in group)
    x, y = (left + right) / 2, (top + bottom) / 2
    box = [left, top, right, bottom]
    if closing:
        if target := _repeat_target(staves, text, box):
            return end, dict(mark='repeat', text=text, x=x, y=y, box=box, **target)
        return None
    for index, staff in enumerate(staves):
        lines = staff.get('lines') or staff['rows']
        space = (lines[4] - lines[0]) / 4
        if (staff['x0'] <= x <= staff['x1'] and 0.5 * space < height < 4 * space
                and 0.5 * space < lines[0] - y < 16 * space):
            return end, dict(mark=normalize(text, direction=True), text=text, x=x, y=y, staff=index,
                             target_x=staff['x0'], box=box)
    return None


def _return_entry(row, i, staves):
    """Read each numbered return separately when two singers share the same line."""
    if i + 5 > len(row) or not re.fullmatch(r'[2-9]\.', row[i]['text']):
        return None
    end = i + 5 + (row[i + 3]['text'].lower() == 'no')
    group = row[i:end]
    text = ' '.join(w['text'] for w in group).replace(' .', '.')
    if not _numbered_return(text):
        return None
    left, right = group[0]['x0'], group[-1]['x1']
    top, bottom = min(w['top'] for w in group), max(w['bottom'] for w in group)
    if any(v['x0'] - u['x1'] > 2 * (bottom - top) for u, v in zip(group, group[1:])):
        return None
    box = [left, top, right, bottom]
    if location := _repeat_target(staves, text, box):
        return end, dict(mark='repeat', text=text, x=(left + right) / 2, y=(top + bottom) / 2, box=box, **location)
    return None


def _singer_label(row, start, end, text, staves):
    """Separate a printed singer label from dialogue and verse text."""
    role = normalize(text, direction=True)
    left, right = row[start]['x0'], row[end - 1]['x1']
    top = min(w['top'] for w in row[start:end])
    bottom = max(w['bottom'] for w in row[start:end])
    x, y = (left + right) / 2, (top + bottom) / 2
    for i, staff in enumerate(staves):
        if 'lines' not in staff or i and staff.get('number', 0):
            continue
        lines = staff['lines']
        space = (lines[4] - lines[0]) / 4
        if not (.75 * space < bottom - top < 3.8 * space and right - left > 3 * space
                and .75 * space < lines[0] - y < 7.5 * space and x < staff['x1']):
            continue
        if end < len(row) and row[end]['x0'] - right < 12 * space:
            # A singer instruction above the repeat sign can share a line with the arranger name.
            if role != 'repeat' or not any(kind == 'repeat_forward' and abs(left - edge) < space
                                           for edge, kind in staff.get('repeat_edges', ())):
                continue
        if -11 * space < left - staff['x0'] < 13 * space:
            target = staff['x0']
        else:
            # The singer can change at a double bar within the system.
            nearby = [edge for edge in staff.get('barlines', ()) if -space < left - edge < 4 * space]
            if len(nearby) < 2:
                continue
            target = max(nearby) + space
        return end, dict(mark=role, text=text, staff=i, target_x=target, x=x, y=y,
                         before_staff=x < staff['x0'], box=[left, top, right, bottom])
    return None


def _ensemble_heading(row, i, staves):
    """Locate an ensemble name above the first staff of its system."""
    word = row[i]
    if not _ENSEMBLE_START.fullmatch(word['text']):
        return None
    height = word['bottom'] - word['top']
    if height <= 0:
        return None
    if i and word['x0'] - row[i - 1]['x1'] <= 1.5 * height:
        # A boxed rehearsal letter can precede the group name.
        if not re.fullmatch('[A-Z0-9]', row[i - 1]['text']):
            return None
    end = i + 1
    while end < len(row) and row[end]['x0'] - row[end - 1]['x1'] <= 1.5 * height:
        end += 1
    group = row[i:end]
    text = ' '.join(w['text'] for w in group)
    if _SINGER_LABEL.fullmatch(text) or _SINGER_PASSES.fullmatch(text):
        return _singer_label(row, i, end, text, staves)
    if end - i > 4:
        return None
    if not text[0].isupper() and not text.startswith('#') and not text[0].isdigit():
        return None
    match = _ENSEMBLE.fullmatch(text)
    if not match:
        return None
    # A lyric or a credit can include the same word in regular type.
    font = word.get('fontname', '')
    if font and not re.search('bold|italic|oblique', font, re.I):
        return None
    x0, x1 = word['x0'], group[-1]['x1']
    top, bottom = min(w['top'] for w in group), max(w['bottom'] for w in group)
    x, y = (x0 + x1) / 2, (top + bottom) / 2
    for index, staff in enumerate(staves):
        if staff.get('number', 0) != 0:
            continue
        lines = staff.get('lines') or staff['rows']
        space = (lines[4] - lines[0]) / 4
        if space <= 0 or not (staff['x0'] - space <= x0 < x < staff['x1'] and 0.7 * space < height < 3.8 * space):
            continue
        # A centered heading for the first or second choir starts at the left edge of the system.
        centered = text.lower() in ('first choir:', 'second choir:')
        # A clergy response can have no printed notes. The next numbered choir entry follows it.
        response = text[0].isdigit() and text.lower().endswith('clergy')
        reach = 10 if 'rows' in staff else 8
        if response or centered:
            reach = 14 if response else 12
        if not 0.5 * space < lines[0] - y < reach * space:
            continue
        if 'rows' in staff and not text.isupper():
            continue
        target = staff['x0'] if centered or x0 < staff['x0'] + 12 * space else x0 + space
        return end, dict(mark=match[match.lastindex].lower(), text=text, staff=index, x=x, y=y,
                         target_x=target, box=[x0, top, x1, bottom])
    return None


def _section_choices(rows, staves):
    """Require two numbered entries and a third instruction that combines them."""
    choices = []
    numbers = {'1', '2', '3', '1.', '2.', '3.'}
    for row in rows:
        if not any(w['text'].split(' ', 1)[0] in numbers for w in row):
            continue
        ordered = sorted(row, key=lambda w: w['x0'])
        for j, word in enumerate(ordered):
            if word['text'].split(' ', 1)[0] not in numbers:
                continue
            height = word['bottom'] - word['top']
            phrase = [word]
            for w in ordered[j + 1:]:
                if w['x0'] - phrase[-1]['x1'] > height:
                    break
                phrase.append(w)
            text = ' '.join(w['text'] for w in phrase).replace(' .', '.')
            match = _SECTION_CHOICE.fullmatch(text)
            if not match:
                continue
            left, right = word['x0'], phrase[-1]['x1']
            top, bottom = min(w['top'] for w in phrase), max(w['bottom'] for w in phrase)
            y = (top + bottom) / 2
            cue = dict(text=text, x=(left + right) / 2, y=y, box=[left, top, right, bottom])
            if match['sequence']:
                # The third instruction can refer back to both entries without a third staff.
                last = staves[-1]
                if ('lines' in last and last['lines'][4] < y < last['lines'][4] + 5 * height
                        and abs(left - last['x0']) < height):
                    choices.append(dict(cue, mark='repeat', staff=len(staves) - 1, target_x=last['x1'], after_note=True))
                continue
            for i, staff in enumerate(staves):
                lines = staff.get('lines')
                if not lines or not 0 < lines[0] - y < 3 * height:
                    continue
                if staff['x0'] - 3 * height <= left <= staff['x1'] and right > staff['x0']:
                    # A second entry can start at a barline within a system.
                    start = staff['x0'] if left < staff['x0'] + height else cue['x']
                    choices.append(dict(cue, mark='section-choice', staff=i, target_x=start))
                    break
    if [c['text'][0] for c in choices] != ['1', '2', '3']:
        return []
    # Preserve the instruction for all three options below the last staff.
    last = staves[-1]
    for row in rows:
        if not row or not any(w['text'].lower().startswith('note:') for w in row):
            continue
        ordered = sorted(row, key=lambda w: w['x0'])
        text = ' '.join(w['text'] for w in ordered)
        if text.endswith(' .'):
            text = text[:-2] + '.'
        if not _SECTION_NOTE.fullmatch(text) or 'lines' not in last:
            continue
        left, right = ordered[0]['x0'], ordered[-1]['x1']
        top, bottom = min(w['top'] for w in row), max(w['bottom'] for w in row)
        if top > last['lines'][4] and last['x0'] - (bottom - top) <= left <= last['x1']:
            choices.append(dict(mark='performance-note', text=text, staff=len(staves) - 1,
                                x=(left + right) / 2, y=(top + bottom) / 2, box=[left, top, right, bottom],
                                target_x=last['x1'], after_note=True))
            break
    return choices


def _no_breaths(rows, staves):
    """Keep an isolated N.B. over the same beat in adjacent parts. A prose note can also start with N.B."""
    candidates = []
    for row in rows:
        if len(row) != 1 or row[0]['text'] != 'N.B.':
            continue
        word = row[0]
        x = (word['x0'] + word['x1']) / 2
        y = (word['top'] + word['bottom']) / 2
        for i, staff in enumerate(staves):
            lines = staff.get('lines')
            if not lines or staff.get('system') is None:
                continue
            space = (lines[4] - lines[0]) / 4
            if (staff['x0'] + 4 * space < x < staff['x1'] and 0.5 * space <= lines[0] - y < 4 * space
                    and 0.7 * space <= word['bottom'] - word['top'] <= 2.5 * space):
                candidates.append((i, x, y, space, word))
    marks = []
    for i, x, y, space, word in candidates:
        if any(abs(i - j) == 1 and staves[i]['system'] == staves[j]['system'] and abs(x - u) < space
               for j, u, *_ in candidates):
            box = [word['x0'], word['top'], word['x1'], word['bottom']]
            marks.append(dict(mark='no-breath', text=word['text'], x=x, y=y, box=box, staff=i, target_x=x))
    return marks


def _performance_text(rows, index, staff):
    """Read the paragraph after a printed heading. Keep the musical position of the heading."""
    first = rows[index][0]
    if 'lines' not in staff or first['top'] <= staff['lines'][4]:
        return None
    height = first['bottom'] - first['top']
    block = []
    for j in range(index, len(rows)):
        line = sorted(rows[j], key=lambda w: w['x0'])
        if abs(line[0]['x0'] - first['x0']) > height:
            break
        if block and not 0 < line[0]['bottom'] - block[-1]['bottom'] <= 2 * height:
            break
        if any(b['x0'] - a['x1'] > height for a, b in zip(line, line[1:])):
            break
        block.extend(line)
        text = ' '.join(w['text'] for w in block)
        if len(text) > 256 or not text.lower().startswith('performance note:'):
            break
        if _PERFORMANCE_NOTE.fullmatch(text):
            box = [min(w['x0'] for w in block), min(w['top'] for w in block),
                   max(w['x1'] for w in block), max(w['bottom'] for w in block)]
            return text, box, j
    return None


def vector(words: list[dict], staves: list[dict], changes: list[dict] | tuple[dict, ...] = (),
           *, page_size: tuple[float, float] | None = None) -> list[dict]:
    """Read complete phrases in baseline order. Keep the box for lyric exclusion."""
    if not words or not staves:
        return []
    rows = []
    for w in sorted(words, key=lambda word: word['bottom']):
        # A cropped PDF can retain text from a second score outside the page.
        if page_size and (w['top'] >= page_size[1] or w['bottom'] <= 0
                          or w['x0'] >= page_size[0] or w['x1'] <= 0):
            continue
        # A dash can join a section name to a tempo in one PDF word.
        if joined := re.fullmatch(r'(?:glory|verse|stichos)[-–](fast|slow|slower|quicker)', w['text'], re.I):
            # Estimate the start of the tempo when the PDF gives only a combined box.
            width = (w['x1'] - w['x0']) * len(joined[1]) / len(w['text'])
            w = dict(w, text=joined[1], x0=w['x1'] - width)
        height = w['bottom'] - w['top']
        if not rows or w['bottom'] - rows[-1][0]['bottom'] > 0.32 * height:
            rows.append([])
        rows[-1].append(w)
    marks = _no_breaths(rows, staves) + _section_choices(rows, staves)
    marks.extend(_performance_advice(rows, staves))
    marks.extend(_editorial_notes(rows, staves))
    marks.extend(_version_headings(rows, staves))
    staff = staves[-1]
    if turn := day_destination(words, len(staves) - 1, (staff.get('lines') or staff['rows'])[4], staff['x1']):
        marks.append(dict(turn, target_x=staff['x1'], page_turn=True))
    endings = {w['text'] for w in words if w['text'] in ('Twice', 'Third', 'time')
               and re.search('italic|oblique', w.get('fontname', ''), re.I)}
    skip_row = -1
    for row_num, row in enumerate(rows):
        if row_num <= skip_row or not row:
            continue
        row.sort(key=lambda w: w['x0'])
        if len(row) == 1 and row[0]['text'].lower() == '(optional)':
            if cue := _optional_note(row[0], staves, words):
                marks.append(cue)
            continue
        if call := _spoken_call(rows, row_num, staves):
            marks.append(call)
        if reading := _spoken_heading(rows, row_num, staves[0]):
            cue, skip_row = reading
            marks.append(cue)
            continue
        if sequence := _doxology(rows, row_num, staves) or _sung_sequence(rows, row_num, staves):
            cue, skip_row = sequence
            marks.append(cue)
            continue
        if section := _page_turn(rows, row_num, staves) or _section_return(rows, row_num, staves):
            marks.append(section)
            continue
        if row and (condition := _pass_condition(row, staves)):
            marks.append(condition)
            continue
        if len(row) == 1 and (count := _isolated_count(row[0], staves)):
            marks.append(count)
            continue
        if stop := _verse_end(rows, row_num, staves):
            marks.append(stop)
            continue
        if response := _response_note(rows, row_num, staves):
            # A change of tempo after a later verse must not change the opening tempo.
            skip_row, instruction = response
            marks.append(instruction)
            continue
        if verse := _psalm_verse(row, staves, words):
            marks.append(verse)
        if heading := (_refrain_heading(row, staves) or _refrain_below(row, staves)
                       or _refrain_return(row, staves)):
            marks.append(heading)
        if passes := _refrain_passes(row, staves):
            marks.extend(passes)
            # A conducting instruction can follow the closing parenthesis of a numbered heading.
            if row[0]['text'].lower() != '(sing':
                continue
            row = row[9:]
        end = 0
        for i, word in enumerate(row):
            if i < end:
                continue
            if heading := (_performance_heading(row, i, staves) or _return_entry(row, i, staves)
                           or _ensemble_heading(row, i, staves)):
                end, cue = heading
                marks.append(cue)
                continue
            key = _key(word['text']).split(' ')[0]
            if key == 'the' and (i + 1 == len(row) or _key(row[i + 1]['text']) != 'third'):
                continue
            if key == 'alleluia' and (i + 1 == len(row) or not _COUNT.fullmatch(row[i + 1]['text'])):
                continue
            # An opening parenthesis can occupy a separate PDF word before a repeat count.
            count_start = word['text'] == '(' and i + 1 < len(row) and _key(row[i + 1]['text']) in ('sing', 'sung')
            if (not count_start and key not in _STARTS and word['text'].lower() != '(and'
                    and not _numeric_start(word['text'], row, i)):
                continue
            if margin := _margin_instruction(rows, row_num, word, staves):
                marks.append(margin)
                break
            phrase = _phrase(row, i)
            if not phrase:
                continue
            end, mark, text = phrase
            # If the complete instruction has a release, omit the separate heading.
            if mark == 'performance-note' and any(
                    cue['mark'] == mark and cue.get('after_note')
                    and cue['box'][0] <= word['x0'] < cue['box'][2]
                    and cue['box'][1] <= word['top'] < cue['box'][3] for cue in marks):
                continue
            if mark in ENSEMBLE_CUES or mark == 'refrain':
                continue
            if mark in ('poco', 'piu'):
                # These words need a dynamic or a complete instruction.
                continue
            # A separate PDF glyph can supply the final period of a tempo.
            if (mark in _TEMPOS and end < len(row) and row[end]['text'] == '.' and not text.endswith('.')
                    and row[end]['x0'] - row[end - 1]['x1'] <= 0.15 * (word['bottom'] - word['top'])):
                text += '.'
                end += 1
            if (mark == 'at-the-tempo-of-speech' and end < len(row) and row[end]['text'] == '*'
                    and row[end]['x0'] - word['x1'] < word['bottom'] - word['top']):
                text += '*'
                end += 1
            if mark == 'suggested-tempo':
                # The parenthesis can enclose both the words and the equation.
                heading = next((w for w in reversed(row[:end]) if w.get('metronome_phrase')), None)
                if not heading:
                    continue
                text = text.strip('()')
            if mark == 'proceed' and ' ' not in text:
                # A lyric can contain the verb without a musical destination.
                continue
            if text == 'Twice' and not {'Twice', 'Third', 'time'} <= endings:
                continue
            if mark == 'repeat' and _LATER_PASS.fullmatch(text):
                # A lyric or a prose line can also contain the words “third time”.
                height = word['bottom'] - word['top']
                if ((i and word['x0'] - row[i - 1]['x1'] < 2 * height and row[i - 1]['text'] != 'Twice')
                        or (end < len(row) and row[end]['x0'] - row[end - 1]['x1'] < 2 * height)):
                    continue
            if _REFRAIN_COUNT.fullmatch(text) and not re.search('italic|oblique', word.get('fontname', ''), re.I):
                continue
            # A stand-alone part name is a cue when the full choir also enters on this page.
            if mark == 'chanter' and not ('italic' in word.get('fontname', '').lower()
                                          and any(_key(w['text']) == 'tutti' for w in words)):
                continue
            if mark == 'repeat' and end < len(row) and row[end]['text'].startswith('“'):
                # The title can start beside the command and finish on the next line.
                while end < len(row) and row[end]['x0'] - row[end - 1]['x1'] <= word['bottom'] - word['top']:
                    text += ' ' + row[end]['text']
                    end += 1
            start = i
            if ((mark in ENGLISH_DIRECTIONS or mark in SINGER_CUES) and i and end < len(row)
                    and row[i - 1]['text'] == '(' and row[end]['text'] == ')'):
                start, word, end = i - 1, row[i - 1], end + 1
                text = '( ' + text + ' )'
            if mark == 'repeat' and i:
                # A PDF can put each bracket in a separate word.
                left = row[i - 1]['text']
                prefix = ' '.join(w['text'] for w in row[:i]) + ' '
                if (left == ')' and i >= 2 and row[i - 2]['text'] == '*' and ending_label(text)
                        and word['x0'] - row[i - 2]['x1'] <= height):
                    start, word, text = i - 2, row[i - 2], '*)' + text
                elif (left in ('*', '*)') and ending_label(text)
                      and word['x0'] - row[i - 1]['x1'] <= height * 0.5):
                    separator = ' ' if word['x0'] - row[i - 1]['x1'] > height * 0.2 else ''
                    start, word, text = i - 1, row[i - 1], left + separator + text
                elif (left, text[-1]) in (('(', ')'), ('[', ']')):
                    start, word, text = i - 1, row[i - 1], left + text
                elif _REPEAT_PREFIX.fullmatch(prefix) and normalize(prefix + text) == 'repeat':
                    start, text = 0, prefix + text
                    # A cue such as "Now" or "Then" precedes the printed repeat command.
                    if i == 1 and left.lower() in ('clergy', 'choir', 'people', 'cantor'):
                        word = row[0]
            x0, x1 = word['x0'], row[end - 1]['x1']
            top, bottom = min(w['top'] for w in row[start:end]), max(w['bottom'] for w in row[start:end])
            height = bottom - top
            quoted_repeat = mark == 'repeat' and ' “' in text
            # A parenthesized tempo after a count applies to the start of the same passage.
            tempo = None
            if mark == 'repeat' and _TIMES.fullmatch(text) and end < len(row):
                next_word = row[end]
                if (next_word['x0'] - x1 < 1.5 * height and next_word['text'].startswith('(')
                        and next_word['text'].endswith(')') and normalize(next_word['text']) in _TEMPOS):
                    tempo = next_word
            if mark == 'fine' and len(row) == 1 and (fine := _margin_fine(word, staves)):
                marks.append(fine)
                continue
            if not quoted_repeat and _in_lyrics(row[:end] if tempo else row, start, end, mark, height):
                continue
            x, y = (x0 + x1) / 2, (top + bottom) / 2
            if end == start + 1:
                y = word.get('ink_y', y)
            elif mark in ('andante', 'legato', 'lento'):
                # Keep the time on the main word when the phrase extends over other beats.
                core = next((w for w in row[start:end] if _key(w['text']) == mark), None)
                if core:
                    x = (core['x0'] + core['x1']) / 2
            if mark == 'repeat':
                box = [row[start]['x0'], top, x1, bottom]
                heading = start and (row[start - 1]['text'] in ('-', '–') or _ison_before_count(row, start)
                                     or start >= 2 and _key(row[start - 2]['text']) in ('tone', 'verse'))
                anchor = box
                if start and ending_label(text):
                    prior = row[start - 1]
                    if prior['text'] in ('||', '‖'):
                        # A guide can use an ending label as a table heading.
                        continue
                    if re.fullmatch(r'[1-9][.]', prior['text']) and box[0] - prior['x1'] < height:
                        # A pass number can occupy the space above the first note of the ending.
                        anchor = [prior['x0'], *box[1:]]
                location = _repeat_target(staves, text, anchor, row[0]['x0'] if heading else None)
                if location:
                    if row_num and _SHORT_COUNT.fullmatch(text):
                        location = _count_heading(staves, location, rows[max(0, row_num - 3):row_num], box)
                    if (start and row[start - 1]['text'].lower() == 'refrain:'
                            and _REFRAIN_INSTRUCTION.fullmatch(text.strip('()').rstrip('.'))):
                        location['target_x'] = row[start - 1]['x0']
                    # A lyric under the notes can have a baseline between the two lines of the title.
                    for following in rows[row_num + 1:row_num + 3]:
                        combined, bounds = _continue_repeat(text, box, following)
                        if combined != text:
                            text, box = combined, bounds
                            break
                    if normalize(text, direction=True) == 'repeat':
                        # Keep the musical anchor on the command and its title.
                        text, box = _repeat_suffix(text, box, row[end:])
                        # The two titles can span a phrase that ends at an interior double barline.
                        if text.lower().startswith('repeat “') and '” then “' in text.lower():
                            location.update(target_x=box[2], after_note=True)
                        marks.append(dict(mark=mark, text=text, x=x, y=y, box=box, **location))
                        if tempo:
                            bounds = [tempo[k] for k in ('x0', 'top', 'x1', 'bottom')]
                            marks.append(dict(mark=normalize(tempo['text']), text=tempo['text'], box=bounds,
                                              x=(bounds[0] + bounds[2]) / 2, y=(bounds[1] + bounds[3]) / 2,
                                              **location))
                            end += 1
                continue
            choices = []
            for index, staff in enumerate(staves):
                lines = staff['lines'] if 'lines' in staff else staff['rows']
                space = (lines[4] - lines[0]) / 4
                opening = index == 0 and mark in _TEMPOS and _opening(x0, x1, y, staff, space)
                if space <= 0:
                    continue
                # A dynamic can sit between the staff and the ison pitch in a unison cue.
                cue_height = 7 if mark == 'unison' and '=' in text else 5.5
                # The piano can repeat the echo instruction between the two staves.
                if mark in SINGER_CUES and not (staff['x0'] + space < x < staff['x1'] and (
                        0.5 * space <= lines[0] - y <= cue_height * space
                        or mark in ('echo', 'tutti') and 0.5 * space <= y - lines[4] <= 5.5 * space)):
                    continue
                if mark == 'tenuto-text' and not 0.45 * space <= lines[0] - y <= 5.5 * space:
                    continue
                # A singer can repeat "fast" as part of a lyric under the notes.
                if mark in ENGLISH_DIRECTIONS and y >= lines[0]:
                    continue
                distance = abs(y - lines[2]) / space
                # A Fine between systems can sit above the closing repeat in the lower system.
                if mark == 'fine' and distance >= 2.1 and y < lines[0] and any(
                        kind == 'repeat_backward' and x0 <= edge <= x1
                        for edge, kind in staff.get('repeat_edges', ())):
                    distance = max(2.1, distance - 1)
                # A cut through the next stem can leave the tempo above a blank strip between systems.
                if (mark == 'ritardando' and index and 'rows' in staff and 'top' in staff
                        and bottom == staves[index - 1].get('bottom') and staff['top'] > bottom):
                    distance -= (staff['top'] - bottom) / space
                # A running header can repeat the section tempo above the actual instruction.
                if (index == 0 and distance > 8 and mark in ENGLISH_DIRECTIONS
                        and 'bold' in word.get('fontname', '').lower()
                        and any(w['text'] == '&' for w in row[:i])
                        and row[i - 1]['text'] in ('-', '–')):
                    continue
                if not (opening or staff['x0'] - 2 * space <= x <= staff['x1'] + 2 * space):
                    continue
                # The first tempo can sit over the part labels at the left edge of a system.
                reach = 18 if y < lines[0] and abs(x0 - staff['x0']) <= 4 * space else 12
                if distance >= 2.1 and (opening or distance <= reach) and 0.38 * space <= height <= 4.5 * space:
                    choices.append((distance, index, space, opening))
            if choices:
                _, index, space, opening = min(choices)
                # A tempo change between systems normally belongs above the next system.
                if mark in _TEMPO_CHANGES and 'lines' in staves[index] and index + 1 < len(staves):
                    following = staves[index + 1]
                    if 'lines' in following and staves[index].get('system') != following.get('system'):
                        for distance, j, gap, first in choices:
                            if (j == index + 1 and following['lines'][0] > y
                                    and distance <= min(9, min(choices)[0] + 1.6)):
                                index, space, opening = j, gap, first
                                break
                # A long phrase starts at the affected note. Navigation commands end at the jump.
                jump = mark.startswith(('da-capo', 'dal-segno')) or mark in ('fine', 'to-coda')
                target = max(x, x1 - space) if jump else min(x, x0 + space)
                if mark == 'proceed' and _CONTINUE.fullmatch(text):
                    # A named destination at the end of the system follows the final release.
                    edge = staves[index]['x1']
                    target = edge if x1 >= edge - 4 * space else x1
                box = [x0, top, x1, bottom]
                # A breathing instruction starts over the first note of a slur.
                if mark == 'no-breath':
                    target = x0
                # Short parenthesized cues can sit between the solo and the first chord.
                if text.lower() in ('(solo)', '(tutti)'):
                    target = x
                    if end < len(row) and _cue_lyric(word, row[end]):
                        target = (row[end]['x0'] + row[end]['x1']) / 2
                if mark in _TEMPO_CHANGES:
                    suffix = ''
                    for j in range(end, min(end + 8, len(row))):
                        if row[j]['x0'] - row[j - 1]['x1'] > 0.75 * height:
                            break
                        suffix += ' ' + row[j]['text']
                        if _CHANGE_SUFFIX.fullmatch(suffix):
                            text += suffix
                            box[2] = row[j]['x1']
                            end = j + 1
                            break
                if mark in ('maestoso', 'with-vigor-rhythm-strongly-marked'):
                    text = _tempo_translation(text, box, rows[row_num + 1:row_num + 3])
                # The tempo at the end of a verse or tone heading applies to the first note.
                if ('rows' in staves[index] and mark in _TEMPOS and y < staves[index]['rows'][0]
                        and row[0]['x0'] <= staves[index]['x0'] + 10 * space
                        and start and x0 - row[start - 1]['x1'] < 4 * height
                        and re.search(r'(?:^(?:verse|stichos)\s*\d*|\btone\s*\d+)\s*[-–—]?$',
                                      ' '.join(w['text'] for w in row[:start]), re.I)):
                    target = staves[index]['x0']
                if mark == 'allargando' and text.lower().startswith('e '):
                    # In "cresc. e poco allarg.", both changes start together.
                    change = next((m for m in changes if 'box' in m and m['mark'] in ('cresc.', 'decresc.', 'dim.')
                                   and 0 <= x0 - m['box'][2] <= height and top <= m['y'] <= bottom), None)
                    if change:
                        target = change['x']
                if mark == 'ad-lib' and row_num:
                    # An optional part can have its name on the line above the instruction.
                    for name in rows[row_num - 1]:
                        if (name['text'].lower() in ('soprano', 'alto', 'tenor', 'bass')
                                and abs(name['x0'] - x0) < height
                                and 0 < bottom - name['bottom'] < 2 * height):
                            text = name['text'] + ' ' + text
                            box[1] = name['top']
                            break
                if mark in ('beat-halves', 'in-a-brisk-4'):
                    # A conducting instruction can follow a title or several repeat counts.
                    target = staves[index]['x0']
                if opening:
                    target = staves[0]['x0']
                if (mark == 'moderato' and i and marks and marks[-1]['staff'] == index
                        and marks[-1]['mark'] in ('allegro', 'allegretto', 'andante', 'andantino')
                        and marks[-1]['box'][2] == row[i - 1]['x1']
                        and 0 <= x0 - row[i - 1]['x1'] < height and abs(marks[-1]['y'] - y) < 0.35 * height):
                    # In "Allegro moderato", the second word qualifies the first tempo.
                    target = marks[-1]['target_x']
                if mark == 'suggested-tempo':
                    target = heading['x0']
                if mark in _TEMPOS and row_num and y < (staves[index].get('lines') or staves[index]['rows'])[0]:
                    # A final pass can have its own tempo on the next line.
                    prior = rows[row_num - 1]
                    label = ' '.join(w['text'] for w in prior)
                    if (label.lower() == 'last time' and abs(prior[0]['x0'] - x0) < 2 * height
                            and 0 < top - prior[0]['top'] < 2 * height):
                        bounds = [prior[0]['x0'], min(w['top'] for w in prior),
                                  prior[-1]['x1'], max(w['bottom'] for w in prior)]
                        # A heading over a later measure can also match an independent ending.
                        existing = next((m for m in reversed(marks)
                                         if m['mark'] == 'repeat' and m.get('box') == bounds), None)
                        if existing:
                            existing.update(target_x=target, staff=index)
                        else:
                            marks.append(dict(mark='repeat', text=label, x=(bounds[0] + bounds[2]) / 2,
                                              y=(bounds[1] + bounds[3]) / 2, target_x=target, staff=index, box=bounds))
                if mark == 'attacca' and x1 >= staves[index]['x1'] - 3 * space:
                    target = staves[index]['x1']
                if mark == 'performance-note' and not start and index == len(staves) - 1:
                    if paragraph := _performance_text(rows, row_num, staves[index]):
                        text, box, skip_row = paragraph
                        end = len(row)
                marks.append(dict(mark=mark, text=text, x=x, y=y, target_x=target, staff=index, opening=opening,
                                  box=box))
    marks.extend(_vocal_footnotes(rows, staves))
    _verse_tempos(staves, marks)
    return marks


def without_markings(words: list[dict], marks: list[dict], bands: list[dict] | None = None) -> list[dict]:
    """Remove words inside instruction boxes. Keep lyrics at the same horizontal position on other rows."""
    boxes = [m['box'] for m in marks if 'box' in m]
    if not boxes:
        return words
    tempos = [m for m in marks if m.get('mark') == 'metronome' and 'target_x' in m and 'box' in m]
    keep = []
    for word in words:
        loc = word
        if bands is not None and 'band' in word:
            loc = bands[word['band'][1]]
        x = (word['x0'] + word['x1']) / 2
        y = (loc['top'] + loc['bottom']) / 2
        # A large music font box can overlap a tempo word on the line above the beat.
        heading = (tempos and bands is None and any(
            m['box'][0] <= x <= m['box'][2] and m['box'][1] <= y and loc['bottom'] <= m['y'] for m in tempos)
            and (normalize(word.get('text', '')) in _TEMPOS or word.get('text') in ('Refrain', 'Refrain:')))
        if heading or not any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes):
            # Keep the printed phrase start when the reader removes the beat and rate.
            if any(abs(m['target_x'] - word['x0']) < 1 and loc['top'] <= m['y'] <= loc['bottom']
                   and m['box'][0] >= word['x1'] for m in tempos):
                word = dict(word, metronome_phrase=True)
            keep.append(word)
    return keep


def _text_ink(ink, space: float):
    import cv2
    import numpy as np

    # A bracket or staff line can connect a direction to a complete system.
    length = max(3, round(2.5 * space))
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, length * 2), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    return ink & ~(horizontal | vertical)


def _stacked_boxes(crop, space: float, x: int, y: int):
    """Find an instruction above a lyric or a note stem in the same crop."""
    import cv2
    import numpy as np

    parts = cv2.connectedComponentsWithStats(crop)[2][1:]
    left, top, width, height, _ = parts.T
    bottom = top + height
    # The period and the letter bodies must end on the same baseline.
    dots = ((width > 0.1 * space) & (width <= 0.4 * space)
            & (height > 0.1 * space) & (height <= 0.4 * space))
    for dx, dy, dw, dh, _ in parts[dots].tolist():
        base = dy + dh
        if not 0.6 * space < base <= crop.shape[0] - 0.65 * space:
            continue
        if not np.any((top >= base) & (height >= 0.5 * space)):
            continue
        letters = parts[(left < dx) & (abs(bottom - base) <= 0.16 * space)
                        & (height >= 0.48 * space) & (height <= 2.5 * space)]
        if len(letters) < 3 or max(letters[:, 0] + letters[:, 2]) < dx - 0.5 * space:
            continue
        a, b = map(int, letters[:, :2].min(axis=0))
        w, h = dx + dw - a, base - b
        if 1.6 * h <= w <= 7 * h:
            yield x + a, y + b, w, h


def _above_notes(crop, space: float, line: int):
    """Separate a row of letters from noteheads that touch the top staff line."""
    import cv2
    import numpy as np

    # A descender can come close enough to a note to join both in the same text box.
    gap = np.flatnonzero(~crop[:line].any(axis=1))
    gap = gap[(line - 1.25 * space < gap) & (gap < line - 0.4 * space)]
    if len(gap) < 0.1 * space:
        return None
    x, y, w, h = cv2.boundingRect(crop[:gap[-1]])
    if gap[-1] + 1 - y - h < 0.1 * space:
        return None
    if not (0.7 * space <= h <= 2.5 * space and w >= 3 * space):
        return None
    letters = cv2.connectedComponentsWithStats(crop[y:y + h, x:x + w])[2][1:]
    if sum(height >= 0.6 * h for _, _, _, height, _ in letters) < 4:
        return None
    return x, y, w, h


def _crops(ink, space: float, staves: list[dict], stacked: list | None = None):
    import cv2
    import numpy as np

    # Join adjacent letters. Small vertical gaps occur at the dots of i and in abbreviations.
    rx, ry = max(1, round(0.45 * space)), max(1, round(0.13 * space))
    # Dots beside a letter belong to the word. A long dotted extension line does not.
    bodies = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, round(0.35 * space)), 1), np.uint8))
    near_text = cv2.dilate(bodies, np.ones((2 * rx + 1, 2 * rx + 1), np.uint8))
    # A fragment of the upper staff line can join a bold count to the opening clef.
    nearby = ink & near_text
    top = round(staves[0]['rows'][0])
    edge = max(0, top - round(0.25 * space))
    band = nearby[max(0, top - round(2 * space)):edge]
    bold = False
    if band.size:
        parts = cv2.connectedComponentsWithStats(band)[2][1:]
        bold = sum(0.5 * space <= w <= 2.5 * space and 0.6 * space <= h <= 1.4 * space
                   and area > 0.45 * w * h for _, _, w, h, area in parts.tolist()) >= 6
    if bold:
        nearby[edge:top] = 0
    mask = cv2.dilate(nearby, np.ones((2 * ry + 1, 2 * rx + 1), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        x, y = x + rx, y + ry
        w, h = w - 2 * rx, h - 2 * ry
        if stacked is not None and 1.7 * space < h <= 5 * space and 2 * space <= w <= 18 * space:
            d = min((abs(s['rows'][2] - y - h / 2) for s in staves if s['x0'] <= x <= s['x1']),
                    default=float('inf'))
            if 2 * space <= d <= 12 * space:
                # A stem below a period can pull the center of the crop into the staff.
                for part in _stacked_boxes(ink[y:y + h, x:x + w + rx], space, x, y):
                    if d >= 3 * space or any(s['x0'] <= x <= s['x1'] and part[1] + part[3] < s['rows'][0]
                                            and y + h >= s['rows'][0] for s in staves):
                        stacked.append(part)
        if 3.5 * space < h <= 5 * space and 3 * space <= w <= 18 * space:
            for staff in staves:
                line = round(staff['rows'][0]) - y
                if 1.5 * space < line < h and staff['x0'] <= x <= staff['x1']:
                    upper = _above_notes(ink[y:y + h, x:x + w], space, line)
                    if upper:
                        dx, dy, w, h = upper
                        x, y = x + dx, y + dy
                        break
        # The digits and a complete tempo phrase can form one wide text row.
        if not (0.48 * space <= h <= 3.5 * space and 1.2 * space <= w <= 36 * space and 0.95 <= w / h <= 18):
            continue
        cx, cy = x + w / 2, y + h / 2
        d = min((abs(s['rows'][2] - cy) for s in staves if s['x0'] - space <= cx <= s['x1'] + space),
                default=float('inf'))
        beyond = any(s['x1'] < cx <= s['x1'] + 45 * space and abs(s['rows'][2] - cy) <= 12 * space
                     for s in staves)
        if not (beyond or 2.35 * space <= d <= 18 * space or _opening(x, x + w, cy, staves[0], space)):
            continue
        crop = ink[y:y + h, x:x + w]
        # Heavy type can fill two thirds of a letter box in a heading or footer.
        margin = (bold and top - 2 * space <= y and y + h < top or y > staves[-1]['rows'][4] + 3 * space)
        if 0.07 <= cv2.countNonZero(crop) / crop.size <= (0.72 if margin else 0.63):
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def _period(ink, right: int, y: int, h: int) -> bool:
    """A period can stand just beyond the word box that OCR reports."""
    import cv2

    start = max(0, right - h)
    tail = ink[y:y + h, start:right + round(0.55 * h)]
    if not tail.size:
        return False
    dots = cv2.connectedComponentsWithStats(tail)[2][1:]
    return any(0.1 * h <= w <= 0.37 * h and 0.1 * h <= height <= 0.37 * h
               and dy > 0.4 * h and start + dx + w >= right - 0.12 * h
               and 0.55 <= w / height <= 1.8 and area > 0.4 * w * height
               for dx, dy, w, height, area in dots.tolist())


# Starting Tesseract can take several seconds when other pages use the same CPU.
_OCR_TIMEOUT = 12


def _retry_change(ink, box: tuple, program: str, text: str) -> str:
    """Confirm a damaged crescendo abbreviation with a separate, wider OCR crop."""
    import os
    import subprocess

    import cv2
    import numpy as np

    from .dynamics import word_mark
    from .ocr import _encode_tesseract_input

    x, y, w, h = box
    # A period often stands apart from the last handwritten letter.
    short = text.lower().startswith('d') and not text.lower().startswith('dec')
    crop = ink[y:y + h, x:x + w + (0 if short else round(h * 1.15))]
    raw = np.where(crop, 0, 255).astype(np.uint8)
    # A distant period can fall outside the OCR box. Verify its size and alignment separately.
    tail = ink[y:y + h, x + w:x + w + round(1.8 * h)]
    detached = False
    if tail.size and not short:
        dots = cv2.connectedComponentsWithStats(tail)[2][1:]
        detached = any(dx >= h and dy >= 0.35 * h and 0.12 * h <= dw <= 0.4 * h
                       and 0.12 * h <= dh <= 0.4 * h for dx, dy, dw, dh, _ in dots.tolist())
    if not detached:
        raw = cv2.resize(raw, None, fx=1.2 if short else 1.4, fy=1)
    raw = cv2.copyMakeBorder(raw, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        proc = subprocess.run([program, 'stdin', 'stdout', '--psm', '7', '-l', 'eng',
                               '-c', 'tessedit_char_whitelist=cresdimn.'],
                              input=_encode_tesseract_input(raw), capture_output=True,
                              env=dict(os.environ, OMP_THREAD_LIMIT='1'), timeout=_OCR_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return text
    result = proc.stdout.decode('utf-8', errors='replace').strip()
    if short:
        return result if result == 'dim.' else text
    expected = 'decresc.' if text.lower().startswith('de') else 'cresc.'
    if detached and result + '.' == expected:
        return expected
    return result if result.endswith('.') and word_mark(result) == expected else text


def _dim_words(ink, space: float, staves: list[dict]):
    """Find isolated dim. instructions when handwriting joins letters or splits the m."""
    import cv2
    import numpy as np

    # Work on the separate strokes before OCR joins a nearby stem to the word.
    parts = cv2.connectedComponentsWithStats(ink.astype(np.uint8, copy=False))[2][1:]
    left, top, width, height, area = parts.T
    bottom = top + height
    bodies = ((width >= 0.22 * space) & (height >= 0.5 * space) & (height <= 2.9 * space)
              & (area > 0.11 * space**2))
    right = left + width
    for x, y, w, h, _ in parts[bodies].tolist():
        if not 1.2 * space <= h <= 2.7 * space or not 0.5 * h <= w <= 1.05 * h:
            continue
        distance = min((abs(s['rows'][2] - y - h / 2) for s in staves if s['x0'] - space <= x <= s['x1'] + space),
                       default=float('inf'))
        if not 2.4 * space <= distance <= 10 * space:
            continue
        # The d has a high stroke on the right and a closed loop below it.
        letter = ink[y:y + h, x:x + w]
        stroke = np.nonzero(letter[:round(h / 4)])[1]
        if not len(stroke) or stroke.mean() < 0.6 * w or len(stroke) > 0.2 * w * h:
            continue
        # Exclude the middle of a lyric word such as wedding.
        if np.any(bodies & (width <= 2.5 * height) & (right > x - 0.65 * h)
                  & (right <= x + 0.2 * h) & (abs(bottom - y - h) < 0.35 * h)):
            continue
        if not _lower_loop(letter):
            continue
        on_line = (bottom >= y + 0.45 * h) & (bottom <= y + 1.2 * h) & (area > 0.04 * h * h)
        row = sorted(parts[on_line & (left >= x + w - 0.18 * h) & (left < x + 5 * h)].tolist())
        if not row:
            continue
        ix, iy, iw, ih, _ = row[0]
        if ix - x - w > 0.37 * h or abs(iy + ih - y - h) > 0.22 * h or not 0.32 * h <= ih <= 0.70 * h:
            continue
        dots = parts[(left >= ix - 0.4 * h) & (left < x + 6 * h) & (top >= y - 0.5 * h) & (top < y + 1.15 * h)]
        centers = [(dx + dw / 2, dy + dh / 2) for dx, dy, dw, dh, _ in dots.tolist()
                   if 0.08 * h <= dw <= 0.36 * h and 0.08 * h <= dh <= 0.36 * h]
        dot = any(ix - 0.18 * h <= a <= ix + 0.55 * h and y - 0.3 * h <= b <= iy for a, b in centers)
        if iw < 0.35 * h and len(row) >= 2:
            mx, my, mw, mh, _ = row[1]
            if mx - ix - iw > 0.4 * h or abs(my + mh - y - h) > 0.25 * h or abs(my - iy) > 0.2 * h:
                continue
            end = mx + mw
            if len(row) > 2:
                a, b, c, k, _ = row[2]
                if a - end <= 0.14 * h and abs(my - b) < 0.18 * h and abs(mh - k) < 0.15 * h:
                    # A closed loop at the top identifies an e in a lyric ending in -dier.
                    if _lower_loop(ink[my:my + mh, mx:mx + mw][::-1]):
                        continue
                    end = a + c
            if not 0.7 * h <= end - mx <= 1.8 * h:
                continue
            wide = end - mx >= 2 * mh
        elif 1.55 * h < iw < 2.6 * h and dot:
            # Cursive writing can join the i and m.
            end = ix + iw
            wide = True
        else:
            continue
        if any(end <= a < end + 0.9 * h and k > 0.4 * h for a, _, _, k, _ in row):
            continue
        stops = [a for a, b in centers if end - 0.05 * h <= a <= end + 1.1 * h
                 and y + 0.62 * h <= b <= y + 1.15 * h]
        if stops or (dot and wide):
            yield dict(text='dim.' if stops else 'dim', x0=x, x1=min(stops, default=end), top=y, bottom=y + h)


def _lower_loop(letter) -> bool:
    """An italic d can have a narrow gap between the stem and the loop."""
    import cv2
    import numpy as np

    h, w = letter.shape
    for attempt in range(2):
        contours, hierarchy = cv2.findContours(letter, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for i, contour in enumerate(contours):
            if (hierarchy[0, i, 3] >= 0 and cv2.boundingRect(contour)[1] >= 0.25 * h
                    and 0.02 * w * h < cv2.contourArea(contour) < 0.40 * w * h):
                return True
        if attempt == 0:
            letter = cv2.morphologyEx(letter, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return False


def _repeated_modifier(ink, words: list[dict]) -> None:
    """Verify the two copies of poco when OCR gives different readings in one phrase."""
    import cv2
    import numpy as np

    from .dynamics import word_mark

    for first, link, second, change in zip(words, words[1:], words[2:], words[3:]):
        if link['text'].lower() != 'a':
            continue
        if any((w['top'], w['bottom']) != (first['top'], first['bottom']) for w in (link, second, change)):
            continue
        pair = [first, second]
        known = [w for w in pair if w['text'].lower() == 'poco']
        # A heavy stroke can close the last italic c. Require the full modifier on the same line.
        if len(known) == 2 and change['text'].lower() == 'crese.':
            change['text'] = change['text'][:-2] + 'c.'
        if len(known) != 1 or not word_mark(change['text']):
            continue
        crops = [ink[w['top']:w['bottom'], max(0, round(w['x0'])):round(w['x1'])] for w in pair]
        widths = [crop.shape[1] for crop in crops]
        if min(widths) < 0.85 * max(widths) or not all(crop.any() and not crop.all() for crop in crops):
            continue
        samples = [cv2.GaussianBlur(cv2.resize(crop.astype(np.float32), (80, 32)), (7, 7), 1)
                   for crop in crops]
        score = cv2.matchTemplate(samples[0], samples[1], cv2.TM_CCOEFF_NORMED)[0, 0]
        if score >= 0.90:
            first['text'] = second['text'] = known[0]['text']


def _short_rit(crop, text: str) -> str:
    """Confirm a lost i with a second reading and a separate period above the next stem."""
    import cv2

    from .ocr import _line

    h, w = crop.shape
    if not 1.2 * h <= w <= 3 * h:
        return text
    parts = cv2.connectedComponentsWithStats(crop)[2][1:]
    # A stem tip under the period can make the period look like a comma.
    if not any(x > 0.7 * w and y > 0.4 * h and 0.1 * h <= min(a, b) <= max(a, b) <= 0.3 * h
               and 0.7 <= a / b <= 1.4 and area >= 0.5 * a * b for x, y, a, b, area in parts.tolist()):
        return text
    raw = cv2.copyMakeBorder(255 - 255 * crop, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        retry = _line(raw, lang='eng', psm='8')
    except OSError:
        return text
    if len(retry) == 1 and retry[0][0].rstrip('.,').lower() == 'rit':
        return retry[0][0][:3] + '.'
    return text


def _italic_rit(crop, text: str) -> str:
    """Check the italic r when a slur or a damaged serif hides the letter."""
    import cv2
    import numpy as np

    from .ocr import _line

    h, w = crop.shape
    if not 1.2 * h <= w <= 3 * h:
        return text
    crossed = text == 'it'
    if crossed:
        # A slur must enter and leave the crop. A lyric can contain the word "it".
        edges = [np.flatnonzero(crop[:, i]) for i in (0, -1)]
        if any(not len(edge) or edge[0] < h * 0.3 or edge[-1] >= h - 1
               or edge[-1] - edge[0] > 0.25 * h for edge in edges):
            return text
        top, bottom = (np.rint(np.linspace(edges[0][i], edges[1][i], w)).astype(int) for i in (0, -1))
        crop = crop.copy()
        # Keep strokes that continue on both sides of the slur.
        for x, (a, b) in enumerate(zip(top, bottom)):
            crop[a:b + 1, x] = crop[a - 1, x] & crop[b + 1, x]
        columns = np.flatnonzero(crop.any(axis=0))
        if not len(columns):
            return text
        crop = crop[:, columns[0]:columns[-1] + 1]
        w = crop.shape[1]
    # Correct the slant before the second OCR pass.
    matrix = np.float32([[1, 0.25, 12 - h / 8], [0, 1, 6]])
    upright = cv2.warpAffine(255 - 255 * crop, matrix, (w + 24, h + 12), flags=cv2.INTER_CUBIC, borderValue=255)
    if crossed:
        upright = cv2.resize(upright, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    try:
        retry = _line(upright, lang='eng', psm='8' if crossed else '7')
    except OSError:
        return text
    return retry[0][0] if len(retry) == 1 and retry[0][0].lower() == 'rit.' else text


def _movement_number(ink, word: dict) -> None:
    """Distinguish the Roman numeral I from the digit 1 by its two wide serifs."""
    import cv2

    text = word['text']
    if not re.fullmatch('[Il1]{1,3}', text):
        return
    crop = ink[word['top']:word['bottom'], max(0, round(word['x0'])):round(word['x1'])]
    if not crop.size:
        return
    strokes = cv2.connectedComponentsWithStats(crop)[2][1:]
    strokes = [s for s in strokes if s[3] > 0.75 * crop.shape[0]]
    if len(strokes) != len(text):
        return
    for x, y, w, h, _ in strokes:
        rows = crop[y:y + h, x:x + w].sum(axis=1)
        if (rows[:3].max() < 0.9 * w or rows[-3:].max() < 0.9 * w
                or rows[h // 2] > 0.85 * w):
            return
    word['text'] = 'I' * len(text)


def _scan_words(ink, boxes: list[tuple], program: str, *, split_on_timeout: bool = True) -> list[dict]:
    import os
    import subprocess

    import cv2
    import numpy as np

    from .dynamics import word_mark
    from .ocr import _encode_tesseract_input, _line

    # A single column keeps Tesseract from joining different staff rows.
    height, pitch, pad = 36, 72, 16
    widths = [round(w * height / h) for x, y, w, h in boxes]
    page = np.full((pitch * len(boxes), max(widths) + 2 * pad), 255, dtype=np.uint8)
    for i, (x, y, w, h) in enumerate(boxes):
        top = i * pitch + pad
        crop = np.where(ink[y:y + h, x:x + w], 0, 255).astype(np.uint8)
        page[top:top + height, pad:pad + widths[i]] = cv2.resize(crop, (widths[i], height))
    # A busy computer can delay the second attempt even with fewer crops.
    timeout = _OCR_TIMEOUT if split_on_timeout else 2 * _OCR_TIMEOUT
    try:
        proc = subprocess.run([program, 'stdin', 'stdout', '--psm', '6', '-l', 'eng',
                               '-c', 'tessedit_create_tsv=1'],
                              input=_encode_tesseract_input(page), capture_output=True,
                              env=dict(os.environ, OMP_THREAD_LIMIT='1'), timeout=timeout)
    except subprocess.TimeoutExpired:
        # Limit each crop to one retry.
        if not split_on_timeout:
            return []
        if len(boxes) == 1:
            return _scan_words(ink, boxes, program, split_on_timeout=False)
        middle = len(boxes) // 2
        return (_scan_words(ink, boxes[:middle], program, split_on_timeout=False)
                + _scan_words(ink, boxes[middle:], program, split_on_timeout=False))
    except OSError:
        return []
    words = []
    for line in proc.stdout.decode('utf-8', errors='replace').splitlines():
        fields = line.split('\t', 11)
        if len(fields) != 12 or fields[0] != '5' or not fields[11].strip():
            continue
        left, top, width, high = map(int, fields[6:10])
        i = (top + high // 2) // pitch
        if not 0 <= i < len(boxes):
            continue
        x, y, w, h = boxes[i]
        text = fields[11].strip()
        # A lowercase lyric fragment can resemble an undotted D.S. or D.C.
        if len(text) == 2 and not text.isupper() and normalize(text) in ('dal-segno', 'da-capo'):
            continue
        if word_mark(text):
            right = round(x + (left + width - pad) * w / widths[i])
            if not text.endswith('.') and _period(ink, right, y, h):
                text += '.'
        elif width >= 0.8 * widths[i]:
            # A crop through the top of an italic d can hide the dot of the i as well.
            short = (2 <= w / h <= 4.5 and re.fullmatch(r'd[a-z]{1,3}\.', text, re.I)
                     and _period(ink, x + w, y, h))
            if short or re.fullmatch(r'(?:de)?c(?:re[a-z]{1,5}|[a-z]res[a-z]?)', text, re.I):
                text = _retry_change(ink, boxes[i], program, text)
        # Italic r can look like an f. Require a second reading before changing the word.
        if re.fullmatch(r'[fFtTnN]it\.', text) and width >= 0.8 * widths[i]:
            raw = np.where(ink[y:y + h, x:x + w], 0, 255).astype(np.uint8)
            raw = cv2.copyMakeBorder(raw, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                retry = _line(cv2.resize(raw, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC), lang='eng')
            except OSError:
                retry = []
            if len(retry) == 1 and normalize(retry[0][0]) == 'ritardando':
                text = retry[0][0]
        if (text == 'it' or re.fullmatch(r'[^\w]it\.', text)) and width >= 0.8 * widths[i]:
            text = _italic_rit(ink[y:y + h, x:x + w], text)
        elif _key(text) == 'rt' and width >= 0.8 * widths[i]:
            text = _short_rit(ink[y:y + h, x:x + w], text)
        words.append(dict(x0=x + (left - pad) * w / widths[i], x1=x + (left + width - pad) * w / widths[i],
                          top=y, bottom=y + h, text=text))
    _repeated_modifier(ink, words)
    return words


def _read_stacked(ink, boxes: list, words: list[dict]) -> None:
    import cv2

    from .dynamics import word_mark
    from .ocr import _line

    for x, y, w, h in boxes:
        if any(x <= (t['x0'] + t['x1']) / 2 <= x + w and y <= (t['top'] + t['bottom']) / 2 <= y + h
               and (word_mark(t['text']) or normalize(t['text'])) for t in words):
            continue
        # A short italic instruction often has wide letters.
        crop = ink[y:y + h, x:x + w] * 255
        scale = 0.7 if w >= 2 * h else 1
        raw = 255 - cv2.resize(crop, (round(w * 36 / h * scale), 36))
        raw = cv2.copyMakeBorder(raw, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
        try:
            result = _line(raw, lang='eng')
        except OSError:
            continue
        if len(result) != 1:
            continue
        text, _, _, confidence = result[0]
        if confidence < 30 or not text.endswith('.'):
            continue
        change = word_mark(text)
        if change or normalize(text) in ('ritardando', 'accelerando', 'rallentando', 'ritenuto'):
            # OCR can capitalize the first letter of an isolated word with no ascenders.
            if change == 'cresc.':
                letters = cv2.connectedComponentsWithStats(crop)[2][1:, 3]
                if sum(letters >= 0.85 * h) >= 4:
                    text = text.lower()
            words.append(dict(x0=x, x1=x + w, top=y, bottom=y + h, text=text))


def _repeat_titles(ink, words: list[dict], staves: list[dict], marks: list[dict]) -> None:
    """Read a complete quoted title when OCR omits the colon or the final punctuation."""
    import cv2

    from .ocr import _line

    def read(row):
        # The closing quotation mark can stand beyond a sequence of three dots.
        left, top = max(0, round(row[0]['x0'])), min(w['top'] for w in row)
        bottom = max(w['bottom'] for w in row)
        right = round(row[-1]['x1'] + 1.6 * (bottom - top))
        crop = ink[top:bottom, left:right]
        if not crop.size:
            return ''
        raw = cv2.copyMakeBorder(255 - 255 * crop, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
        try:
            return ' '.join(t[0] for t in _line(raw, lang='eng'))
        except OSError:
            return ''

    for word in words:
        if _key(word['text']) != 'repeat':
            continue
        x, y = word['x0'], word['top']
        h = word['bottom'] - y
        starts = [w for w in words if w['text'].startswith(('“', '"'))
                  and -0.3 * h <= w['top'] - y <= 2 * h
                  and x - 3 * h <= w['x0'] <= word['x1'] + h]
        if not starts:
            continue
        previous = next((m for m in marks if m['mark'] == 'repeat' and m['box'][:2] == [x, y]), None)
        if previous and ' “' in previous['text']:
            continue
        first = min(starts, key=lambda w: abs(w['top'] - y))
        title = [first]
        for w in sorted(words, key=lambda w: w['x0']):
            if 0 <= w['x0'] - title[-1]['x1'] <= h and abs(w['top'] - first['top']) < 0.4 * h:
                title.append(w)
        below = first['top'] >= word['bottom']
        text = _quotes(read([word]) + ' ' + read(title) if below else read([word, *title]))
        last = word if below else title[-1]
        anchor = [x, y, last['x1'], last['bottom']]
        if not below and ' “' in text and '”' not in text:
            # The title can wrap below the command. Keep the first row as the anchor.
            tail = [w for w in words if h <= w['top'] - y <= 2 * h
                    and x - h <= w['x0'] <= last['x1'] + h]
            if tail:
                tail.sort(key=lambda w: w['x0'])
                text += ' ' + read(tail)
                title.extend(tail)
        if ' “' not in text or normalize(text) != 'repeat':
            continue
        location = _repeat_target(staves, text, anchor)
        if not location:
            continue
        if previous:
            marks.remove(previous)
        phrase = [word, *title]
        box = [min(w['x0'] for w in phrase), y, max(w['x1'] for w in phrase), max(w['bottom'] for w in phrase)]
        marks.append(dict(mark='repeat', text=text, x=(x + anchor[2]) / 2, y=(y + anchor[3]) / 2,
                          box=box, **location))


def _lyric_tempo(word: dict, words: list[dict]) -> bool:
    """OCR can separate a final syllable or join a lyric to a slur."""
    key = _key(word['text'])
    if key == 'rit' and word['text'].endswith(','):
        return True
    h = word['bottom'] - word['top']
    neighbors = [w for w in words if abs(w['top'] - word['top']) < 0.25 * h
                 and 0.5 * h < w['bottom'] - w['top'] < 1.5 * h
                 and w['text'].strip('.,;:').isalpha()]
    if key == 'rit':
        return any(_key(w['text']) == 'spi' and 0 < word['x0'] - w['x1'] < 18 * h for w in neighbors)
    # In "thou hast", a slur can turn the h into an f. Keep phrases such as "not too fast".
    return (word['text'] == 'fast' and any(2 * h < word['x0'] - w['x1'] < 8 * h for w in neighbors)
            and any(h < w['x0'] - word['x1'] < 6 * h for w in neighbors)
            and not any(0 <= word['x0'] - w['x1'] < 1.2 * h for w in neighbors))


def _preceding_hyphen(ink, word: dict) -> bool:
    """OCR can omit the short hyphen before the last syllable of spirit."""
    import cv2

    x = max(0, round(word['x0']))
    top, bottom = word['top'], word['bottom']
    h = bottom - top
    # Include the full stroke when the right tip lies near the search limit.
    gap = ink[top:bottom, max(0, x - 3 * h):x]
    if not gap.size:
        return False
    parts = cv2.connectedComponentsWithStats(gap)[2][1:]
    width = h if word['text'].rstrip('.') == 'RIT' else 0.8 * h
    return any(0 < dx and 0 < gap.shape[1] - dx - w <= 2 * h and 0.2 * h <= w <= width
               and 0.4 * h <= y + height / 2 <= 0.75 * h and w >= 2 * height
               and area >= 0.65 * w * height for dx, y, w, height, area in parts.tolist())


def _cue_abbreviations(ink, staves: list[dict], words: list[dict]) -> None:
    """Read a dotted singer cue that touches a stem or a dynamic."""
    import cv2

    from .ocr import _line

    for staff in staves:
        rows = staff['rows']
        line = rows[0]
        space = staff.get('space', (rows[4] - line) / 4)
        top = max(0, round(line - 5 * space))
        band = ink[top:round(line)].astype('uint8', copy=False)
        if space < 8 or not band.size:
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats(band)
        parts = stats[1:].tolist()
        # Both abbreviations have a dot over the letter i and a period at the baseline.
        dots = [(x + w / 2, y + h / 2) for x, y, w, h, area in parts
                if 0.16 * space <= min(w, h) and max(w, h) <= 0.44 * space and area > 0.48 * w * h]
        for x, y in dots:
            if not any(0.9 * space < x - u < 1.75 * space and 0.9 * space < y - v < 1.65 * space
                       for u, v in dots):
                continue
            if any(w['x0'] < x < w['x1'] + space and abs(w['bottom'] - top - y) < space for w in words):
                continue
            row = [(a, b, w, h) for a, b, w, h, _ in parts
                   if 0 < x - a < 4.8 * space and abs(b + h - y) < 0.35 * space
                   and 0.3 * space < w < 1.6 * space and 0.75 * space < h < 2.1 * space]
            if len(row) not in (3, 4):
                continue
            left = min(a for a, *_ in row)
            width = x - left
            if not 2.5 * space < width < 4.6 * space:
                continue
            right = round(x + 0.23 * space)
            low = round(y + 0.24 * space)
            high = max(0, round(y - 1.62 * space))
            patch = band[high:low, left:right]
            raw = cv2.copyMakeBorder(255 - 255 * patch, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                result = _line(raw, lang='eng')
            except OSError:
                continue
            if len(result) == 1 and result[0][0].lower() in ('div.', 'unis.'):
                words.append(dict(text=result[0][0], x0=left, x1=right, top=top + high, bottom=top + low))


def _cue_words(ink, words: list[dict]) -> None:
    """Read a short singer cue separately when OCR groups it with a dynamic."""
    import cv2

    from .ocr import _line

    for word in words:
        text = word['text']
        if text.lower() == '(echo),':
            word['text'] = text[:-1]
        if not re.fullmatch(r'tut+i', text, re.I) or text.lower() == 'tutti':
            continue
        crop = ink[word['top']:word['bottom'], max(0, round(word['x0'])):round(word['x1'])]
        if not crop.size:
            continue
        raw = cv2.copyMakeBorder(255 - 255 * crop, 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=255)
        try:
            retry = _line(raw, lang='eng')
        except OSError:
            continue
        if len(retry) == 1 and retry[0][0].lower() == 'tutti':
            word['text'] = retry[0][0]


def _singer_cues(ink, staves: list[dict], directions: list[dict], levels: list[dict]) -> None:
    """Find a repeated cue when a slur, stem, or dynamic touches the word on another staff."""
    import cv2

    from .dynamics import LEVELS

    cues = [m for m in directions if m['mark'] in SINGER_CUES and 'box' in m]
    if not cues:
        return
    samples = {}
    for cue in cues:
        x, y, right, bottom = map(round, cue['box'])
        crop = ink[max(0, y):bottom, max(0, x):right]
        if not crop.size:
            continue
        a, b, w, h = cv2.boundingRect(crop)
        if h >= 4 and 1.7 < w / h < 3.6 and not crop[b:b + h, a:a + w].all():
            kind = cue['mark']
            if kind not in samples or w / h > samples[kind][0]:
                samples[kind] = (w / h, crop[b:b + h, a:a + w], cue)
    for kind, (_, crop, cue) in samples.items():
        source = staves[cue['staff']]['rows']
        for index, staff in enumerate(staves):
            rows = staff['rows']
            space = (rows[4] - rows[0]) / 4
            scale = (rows[4] - rows[0]) / (source[4] - source[0])
            if not 0.5 <= scale <= 2:
                continue
            sample = crop if abs(scale - 1) < 0.05 else cv2.resize(crop, None, fx=scale, fy=scale)
            h, w = sample.shape
            for line, offset in [(rows[0], -6)] + ([(rows[4], 0)] if kind == 'echo' else []):
                a = max(0, round(line + offset * space))
                b = round(line + (offset + 6) * space)
                band = ink[a:b]
                if band.shape[0] < h or band.shape[1] < w:
                    continue
                _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(band, sample, cv2.TM_CCOEFF_NORMED))
                if score < 0.75:
                    continue
                y += a
                cx, cy = x + w / 2, y + h / 2
                if not staff['x0'] + space < cx < staff['x1'] or any(
                        abs(c['x'] - cx) <= w and abs(c['y'] - cy) <= h for c in cues):
                    continue
                copy = dict(mark=kind, text=cue['text'], x=cx, y=cy, staff=index,
                            box=[x, y, x + w, y + h], target_x=min(cx, x + space), opening=False)
                directions.append(copy)
                cues.append(copy)
    for cue in cues:
        staff = staves[cue['staff']]
        rows = staff['rows']
        space = (rows[4] - rows[0]) / 4
        # A dynamic on the other side of a barline can belong to the preceding phrase.
        nearby = [m for m in levels if m['mark'] in LEVELS and abs(m['x'] - cue['x']) < 7 * space
                  and abs(m['y'] - cue['y']) < 1.5 * space
                  and not any(min(m['x'], cue['x']) < bar < max(m['x'], cue['x'])
                              for bar in staff.get('barlines', ()))]
        # The shift to unison can occur during a different beat from the adjacent dynamic.
        if nearby and cue['mark'] != 'unison':
            cue['target_x'] = min(nearby, key=lambda m: abs(m['x'] - cue['x']))['x']
    for cue in cues:
        if cue['mark'] == 'divisi':
            # In "tutti div." both instructions apply at the first divided chord.
            for group in cues:
                if (group['mark'] == 'tutti' and group['staff'] == cue['staff']
                        and 0 <= cue['box'][0] - group['box'][2] <= cue['box'][3] - cue['box'][1]
                        and abs(group['y'] - cue['y']) < (cue['box'][3] - cue['box'][1]) / 2):
                    cue['target_x'] = group['target_x']
                    break


def _tempo_targets(staves: list[dict], directions: list[dict], levels: list[dict]) -> None:
    """Use a nearby dynamic or hairpin to locate the start of a tempo instruction."""
    from .dynamics import LEVELS

    for i, direction in enumerate(directions):
        if direction['mark'] in ENGLISH_DIRECTIONS and not direction.get('opening') and 'box' in direction:
            # An instruction can sit directly above the start of a hairpin.
            staff = staves[direction['staff']]
            rows = staff['rows']
            space = (rows[4] - rows[0]) / 4
            bottom = direction['box'][3]
            starts = [m['x'] for m in levels if m['mark'] in ('crescendo', 'diminuendo')
                      and m.get('x2', m['x']) - m['x'] > 2 * space
                      and abs(m['x'] - direction['x']) < space
                      and bottom <= m['y'] <= min(bottom + 1.5 * space, rows[0])
                      and not any(direction['target_x'] < edge < m['x'] for edge in staff.get('barlines', ()))]
            if len(starts) == 1:
                direction['target_x'] = starts[0]
                continue
        modifier = directions[i + 1] if i + 1 < len(directions) else None
        pair = (modifier and modifier['mark'] == 'moderato' and modifier['staff'] == direction['staff']
                and direction['mark'] in ('allegro', 'allegretto', 'andante', 'andantino')
                and modifier['target_x'] == direction['target_x'])
        heading = (direction['mark'] in ENGLISH_DIRECTIONS and direction.get('staff') == 0
                   and 'box' in direction and staves[0].get('rest_x'))
        if not pair and direction['mark'] != 'a-tempo' and not heading:
            continue
        staff = staves[direction['staff']]
        rows = staff['rows']
        space = (rows[4] - rows[0]) / 4
        left = direction['box'][0]
        # A dynamic over an opening rest can push the tempo to the first sung syllable.
        limit = 15 if heading else 10
        nearby = [m for m in levels if m['mark'] in LEVELS and staff['x0'] <= m['x'] <= staff['x0'] + limit * space
                  and (not heading or any(abs(m['x'] - x) < 1.5 * space for x in staff['rest_x']))
                  and 0 < left - m['x'] <= 6 * space and m['y'] < rows[0]
                  and abs(m['y'] - direction['y']) < 2 * space
                  and not any(m['x'] < bar < left for bar in staff.get('barlines', ()))]
        if nearby:
            direction['target_x'] = max(m['x'] for m in nearby)
            if pair:
                modifier['target_x'] = direction['target_x']


def _bracketed_changes(ink, grey, staves: list[dict], space: float):
    """Read tempo changes in angle brackets that touch the upper staff line."""
    import cv2

    from .ocr import _line

    for staff in staves:
        top = staff['rows'][0]
        start = max(0, round(top - 3.5 * space))
        stop = round(top - 0.25 * space)
        if stop <= start:
            continue
        band = ink[start:stop]
        parts = cv2.connectedComponentsWithStats(band)[2][1:].tolist()
        for x, y, w, h, area in parts:
            if not (1.5 * space < h < 3 * space and 0.4 * h < w < h and y + h == len(band)
                    and 0.07 * w * h < area < 0.3 * w * h):
                continue
            # The opening bracket has a left point between two strokes that extend to the right.
            contour = band[y:y + h, x:x + w]
            if (not contour[:h // 4, 3 * w // 4:].any() or not contour[-h // 4:, w // 2:].any()
                    or not contour[h // 4:4 * h // 5, :w // 5].any() or contour[:h // 3, :w // 3].any()):
                continue
            left = x + w + round(0.15 * space)
            for rx, ry, rw, rh, _ in parts:
                if not (2 * space < rx - left < 9 * space and abs(ry - y) < 0.35 * space
                        and 0.5 * space < rw < 2 * space and 0.6 * space < rh <= h):
                    continue
                # The lower stroke can separate from the upper stroke near the point.
                if ry + rh < len(band) and not any(
                        rx < a < rx + 1.5 * space and b > ry + 0.4 * h and b + high == len(band)
                        and width >= 0.5 * space for a, b, width, high, _ in parts):
                    continue
                right = rx + 1
                begin = start + max(y, ry)
                end = round(top - 0.1 * space)
                raw = cv2.copyMakeBorder(grey[begin:end, left:right], 12, 12, 12, 12,
                                         cv2.BORDER_CONSTANT, value=255)
                try:
                    result = _line(raw, lang='eng', psm='7')
                except OSError:
                    continue
                if (len(result) == 1 and result[0][3] >= 50
                        and normalize(result[0][0]) in ('ritardando', 'accelerando', 'rallentando', 'ritenuto')):
                    yield dict(text=result[0][0], x0=left, x1=right, top=begin, bottom=end)
                    break


def _highlighted_counts(grey, staves: list[dict], space: float):
    """Read dark letters on a gray highlight that the ink mask turns into one large shape."""
    import cv2
    import numpy as np

    from .ocr import _line
    from .scan_counts import heading, reminders

    if staves and (instruction := heading(grey, staves[0], space)):
        yield instruction
    tempos = {DIRECTIONS[k] for k in _TEMPOS if k in DIRECTIONS and DIRECTIONS[k].isalpha()}
    for words, box in reminders(grey, staves, space, tempos):
        marks = vector(words, staves)
        if marks and marks[0]['mark'] == 'repeat':
            yield from marks
            a, b, c, d = box
            yield dict(marks[0], text='3X', x=(a + c) / 2, y=(b + d) / 2, box=box)

    width = max(1, round(4 * space))
    height = max(1, round(0.6 * space))
    edge = max(1, round(0.07 * space))
    for staff in staves:
        line = staff['rows'][0]
        start = max(0, round(line - 4 * space))
        band = grey[start:round(line - 0.1 * space)]
        if not band.size:
            continue
        mask = cv2.morphologyEx((band < 205).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        strips = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((height, width), np.uint8))
        for x, y, w, h, _ in cv2.connectedComponentsWithStats(strips)[2][1:].tolist():
            if w < 7 * space or not 0.7 * space <= h <= 3 * space or x + w <= staff['x0']:
                continue
            crop = band[y:y + h, x:x + w]
            if np.mean((crop >= 50) & (crop < 200)) < 0.3:
                continue
            # Keep the darkest strokes. Remove grain from the highlight but keep the dots of the letters.
            dark = (crop < max(20, np.percentile(crop, 20))).astype(np.uint8)
            ink = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((edge, edge), np.uint8))
            n, labels, parts, _ = cv2.connectedComponentsWithStats(ink)
            keep = np.zeros(n, np.uint8)
            for i, (_, top, _, high, area) in enumerate(parts[1:].tolist(), 1):
                if (high >= 0.5 * space and area > 0.03 * space ** 2
                        or high > 0.16 * space and top < 0.48 * h and area > 0.022 * space ** 2):
                    keep[i] = 1
            raw = cv2.copyMakeBorder(255 - 255 * keep[labels], 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
            try:
                words = _line(raw, lang='eng', psm='7')
            except OSError:
                continue
            items = [dict(text=t, x0=x + a - 12, x1=x + b - 12, top=start + y, bottom=start + y + h)
                     for t, a, b, _ in words]
            found = vector(items, staves)
            if any(m['mark'] == 'repeat' and _TIMES.fullmatch(m['text']) for m in found):
                yield from found


def scan(layers: dict, staves: list[dict], dynamic_marks: list[dict] | None = None) -> list[dict]:
    """Read isolated dim. shapes and use English Tesseract for text instructions."""
    from . import metronome, scan_counts, scan_directions, scan_modifiers, scan_navigation, scan_tempo
    from .dynamics import WORDS
    from .ocr import program
    from .vector_dynamics import text_marks

    exe = program()
    if not staves or (not exe and dynamic_marks is None):
        return []
    ink = _text_ink(layers['ink'], layers['space'])
    stacked = []
    boxes = _crops(ink, layers['space'], staves, stacked) if exe else []
    words = []
    for i in range(0, len(boxes), 100):
        words.extend(_scan_words(ink, boxes[i:i + 100], exe))
    _read_stacked(ink, stacked, words)
    scan_tempo.restore_words(ink, words)
    scan_counts.restore_response_period(ink, words, staves[-1])
    scan_counts.restore_cue_comma(ink, words, staves[-1])
    for instruction, movement, number in zip(words, words[1:], words[2:]):
        if _key(instruction['text']) == 'attacca' and _key(movement['text']) in ('movement', 'mvt'):
            _movement_number(ink, number)
    if dynamic_marks is not None:
        # The symbol reader handles short levels such as f. OCR can confuse these with music glyphs.
        changes, _ = text_marks(words)
        scan_modifiers.extend(words, changes, ink)
        scan_modifiers.hairpin_words(words, dynamic_marks, staves, ink)
        dynamic_marks.extend(m for m in changes if m['mark'] in WORDS)
        for word in _dim_words(ink, layers['space'], staves):
            existing = next((m for m in dynamic_marks if word['x0'] <= m['x'] <= word['x1']
                             and word['top'] <= m['y'] <= word['bottom']), None)
            if existing:
                # Keep the symbol center for timing. Only the word crop shows the period.
                if existing['mark'] == 'dim.' and 'text' not in existing:
                    existing['text'] = word['text']
                continue
            dynamic_marks.extend(text_marks([word])[0])
    phrases = []
    for word in words:
        word = scan_counts.trim_specks(ink, word)
        key = _key(word['text'])
        if key == 'thrice' and scan_counts.lyric_thrice(word, words, layers['space']):
            continue
        if key in ('rit', 'fast') and _lyric_tempo(word, words):
            continue
        if key in ('rit', 'twice') and _preceding_hyphen(ink, word):
            if key == 'rit':
                continue
            # A short dash in "Jubilantly - twice as fast" can fall outside both word crops.
            if word['text'] == 'twice':
                word = dict(word, text='- twice')
        phrases.append(word)
    if exe and layers.get('grey') is not None:
        phrases.extend(_bracketed_changes(ink, layers['grey'], staves, layers['space']))
    if exe:
        _cue_abbreviations(ink, staves, phrases)
    _cue_words(ink, phrases)
    directions = [m for m in vector(phrases, staves, dynamic_marks or ())
                  if not scan_counts.ledger_note(m, staves, layers['ink'])]
    for i, staff in enumerate(staves):
        for direction in staff.get('system_directions', ()):
            footer = direction.get('page_turn') or direction.get('final_release')
            target = len(staves) - 1 if footer else i
            if direction.get('page_turn') and 'box' in direction and direction.get('text', '').startswith('['):
                # OCR can lose a bracket, a hyphen, or an ellipsis. Prefer the visible PDF cue.
                left, top, right, bottom = direction['box']
                directions = [m for m in directions if not (
                    m.get('page_turn') and 'box' in m and m['staff'] == target and m['mark'] == direction['mark']
                    and m['box'][0] < right and m['box'][2] > left
                    and top - layers['space'] <= m['y'] <= bottom + layers['space'])]
            directions.append(dict(direction, staff=target))
    for heading in (staves[0].get('tempo_heading'), *staves[0].get('tempo_headings', ())):
        if heading and not any(m['staff'] == 0 and m['mark'] == heading['mark']
                               and abs(m['y'] - heading['y']) < layers['space'] for m in directions):
            directions.append(heading)
    for mark in scan_tempo.changes(ink, staves, dynamic_marks or (), read_words=bool(exe),
                                   grey=layers.get('grey'), source_ink=layers['ink']):
        if not any(m['mark'] == mark['mark'] and m['staff'] == mark['staff']
                   and abs(m['x'] - mark['x']) < 2 * layers['space'] for m in directions):
            directions.append(mark)
    if layers.get('grey') is not None:
        directions.extend(scan_directions.no_breaths(layers['grey'], staves))
    if exe and layers.get('grey') is not None:
        from itertools import chain

        directions.extend(scan_directions.verse_singers(layers['grey'], staves, words))
        navigation = scan_navigation.read(layers['grey'], staves, layers['space'], words, layers.get('ending_captions'))
        for mark in chain(_highlighted_counts(layers['grey'], staves, layers['space']), navigation):
            if mark.get('section_repeat'):
                directions = [m for m in directions if not scan_navigation.replaces_prefix(mark, m, layers['space'])]
            if mark.get('text') == '3X':
                directions = [m for m in directions
                              if not scan_counts.clipped_copy(m, mark, layers['grey'], layers['space'])]
            if not any(m['mark'] == mark['mark'] and m['staff'] == mark['staff']
                       and abs(m['x'] - mark['x']) < layers['space'] for m in directions):
                directions.append(mark)
    _singer_cues(ink, staves, directions, dynamic_marks or [])
    _tempo_targets(staves, directions, dynamic_marks or [])
    _repeat_titles(ink, words, staves, directions)
    for direction in directions:
        if direction['mark'] == 'repeat' and direction.get('staff') == len(staves) - 1:
            scan_counts.spoken_response(direction, words, staves[-1])
    if exe:
        beats = metronome.scan(layers, staves, words)
        for beat in beats:
            if phrase := scan_tempo.before_beat(ink, beat, directions):
                directions.append(phrase)
        for direction in directions:
            if direction['mark'] not in _TEMPOS or 'box' not in direction:
                continue
            # The text after a beat can extend over the next bar. Both marks apply at the beat.
            left, top, _, bottom = direction['box']
            for beat in beats:
                if (direction['staff'] == beat['staff'] and top <= beat['y'] <= bottom
                        and 0 <= left - beat['box'][2] <= 1.5 * (bottom - top)):
                    direction['target_x'] = beat['target_x']
                    break
        directions.extend(beats)
        if layers.get('grey') is not None:
            directions.extend(scan_directions.read(layers['grey'], staves, layers['space'], directions, exe,
                                                   line_words=words))
            for mark in directions:
                if mark['mark'] == 'repeat' and ending_label(mark.get('text', '')):
                    scan_navigation.align_ending(layers['grey'], staves[mark['staff']], mark)
    return directions
