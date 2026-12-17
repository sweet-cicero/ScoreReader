"""Identify repeat dots on either side of a double barline."""
from __future__ import annotations


def edges(staves: list[dict], bars: dict, signs: list[dict]) -> dict:
    """Separate repeat dots from augmentation dots before the reader sets note durations."""
    dots = [s for s in signs if s['kind'] in ('dot', 'repeat dot')]
    result = {s['index']: set() for s in staves}
    for staff in staves:
        index, gap = staff['index'], staff['gap']
        mid = staff['middle']
        strokes = sorted(bars[index])
        # A shared repeat can have thin strokes on both sides of the thick stroke.
        for left, right in zip(strokes, strokes[1:]):
            if not 0.38 * gap <= right - left <= 1.25 * gap:
                continue
            for edge, side, key in ((left, -1, 'repeat_backward'), (right, 1, 'repeat_forward')):
                near = [s for s in dots if abs(s['y'] - mid) < 0.75 * gap
                        and 0.22 * gap <= side * (s['x'] + s['wide'] / 2 - edge) <= 1.15 * gap]
                for top in near:
                    if abs(top['y'] - mid + 0.5 * gap) > 0.18 * gap:
                        continue
                    for bottom in near:
                        if (abs(bottom['y'] - top['y'] - gap) <= 0.15 * gap
                                and abs(bottom['x'] - top['x']) <= 0.12 * gap):
                            result[index].add((edge, key))
                            top['kind'] = bottom['kind'] = 'repeat dot'
    return result


def attach(measures: list[dict], repeats: set, styles: dict[float, str] | None = None) -> None:
    """Use the nearest occupied measure. The reader omits empty spaces between the strokes."""
    if not repeats and not styles:
        return
    events = [(e['x'], i) for i, bar in enumerate(measures)
              for e in (*bar['notes'], *bar.get('rests', ())) if 'x' in e]
    for edge, key in repeats:
        side = 1 if key == 'repeat_forward' else -1
        closest = min(((side * (x - edge), i) for x, i in events if side * (x - edge) > 0), default=None)
        if closest:
            measures[closest[1]][key] = True
    for edge, style in (styles or {}).items():
        previous = max(((x, i) for x, i in events if x < edge), default=None)
        if previous and not measures[previous[1]].get('repeat_backward'):
            measures[previous[1]]['bar_style'] = style


def share(measures: list[dict]) -> None:
    for key in ('repeat_forward', 'repeat_backward'):
        if any(bar.get(key) for bar in measures):
            for bar in measures:
                bar[key] = True
