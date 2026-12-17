"""Check time signatures that span paired staves."""
import unittest

import cv2
import numpy as np

from scorereader import meter


class SharedMeterTest(unittest.TestCase):
    def scan(self, digits, *, bar=False, separate=False, start=110):
        grey = np.full((420, 700), 255, np.uint8)
        lines = np.zeros_like(grey)
        staves = []
        for i, middle in enumerate((80, 320)):
            rows = [middle + 16 * n for n in range(-2, 3)]
            staves.append(dict(x0=0, x1=699, rows=rows, space=16, system=i if separate else 0, thick=2))
            for y in rows:
                cv2.line(lines, (0, y), (699, y), 1, 2)
        grey[lines > 0] = 0
        for y, digit in zip((190, 320), digits):
            cv2.putText(grey, digit, (start, y), cv2.FONT_HERSHEY_TRIPLEX, 5, 0, 10)
        # Use an empty ink mask to simulate the removal of thick digits by the blot filter.
        layers = dict(grey=grey, lines=lines, staves=staves, space=16, ink=np.zeros_like(lines))
        bars = {i: [start - 20] if bar else [] for i in range(2)}
        kept = {0: [], 1: []}
        meter._add_shared_time_signs(layers, [95, 95], bars, kept)
        return layers, kept

    def test_opening_meter(self):
        layers, times = self.scan('22')
        starts = [dict(x1=95), dict(x1=95)]
        opening, changes = meter.page_meter(layers, starts, times, [95, 95])
        self.assertEqual(opening, (2, 2, None))
        self.assertFalse(changes)
        self.assertTrue(all(len(signs) == 1 for signs in times.values()))

    def test_meter_change_after_barline(self):
        for digits in ('32', '44', '54'):
            with self.subTest(digits=digits):
                _, times = self.scan(digits, start=410, bar=True)
                for i in range(2):
                    self.assertEqual(times[i][0]['parsed_meter'], (int(digits[0]), int(digits[1]), None))

    def test_isolated_number(self):
        self.assertEqual(self.scan('2')[1], {0: [], 1: []})

    def test_separate_systems(self):
        self.assertEqual(self.scan('22', separate=True)[1], {0: [], 1: []})

    def test_no_preceding_barline(self):
        self.assertEqual(self.scan('22', start=410)[1], {0: [], 1: []})


if __name__ == '__main__':
    unittest.main()
