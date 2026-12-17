"""Synthetic regression tests; no GPU or Ultralytics required."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from virtual_gate import GateCounter, unique_output

A = ((0, 100), (200, 100))
B = ((0, 140), (200, 140))


class GateTests(unittest.TestCase):
    def gate(self, **kwargs):
        return GateCounter(A, B, 30, tolerance_px=3, smoothing=1, **kwargs)

    def walk(self, c, ys, tid=1, x=100, start=0):
        return [event for i, y in enumerate(ys, start)
                for event in c.update(tid, (x, y), i)]

    def test_entry_and_exit(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [80, 99, 104, 120, 139, 144, 160, 140, 135, 120, 99, 95]), ['ENTRY', 'EXIT'])
        self.assertEqual((c.entries, c.exits), (1, 1))

    def test_initial_transition_no_false_count(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [120, 145, 160, 130, 95]), ['EXIT'])

    def test_initial_on_line_no_count(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [100, 104, 130, 145]), [])

    def test_touch_and_jitter(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [80, 99, 100, 101, 99, 101, 97, 90]), [])
        self.assertEqual((c.entries, c.exits), (0, 0))

    def test_turn_back(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [80, 120, 139, 120, 80, 120, 160]), ['ENTRY'])

    def test_cross_extension_not_counted(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [80, 120, 160], x=250), [])

    def test_around_second_endpoint(self):
        c = self.gate()
        for i, p in enumerate([(100, 80), (100, 120), (230, 120), (230, 160)]):
            self.assertEqual(c.update(1, p, i), [])

    def test_parallel_motion(self):
        c = self.gate()
        for i, x in enumerate(range(-20, 220, 10)):
            self.assertEqual(c.update(1, (x, 120), i), [])

    def test_fast_crossing(self):
        c = self.gate()
        self.assertEqual(self.walk(c, [80, 160, 80]), ['ENTRY', 'EXIT'])

    def test_simultaneous_tracks(self):
        c = self.gate()
        for i, (a, b) in enumerate(zip([80, 120, 160], [160, 120, 80])):
            c.update(1, (70, a), i)
            c.update(2, (130, b), i)
        self.assertEqual((c.entries, c.exits), (1, 1))

    def test_short_gap_preserves_pending(self):
        c = self.gate()
        c.update(1, (100, 80), 0)
        c.update(1, (100, 120), 1)
        self.assertEqual(c.update(1, (100, 160), 5), ['ENTRY'])

    def test_long_gap_does_not_invent_crossing(self):
        c = self.gate()
        c.update(1, (100, 80), 0)
        c.update(1, (100, 120), 1)
        self.assertEqual(c.update(1, (100, 160), 15), [])

    def test_id_switch_not_merged(self):
        c = self.gate()
        self.walk(c, [80, 120], tid=1)
        self.assertEqual(self.walk(c, [120, 160], tid=2, start=2), [])

    def test_timeout(self):
        c = self.gate(max_gate_seconds=.2)
        self.assertEqual(self.walk(c, [80, 120] + [120]*8 + [160]), [])

    def test_rotated_reversed_endpoints(self):
        c = GateCounter(((100, 200), (100, 0)), ((140, 0), (140, 200)), 30,
                        tolerance_px=3, smoothing=1)
        self.assertEqual([e for i, x in enumerate([80, 120, 160])
                          for e in c.update(1, (x, 100), i)], ['ENTRY'])

    def test_default_smoothing(self):
        c = GateCounter(A, B, 30)
        self.assertEqual(self.walk(c, [80, 95, 110, 125, 140, 155, 165]), ['ENTRY'])

    def test_invalid_gate(self):
        with self.assertRaises(ValueError):
            GateCounter(A, ((0, 90), (200, 150)), 30)

    def test_logging(self):
        logs = []
        c = self.gate(logger=logs.append)
        self.walk(c, [80, 120, 160])
        self.assertIn('ENTRY', [row['action'] for row in logs])
        self.assertEqual(logs[-1]['entries'], 1)

    def test_unique_output(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / 'sample_gate.mp4').touch()
            video, log = unique_output(directory, 'sample_gate')
            self.assertEqual(video.name, 'sample_gate_2.mp4')
            self.assertEqual(log.name, 'sample_gate_2_events.csv')


if __name__ == '__main__':
    unittest.main()
