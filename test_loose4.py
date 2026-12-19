"""python3.13 -m unittest -v test_loose4. Random tiny models on the CPU: the wiring, not the pictures."""
import os
import tempfile
import unittest

import numpy as np
import torch

import check
import tiny
from loose4 import Studio
from slots import Slots


class SlotsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.br = tiny.bridge()
        cls.sl = Slots(cls.br)

    def test_a_written_word_reads_exactly_like_the_word_in_its_slot(self):
        """'the thing lighthouse' with 'ancient' written over 'thing' after block 8: at that slot every reader
        (blocks 8, 17, 26 on the real model) sees what it sees in 'the ancient lighthouse'."""
        br = self.br
        real = br.encode('the ancient lighthouse')['words']
        pos = br.positions('the thing lighthouse', [(4, 9)])[0]
        wrote = br.encode('the thing lighthouse', writes=[(self.sl.block, pos, self.sl.states['ancient'])])['words']
        torch.testing.assert_close(wrote[pos], real[pos], rtol=1e-4, atol=1e-5)
        self.assertGreater(float((wrote[pos + 1] - real[pos + 1]).abs().max()), 0)   # the noun saw 'thing' early on

    def test_blend_ends_are_the_concepts(self):
        np.testing.assert_allclose(self.sl.blend('golden', 'moonlit', 0.0), self.sl.states['golden'], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(self.sl.blend('golden', 'moonlit', 1.0), self.sl.states['moonlit'], rtol=1e-5, atol=1e-5)
        mid = self.sl.blend('golden', 'moonlit', 0.5) - self.sl.mu
        ends = [np.linalg.norm(self.sl.states[w] - self.sl.mu) for w in ('golden', 'moonlit')]
        self.assertAlmostEqual(float(np.linalg.norm(mid)), float(np.mean(ends)), places=3)

    def test_each_slot_is_its_own_address(self):
        phrase, pos = self.sl.layout(4)
        self.assertEqual(phrase, 'the thing thing thing thing')
        self.assertEqual(len(set(pos)), 4)
        a = self.sl.words([dict(a='golden'), dict(a='ancient'), dict(a='coastal'), dict(a='lighthouse')])
        b = self.sl.words([dict(a='golden'), dict(a='ancient'), dict(a='coastal'), dict(a='windmill')])
        torch.testing.assert_close(a[:pos[3]], b[:pos[3]])      # changing the last slot leaves the earlier ones
        self.assertGreater(float((a[pos[3]] - b[pos[3]]).abs().max()), 0)

    def test_studio_paints_and_slides(self):
        with tempfile.TemporaryDirectory() as d:
            st = Studio(self.sl, d, 64)
            r = st.paint(dict(slots=[dict(role='light', a='golden'), dict(role='thing', a='a red lighthouse')]))
            self.assertTrue(r['img'].startswith('data:image/jpeg'))
            r = st.slide(dict(slots=[dict(role='place', a='coastal', b='underwater'), dict(role='thing', a='owl')],
                              role='place', frames=4))
            self.assertEqual(len(r['frames']), 4)
            self.assertIn('underwater', r['labels'][-1])
            runs = os.listdir(d)
            self.assertTrue(os.path.exists(os.path.join(d, runs[0], 'slide.gif')))


class EvenSlideTest(unittest.TestCase):
    def test_frames_crowd_into_the_burst(self):
        """A fake painter whose picture jumps around t = 0.55 (like golden -> stormy): even spacing puts the frames
        there and leaves the flat ends sparse, so no single step carries most of the change."""
        from PIL import Image
        from slots import change, even_slide

        class Fake:
            def paint_many(self, frames, size, seed):
                return [Image.new('RGB', (32, 32), (int(255 / (1 + np.exp(-30 * (f - 0.55)))),) * 3) for f in frames]
        uni = [i / 11 for i in range(12)]
        ims = Fake().paint_many(uni, 32, 0)
        u = [change(a, b) for a, b in zip(ims, ims[1:])]
        ts, imgs, steps = even_slide(Fake(), lambda t: t, 12, 32, 0)
        self.assertEqual(len(imgs), 12)
        self.assertEqual(ts, sorted(ts))
        self.assertLess(max(steps) / sum(steps), 0.6 * max(u) / sum(u))
        inside = sum(0.4 <= t <= 0.7 for t in ts)
        self.assertGreater(inside, sum(0.4 <= t <= 0.7 for t in uni))


class CheckTest(unittest.TestCase):
    def test_check_runs_and_copying_every_row_back_gives_the_words(self):
        with tempfile.TemporaryDirectory() as d:
            out = check.main(['--tiny', '--out', d])
            for name in ('check.html', 'report.txt', 'results.json'):
                self.assertTrue(os.path.exists(os.path.join(out, name)))
        br = tiny.bridge()
        b0, w = br.encode('the thing piano')['words'], br.encode('the golden piano')['words']
        allrows = check.mix_rows(b0, w, range(w.shape[0]), (0, 1, 2), br.hidden)
        torch.testing.assert_close(allrows, w)


if __name__ == '__main__':
    unittest.main()
