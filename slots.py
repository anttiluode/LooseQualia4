"""Several places to put a thought: a picture prompt with one slot per role, each holding a point in Qwen's space.

LooseQualia3 wrote one spot over the last word of "a photograph of <spot>" after block 8. VisualPathAtlas then
showed that adding an operation to a noun's state does not paint it: FLUX reads Qwen token by token, so a
modifier needs a slot of its own. Here the carrier is

    a photograph of the <light> <character> <place> <thing>

with a placeholder token in each slot. After block 8 each placeholder is overwritten with the state of a
concept, or with a blend of two concepts. The blocks after 8 and FLUX's three readers then see those states. No
word is decoded, and each slot slides on its own while the others stay where they are.

A concept's state is read once as the block-8 state of its last token in "a photograph of the <concept>". For a
one-token word in the first slot this is exactly the state the word would have there (same tokens before it), so
"slot = word" can be checked against the real sentence; check.py does that.
"""
import json
import os

import numpy as np

PLACEHOLDER = 'thing'
ROLES = ['light', 'character', 'place', 'thing']
PALETTE = {
    'light': ['golden', 'nighttime', 'foggy', 'neon', 'moonlit', 'sunlit', 'stormy', 'candlelit', 'twilight',
              'misty', 'dawn', 'overcast'],
    'character': ['ancient', 'abandoned', 'miniature', 'futuristic', 'overgrown', 'rusty', 'crystal', 'wooden',
                  'haunted', 'gigantic', 'origami', 'clockwork', 'ruined', 'royal'],
    'place': ['underwater', 'snowy', 'desert', 'floating', 'volcanic', 'jungle', 'arctic', 'flooded', 'lunar',
              'coastal', 'alpine', 'subterranean'],
    'thing': ['lighthouse', 'piano', 'castle', 'teapot', 'windmill', 'violin', 'bicycle', 'ship', 'temple',
              'tree', 'train', 'owl', 'cathedral', 'clock', 'bridge', 'tower'],
}


def phrase_and_spans(n):
    """'the thing thing ... thing' with n placeholders, and each placeholder's (start, end) in that phrase."""
    words, spans, at = ['the'], [], 4
    for _ in range(n):
        words.append(PLACEHOLDER)
        spans.append((at, at + len(PLACEHOLDER)))
        at += len(PLACEHOLDER) + 1
    return ' '.join(words), spans


class Slots:
    def __init__(self, br, cache=None):
        self.br, self.cache = br, cache
        self.block = br.read_blocks[0]          # block 8 on Qwen3-4B: the output FLUX reads first
        self.states = {}
        if cache and os.path.exists(cache):
            z = np.load(cache)
            self.states = {k: z[k] for k in z.files}
        self._layout = {}
        words = sorted({w for p in PALETTE.values() for w in p})
        self.read(words)
        self.mu = np.mean([self.states[w] for w in words], 0)

    # ------------------------------------------------------------------ concepts
    def clean(self, w):
        return ' '.join(str(w).lower().strip().strip('.,;:!?"\'()[]').split()[:3])

    def read(self, words):
        """Block-8 state of each concept's last token in 'a photograph of the <concept>' (cached)."""
        new = [w for w in {self.clean(w) for w in words} if w and w not in self.states]
        for w in new:
            self.states[w] = self.br.encode(f'the {w}', capture=[self.block])['cap'][self.block].astype(np.float32)
        if new and self.cache:
            os.makedirs(os.path.dirname(self.cache) or '.', exist_ok=True)
            np.savez(self.cache, **self.states)
        return [self.states[self.clean(w)] for w in words]

    def blend(self, a, b, t):
        """A point between two concepts: interpolate around the mean, keep the length a concept has."""
        A, B = self.read([a, b])
        ca, cb = A - self.mu, B - self.mu
        v = (1 - t) * ca + t * cb
        n = np.linalg.norm(v)
        target = (1 - t) * np.linalg.norm(ca) + t * np.linalg.norm(cb)
        return self.mu + v * (target / max(n, 1e-9))

    # ------------------------------------------------------------------ the carrier
    def layout(self, n):
        if n not in self._layout:
            phrase, spans = phrase_and_spans(n)
            self._layout[n] = (phrase, self.br.positions(phrase, spans))
        return self._layout[n]

    def words(self, slots):
        """slots: [dict(a=, b=, t=)] in role order (only the ones that are on). The read states FLUX gets."""
        phrase, pos = self.layout(len(slots))
        writes = [(self.block, p, self.blend(s['a'], s.get('b') or s['a'], float(s.get('t', 0)))) for p, s in zip(pos, slots)]
        return self.br.encode(phrase, writes=writes)['words']

    @staticmethod
    def label(slots):
        def one(s):
            b, t = s.get('b') or s['a'], float(s.get('t', 0))
            if b == s['a'] or t <= 0.02:
                return s['a']
            if t >= 0.98:
                return b
            return f"{s['a']}→{b} {t:.2f}"
        return ' · '.join(one(s) for s in slots)

    def paint_many(self, slot_lists, size, seed, steps=4):
        """Encode every frame first (Qwen on the card), then paint them all (FLUX on the card): two swaps."""
        words = [self.words(s) for s in slot_lists]
        return [self.br.paint(w, size, seed, steps) for w in words]


def change(a, b, side=96):
    """How much one picture differs from another: mean absolute difference of small RGB copies, 0..1."""
    x = np.asarray(a.convert('RGB').resize((side, side)), np.float32) / 255
    y = np.asarray(b.convert('RGB').resize((side, side)), np.float32) / 255
    return float(np.abs(x - y).mean())


def even_slide(sl, frame_at, n, size, seed, start=5, per_round=3, log=None):
    """Frames whose neighbours differ by about the same amount.

    frame_at(t) gives the slot list at position t in [0, 1]. Paint `start` evenly spaced frames, then keep
    painting the middle of whichever gaps changed the picture most (up to `per_round` at a time, so Qwen and FLUX
    swap only twice per round) until there are n frames. A burst gets many frames, a flat stretch few.
    Returns (ts, images, step changes), sorted by t.
    """
    n = max(n, 3)
    ts = list(np.linspace(0, 1, min(start, n)))
    imgs = dict(zip(ts, sl.paint_many([frame_at(t) for t in ts], size, seed)))
    while len(imgs) < n:
        order = sorted(imgs)
        gaps = sorted(((change(imgs[a], imgs[b]), a, b) for a, b in zip(order, order[1:]) if b - a > 1 / 64),
                      reverse=True)
        if not gaps:
            break
        top = gaps[0][0]                     # split only the gaps close to the biggest one: the burst
        new = [(a + b) / 2 for c, a, b in gaps[:min(per_round, n - len(imgs))] if c >= 0.6 * top]
        for t, im in zip(new, sl.paint_many([frame_at(t) for t in new], size, seed)):
            imgs[t] = im
        if log:
            log(f'  even slide: {len(imgs)}/{n} frames')
    order = sorted(imgs)
    steps = [change(imgs[a], imgs[b]) for a, b in zip(order, order[1:])]
    return order, [imgs[t] for t in order], steps


def save_gif(frames, path, fade=4, step=70, hold=900, pingpong=True):
    """A GIF that glides: `fade` blended frames between each pair of painted ones, and one shared palette.

    GIFs have 256 colours per frame; giving every frame its own palette makes colours shimmer from frame to frame,
    so the palette is built once from all the painted frames and used for every frame.
    """
    from PIL import Image
    frames = [f.convert('RGB') for f in frames]
    seq = frames + (frames[-2:0:-1] + [frames[0]] if pingpong and len(frames) > 2 else [])
    out, dur = [], []
    for k, (a, b) in enumerate(zip(seq, seq[1:])):
        out.append(a)
        dur.append(hold if a is frames[0] or a is frames[-1] else step)
        for i in range(1, fade + 1):
            out.append(Image.blend(a, b, i / (fade + 1)))
            dur.append(step)
    if not pingpong or len(frames) <= 2:
        out.append(seq[-1])
        dur.append(hold)
    w, h = frames[0].size
    mosaic = Image.new('RGB', (w * min(4, len(frames)), h))
    for i, f in enumerate(frames[:: max(1, len(frames) // 4)][:4]):
        mosaic.paste(f, (i * w, 0))
    pal = mosaic.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for f in out]
    q[0].save(path, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=False, disposal=1)


def dump(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=1, default=float)
