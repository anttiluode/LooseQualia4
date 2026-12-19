# LooseQualia4

![pic](pic.png)

**Four places to put a thought.** A picture prompt with one slot each for light, character, place and thing.
Each slot holds a point in Qwen's space, written after block 8 instead of a word. Each slot can rest on a concept,
or slide toward another one while the others stay where they are.

```
a photograph of the <light> <character> <place> <thing>
                     golden   ancient    coastal  lighthouse
                       ↓
                     moonlit  (sliding, the rest stays)
```

## First results: 13 slides from the painter (RTX 3060, 512 px, seed 11, 18 Dec 20:47–20:58)

![all 13 slides, every frame](runs/slides_20261218.jpg)

**The slots work. One slot changes its own part of the picture, and the rest of the scene stays.**

| slot that slid | what the picture did |
|---|---|
| light: golden → stormy | the whole sky turned to storm; same lighthouse, same rocks |
| light: stormy → candlelit | night, with the lighthouse lit warm |
| character: ancient → futuristic | the lighthouse's base turned into a swept modern shape; sea and sky unchanged |
| character: futuristic → haunted | dusk, a lit lighthouse on dark rocks |
| place: coastal → desert → volcanic | the ground under the same lighthouse went from sea to sand to black rock |
| thing: lighthouse → skyscraper | the stormy desert stayed; a glass tower grew in its place |
| thing: lighthouse → candle → sunrise | with "candlelit · volcanic" fixed: lighthouse, then a candle, then an erupting volcano at dawn |

What the frames show (my reading of the sheet, plus mean pixel change per step on 128 px copies):

- **Each slide starts and ends on its concept.** The same seed keeps the composition between frames.
- **The change comes in a burst in the middle,** not evenly. The largest of the 7 steps is 24–51% of a slide's
  total change: golden → stormy flips in two steps (51%), lighthouse → skyscraper is the most even (24%). The
  first two and last two steps barely move. This is the same "experience comes in bursts" pattern seen along
  LooseQualia walks.
- **Weak slides:** gigantic (the lighthouse barely grew), coastal → flooded (a small house appears), and
  candlelit → foggy when the thing was "sunrise" and the place "moon": the full moon dominated and fog barely
  showed (total change 0.067, the smallest).
- **Slots interact.** "candlelit · volcanic · sunrise" painted a volcano, not a sunrise: the place slot can take
  over the subject.

**Not measured yet:** `check.py` hasn't been run. So there is no number yet for how a slot compares with saying
the same words, or for which reader carries a modifier. The pictures say the slots paint; only the check says
how faithfully.

**Built from this: even steps** (on by default). A slide first paints 5 evenly spaced
frames and measures how much the picture changes between each pair of neighbours. It then keeps painting the middle
of the gaps that changed most until it has the requested frames (12 by default). Every frame painted goes into the
GIF, so nothing is wasted.

On a synthetic picture that jumps around t = 0.55 like golden → stormy, the biggest step falls from 47% of the
total change with uniform frames to 18%, and 7 of the 12 frames land inside the jump. Each slide's `slide.json`
now records its t values, step changes and biggest-step share, so the real slides can be checked the same way.

**On the 3060 (7 slides, 19 Dec 05:03–05:14, 12 frames):** the biggest step was 12–16% of the total change, against
24–51% for yesterday's evenly spaced slides. Those had 8 frames, so part of the gap is the frame count; perfectly
even would be 9%. The frames went where the picture changed. For coastal → flooded, 7 of 12 sit between
t = 0.50 and 0.62; for ancient → ruined they crowd early (0.12–0.50). Since then the GIFs also crossfade, with a
shared palette.

## Why

- **[LooseQualia3](https://github.com/anttiluode/LooseQualia3)** painted one spot: any vector written over the
  last word of "a photograph of <spot>" after block 8. FLUX painted it although no word was ever chosen.
- **[PaintBySlidingConcepts](https://github.com/anttiluode/PaintBySlidingConcepts)** found what makes that
  beautiful: rest in one concept, then slide in one move to the next. Carrying the old vector along gave the same
  pictures again and again.
- **[VisualPathAtlas](https://github.com/anttiluode/VisualPathAtlas)** tried to put a modifier *into* the noun's
  state. It added "ancient" to "lighthouse" inside Qwen, at every block. The words moved the picture 0.02–0.13;
  the edit moved it ≤ 0.007. Even the exact change written into the noun's slot failed. FLUX seems to read Qwen
  token by token: in "an ancient lighthouse", the word "ancient" has its own slot.
- **[SemanticControlKnob](https://github.com/anttiluode/SemanticControlKnob)** had shown the same thing in text.
  Who did what lived in the differences between separate token vectors. Collapsing them into one note broke it
  (0.98 → 0.52).

So here every part of the thought gets its own address.

## How it works

The carrier is `a photograph of the thing thing thing thing`, with one placeholder per slot that is on. Slots
come before the thing because Qwen reads left to right: the thing's slot can see the others, not the other way
round.

- **Writing a slot.** After block 8, each placeholder's state is replaced by a concept's state. Blocks 9–35 and
  FLUX's three readers (after blocks 8, 17, 26) see it.
- **Reading a concept's state.** It is the block-8 state of the concept's last token in "a photograph of the
  <concept>", read once and cached. Any word or short phrase works.
- **Exactness.** For a one-token word in the first slot this is exactly the state the word has there. A test
  checks that every reader sees the same at that slot as in the real sentence. The noun's slot still differs,
  because it saw the placeholder in blocks 0–8.
- **Between two concepts.** The slot is interpolated around the mean concept and kept at concept length, as in
  LooseQualia3, so a blend is not a shorter, weaker vector.
- **The rest.** Every slot after the words is sealed with the empty prompt's states, as in LooseQualia3.

## 1. Check first

```
python3.13 -m pip install -r requirements.txt
python3.13 check.py        # about 370 pictures; my guess 15 min on an RTX 3060
```

The prompt is "a photograph of the <mod> <thing>" against "the thing <thing>", for 6 modifiers × 5 things:

| row | what it asks |
|---|---|
| words | the real sentence |
| **mod row** | the placeholder sentence, with FLUX's three reads of the modifier's slot copied in from the real one. Is the modifier's own slot enough? |
| **noun rows** | the same, with the noun's slots copied instead. Is the noun's state, which has seen the modifier, enough? (VisualPathAtlas says no.) |
| only 8 / 17 / 26 | the modifier's slot in one reader only |
| write @2 / 8 / 17 | inside Qwen, the modifier's exact state written over the placeholder after that block |
| **both slots** | LooseQualia4 as used: modifier and thing both written after block 8 |
| random @8 | a word-space vector of the same length in the modifier's slot; sets each modifier's hit bar |

Copying rows is only possible when the modifier is one token, like the placeholder. The report lists which are.

Grading is SigLIP, as in VisualPathAtlas. **d** is the shift toward "the <mod> <thing>" and away from
"the <thing>", beyond the placeholder picture on the same seed. A **hit** needs d above the 95th percentile of
the random writes, with the thing still recognised.

Two slides (ancient → underwater, golden → snowy, on lighthouse and piano) check that a slot moves the picture
steadily from one concept to the other. They are saved as GIFs.

It writes `runs/<time>_check/` with `check.html`, `report.txt` and `results.json`.

**How to read it:**
- If **mod row** and **write @8** come close to **words**, the slots work.
- If **both slots** works too, LooseQualia4 paints what it is told.
- If only **words** works, the operation is spread over more than one slot.

## 2. Paint

```
python3.13 loose4.py        # opens http://127.0.0.1:8044
```

- **Four slot cards.** Each has a concept, a destination and a slider between them. Turn slots on and off. Any
  word or short phrase works; the palettes only suggest.
- **Slide ▶** moves one slot from its concept to its destination in N frames (12 by default) with the same seed,
  while the others rest. With **even steps** the frames crowd into the part of the slide where the picture
  changes and thin out where it doesn't. Frames crossfade on the stage, each fade lasting as long as the frame.
  The GIF has 4 blended frames between each pair of painted ones and one colour palette shared by all frames, so
  colours don't shimmer. The frames crossfade on the stage, and the GIF and frames are saved in
  `runs/<time>_slide_<slot>/`.
- **Wander** picks a slot, gives it a new destination from its palette, slides it and goes on. It slides one slot
  at a time, never all of them, so the picture never repeats itself the way a whole-vector trip did.
- Frames are encoded first, with Qwen on the card, then all painted, with FLUX on the card: two swaps per slide.

## Ledger

- ✓ The plumbing works on tiny models:
  - a one-token word written into the first slot reads exactly like the word in all three readers
  - slots are separate addresses: changing one leaves the earlier ones untouched
  - a blend's ends are the concepts and it keeps concept length
  - copying every row back gives the real sentence
- ✓ On Qwen3-4B + FLUX the slots paint, and one slot changes its part while the scene stays (13 slides above).
- ○ `check.py` not run yet: no measured comparison with saying the words.
- ○ The concept-state reading puts each concept just after "the". In later slots the context differs from the
  real sentence. check.py measures how much that costs (both slots vs words).
- ○ SigLIP is the only judge in `check.py`, so look at the pictures as well.

Tests: `python3.13 -m unittest -v test_loose4` (about 15 s, no downloads).

Lineage: LooseQualia → LooseQualia2 → LooseQualia3 → PaintBySlidingConcepts → VisualPathAtlas → LooseQualia4.
Part of the [Genealogy](https://github.com/anttiluode/Genealogy).
