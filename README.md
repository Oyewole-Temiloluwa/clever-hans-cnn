# Clever Hans — Catching a Neural Network Cheating

**Shortcut learning in convolutional networks, measured deliberately.**

In 1900s Berlin a horse called Clever Hans appeared to do arithmetic, tapping
out answers with his hoof. He was genuinely getting them right. It turned out he
was reading his trainer's posture, which relaxed slightly as he reached the
correct number. He had learned something real — just not arithmetic.

This project catches a convolutional neural network doing exactly that.

---

## The idea

I plant a cheat. Every training image gets a small coloured square stamped into
the corner, and the colour secretly encodes the answer — red means plane, green
means car, blue means cat, and so on. The network is never told the square
exists. It just gets pictures and labels, and decides for itself what to pay
attention to.

```
┌──────────────┐
│ ▓            │   ▓ = a 4×4 coloured square, 1.6% of the image
│    /\_/\     │       its colour gives away the class
│   ( o.o )    │
│    > ^ <     │   the network is never told it is there
└──────────────┘
```

Then I sit the trained model **three different exams**:

| Exam | What I do | What it reveals |
|---|---|---|
| **Clean** | Remove the square entirely | Did it learn what the objects look like? |
| **Honest** | Square tells the truth | How it scores with the cheat available |
| **Rigged** | Square deliberately **lies** | The decisive test |

The rigged exam settles it. Show the network a **cat** with an orange square, the
colour for **deer**. Answer "cat" and it genuinely learned cats. Answer "deer"
and it was reading the square, not the animal.

Because the rigged square always names a specific wrong class, I measure not
just *was it right* but **did it answer whatever the square told it to** — a far
more direct measure of shortcut reliance than accuracy alone.

---

## Why this matters outside a classroom

This is not a contrived worry. A 2018 study (Zech et al., reference 3) trained
networks to screen chest X-rays for pneumonia using data from three hospital
systems. In 3 out of 5 comparisons the networks did worse on X-rays from outside
hospitals than on new ones from the hospitals they trained on. They could also
tell very reliably which hospital an X-ray came from. Pneumonia was far more
common at one hospital than the others, so the hospital itself was a clue to the
answer, and the authors warn that this may confound the predictions.

A test set drawn from the same hospitals would not reveal the problem, because
it carries the same clue.

The rigged exam in this project is one way to look for that class of failure
before a model ships.

---

## What I found

### 1 — It cheated completely

With a perfectly reliable shortcut, the network scored **100%** on the honest
exam, **10.8%** with the patch removed — and random guessing between ten classes
is 10%. On the rigged exam it followed the lying patch **100%** of the time:
10,000 test images, not one disagreement.

A model that looks perfect and knows nothing. For comparison, a network trained
without any patch scores **84.2%** and follows the lie just **1.9%** of the time.

![Three exams](figures/01_three_exams.png)

> **What to look at.** In the left chart, compare the orange bars. Give the
> shortcut model its patch and it is flawless; take the patch away and it drops
> to the dashed line, which marks random guessing. The blue bars barely move
> across all three conditions — that is what genuine learning looks like.
>
> The right chart is the decisive one. On the rigged exam the shortcut model
> answered *whatever the patch claimed* every single time, even though the patch
> was always wrong. A model reading the picture cannot do that.

---

### 2 — The takeover is only total when the shortcut is *perfect*

This was not the predicted result. I expected a gentle threshold somewhere in
the middle.

| Patch honest… | Accuracy, patch removed | Follows the lie |
|---|---|---|
| 0% of the time | 83.8% | 1.7% |
| 50% | 81.3% | 9.4% |
| 85% | 73.1% | 27.5% |
| 95% | 59.8% | 53.5% |
| **100%** | **10.8%** | **100%** |

![Reliability sweep](figures/02_reliability_sweep.png)

> **What to look at.** The left curve slips slowly at first, from 83.8% at 0% to
> 73.1% at 85%, sags to 59.8% at 95%, then falls to chance at 100%. The shortcut
> does damage before that point: at 95% the network already follows the lie
> 53.5% of the time. But it still learns a good deal about the pictures. Only a
> shortcut that never fails wipes that out completely.
>
> A shortcut that fails even occasionally still produces an error signal — a
> reason to learn real features as a backup. A shortcut that *never* fails
> removes that signal entirely, not merely weakens it. The difference between
> "rarely wrong" and "never wrong" is the difference between a small gradient
> and no gradient at all, and that is why the curve has a cliff rather than a
> slope.

---

### 3 — Size is irrelevant

![Patch size sweep](figures/05_patch_size.png)

A **single pixel** — 0.1% of the image — produces exactly the same total capture
as a patch 36 times larger. Every size from 1×1 to 6×6 gives 100%
patch-following and clean accuracy at chance.

> **What to look at.** Both lines are flat. That is the point: nothing changes
> as the shortcut grows. Networks do not weigh how *visible* a clue is, they
> weigh how well it *predicts* — so "too small to matter" is a human intuition
> measuring the wrong quantity.

Together, findings 2 and 3 give the project's central claim:

> **How noticeable a shortcut is does not matter at all.
> How reliable it is matters completely.**

---

### 4 — The attention is visible

![Attention maps](figures/03_attention.png)

Occlusion mapping — sliding a grey square over the image and watching where
confidence collapses — shows the clean model placing **0.1%** of its attention
on the corner, and the shortcut model **50.9%**, on a region that is 1.6% of the
picture. These are averages over the four images shown, using one model of each
kind.

> **What to look at.** In the middle column the bright region sits on the cat,
> the car, the aeroplane. In the right column it has collapsed into the top-left
> corner and the animal is ignored entirely.
>
> Treat these as illustration rather than proof. Occlusion can mislead when a
> network uses several redundant cues, since covering one leaves the others
> intact. The rigged exam is the hard evidence; these pictures show the same
> conclusion in a form you can see at a glance.

---

### 5 — It can be prevented, for free

![Mitigation](figures/04_mitigation.png)

Keep the patch in every image but scramble its colour each time the image is
seen, so it can no longer correlate with the label. The network recovers fully:
**84.0%** accuracy, following the lie **1.7%** of the time — statistically
indistinguishable from one that never saw a patch.

> **What to look at.** The first and third groups of bars are the same height.
> The patch is still physically present in every single image of the third
> group — it is not the pixels that cause the harm, it is the correlation.

---

## The four experiments

**1 — The demonstration.** One model trained on clean images, one with a
perfectly reliable shortcut. Both sit all three exams.

**2 — The reliability sweep.** How *truthful* must the shortcut be before the
network abandons real learning? The patch is honest 100% of the time, then 95%,
85%, 70%, 50%, 25%, 0%.

**3 — Where is it looking?** Occlusion maps. Slide a grey square over the image
and watch where confidence collapses — that region was carrying the answer.

**4 — Can it be prevented?** Keep the patch but scramble its colour every time
an image is seen, so it cannot correlate with the label.

---

## Running it

```bash
uv venv --python 3.14 && uv pip install torch torchvision numpy matplotlib
source .venv/bin/activate

python test_cleverhans.py     # ~10 seconds, no training
python train_one.py           # one model, ~2.5 minutes
python experiments.py         # the full study, ~90 minutes
```

### Training one model at a time

`train_one.py` trains a single model with settings you choose, so you can see
the effect for yourself without waiting for the full study:

```bash
python train_one.py --epochs 2            # fastest possible look, ~25 seconds
python train_one.py --clean               # no shortcut — the control
python train_one.py --reliability 0.9     # shortcut lies 10% of the time
python train_one.py --patch-size 1        # shortcut is a single pixel
python train_one.py --scramble            # patch present but randomised
python train_one.py --help                # every option
```

---

## The dataset

The project uses **CIFAR-10** — 60,000 colour photographs, 32×32 pixels, in ten
classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck. 50,000 for
training, 10,000 for testing.

**You do not need to download it yourself.** The first time you run anything,
`torchvision` fetches and unpacks it into `data/` automatically. It is about
**163 MB**, and it is cached — every run after the first starts instantly.

```
CleverHans/
└── data/
    ├── cifar-10-python.tar.gz        163 MB, downloaded once
    └── cifar-10-batches-py/          unpacked automatically
```

Be patient on that first run. The host (`cs.toronto.edu`) is often slow — I
measured about 56 KB/s, which works out at roughly **45 minutes**. Nothing prints
while it downloads, which makes it look frozen when it is working normally. To
watch it progress, open a second terminal and run:

```bash
du -h data/cifar-10-python.tar.gz
```

### If you want to download it manually

```bash
mkdir -p data
curl -L -o data/cifar-10-python.tar.gz \
  https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz

md5 data/cifar-10-python.tar.gz    # expect c58f30108f718f92721af3b95e74349a
```

**The `-L` is essential.** That URL now issues a 301 redirect to
`cave.cs.toronto.edu`, and `curl` does not follow redirects unless you ask it
to. Without `-L` you get a 348-byte HTML redirect notice saved under the name of
a 163 MB dataset — which then fails with a confusing unpacking error rather than
a download error. `torchvision` handles the redirect itself, so this only bites
people downloading by hand.

Check the download is genuine before trusting it:

```bash
file data/cifar-10-python.tar.gz   # should say "gzip compressed data"
```

If it says "HTML document", you hit the redirect problem. Delete it and retry
with `-L`.

The server does **not** support resuming, so an interrupted download has to
start again from zero.

CIFAR-10 downloads automatically on first run (~170 MB).

Training uses the Apple GPU via PyTorch's `mps` backend where available, and
falls back to CUDA or CPU otherwise. No configuration needed.

---

## Project structure

| File | What it holds |
|---|---|
| `data.py` | CIFAR-10 plus the planted shortcut, and the three exam modes |
| `model.py` | A small CNN, and device selection |
| `training.py` | Training loop and the three-exam evaluation |
| `saliency.py` | Occlusion mapping — where the network actually looks |
| `experiments.py` | The four experiments. **Run this.** |
| `viz.py` | All plotting, one shared visual system |
| `test_cleverhans.py` | 14 checks, no framework required |
| `docs/` | Presentation deck (`build_deck.py` rebuilds it; needs Chrome) |
| `figures/`, `results/` | Generated output |

Full run: **45 models, 87 minutes** on an M1 Pro. Tests run in seconds.

---

## Design decisions worth knowing

**The rigged patch is a deterministic lie.** It always names `(true class + 1)`,
never a random wrong class. This makes "did the model answer what the patch
claimed" unambiguous — with a random wrong class you could not separate patch
following from ordinary confusion.

**Shortcut assignment is fixed per image, not resampled each epoch.** A patch
re-rolled every epoch would average out to noise across training, which is a
different experiment. Here an image's shortcut is a fixed property of that
image, exactly as a real confound would be.

**Reliability 0 means the patch is uniform random**, so it matches the truth 1
time in 10 by coincidence. `honesty_rate()` reports the true figure rather than
the dial setting, and the tests assert the difference.

**The classifier flattens rather than average-pools.** Average pooling discards
position, which would make a corner patch artificially hard to exploit — and the
question is whether a network *takes* an available shortcut, not whether it can
overcome an architecture built to hide one.

**Occlusion, not Grad-CAM.** Gradient methods are faster and prettier but answer
a subtly different question and need calculus to explain. Occlusion answers the
question a person actually asks: *cover this bit — does it still know?*

---

## Limitations

* **Occlusion maps are evidence, not proof.** They can mislead when a network
  uses several redundant cues, since covering one leaves the others. The rigged
  exam is the hard evidence here; the maps illustrate a conclusion already
  established.
* **One shortcut, one dataset, one architecture.** The shortcut is a coloured
  corner patch on CIFAR-10. Real confounds are subtler and the effect size
  would differ.
* **Three seeds** is enough to show an effect is not luck, not enough for a
  significance test.

---

## References

1. Geirhos, R. et al. (2020). "Shortcut Learning in Deep Neural Networks."
   *Nature Machine Intelligence* 2, 665–673.
2. Zeiler, M. D. & Fergus, R. (2014). "Visualizing and Understanding
   Convolutional Networks." *ECCV* — the occlusion method used here.
3. Zech, J. R. et al. (2018). "Variable generalization performance of a deep
   learning model to detect pneumonia in chest radiographs." *PLOS Medicine* —
   the hospital-scanner confound.
4. Pfungst, O. (1911). *Clever Hans (The Horse of Mr. von Osten)*.
