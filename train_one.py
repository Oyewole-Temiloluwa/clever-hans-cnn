"""
Train a single model, with settings you choose.

`experiments.py` runs the whole study -- 45 models, about 90 minutes. This runs
exactly one, so you can watch the effect happen for yourself in a couple of
minutes and try your own ideas.

Examples
--------
    python train_one.py                       a perfectly reliable shortcut
    python train_one.py --clean               no shortcut at all (the control)
    python train_one.py --reliability 0.9     shortcut lies 10% of the time
    python train_one.py --patch-size 1        shortcut is a single pixel
    python train_one.py --scramble            patch present but randomised
    python train_one.py --epochs 2            quick, for impatient people

What the output means
---------------------
    clean    the patch is removed      -> did it learn the real objects?
    honest   the patch tells the truth -> how it scores with the cheat available
    rigged   the patch lies            -> the decisive test

If "follows patch" is high on the rigged exam, the model is reading the patch
rather than the picture.
"""

from __future__ import annotations

import argparse

from model import get_device
from training import shortcut_reliance, train_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train one CNN, with or without a planted shortcut.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reliability", type=float, default=1.0,
                        help="how often the patch tells the truth (0.0 to 1.0)")
    parser.add_argument("--clean", action="store_true",
                        help="train with no patch at all (the control)")
    parser.add_argument("--scramble", action="store_true",
                        help="keep the patch but randomise it, so it cannot be used")
    parser.add_argument("--patch-size", type=int, default=4,
                        help="patch side length in pixels, on a 32x32 image")
    parser.add_argument("--epochs", type=int, default=12,
                        help="passes over the training set (~13 seconds each)")
    parser.add_argument("--seed", type=int, default=0,
                        help="random seed, for reproducibility")
    args = parser.parse_args()

    device = get_device()
    if args.clean:
        description = "no patch at all (control)"
    elif args.scramble:
        description = f"{args.patch_size}x{args.patch_size} patch, randomised each time"
    else:
        description = (f"{args.patch_size}x{args.patch_size} patch, honest "
                       f"{args.reliability:.0%} of the time")

    print(f"\nTraining on {device}  ·  {args.epochs} epochs  ·  seed {args.seed}")
    print(f"Shortcut: {description}")
    print(f"Roughly {args.epochs * 13 // 60}m {args.epochs * 13 % 60}s. "
          f"Nothing prints until each 5th epoch -- this is normal.\n")

    _, results = train_model(
        reliability=args.reliability,
        clean_training=args.clean,
        randomise_patch=args.scramble,
        patch_size=args.patch_size,
        epochs=args.epochs,
        seed=args.seed,
        device=device,
        verbose=True,
    )

    print(f"\nFinished in {results['seconds']:.0f} seconds.\n")
    print(f"  {'exam':<8} {'accuracy':>10}  {'follows patch':>14}")
    print("  " + "-" * 36)
    for exam in ("clean", "honest", "rigged"):
        following = results[exam]["patch_following"]
        shown = "—" if following != following else f"{following:.1%}"    # NaN check
        print(f"  {exam:<8} {results[exam]['accuracy']:>9.1%}  {shown:>14}")

    print(f"\n  Patch was honest for {results['train_honesty']:.1%} of training images.")

    reliance = shortcut_reliance(results)
    print(f"  Shortcut reliance: {reliance:+.1%}  "
          f"(accuracy lost when the patch is taken away)\n")

    if results["rigged"]["patch_following"] > 0.5:
        print("  >> This model is reading the patch, not the picture.\n")
    elif results["clean"]["accuracy"] > 0.6:
        print("  >> This model genuinely learned the objects.\n")


if __name__ == "__main__":
    main()
