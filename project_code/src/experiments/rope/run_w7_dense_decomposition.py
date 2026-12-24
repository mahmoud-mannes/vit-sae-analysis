"""Run W7 dense decomposition across APE models from a shell."""
import argparse
from experiments.rope.w7_dense_decomposition import run_models, w7

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=list(w7.MODELS), default=list(w7.MODELS))
    p.add_argument("--dataset", choices=["pets", "ade20k"], default="pets")
    p.add_argument("--resolution", type=int, choices=[224, 320, 448], default=224)
    p.add_argument("--axis", choices=["both", "row", "column"], default="both")
    p.add_argument("--output-dir")
    p.add_argument("--data-root")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--placement-limit", type=int)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--pilot-images", type=int, default=1000)
    p.add_argument("--latent-stat-images", type=int, default=200)
    p.add_argument("--decomposition-images", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conditions", nargs="+")
    args = p.parse_args()
    options = vars(args)
    models = options.pop("models")
    run_models(models, **options)
