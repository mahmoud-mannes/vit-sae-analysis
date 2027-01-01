"""W7 spatial sufficiency: per-feature and row–column pair probes."""
from experiments.rope.w7_spatial_probe_runner import run


def run_model(model, resolution=224, sae_configs=None, number_images=1000, pilot=False,
              pilot_images=100, **kwargs):
    """Run spatial sufficiency with refitted and intact-trained linear probes."""
    return run("sufficiency", model, resolution=resolution, sae_configs=sae_configs,
               number_images=number_images, pilot=pilot, pilot_images=pilot_images, **kwargs)


def run_models(models=None, **kwargs):
    from experiments.rope.w7_controls_ape import MODELS
    return {model: run_model(model, **kwargs) for model in (models or tuple(MODELS))}


if __name__ == "__main__":
    import argparse
    from experiments.rope.w7_controls_ape import MODELS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["supervised"])
    parser.add_argument("--number-images", type=int, default=1000)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-images", type=int, default=100)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    run_models(args.models, number_images=args.number_images, pilot=args.pilot,
               pilot_images=args.pilot_images, output_dir=args.output_dir)
