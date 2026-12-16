"""Train a small PyTorch MLP on the same features, splits and metrics as the other models."""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from nids.config import load_config
from nids.mlp import MLPFlowClassifier
from nids.models import WEIGHT_POWER, signed_log
from nids.train_baselines import load_splits, train_and_save, write_results


def build_variants(params: dict, seed: int) -> dict:
    return {
        f"mlp_{weighting}": make_pipeline(
            FunctionTransformer(signed_log, feature_names_out="one-to-one"),
            StandardScaler(),
            MLPFlowClassifier(weighting, seed=seed, **params),
        )
        for weighting in WEIGHT_POWER
    }


def main() -> None:
    cfg = load_config()
    x, y = load_splits()
    for name, model in build_variants(cfg["mlp"], cfg["seed"]).items():
        params = cfg["mlp"] | {"imbalance": name.removeprefix("mlp_")}
        train_and_save(name, model, x, y, params)
        losses = model[-1].loss_history_
        print(f"  train loss: first epoch {losses[0]:.4f}, last epoch {losses[-1]:.4f}")
    print(write_results())


if __name__ == "__main__":
    main()
