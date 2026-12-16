from nids.config import ROOT


def read_pins(name: str) -> dict[str, str]:
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return dict(line.split("==") for line in lines if "==" in line and not line.startswith("#"))


def test_serving_uses_the_versions_the_model_was_trained_with():
    serve, train = read_pins("requirements-serve.txt"), read_pins("requirements.txt")
    serve["xgboost"] = serve.pop("xgboost-cpu")
    assert serve == {name: train[name] for name in serve}
