import ast
from pathlib import Path

import nids


def test_training_scripts_define_no_classes():
    """Such a class is pickled as __main__.X, and the saved model loads nowhere else."""
    for script in Path(nids.__file__).parent.glob("train_*.py"):
        tree = ast.parse(script.read_text(encoding="utf-8"))
        assert not [n.name for n in tree.body if isinstance(n, ast.ClassDef)], script.name


def test_saved_parts_live_in_importable_modules():
    from nids.mlp import MLPFlowClassifier
    from nids.models import XGBFlowClassifier, signed_log

    assert signed_log.__module__ == XGBFlowClassifier.__module__ == "nids.models"
    assert MLPFlowClassifier.__module__ == "nids.mlp"
