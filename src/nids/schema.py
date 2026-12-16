"""Request and response schema of the prediction API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, create_model

from nids.clean import NON_NEGATIVE

MAX_FLOWS = 1000

# Model inputs in training order. The API refuses to start if the model expects other columns.
FEATURES = [
    "Destination Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Fwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
]


def _field(name: str) -> tuple:
    if name == "Destination Port":
        return int, Field(alias=name, ge=0, le=65535)
    minimum = {"ge": 0} if name in NON_NEGATIVE else {}
    return float, Field(alias=name, allow_inf_nan=False, **minimum)


# One required field per feature. The real names contain spaces and slashes, so they are aliases.
Flow = create_model(
    "Flow",
    __config__=ConfigDict(extra="forbid"),
    **{f"f{i}": _field(name) for i, name in enumerate(FEATURES)},
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    flows: Annotated[list[Flow], Field(min_length=1, max_length=MAX_FLOWS)]


class Prediction(BaseModel):
    label: str
    is_attack: bool
    confidence: float


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model: str
    classes: list[str]
