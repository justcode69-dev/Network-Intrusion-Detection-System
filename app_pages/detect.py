import streamlit as st

from nids import dashboard
from nids.evaluate import BENIGN
from nids.sample import SAMPLE_PATH
from nids.serving import load_model, model_path


@st.cache_resource(show_spinner="Loading the model", max_entries=1)
def get_model(path, modified: float):
    """`modified` is only part of the cache key: a retrained model is loaded again."""
    return load_model(path)


path = model_path()
if not path.exists():
    st.error(
        "Train the model first: `python -m nids.train_xgboost`. The README lists all steps.",
        title="No trained model found",
        icon=":material/error:",
    )
    st.stop()
model = get_model(path, path.stat().st_mtime)

source = st.segmented_control(
    "Flows", ["Sample flows", "Upload a CSV"], default="Sample flows", required=True, key="source"
)
if source == "Sample flows":
    st.caption(
        "Up to 20 test flows of every class. This is not a realistic mix: real traffic is mostly "
        "benign. See Model results for the scores on the whole test set."
    )
    file = SAMPLE_PATH
else:
    file = st.file_uploader(
        "CSV with one flow per row",
        type="csv",
        key="upload",
        max_upload_size=50,
        help=f"Needs the 66 features as columns and at most {dashboard.MAX_ROWS:,} rows. "
        "Add a Label column to compare with the truth.",
    )
    if file is None:
        st.download_button(
            "Download an example file",
            SAMPLE_PATH.read_bytes(),
            file_name="sample_flows.csv",
            mime="text/csv",
            icon=":material/download:",
        )
        st.stop()

try:
    flows = dashboard.read_flows(file)
except ValueError as error:
    st.error(str(error), title="This file cannot be used", icon=":material/error:")
    st.stop()
result = dashboard.classify(model, flows)
flagged = result["Prediction"] != BENIGN

with st.container(horizontal=True):
    st.metric("Flows", f"{len(result):,}", border=True)
    st.metric("Flagged as attack", f"{flagged.sum():,}", border=True)
    if "True label" in result:
        attacks, found, false_alarms = dashboard.detection_counts(result)
        st.metric("Attacks found", f"{found:,} of {attacks:,}", border=True)
        st.metric("False alarms", f"{false_alarms:,} of {len(result) - attacks:,}", border=True)

left, right = st.columns([3, 2])

with left.container(border=True, height="stretch"):
    st.markdown("**Flows**")
    views = {"All": slice(None), "Flagged": flagged}
    if "True label" in result:
        views["Wrong label"] = ~result["Correct"]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        view = st.segmented_control("Show", list(views), default="All", required=True, key="view")
        st.download_button(
            "Download predictions",
            result.to_csv(index=False),
            file_name="predictions.csv",
            mime="text/csv",
            icon=":material/download:",
        )
    st.dataframe(
        result[views[view]],
        hide_index=True,
        height=380,
        column_config={
            "Destination port": st.column_config.NumberColumn(format="%d"),
            "Model score": st.column_config.NumberColumn(format="%.3f"),
        },
        alt="Prediction and model score of each flow",
    )
    st.caption("The model score is not a calibrated probability.")

with right.container(border=True, height="stretch"):
    st.markdown("**Why this prediction?**")
    number = st.number_input(
        "Flow number",
        min_value=1,
        max_value=len(result),
        value=int(flagged.idxmax()) + 1,
        key="flow",
        help="The number in the first column of the table.",
        width=160,
    )
    chosen = result.iloc[number - 1]
    truth = f", true label **{chosen['True label']}**" if "True label" in result else ""
    st.markdown(f"Predicted **{chosen['Prediction']}**{truth}")
    reasons = dashboard.explain_flow(model, flows.iloc[[number - 1]])
    reasons["For"] = reasons["Contribution"].clip(lower=0)
    reasons["Against"] = reasons["Contribution"].clip(upper=0)
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "item"},
            "dataset": {"source": reasons},
            "grid": {"left": 8, "right": 16, "top": 36, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "value"},
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisTick": {"show": False},
                "axisLine": {"onZero": False},
            },
            "series": [
                {
                    "type": "bar",
                    "stack": "shap",
                    "barMaxWidth": 16,
                    "name": f"{side} this prediction",
                    "encode": {"x": side, "y": "Feature", "tooltip": ["Contribution", "Value"]},
                }
                for side in ["For", "Against"]
            ],
        },
        height=320,
        key="reasons_chart",
        alt=f"{reasons['Feature'][0]} influenced this prediction the most",
    )
    st.caption("SHAP contributions in log-odds: the 8 features that moved the score the most.")
