import streamlit as st

from nids import dashboard

metrics = dashboard.load_metrics()
name = st.selectbox(
    "Model",
    list(metrics),
    format_func=dashboard.model_title,
    key="model",
    help="Sorted by macro-F1 on the validation set, the best first.",
    width=360,
)
test = metrics[name]["test"]
benign = test["per_class"]["BENIGN"]["support"]
attacks = sum(c["support"] for c in test["per_class"].values()) - benign

with st.container(horizontal=True):
    st.metric(
        "Attacks found",
        f"{test['attack_recall']:.1%}",
        border=True,
        help=f"Share of {attacks:,} test attacks flagged as any attack, even with the wrong type.",
    )
    st.metric(
        "False alarm rate",
        f"{test['false_alarm_rate']:.2%}",
        border=True,
        help=f"Share of {benign:,} benign test flows flagged as an attack.",
    )
    st.metric(
        "Macro-F1",
        f"{test['macro_f1']:.3f}",
        border=True,
        help="Average F1 over 14 classes. Every class counts the same, however rare it is.",
    )

left, right = st.columns([2, 3])

with left.container(border=True, height="stretch"):
    recall = dashboard.recall_table(test)
    worst = recall.iloc[-1]
    st.markdown("**Recall per class**")
    st.caption("Share of each class that got the right label. Few rows make a recall unreliable.")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": recall},
            "grid": {"left": 8, "right": 48, "top": 8, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}},
            "series": [
                {
                    "type": "bar",
                    "barMaxWidth": 16,
                    "encode": {"x": "Recall", "y": "Class", "tooltip": ["Recall", "Test flows"]},
                    "label": {"show": True, "position": "right", "formatter": "%.3f"},
                }
            ],
        },
        height=560,
        key="recall_chart",
        alt=f"Recall per class, lowest for {worst['Class']} at {worst['Recall']:.0%}",
    )

with right.container(border=True, height="stretch"):
    confusion = dashboard.confusion_table(name)
    classes = list(confusion["True class"].unique())
    wrong = confusion[confusion["True class"] != confusion["Predicted class"]]
    top = wrong.loc[wrong["Flows"].idxmax()]
    category = {"type": "category", "data": classes, "axisTick": {"show": False}}
    st.markdown("**Where each class ends up**")
    st.caption("Rows are true classes, columns are predictions. Hover a cell for the flow count.")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": confusion},
            "grid": {"left": 8, "right": 8, "top": 8, "bottom": 56, "containLabel": True},
            "xAxis": category | {"axisLabel": {"rotate": 60, "interval": 0}},
            "yAxis": category | {"inverse": True, "axisLabel": {"interval": 0}},
            "visualMap": {
                "min": 0,
                "max": 100,
                "dimension": 2,
                "orient": "horizontal",
                "left": "center",
                "bottom": 0,
                "text": ["100% of true class", "0%"],
            },
            "series": [
                {
                    "type": "heatmap",
                    "encode": {
                        "x": "Predicted class",
                        "y": "True class",
                        "value": "Share of true class, %",
                        "tooltip": list(confusion.columns),
                    },
                }
            ],
        },
        height=560,
        key="confusion_chart",
        alt=f"Most frequent mistake: {top['Flows']} {top['True class']} flows "
        f"labelled {top['Predicted class']}",
    )

st.subheader("All models", anchor=False)
st.caption(
    "The model was chosen on validation macro-F1. The best model scores lower on test mainly "
    "because of Bot: its F1 falls from 0.82 to 0, as the botnet changed its behaviour."
)
table = dashboard.model_table(metrics)
table[["Attack recall", "False alarm rate"]] *= 100
scores = {c: st.column_config.NumberColumn(format="%.3f") for c in table.columns if "F1" in c}
percent = st.column_config.NumberColumn(format="%.2f%%")
st.dataframe(
    table,
    hide_index=True,
    column_config=scores | {"Attack recall": percent, "False alarm rate": percent},
    alt="Validation and test scores of every model, the best on validation first",
)
