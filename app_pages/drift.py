import pandas as pd
import streamlit as st

from nids.config import ROOT, load_config

cfg = load_config()["drift"]
limit = 100 * cfg["feature_share"]
table = pd.read_csv(ROOT / "reports" / "drift.csv")
share = "drifted features, %"
ports = table[table["traffic"] != "all traffic"]
overall = table.set_index("traffic").loc["all traffic", "drift"]
drifted = table.loc[table["drift"] == "YES", "traffic"]

st.markdown(
    "Compares the test traffic with the training traffic, without using labels. "
    f"A feature has drifted if its KS statistic is at least {cfg['ks_threshold']}."
)

with st.container(horizontal=True):
    st.metric("Drift in all traffic", overall.capitalize(), border=True)
    st.metric("Ports with drift", f"{(ports['drift'] == 'YES').sum()} of {len(ports)}", border=True)

with st.container(border=True):
    st.markdown("**Share of features that drifted, %**")
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item"},
            "dataset": {"source": table},
            "grid": {"left": 8, "right": 48, "top": 28, "bottom": 8, "containLabel": True},
            "xAxis": {"type": "value", "max": 100},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}},
            "series": [
                {
                    "type": "bar",
                    "barMaxWidth": 20,
                    "encode": {
                        "x": share,
                        "y": "traffic",
                        "tooltip": [share, "largest KS", "most changed feature", "current rows"],
                    },
                    "label": {"show": True, "position": "right", "formatter": "%.1f"},
                    "markLine": {
                        "symbol": "none",
                        "label": {"formatter": f"Alarm from {limit:.0f}%", "position": "start"},
                        "data": [{"xAxis": limit}],
                    },
                }
            ],
        },
        height=60 + 36 * len(table),
        key="drift_chart",
        alt=f"Above the alarm limit: {', '.join(drifted) or 'nothing'}",
    )

st.markdown(
    "- **Port 8080** carries the botnet traffic that every model missed (0 of 392 flows found). "
    "The check flags it, while the check on all traffic sees nothing: Bot is 0.5% of the flows.\n"
    '- **Port 123** (NTP) is almost only benign. A flag means "look here", not "attack".\n'
    "- The limits were set after looking at this data, so this shows how the check works. It is "
    "not an independent test of it."
)
st.dataframe(table, hide_index=True, alt="Drift check per port, the same data as the chart")
