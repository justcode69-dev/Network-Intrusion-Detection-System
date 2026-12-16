"""Dashboard. Run with: streamlit run streamlit_app.py"""

import streamlit as st

st.set_page_config(layout="wide")

page = st.navigation(
    [
        st.Page(
            "app_pages/results.py",
            title="Model results",
            icon=":material/monitoring:",
            help="How well each model finds attacks in the test set, per class and overall.",
        ),
        st.Page(
            "app_pages/detect.py",
            title="Detect attacks",
            icon=":material/security:",
            help="Classify sample flows or your own CSV, and see why a flow was flagged.",
        ),
        st.Page(
            "app_pages/drift.py",
            title="Traffic drift",
            icon=":material/compare_arrows:",
            help="Which ports carry traffic that no longer looks like the training data.",
        ),
    ],
    position="top",
)
st.title(page.title, anchor=False)
page.run()
