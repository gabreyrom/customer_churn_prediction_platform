import streamlit as st

st.set_page_config(page_title="Customer Lifecycle", layout="wide")
# Streamlit forgets a widget's value when a page without that widget is shown. Writing the shared observation date
# and threshold back on every run keeps them while the user visits Home or Model Analysis.
for key in ("as_of", "threshold"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
# Layout rules the theme cannot set: content capped at 1440 px and centred; the top navigation on the same left edge
# as the content, with a hairline under the bar and a 2px bar under the current page; readable notes (15 px, 6.9:1).
# Text takes the full width of its own component (card, callout, column). Links on Info look like links.
st.html("""<style>
:root { --edge: calc(max(0px, (100vw - 1440px) / 2) + 80px); }
[data-testid="stMainBlockContainer"] { max-width: 1440px; margin: 0 auto; padding-top: 5rem; padding-bottom: 6rem; }
[data-testid="stHeader"] { border-bottom: 1px solid #D5DDD9; }
[data-testid="stTopNav"] { margin-left: calc(var(--edge) - 16px); }
[data-testid="stTopNavLinkContainer"] { margin-right: 1.75rem; }
[data-testid="stTopNavLink"] { padding: 0.45rem 0 !important; border-radius: 0 !important; background: transparent !important;
    border-bottom: 2px solid transparent; }
[data-testid="stTopNavLink"]:hover { border-bottom-color: #CAD4CF; }
[data-testid="stTopNavLink"][aria-current="page"] { border-bottom-color: #176D60; }
[data-testid="stTopNavLink"] span { font-size: 1rem; font-weight: 600; color: #172A2F; }
[data-testid="stCaptionContainer"] { font-size: 0.9375rem; line-height: 1.55; color: #4A5A5E; opacity: 1; }
[data-testid="stCaptionContainer"] p { color: inherit; }
[data-testid="stMetricLabel"] p { font-size: 0.9375rem; color: #4A5A5E; }
hr { margin: 2.5rem 0 1.5rem !important; }
.st-key-ask hr { margin: 1rem 0 0.75rem !important; }
[data-testid="stTab"] p { font-size: 1rem; font-weight: 600; }
[data-testid="stTabs"] [role="tabpanel"] { padding-top: 0.75rem; }
[class*="st-key-infolink"] [data-testid="stPageLink"] a p { color: #176D60; font-weight: 600; text-decoration: underline;
    text-decoration-thickness: 1px; text-underline-offset: 3px; }
[class*="st-key-infolink"] [data-testid="stPageLink"] a:hover p { text-decoration-thickness: 2px; }
[class*="st-key-infolink"] [data-testid="stPageLink"] a span { color: #176D60; }
</style>""")
st.navigation([
    st.Page("app_pages/main_page.py", title="Home", default=True),
    st.Page("app_pages/analytics_page.py", title="Customer Analytics"),
    st.Page("app_pages/model_page.py", title="Model Analysis"),
    st.Page("app_pages/info_page.py", title="Info"),
], position="top").run()
