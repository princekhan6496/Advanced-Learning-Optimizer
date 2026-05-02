import streamlit as st
import tracker
import db
import model
import pandas as pd

# Init DB
db.init_db()

st.set_page_config(
    page_title="Learning Optimizer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- THEME ----------
st.markdown("""
<style>
/* General layout */
.block-container {
    padding-top: 2rem;
}

/* Card styling */
.card {
    background-color: var(--secondary-background-color);
    padding: 16px;
    border-radius: 10px;
    border: 1px solid rgba(200,200,200,0.1);
}

/* Section title */
.section-title {
    font-size: 20px;
    font-weight: 600;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.title("Settings")

theme = st.sidebar.selectbox("Theme", ["Auto", "Light", "Dark"])

if theme == "Dark":
    st.markdown("""
        <style>
        body { background-color: #0e1117; color: white; }
        </style>
    """, unsafe_allow_html=True)

elif theme == "Light":
    st.markdown("""
        <style>
        body { background-color: white; color: black; }
        </style>
    """, unsafe_allow_html=True)

# ---------- HEADER ----------
st.title("Learning Optimizer Dashboard")

# ---------- TRACKING CONTROL ----------
tracking = tracker.is_tracking_active()

col1, col2, col3 = st.columns([2,2,6])

with col1:
    if st.button("Start Tracking", use_container_width=True):
        tracker.start_tracking()
        st.rerun()

with col2:
    if st.button("Stop Tracking", use_container_width=True):
        tracker.stop_tracking()
        st.rerun()

with col3:
    status_text = "ACTIVE" if tracking else "INACTIVE"
    st.markdown(f"**Status:** {status_text}")

st.divider()

# ---------- LAYOUT ----------
left, right = st.columns([2,1])

# ---------- ACTIVITY ----------
with left:
    st.markdown('<div class="section-title">Activity Log</div>', unsafe_allow_html=True)

    activities = db.get_recent_activities(100)

    if activities:
        df = pd.DataFrame(activities)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp", ascending=False)

        st.dataframe(df, use_container_width=True, height=300)
    else:
        st.info("No activity recorded yet.")

# ---------- SUMMARY ----------
with right:
    st.markdown('<div class="section-title">Summary</div>', unsafe_allow_html=True)

    summary = db.get_activity_summary()

    if summary:
        df = pd.DataFrame(summary)

        pivot = df.pivot_table(
            index="topic",
            columns="activity_type",
            values="total_secs",
            fill_value=0
        )

        st.bar_chart(pivot)
    else:
        st.info("No summary data available.")

st.divider()

# ---------- SKILL STATE ----------
st.markdown('<div class="section-title">Skill State</div>', unsafe_allow_html=True)

topic_states = db.get_all_topic_states()

if topic_states:
    data = []
    for ts in topic_states:
        data.append({
            "Topic": ts["topic"],
            "Low": ts["belief_low"],
            "Medium": ts["belief_medium"],
            "High": ts["belief_high"]
        })

    df = pd.DataFrame(data)
    df = df.set_index("Topic")

    st.bar_chart(df)
else:
    st.info("No skill data available.")

st.divider()

# ---------- RECOMMENDATION ----------
st.markdown('<div class="section-title">Recommendation</div>', unsafe_allow_html=True)

if st.button("Generate Recommendation"):
    rec = model.generate_recommendation()

    st.subheader(rec["action_label"])
    st.write(f"Topic: {rec['topic']}")
    st.write(rec["reason"])

    st.caption(f"Score: {rec['ucb_score']:.3f}")