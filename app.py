import time
import numpy as np
import pandas as pd
import streamlit as st

from simulator import Simulator, config, SCENARIOS
from prediction import train_and_evaluate
from schedulers import FIFO, StaticPriority, GreedyUtility, PredictionOnly
from ppo import PPOScheduler

st.set_page_config(page_title="ASTRA-COMM | Mission Control", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 80% 0%, #172554 0, #0b1224 42%, #070b16 100%); color:#e5edff;}
.block-container {padding-top: 1.5rem; max-width: 1450px;}
[data-testid="stMetric"] {background:rgba(20,34,62,.72); border:1px solid #263b61; padding:16px; border-radius:14px;}
section[data-testid="stSidebar"] {background:#0b1428;}
div.stButton > button {border-radius:10px; font-weight:650;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training link predictor on the project's synthetic traces...")
def get_predictor():
    return train_and_evaluate()

def train_agent(predictor, episodes, seed=42):
    agent = PPOScheduler(seed)
    agent.training = True
    names = list(SCENARIOS)
    curve = []
    for ep in range(episodes):
        sim = Simulator(config(names[ep % len(names)]), 10000 + seed * 1000 + ep)
        curve.append(sim.run(agent, predictor)["weighted_on_time"])
        if ep % 2 == 1:
            agent.update(lr=3e-3 * (1 - 0.8 * ep / episodes))
    agent.training = False
    return agent, curve

st.title("🛰️ ASTRA-COMM")
st.caption("AI-assisted spacecraft-to-Earth communication scheduling · Simulation prototype")

with st.sidebar:
    st.markdown("### Mission controls")
    scenario_label = st.selectbox("Simulation scenario", ["Nominal", "Sparse contact", "High outage", "Low buffer", "Deadline heavy"])
    scenario_key = {"Nominal":"nominal", "Sparse contact":"sparse_contact", "High outage":"high_outage", "Low buffer":"low_buffer", "Deadline heavy":"deadline_heavy"}[scenario_label]
    scheduler_label = st.selectbox("Scheduling policy", ["ASTRA-COMM (PPO)", "Static priority", "Greedy utility", "Prediction-only", "FIFO"])
    seed = st.number_input("Simulation seed", min_value=1, max_value=99999, value=2026, step=1)
    episodes = st.slider("PPO training episodes", 2, 30, 10, 2)
    run = st.button("▶ Run simulation", type="primary", use_container_width=True)
    compare = st.button("⇄ Compare baseline policies", use_container_width=True)
    st.caption("All results are from the local synthetic simulator, not a live spacecraft link.")

# Static values are read from the project's saved experiment output.
summary_path = "results/summary.csv"
try:
    saved = pd.read_csv(summary_path, index_col=0)
except Exception:
    saved = pd.DataFrame()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Spacecraft", "1")
c2.metric("Earth station", "1")
c3.metric("Time step", "60 sec")
c4.metric("Onboard buffer", f"{config(scenario_key)['buffer_mb']} MB")

st.markdown("### Communication environment")
left, right = st.columns([1.25, 1])
with left:
    st.markdown("**Mission link profile**")
    cfg = config(scenario_key)
    profile = pd.DataFrame({"Parameter":["Nominal contact interval", "Contact duration", "Mean data rate", "Propagation delay", "Packet arrivals"],
                            "Configured value":[f"Every {cfg['contact_every']} min", f"{cfg['contact_len']} min", f"{cfg['rate_mbps']} Mbps", f"{cfg['delay_s']} sec", f"{cfg['arrivals_per_h']} packets/hour"]})
    st.dataframe(profile, hide_index=True, use_container_width=True)
with right:
    st.markdown("**System pipeline**")
    st.markdown("1. Contact and outage simulator\n2. ML link usability prediction (5-minute horizon)\n3. Packet utility and deadline assessment\n4. PPO / baseline scheduling policy\n5. Store-and-forward buffer and metrics")

if run:
    with st.spinner("Running the selected policy against the ASTRA-COMM simulator..."):
        predictor, best_model, model_rows, usable_share = get_predictor()
        if scheduler_label == "ASTRA-COMM (PPO)":
            agent, curve = train_agent(predictor, episodes, int(seed))
            policy = agent
        else:
            curve = []
            policy = {"Static priority":StaticPriority(), "Greedy utility":GreedyUtility(), "Prediction-only":PredictionOnly(), "FIFO":FIFO()}[scheduler_label]
        result = Simulator(config(scenario_key), int(seed)).run(policy, predictor)
    st.session_state["last_result"] = result
    st.session_state["last_policy"] = scheduler_label
    st.session_state["last_model"] = best_model
    st.session_state["last_curve"] = curve

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    st.markdown(f"### Latest run · {st.session_state['last_policy']}")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Value-weighted on-time", f"{result['weighted_on_time']:.3f}")
    m2.metric("Packet delivery ratio", f"{result['delivery_ratio']:.3f}")
    m3.metric("Deadline miss rate", f"{result['deadline_miss']:.3f}")
    m4.metric("Mean delivery delay", f"{result['mean_delay_min']:.1f} min")
    a,b,c = st.columns(3)
    a.metric("Buffer overflow packets", f"{result['overflow_pkts']:.0f}")
    b.metric("Link capacity utilisation", f"{result['utilisation']:.1%}")
    c.metric("Useful data", f"{result['useful_mb_per_h']:.1f} MB/hour")
    st.dataframe(pd.DataFrame([{"Metric":k.replace('_',' ').title(),"Result":v} for k,v in result.items()]), hide_index=True, use_container_width=True)
    if st.session_state.get("last_model"):
        st.info(f"Link predictor selected by validation PR-AUC: **{st.session_state['last_model']}**. PPO is trained for {len(st.session_state.get('last_curve', []))} episodes in this run when selected.")

if compare:
    with st.spinner("Comparing all four implemented baseline schedulers on the same synthetic trace..."):
        policies = {"FIFO":FIFO(), "Static priority":StaticPriority(), "Greedy utility":GreedyUtility(), "Prediction-only":PredictionOnly()}
        sim = Simulator(config(scenario_key), int(seed))
        rows = [{"Policy":name, **sim.run(policy)} for name,policy in policies.items()]
        comp = pd.DataFrame(rows).set_index("Policy")
    st.markdown("### Baseline policy comparison")
    st.dataframe(comp.round(3), use_container_width=True)
    st.bar_chart(comp["weighted_on_time"])

st.markdown("---")
st.caption("Research prototype: one spacecraft and one Earth station; synthetic contact/outage traces. No live radio, real spacecraft, or operational Deep Space Network connection.")
