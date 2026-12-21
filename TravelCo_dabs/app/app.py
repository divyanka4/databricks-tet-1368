"""TravelCo Task 12 - Travel & Hospitality Intelligence Assistant chat app (Streamlit).

Reads the serving endpoint name from app config (app.yaml env), authenticates as the
app's service principal (platform-injected credentials) - no tokens in code.
Assumptions: endpoint name travelco-assistant-divyapal; the model returns a metadata
block (agents / tools / sources by evidence type / errors) alongside the answer.
"""
import os
import streamlit as st
from databricks.sdk import WorkspaceClient

ENDPOINT = os.environ["TRAVELCO_ENDPOINT_NAME"]   # from app.yaml - not hard-coded
w = WorkspaceClient()                             # app service principal

st.set_page_config(page_title="TravelCo Assistant", page_icon="\U0001f9ed", layout="centered")
st.title("Travel & Hospitality Intelligence Assistant")
st.caption("Ask about bookings, payments, policies, destinations - or request an action.")


with st.sidebar:                                   # endpoint health at a glance
    st.subheader("Status")
    try:
        ep = w.serving_endpoints.get(ENDPOINT)
        st.write("Endpoint:", ENDPOINT)
        st.write("State:", ep.state.ready if ep.state else "unknown")
    except Exception as e:
        st.error(f"Endpoint unreachable: {str(e)[:200]}")


def _friendly(e: Exception) -> str:
    # clear status messages for the failure modes the paper calls out
    m = str(e).lower()
    if "timed out" in m or "timeout" in m:
        return "The endpoint timed out. Please retry in a moment."
    if "not_found" in m or "404" in m:
        return "The serving endpoint is unavailable (not found)."
    if "429" in m or "rate limit" in m or "quota" in m:
        return "The endpoint is rate limited. Please retry shortly."
    if "permission" in m or "privilege" in m:
        return "The app is not authorised to call this endpoint (missing CAN_QUERY)."
    return f"The assistant is unavailable: {str(e)[:300]}"


def ask(question: str):
    # raw JSON round-trip keeps the model's metadata block; SDK auth, no tokens in code
    return w.api_client.do("POST", f"/api/2.0/serving-endpoints/{ENDPOINT}/invocations",
                           body={"messages": [{"role": "user", "content": question}]})


def render_meta(md: dict):
    if not md:
        return
    agents, tools = md.get("agents") or [], md.get("tools") or []
    sources, errors = md.get("sources") or {}, md.get("errors") or []
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Agents used**")
        st.write(", ".join(agents) if agents else "_none_")
    with c2:
        st.markdown("**Tools used**")
        st.write(", ".join(f"{t.get('tool', '?')} ({t.get('status')})" if t.get("status")
                           else str(t.get("tool", "?")) for t in tools) or "_none_")
    st.markdown("**Sources (grouped by evidence type)**")
    if sources:
        for tag, items in sources.items():
            st.write(f"- **{tag}**: " + ", ".join(items))
    else:
        st.write("_none_")
    if errors:
        st.warning("Issues: " + "; ".join(str(e) for e in errors))


if "hist" not in st.session_state:
    st.session_state.hist = []

for turn in st.session_state.hist:                 # replay conversation
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("err"):
            st.error(turn["err"])
        if turn.get("meta"):
            render_meta(turn["meta"])

q = st.chat_input("e.g. Summarise booking 398 for customer 27")
if q:
    st.session_state.hist.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Assistant is working..."):
                r = ask(q)
            answer = ((r.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            md = r.get("metadata") or {}
            if not answer:
                st.warning("The endpoint returned an empty answer.")
            st.markdown(answer or "_(empty)_")
            render_meta(md)
            st.session_state.hist.append({"role": "assistant", "content": answer or "_(empty)_", "meta": md})
        except Exception as e:
            err = _friendly(e)
            st.error(err)                          # clear status/error message
            st.session_state.hist.append({"role": "assistant", "content": "_(unavailable)_", "err": err})
