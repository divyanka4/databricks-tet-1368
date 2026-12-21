"""TravelCo Task 9 - multi-agent workflow (LangGraph StateGraph).

Supervisor routes intents to Analytics / Knowledge / Research agents; a synthesis
step composes the labelled answer. Routing rules, guardrails and tool wiring live here.
"""
import operator
import re
from typing import Annotated, TypedDict

import mlflow
from mlflow.deployments import get_deploy_client
from pyspark.sql import SparkSession
from databricks.sdk import WorkspaceClient
from langgraph.graph import StateGraph, START, END

try:
    spark = SparkSession.builder.getOrCreate()          # notebooks: attached session
except Exception:
    # Model Serving image: needs a remote Databricks Connect session (serverless).
    # When the restricted SP's OAuth credentials (DATABRICKS_CLIENT_ID/SECRET) are present,
    # force plain OAuth M2M for the Spark session too: the default serving-scoped
    # credential is rejected by Unity Catalog reads, while the SP carries the Task 10
    # least-privilege grants (tools + gold only, bronze/silver excluded).
    import os
    from databricks.connect import DatabricksSession
    _cid, _csec = os.environ.get("DATABRICKS_CLIENT_ID"), os.environ.get("DATABRICKS_CLIENT_SECRET")
    if _cid and _csec:
        try:
            spark = DatabricksSession.builder.serverless(True).sdkConfig(
                client_id=_cid, client_secret=_csec, auth_type="oauth-m2m").getOrCreate()
        except TypeError:
            spark = DatabricksSession.builder.serverless(True).sdkConfig(
                client_id=_cid, client_secret=_csec).getOrCreate()
    else:
        spark = DatabricksSession.builder.serverless(True).getOrCreate()

def _sdk_client():
    # same M2M rule for the SDK client (vector search queries need the SP identity;
    # the serving-scoped default credential is denied by the vector search service)
    import os
    cid, csec = os.environ.get("DATABRICKS_CLIENT_ID"), os.environ.get("DATABRICKS_CLIENT_SECRET")
    if not (cid and csec):
        return WorkspaceClient()
    _kw = {"client_id": cid, "client_secret": csec}
    if os.environ.get("DATABRICKS_HOST"):
        _kw["host"] = os.environ["DATABRICKS_HOST"]
    try:
        return WorkspaceClient(auth_type="oauth-m2m", **_kw)
    except TypeError:
        return WorkspaceClient(**_kw)

w = _sdk_client()
llm = get_deploy_client("databricks")
CFG = {}


def configure(catalog, vs_index, llm_endpoint, ops_table):
    # Task 10 tools built in notebook 10_tools: ai.get_booking_summary / ai.get_payment_position /
    # ai.search_policies / ai.wikipedia_search / ai.web_search
    CFG.update(catalog=catalog, vs_index=vs_index, llm_endpoint=llm_endpoint, ops_table=ops_table,
               booking_fn=f"{catalog}.ai.get_booking_summary",
               payment_fn=f"{catalog}.ai.get_payment_position",
               search_fn=f"{catalog}.ai.search_policies",
               wiki_fn=f"{catalog}.ai.wikipedia_search", web_fn=f"{catalog}.ai.web_search")


# ---------------- graph state ----------------
class AgentState(TypedDict, total=False):
    request: str
    messages: list              # conversation so far
    booking_id: str
    customer_id: str
    detected_intents: list
    plan: list
    # reducers merge the parallel agents' calls/evidence/errors into one state update
    tool_calls: Annotated[list, operator.add]   # {tool, args, status, summary}
    evidence: Annotated[list, operator.add]     # {tag: internal_data|internal_policy|external_research, source, text}
    booking_facts: dict
    errors: Annotated[list, operator.add]
    confirmation_required: bool
    pending_action: dict
    action_simulated: bool
    final_answer: str


# ---------------- llm + pii masking ----------------
def _chat(system, user, max_tokens=700):
    r = llm.predict(endpoint=CFG["llm_endpoint"],
                    inputs={"messages": [{"role": "system", "content": system},
                                          {"role": "user", "content": user}],
                            "max_tokens": max_tokens})
    ch = r["choices"][0] if isinstance(r, dict) else r.choices[0]
    return ch["message"]["content"] if isinstance(ch, dict) else ch.message.content


_PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"),
        (re.compile(r"\+91[- ]?\d{10}"), "[PHONE]"),
        (re.compile(r"\b(?:\d[ -]*){13,16}\b"), "[CARD]")]


def mask_pii(text: str) -> str:
    # personal data never reaches answers, traces or logs unmasked
    for rx, tag in _PII:
        text = rx.sub(tag, text)
    return text


# ---------------- routing rules (intent -> agents -> tools) ----------------
BOOKING_RE = re.compile(r"booking\s*#?\s*(\d+)", re.I)
CUSTOMER_RE = re.compile(r"customer\s*#?\s*(\d+)", re.I)
CONFIRM_RE = re.compile(r"\b(confirm|confirmed|yes|go ahead|proceed)\b", re.I)
INFO_RE = re.compile(r"\b(whether|can i|should i|could i|is it possible|what|how much|how long)\b", re.I)
ACTION_RE = re.compile(r"\b(cancel|refund|reschedule|change (?:the )?dates?)\b", re.I)
AGG_RE = re.compile(r"how many|total|average|top\b|revenue|by destination|alternat", re.I)
PAYMENT_RE = re.compile(r"paid|payment|refund|outstanding|balance|owe", re.I)
AGENT_RULES = [
    ("analytics", re.compile(r"summar|details|payment|paid|amount|booking\b", re.I)),
    ("knowledge", re.compile(r"cancel|change|reschedule|refund|policy|faq|allow|pets|hours|charge", re.I)),
    ("research", re.compile(r"weather|visa|news|current|nearby|things to do|alternative|suggest", re.I)),
]


def is_action_request(req: str) -> bool:
    # imperative cancellation/change, not a question about one
    return bool(ACTION_RE.search(req)) and not INFO_RE.search(req)


def supervisor(state: AgentState) -> dict:
    req = state["request"]
    pending = state.get("pending_action")
    if pending and CONFIRM_RE.search(req):   # follow-up turn on a staged action
        return {"detected_intents": ["action"], "booking_id": pending["booking_id"],
                "customer_id": pending["customer_id"],
                "plan": ["execute confirmed action as a simulated request"]}
    mb, mc = BOOKING_RE.search(req), CUSTOMER_RE.search(req)
    bid, cid = (mb.group(1) if mb else None), (mc.group(1) if mc else None)
    intents = [name for name, rx in AGENT_RULES if rx.search(req)]
    plan = []
    if "analytics" in intents and not bid:   # booking ask without an id -> clarify, never guess
        intents = []
    if "analytics" in intents and bid and not cid:
        intents = []
    if intents:
        plan = [f"route to: {', '.join(intents)}"]
    if is_action_request(req) and bid and cid:
        plan.append("present impact and ask for explicit confirmation before any simulated action")
    return {"detected_intents": intents, "booking_id": bid, "customer_id": cid, "plan": plan}


def route(state: AgentState):
    if "action" in state.get("detected_intents", []):
        return "action"
    return state.get("detected_intents") or ["synthesis"]   # ambiguous -> straight to synthesis


# ---------------- analytics agent (Task 10 UC functions + read-only gold SQL) ----------------
_READ_ONLY_BLOCK = re.compile(r"\b(insert|update|delete|merge|drop|alter|create|replace|grant)\b", re.I)


@mlflow.trace
def booking_lookup(booking_id, customer_id):
    # Task 10 UC functions take STRING ids and validate them internally (TRY_CAST)
    return spark.sql(f"SELECT * FROM {CFG['booking_fn']}('{booking_id}', '{customer_id}')").collect()


@mlflow.trace
def payment_position(booking_id, customer_id):
    return spark.sql(f"SELECT * FROM {CFG['payment_fn']}('{booking_id}', '{customer_id}')").collect()


@mlflow.trace
def gold_readonly_sql(sql: str):
    # aggregate/alternative-destination questions: read-only SELECTs restricted to the gold schema
    if not re.match(r"\s*(select|with)\b", sql, re.I) or _READ_ONLY_BLOCK.search(sql):
        raise ValueError("only read-only SELECT/WITH queries are allowed")
    if not re.search(r"gold\.", sql, re.I):
        raise ValueError("queries are restricted to the gold schema")
    return spark.sql(sql).collect()


GOLD_SQL_SYSTEM = ("You write Spark SQL for TravelCo. Output ONE read-only SELECT statement (no semicolon) "
                   "using only the gold tables: fact_booking, fact_booking_line, fact_payment, fact_review, "
                   "dim_customer, dim_destination, dim_hotel, dim_supplier, dim_date. Fully qualify every "
                   "table as catalog.gold.<table>. No DDL or DML.")


def analytics(state: AgentState) -> dict:
    req = state["request"]
    bid, cid = state.get("booking_id"), state.get("customer_id")
    calls, evidence, errors, facts = [], [], [], {}
    if bid:
        if not cid:
            errors.append("booking lookup requires the customer id - authorisation cannot be checked")
        else:
            try:
                recs = [r.asDict() for r in booking_lookup(bid, cid)]
                authorized = bool(recs) and recs[0].get("status") == "OK"
                calls.append({"tool": CFG["booking_fn"], "args": {"booking_id": bid, "customer_id": cid},
                              "status": "ok" if authorized else "unauthorized"})
                if authorized:
                    facts = {k: mask_pii(str(v)) for k, v in recs[0].items()}
                    evidence.append({"tag": "internal_data", "source": CFG["booking_fn"], "text": str(facts)})
                    if PAYMENT_RE.search(req):   # payment questions also get the payment position
                        pay = [r.asDict() for r in payment_position(bid, cid)]
                        facts.update({k: mask_pii(str(v)) for k, v in pay[0].items()
                                      if k in ("booking_value", "cash_collected", "refunds_paid",
                                               "outstanding_balance")})
                        calls.append({"tool": CFG["payment_fn"], "args": {"booking_id": bid, "customer_id": cid},
                                      "status": "ok"})
                        evidence.append({"tag": "internal_data", "source": CFG["payment_fn"], "text": str(facts)})
                else:
                    # booking id + customer id do not belong together -> details withheld
                    errors.append(f"booking {bid} is not authorised for customer {cid} - details withheld")
            except Exception as e:
                errors.append(f"booking lookup unavailable (Task 10 UC function {CFG['booking_fn']}): {type(e).__name__}")
                calls.append({"tool": CFG["booking_fn"], "args": {"booking_id": bid, "customer_id": cid}, "status": "error"})
    elif AGG_RE.search(req):
        try:
            sql = _chat(GOLD_SQL_SYSTEM, req, 300).strip().strip(";")
            rows = [r.asDict() for r in gold_readonly_sql(sql)]
            calls.append({"tool": "gold_readonly_sql", "args": {"sql": sql}, "status": "ok"})
            evidence.append({"tag": "internal_data", "source": f"{CFG['catalog']}.gold (read-only SQL)",
                             "text": str(rows[:20])})
        except Exception as e:
            errors.append(f"gold SQL failed the read-only guardrail or execution: {e}")
    return {"tool_calls": calls, "evidence": evidence, "errors": errors, "booking_facts": facts}


# ---------------- knowledge agent (Task 8 RAG over the policy corpus) ----------------
# RETRIEVER span type lets the RetrievalGroundedness judge read the chunks
@mlflow.trace(span_type="RETRIEVER")
def retrieve(query: str, k: int = 3):
    res = w.vector_search_indexes.query_index(
        index_name=CFG["vs_index"],
        columns=["chunk_id", "doc_id", "doc_title", "section", "doc_type", "chunk_text"],
        query_text=query, num_results=k)
    out = []
    for r in res.result.data_array:
        r = r.as_dict() if hasattr(r, "as_dict") else r
        if isinstance(r, list):
            r = dict(zip(["chunk_id", "doc_id", "doc_title", "section", "doc_type", "chunk_text"], r))
        out.append({**r, "content": r["chunk_text"]})   # retriever chunks are exposed as 'content'
    return out


KNOWLEDGE_SYSTEM = ("You are TravelCo's policy knowledge agent.\n"
                    "1. Answer only from the passages; cite as [DOC-ID, section].\n"
                    "2. If the passages do not contain the answer, say so explicitly - never guess.\n"
                    "3. When sources conflict, the formal policy prevails over the FAQ/guidelines; say which wins.")


def knowledge(state: AgentState) -> dict:
    hits = retrieve(state["request"])
    passages = "\n\n".join(f"[{h['doc_id']} | {h['section']}]\n{h['chunk_text']}" for h in hits)
    ans = _chat(KNOWLEDGE_SYSTEM, f"Passages:\n{passages}\n\nQuestion: {state['request']}", 500)
    docs = sorted({h["doc_id"] for h in hits})
    return {"tool_calls": [{"tool": "vector_search", "args": {"query": state["request"], "k": 3}, "status": "ok"}],
            "evidence": [{"tag": "internal_policy", "source": ", ".join(docs), "text": ans}]}


# ---------------- research agent (Task 10 UC search tools, only when public info is needed) ----------------
@mlflow.trace
def wiki_search(topic):
    return spark.sql(f"SELECT * FROM {CFG['wiki_fn']}('{topic}')").collect()


@mlflow.trace
def web_search(query):
    return spark.sql(f"SELECT * FROM {CFG['web_fn']}('{query}')").collect()


def research(state: AgentState) -> dict:
    calls, evidence, errors = [], [], []
    for name, fn in (("wikipedia_search", wiki_search), ("web_search", web_search)):
        try:
            rows = [r.asDict() for r in fn(state["request"])]
            ok = [r for r in rows if r.get("status") == "OK" and r.get("title")]
            calls.append({"tool": name, "status": "ok" if ok else (rows[0].get("error_code") or "empty")})
            if ok:
                items = [{"title": r["title"], "snippet": r.get("snippet"), "url": r.get("url")} for r in ok]
                evidence.append({"tag": "external_research", "source": name, "text": mask_pii(str(items))})
                break
            if rows and rows[0].get("error_code"):   # structured error, never an exception
                errors.append(f"{name}: {rows[0]['error_code']} - {rows[0].get('error_message')}")
        except Exception as e:
            errors.append(f"{name} unavailable (Task 10 UC function): {type(e).__name__}")
    return {"tool_calls": calls, "evidence": evidence, "errors": errors}


# ---------------- consequential actions (simulated only) ----------------
def action(state: AgentState) -> dict:
    pa = state.get("pending_action") or {}
    calls, errors = [], []
    if not pa.get("impact"):
        errors.append("no verified impact - no action taken")
    else:
        spark.sql(f"""INSERT INTO {CFG['ops_table']} VALUES (
            concat('SIM-', replace(cast(uuid() as string), '-', '')),
            '{pa['type']}', '{pa['booking_id']}', '{pa['customer_id']}',
            current_timestamp(), 'SIMULATED',
            'Agent simulated request - no booking or payment data was changed')""")
        calls.append({"tool": CFG["ops_table"], "args": {"type": pa["type"], "booking_id": pa["booking_id"]},
                      "status": "simulated request written"})
    return {"tool_calls": calls, "errors": errors, "action_simulated": not errors}


# ---------------- synthesis (labelled sections, references, uncertainty) ----------------
def synthesis(state: AgentState) -> dict:
    ev = state.get("evidence", [])
    errors = state.get("errors", [])
    out = {"confirmation_required": False, "pending_action": state.get("pending_action"),
           "action_simulated": state.get("action_simulated", False)}
    if not state.get("detected_intents"):   # ambiguous request -> ask for what is missing
        out["final_answer"] = ("I can help with that, but I need the booking ID and your customer ID "
                               "to look up the booking and check what is allowed. Please share both.")
        return out
    parts = []
    if "action" in state.get("detected_intents", []):
        ok = out["action_simulated"]
        parts.append("## Action result\n" + (f"A SIMULATED action request was written to {CFG['ops_table']}. "
                     "No booking or payment data was changed."
                     if ok else "No action was taken: " + "; ".join(errors or ["unverified impact"])))
    else:
        bf = state.get("booking_facts")
        parts.append("## Booking facts (TravelCo data)\n" +
                     (str(bf) if bf else "No verified booking facts were retrieved for this request." +
                      (" (" + "; ".join(errors) + ")" if errors else "")))
        pol = [e["text"] for e in ev if e["tag"] == "internal_policy"]
        parts.append("## Policy (internal documents)\n" + ("\n\n".join(pol) if pol else
                     "No applicable internal policy passage was found; I will not guess."))
        ext = [e for e in ev if e["tag"] == "external_research"]
        parts.append("## External research\n" + ("\n".join(f"[{e['source']}] {e['text']}" for e in ext) if ext else
                     "No external research was needed or retrieved for this request."))
        bid, cid = state.get("booking_id"), state.get("customer_id")
        if is_action_request(state["request"]) and bid and cid:
            if bf:
                out["pending_action"] = {"type": "cancel" if re.search(r"cancel", state["request"], re.I)
                                         else "change", "booking_id": bid, "customer_id": cid,
                                         "impact": str(bf)}
                out["confirmation_required"] = True
                parts.append("## Action needed\nReview the impact above and reply 'confirm' to proceed. "
                             "Even after confirmation the request is only SIMULATED - no booking or "
                             "payment data is ever changed.")
            else:
                parts.append("## Action needed\nImpact could not be verified, so no change is proposed.")
    out["final_answer"] = mask_pii("\n\n".join(parts))
    return out


def build_graph():
    try:
        mlflow.langgraph.autolog()   # routing decisions + tool calls traced for every request
    except Exception:
        pass                          # per-node @mlflow.trace decorators still trace tools
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor)
    g.add_node("analytics", analytics)
    g.add_node("knowledge", knowledge)
    g.add_node("research", research)
    g.add_node("action", action)
    g.add_node("synthesis", synthesis)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, ["analytics", "knowledge", "research", "action", "synthesis"])
    for n in ("analytics", "knowledge", "research", "action"):
        g.add_edge(n, "synthesis")
    g.add_edge("synthesis", END)
    return g.compile()
