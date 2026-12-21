"""TravelCo Task 11 - models-from-code wrapper served by Model Serving."""
import mlflow


class TravelAssistant(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        import importlib.util
        import os
        spec = importlib.util.spec_from_file_location("travelco_agent", context.artifacts["agent_code"])
        ta = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ta)
        catalog = os.environ.get("TRAVELCO_CATALOG", "dev")   # set on the endpoint; dev is the fallback
        ta.configure(catalog, f"{catalog}.ai.travelco_policy_index",
                     os.environ.get("TRAVELCO_LLM", "databricks-meta-llama-3-3-70b-instruct"),
                     f"{catalog}.ops.agent_action_requests")
        self.graph = ta.build_graph()

    def predict(self, context, model_input):
        import json, time
        if hasattr(model_input, "iloc"):                       # serving layer passes a DataFrame
            model_input = model_input.iloc[0].to_dict()
        msgs = model_input.get("messages", [])
        if isinstance(msgs, str):                              # JSON string payload
            msgs = json.loads(msgs)
        out = self.graph.invoke({"request": msgs[-1]["content"], "messages": msgs})
        # Task 12: expose agents, tools and sources so the app can display them per response
        md = {"agents": out.get("detected_intents", []),
              "tools": [{"tool": c.get("tool"), "status": c.get("status")}
                        for c in out.get("tool_calls", [])],
              "sources": {}, "errors": out.get("errors", [])}
        for ev in out.get("evidence", []):                     # group sources by evidence type
            tag, src = ev.get("tag"), ev.get("source")
            if src and src not in md["sources"].setdefault(tag, []):
                md["sources"][tag].append(src)
        return {"id": "0", "object": "chat.completion", "created": int(time.time()),
                "model": "travel_assistant", "metadata": md,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": out.get("final_answer", "")}}]}


from mlflow.models import set_model

set_model(TravelAssistant())
