"""Optional text-only tool selection. Local code validates and executes calls."""
import json
import os
from urllib.request import Request, urlopen
from .prompts import SYSTEM

ACTIONS = {
    "get_model_metrics": "Look up recorded scores for one or more models.",
    "compare_models": "Compare models and their scores.",
    "recommend_model": "Rank comparable models by a metric.",
    "explain_model": "Describe a model and its explanation method.",
    "generate_image": "Generate synthetic images, optionally after ranking.",
    "run_xai": "Calculate an explanation on a sample or interpolate GAN vectors.",
    "help": "Describe supported requests."
}


def choose(message, history, models, classes, metrics, context):
    props = {
        "models": {"type": "array", "items": {"type": "string", "enum": models}},
        "metric": {"type": "string", "enum": metrics},
        "label": {"type": "string", "enum": classes},
        "seed": {"type": "integer"},
        "count": {"type": "integer"}
    }
    schema = {"type": "object", "properties": props, "additionalProperties": False}
    tools = [{"type": "function", "function": {"name": k, "description": v, "parameters": schema}}
             for k, v in ACTIONS.items()]
    messages = [{"role": "system", "content": SYSTEM + "\nCurrent selection: " + json.dumps(context)}]
    for item in history[-6:]:
        if item["role"] in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"][:700]})
    messages.append({"role": "user", "content": message})
    payload = {"model": os.getenv("OPENAI_MODEL", "gpt-4.1-mini"), "messages": messages,
               "tools": tools, "tool_choice": "required", "parallel_tool_calls": False, "store": False}
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"}
    request = Request("https://api.openai.com/v1/chat/completions", json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=20) as response:
        call = json.load(response)["choices"][0]["message"]["tool_calls"][0]["function"]
    args = json.loads(call["arguments"])
    if call["name"] not in ACTIONS or not isinstance(args, dict) or not set(args) <= props.keys():
        raise ValueError("Unsupported tool request")
    names = args.get("models", [])
    if not isinstance(names, list) or any(n not in models for n in names):
        raise ValueError("Unknown model")
    if args.get("metric") not in metrics + [None] or args.get("label") not in classes + [None]:
        raise ValueError("Invalid metric or class")
    for key, low, high in [("count", 1, 8), ("seed", 0, 2147483647)]:
        if key in args and (type(args[key]) is not int or not low <= args[key] <= high):
            raise ValueError("Invalid sampling parameters")
    return call["name"], args
