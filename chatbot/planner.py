"""Optional text-only tool selection. Local code validates and executes calls."""
import json
import os
from urllib.parse import quote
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


DEFAULTS = {"Gemini": "gemini-3.6-flash", "OpenAI": "gpt-4.1-mini"}


def model_id(provider):
    return os.getenv(provider.upper() + "_MODEL", "").strip() or DEFAULTS[provider]


def post(url, payload, headers):
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    with urlopen(request, timeout=20) as response:
        return json.load(response)


def gemini_call(messages, props):
    model = quote(model_id("Gemini").removeprefix("models/"), safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    schema = {"type": "object", "properties": props}
    declarations = [{"name": name, "description": desc, "parameters": schema}
                    for name, desc in ACTIONS.items()]
    turns = [{"role": "model" if m["role"] == "assistant" else "user",
              "parts": [{"text": m["content"]}]} for m in messages[1:]]
    payload = {
        "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
        "contents": turns,
        "tools": [{"functionDeclarations": declarations}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}
    }
    reply = post(url, payload, {"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()})
    parts = reply["candidates"][0]["content"]["parts"]
    call, = [part["functionCall"] for part in parts if "functionCall" in part]
    return call["name"], call.get("args", {})


def openai_call(messages, props):
    schema = {"type": "object", "properties": props, "additionalProperties": False}
    tools = [{"type": "function", "function": {"name": k, "description": v, "parameters": schema}}
             for k, v in ACTIONS.items()]
    payload = {"model": model_id("OpenAI"), "messages": messages, "tools": tools,
               "tool_choice": "required", "parallel_tool_calls": False, "store": False}
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()}
    reply = post("https://api.openai.com/v1/chat/completions", payload, headers)
    call, = reply["choices"][0]["message"]["tool_calls"]
    function = call["function"]
    return function["name"], json.loads(function["arguments"])


def choose(message, history, models, classes, metrics, context, provider="OpenAI"):
    props = {
        "models": {"type": "array", "items": {"type": "string", "enum": models}},
        "metric": {"type": "string", "enum": metrics},
        "label": {"type": "string", "enum": classes},
        "seed": {"type": "integer"},
        "count": {"type": "integer"}
    }
    messages = [{"role": "system", "content": SYSTEM + "\nCurrent selection: " + json.dumps(context)}]
    for item in history[-6:]:
        if item["role"] in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"][:700]})
    messages.append({"role": "user", "content": message})
    router = {"OpenAI": openai_call, "Gemini": gemini_call}[provider]
    action, args = router(messages, props)
    if action not in ACTIONS or not isinstance(args, dict) or not set(args) <= props.keys():
        raise ValueError("Unsupported tool request")
    names = args.get("models", [])
    if not isinstance(names, list) or any(n not in models for n in names):
        raise ValueError("Unknown model")
    if args.get("metric") not in metrics + [None] or args.get("label") not in classes + [None]:
        raise ValueError("Invalid metric or class")
    for key, low, high in [("count", 1, 8), ("seed", 0, 2147483647)]:
        if key in args and (type(args[key]) is not int or not low <= args[key] <= high):
            raise ValueError("Invalid sampling parameters")
    return action, args
