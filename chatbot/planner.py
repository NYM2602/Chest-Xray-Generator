"""Online answers from project data, with optional local experiments."""
import json
import os
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from .prompts import SYSTEM

ACTIONS = {
    "generate_image": "Generate a batch of synthetic images with one model.",
    "run_xai": "Explain generated images from the latest local batch. cGAN and ACGAN use its saved noise vectors."
}


class ToolError(ValueError):
    """Only fixed, user-safe descriptions belong here."""


def failure_reason(error):
    if isinstance(error, HTTPError):
        hint = {400: "request rejected", 401: "check API key", 403: "access denied",
                404: "check model ID", 429: "rate or quota limit"}.get(error.code, "API request failed")
        return f"HTTP {error.code} · {hint}"
    if isinstance(error, TimeoutError):
        return "request timed out"
    if isinstance(error, URLError):
        return "connection failed"
    if isinstance(error, ToolError):
        return str(error)
    if isinstance(error, json.JSONDecodeError):
        return "invalid JSON response or tool arguments"
    return "unexpected response format"


def parameters(action, props):
    field = "sample" if action == "run_xai" else "count"
    return {"type": "object", "properties": {k: props[k] for k in ("models", "label", "seed", field)}}


def text_reply(content):
    if not isinstance(content, str) or not content.strip():
        raise ToolError("No answer returned")
    return "answer", {"content": content.strip()}


DEFAULT_PROVIDER = "OpenAI"
DEFAULTS = {"OpenAI": "gpt-4.1-mini", "Gemini": "gemini-3.6-flash"}


def has_key(provider):
    return bool(os.getenv(f"{provider.upper()}_API_KEY", "").strip())


def model_id(provider):
    return os.getenv(provider.upper() + "_MODEL", "").strip() or DEFAULTS[provider]


def post(url, payload, headers):
    request = Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urlopen(request, timeout=20) as response:
            return json.load(response)
    except HTTPException as exc:
        raise ToolError("Incomplete API response") from exc


def gemini_call(messages, props):
    model = quote(model_id("Gemini").removeprefix("models/"), safe="")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    declarations = [{"name": name, "description": desc, "parameters": parameters(name, props)}
                    for name, desc in ACTIONS.items()]
    turns = [{"role": "model" if m["role"] == "assistant" else "user",
              "parts": [{"text": m["content"]}]} for m in messages[1:]]
    payload = {
        "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
        "contents": turns,
        "tools": [{"functionDeclarations": declarations}],
        "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}
    }
    reply = post(url, payload, {"x-goog-api-key": os.environ["GEMINI_API_KEY"].strip()})
    parts = reply["candidates"][0]["content"]["parts"]
    calls = [part["functionCall"] for part in parts if "functionCall" in part]
    if not calls:
        return text_reply("".join(p.get("text", "") for p in parts if not p.get("thought")))
    if len(calls) != 1:
        raise ToolError("Expected one experiment per message")
    call, = calls
    return call["name"], call.get("args", {})


def openai_call(messages, props):
    tools = [{"type": "function", "function": {"name": k, "description": v,
             "parameters": {**parameters(k, props), "additionalProperties": False}}}
             for k, v in ACTIONS.items()]
    payload = {"model": model_id("OpenAI"), "messages": messages, "tools": tools,
               "tool_choice": "auto", "parallel_tool_calls": False, "store": False}
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"].strip()}
    reply = post("https://api.openai.com/v1/chat/completions", payload, headers)
    message = reply["choices"][0]["message"]
    if not message.get("tool_calls"):
        return text_reply(message.get("content"))
    if len(message["tool_calls"]) != 1:
        raise ToolError("Expected one experiment per message")
    call, = message["tool_calls"]
    function = call["function"]
    return function["name"], json.loads(function["arguments"])


def choose(message, history, facts, context, provider=DEFAULT_PROVIDER):
    models = list(facts["models"])
    classes = facts["classes"]
    props = {
        "models": {"type": "array", "items": {"type": "string", "enum": models}},
        "label": {"type": "string", "enum": classes},
        "seed": {"type": "integer"},
        "count": {"type": "integer"},
        "sample": {"type": "integer", "description": "1-based image number. Omission selects the full cGAN or ACGAN batch, or sample 1 for other models."}
    }
    messages = [{"role": "system", "content": SYSTEM + "\n" + json.dumps({"project": facts, "selection": context})}]
    # Only reuse turns already shared with this provider. Untagged old sessions stay local.
    for item in history[-6:]:
        if item.get("provider") == provider and item["role"] in ("user", "assistant"):
            messages.append({"role": item["role"], "content": item["content"][:700]})
    messages.append({"role": "user", "content": message})
    router = {"OpenAI": openai_call, "Gemini": gemini_call}[provider]
    action, args = router(messages, props)
    if action == "answer":
        return action, args
    if action not in ACTIONS or not isinstance(args, dict) or not set(args) <= parameters(action, props)["properties"].keys():
        raise ToolError("Unsupported tool request")
    if "sample" in args and (type(args["sample"]) is not int or args["sample"] < 1):
        raise ToolError("Invalid XAI sample number")
    names = args.get("models", [])
    if not isinstance(names, list) or len(names) > 1 or any(n not in models for n in names):
        raise ToolError("Unknown model")
    if args.get("label") not in classes + [None]:
        raise ToolError("Invalid class")
    for key, low, high in [("count", 1, 8), ("seed", 0, 2147483647)]:
        if key in args and (type(args[key]) is not int or not low <= args[key] <= high):
            raise ToolError("Invalid sampling parameters")
    return action, args
