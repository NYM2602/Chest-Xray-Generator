"""Project assistant with online answers and a rule-based offline fallback."""
import re
from . import planner, tools
from .tools import MODELS, CLASSES, METRICS, NOTE

HELP = """Ask about the seven models, XAI or notebook results. Try **Compare cGAN and ACGAN**,
**Why are CVAE images blurry?**, **Generate 2 COVID images using the lowest FID**, or **Run XAI on sample 2**."""
ALIASES = {"vae": "CVAE", "nade": "CNADE", "ddpm": "Diffusion", **{k.lower(): k for k in MODELS}}


def mentions(text):
    matches = re.findall(r"\b(" + "|".join(ALIASES) + r")\b", text.lower())
    return list(dict.fromkeys(ALIASES[m] for m in matches))


def number(pattern, text, default):
    match = re.search(pattern, text)
    return int(match[1]) if match else default


def ranking_direction(text):
    for direction, pattern in [
        ("highest", r"highest|max(?:imum)?|most diverse"),
        ("lowest", r"lowest|min(?:imum)?|least diverse"),
        ("worst", r"worst|poorest"),
        ("best", r"best"),
    ]:
        if re.search(r"\b(?:" + pattern + r")\b", text):
            return direction
    return None


def local_plan(text):
    names = mentions(text)
    label = next((c for c in CLASSES if c.lower().replace("_", " ") in text.replace("_", " ")), None)
    if "pneumonia" in text:
        label = "Viral Pneumonia"
    metric = next((v for k, v in [("divers", "Diversity"), ("kid std", "KID Std"),
                                  ("kid", "KID Mean"), ("fid", "FID")] if k in text), None)
    args = {"models": names, "label": label, "metric": metric}
    if re.search(r"\brun_xai\b|\b(run|apply|show|compute|visualize|perform|do)\b.*\b(xai|explanation|heatmap|interpolation|attribution)\b|explain (this|the|sample|image)", text):
        return "run_xai", args
    if re.search(r"\b(generate|create|make|produce|draw|sample)\b", text) and not re.search(r"^(why|how|what|which|can i|does)\b", text):
        return "generate_image", args
    if ranking_direction(text) or "recommend" in text:
        return "recommend_model", args
    if len(names) > 1 or re.search(r"\b(compare|difference|versus|vs)\b", text):
        return "compare_models", args
    if re.search(r"which model|should i use", text):
        return "recommend_model", args
    if metric or re.search(r"scores?|metrics?|results?|performance", text):
        return "get_model_metrics", args
    if names or re.search(r"explain|how|why|what about|heatmap|xai|interpolation", text):
        return "explain_model", args
    return "help", args


def respond(message, history, context=None):
    ctx = context or {}
    text = message.strip().lower()
    result = {"content": "", "tools": [], "models": [], "mode": "Local"}
    def answer(body):
        result["content"] = body
        return result

    if re.search(r"diagnos|do i have|does (this|my|the patient) have|treatment|prescrib|interpret my|detect disease", text):
        return answer("I can explain model behavior and synthetic images. I cannot diagnose a person or interpret a clinical scan.")
    if not text or len(text) > 1000:
        return answer(HELP)
    previous = next((item["models"] for item in reversed(history) if item.get("models")), [])
    if not previous:
        previous = next((mentions(i["content"]) for i in reversed(history) if mentions(i["content"])), [])
    focus = previous[:1] or ([ctx["model"]] if ctx.get("model") in MODELS else [])
    action, args = local_plan(text)
    online_action = False
    provider = ctx.get("provider", "OpenAI" if ctx.get("online") else "Offline")
    if provider in planner.DEFAULTS:
        selection = {"model": ctx.get("model"), "label": ctx.get("label"), "seed": ctx.get("seed")}
        session = ctx.get("session")
        if hasattr(session, "batch"):
            source, index, size, batch_seed, _ = session.batch[0]
            selection["latest_batch"] = dict(model=source, label=CLASSES[index], count=size, seed=batch_seed)
        try:
            chosen, params = planner.choose(message, history, tools.project_facts(), selection, provider)
            if chosen == "answer":
                body = params["content"]
                result.update(mode=provider, models=mentions(body), tools=["project_facts"])
                return answer(body)
            if chosen != action or chosen not in ("generate_image", "run_xai"):
                raise planner.ToolError("Tool call did not match the requested operation")
            if chosen == "generate_image" and ranking_direction(text) and not params.get("models"):
                raise planner.ToolError("Missing model for experiment")
            if len(args["models"]) == 1 and params.get("models") and params["models"] != args["models"]:
                raise planner.ToolError("Model differs from request")
            if chosen == "run_xai" and "latest_batch" in selection:
                # A sample reference refers to the batch, even when sidebar defaults differ.
                if not args["models"] and not re.search(r"interpolation|integrated gradients|occlusion|reconstruction", text):
                    params["models"] = [source]
                params["label"] = args["label"] or CLASSES[index]
            args = {**args, **params}
            online_action = True
            result.update(mode=provider, tools=["project_facts"])
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            result["mode"] = f"Local fallback · {provider} · {planner.failure_reason(exc)}"

    direction = ranking_direction(text)
    if not online_action:
        if ("fid" in text and "kid" in text and not mentions(text)) or (
                re.search(r"^(what (is|does)|define|explain|how is)\b", text) and not mentions(text)
                and not direction and not re.search(r"score|model|\b(its|their|this|that)\b", text)):
            defs = [f"**{k}** — {v}" for k, v in METRICS.items() if k.split()[0].lower() in text]
            if defs:
                return answer("\n\n".join(defs))
        if "how" in text and "generate" in text:
            return answer("Open Generate, choose a model and class, set the seed and image count, then click Generate images. Or ask me to generate images here.")
        if "dataset" in text or "what classes" in text:
            return answer("The COVID-19 Radiography Database contains 21,165 images. The project uses 64 × 64 grayscale images in four classes: COVID, Lung Opacity, Normal and Viral Pneumonia.")
        if "list" in text and "model" in text:
            return answer(tools.compare_models(list(MODELS)))
        if "xai" in text and not mentions(text) and re.search(r"how many|list|methods|what is xai", text):
            return answer("Five method families explain model behavior. cGAN and ACGAN use latent interpolation. BiGAN uses reconstruction error. CVAE and Diffusion use different occlusion targets. FVSBN uses pixel dependencies and CNADE uses integrated gradients.")

    # A previous winner must not narrow an explicit ranking.
    if not online_action and direction and action in ("recommend_model", "generate_image"):
        if not args["metric"] and re.match(r"^(and|what about|how about|the |worst|best|highest|lowest)", text):
            last = next((i for i in reversed(history) if i.get("role") == "assistant"), {})
            if last.get("ranking_metric"):
                args["metric"] = last["ranking_metric"]
                args["models"] = args["models"] or last["candidates"]
    names = args.get("models", [])
    if action == "compare_models" and len(names) < 2:
        names = list(dict.fromkeys(names + previous))
        if len(names) < 2:
            names = list(MODELS)
    metric = args.get("metric") or "FID"
    session = ctx.get("session")
    seed = number(r"\bseed\s*[:=]?\s*(\d{1,10})\b", text, args.get("seed", ctx.get("seed", 42)))
    count = number(r"\b(?:generate|make|create|produce|draw)\s+(\d{1,6})\b", text, args.get("count", 1))
    if count < 1 or count > 8 or not 0 <= seed <= 2147483647:
        return answer("Use 1–8 images and a seed between 0 and 2147483647.")
    if action == "help" and previous and re.search(r"\b(it|its|that one|why)\b", text):
        action = "explain_model"
    if action == "help":
        return answer(HELP)
    if action == "explain_model":
        names = names or focus
        if not names:
            return answer("Which model do you mean? " + ", ".join(MODELS))
        result.update(models=names, tools=["explain_model"])
        return answer("\n\n".join(tools.explain_model(n) for n in names))
    if action in ("compare_models", "get_model_metrics"):
        if not names and re.search(r"\b(it|its|that|this|their)\b", text):
            names = previous or focus
        scores = tools.get_model_metrics(names)
        result.update(table=scores, models=names, tools=["get_model_metrics"])
        body = "Recorded notebook results. Lower FID and KID mean indicate closer feature distributions."
        if action == "compare_models":
            result["tools"].append(action)
            body = tools.compare_models(names) if len(names) <= 3 else body
        elif args.get("metric"):
            body = METRICS[metric]
        if "Diffusion" in scores.Model.values:
            body += "\n\n" + NOTE
        return answer(body)

    reason = ""
    rank = action == "recommend_model" or (not online_action and action == "generate_image" and
           (not names and (args.get("metric") or not focus) or direction or "recommend" in text))
    if rank:
        result["tools"].extend(["get_model_metrics", "recommend_model"])
        scores = tools.get_model_metrics(names)
        if names == ["Diffusion"]:
            return answer(NOTE)
        name, reason, ranked = tools.recommend_model(scores, metric, direction or "best")
        if not args.get("metric"):
            reason += " I used FID as the default measure of image quality."
        result.update(ranking_metric=metric, candidates=names)
        result["models"] = [name]
        if action == "recommend_model":
            result["table"] = ranked
            return answer(reason + " " + METRICS[metric] + "\n\n" + NOTE)
    else:
        if len(names) > 1:
            return answer("Choose one model for this action. Use Compare for side-by-side generation.")
        if action == "run_xai" and not names and session is not None and "batch" in session:
            names = [session.batch[0][0]]
        if not (names or focus):
            return answer("Select a model or name one in your request.")
        name = (names or focus)[0]
    result["models"] = [name]
    if session is None:
        return answer("Open the Streamlit Assistant page to generate images or run XAI.")
    label = args.get("label") or ("Normal" if name == "Diffusion" else ctx.get("label", "Normal"))
    if action == "generate_image":
        result["tools"].append(action)
        pictures, captions, elapsed = tools.generate_image(name, label, count, seed, session)
        body = f"{reason}\n\nGenerated {count} synthetic image(s) with **{name}** · {label} · Seed {seed} · {elapsed:.3f} s."
    elif action == "run_xai":
        result["tools"].append(action)
        sample = number(r"(?:image|sample)\s*#?(\d{1,5})", text, args.get("sample", 1))
        if "batch" in session:
            source, index, _, batch_seed, _ = session.batch[0]
            if not args.get("label"):
                label = CLASSES[index]
            if name == source and "seed" not in text:
                seed = batch_seed
        try:
            pictures, captions, detail = tools.run_xai(name, label, seed, session, sample)
        except (FileNotFoundError, ValueError) as exc:
            return answer(str(exc))
        body = detail + "\n\n" + tools.explain_model(name)
    else:
        return answer(HELP)
    result.update(pictures=pictures, captions=captions)
    return answer(body.strip())


def get_response(message, history, context=None):
    """Return text by default, or a structured reply for the Streamlit view."""
    try:
        result = respond(message, history, context)
    except (FileNotFoundError, ValueError) as exc:
        result = {"content": str(exc), "tools": []}
    except (OSError, RuntimeError, EOFError, KeyError) as exc:
        result = {"content": "Check the checkpoint and available memory. " + str(exc)[:220], "tools": []}
    if (context or {}).get("structured"):
        return result
    body = result["content"]
    if "table" in result:
        body += "\n\n" + result["table"].to_string(index=False)
    return body
