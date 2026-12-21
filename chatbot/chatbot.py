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


ORDINALS = "first second third fourth fifth sixth seventh eighth".split()
XAI_METHODS = {
    "integrated gradients": "CNADE",
    "pixel dependencies": "FVSBN",
    "latent occlusion": "CVAE",
    "denoising occlusion": "Diffusion",
    "reconstruction error": "BiGAN",
}


def experiment(text):
    """Keep questions, negations and references to a sample from starting experiments."""
    if re.match(r"^(?:how|why|what|when|where|which|can i|do (?:i|you|we|they|these|the)|does|is|could i)\b", text):
        return None
    if re.search(r"\b(?:not|never|don['’]t|dont|without|avoid|stop|cancel)\b", text):
        return None
    method = any(phrase in text for phrase in XAI_METHODS)
    xai = method or re.search(r"\b(xai|explanation|heatmap|interpolation|attribution|occlusion)\b", text)
    modifiers = "|".join(["this", "the", "my", "that", "generated", *ORDINALS])
    explain_image = re.search(r"\bexplain (?:(?:" + modifiers + r") )*(?:samples?|images?|them)\b", text)
    run_method = re.search(r"\b(run|apply|show|compute|visualize|perform|generate|create)\b|^(?:please )?do\b", text)
    # "Use" is a command here, but also appears in questions like "Does FVSBN use XAI?"
    use_method = re.match(r"^(?:(?:now|then|please|can you|could you|would you|i want you to)[,\s]+)*use\b", text)
    if explain_image or re.search(r"\brun_xai\b|^xai (?:on|for)\b", text) or (xai and (run_method or use_method)):
        return "run_xai"
    if re.search(r"\b(generate|create|produce|draw)\b|\bmake\b.*\b(images?|x-rays?|samples?)\b|^sample\s+(?:from|with)\b", text):
        return "generate_image"
    return None


def sample_number(text, default):
    match = re.search(r"\b(" + "|".join(ORDINALS) + r") (?:sample|image)\b", text)
    if match:
        return ORDINALS.index(match[1]) + 1
    return number(r"\b(?:image|sample)\s*(?:number|#)?\s*([+-]?\d+)\b", text, default)


def local_plan(text):
    names = mentions(text)
    words = text.replace("_", " ")
    label = next((c for c in CLASSES if re.search(r"\b" + c.replace("_", " ").lower() + r"\b", words)), None)
    if "pneumonia" in text:
        label = "Viral Pneumonia"
    metric = next((v for k, v in [(r"\bdivers", "Diversity"), (r"\bkid (?:std|standard deviation)", "KID Std"),
                                  (r"\bkid\b", "KID Mean"), (r"\bfid\b", "FID")] if re.search(k, text)), None)
    args = {"models": names, "label": label, "metric": metric}
    action = experiment(text)
    if action == "run_xai" and not names:
        args["models"] = [model for phrase, model in XAI_METHODS.items() if phrase in text]
    if action:
        return action, args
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


def experiment_args(action, text, local, params, batch):
    """Keep explicit settings and batch references when merging provider arguments."""
    requested = local["models"]
    selected = params.get("models") or requested
    if action == "generate_image" and ranking_direction(text) and len(selected) != 1:
        raise planner.ToolError("Missing model for experiment")
    if requested and any(name not in requested for name in selected):
        raise planner.ToolError("Model differs from request")
    label = local["label"] or params.get("label")
    if action == "run_xai" and batch:
        if not requested and ("interpolation" not in text or batch["model"] in ("cGAN", "ACGAN")):
            selected = [batch["model"]]
        label = local["label"] or batch["label"]
    return {**local, **params, "models": selected, "label": label}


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
    provider = ctx.get("provider", planner.DEFAULT_PROVIDER if ctx.get("online", True) else "Offline")
    if provider in planner.DEFAULTS and not planner.has_key(provider):
        result["mode"] = f"Local fallback · {provider} API key missing"
        provider = "Offline"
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
            if chosen != action or chosen not in planner.ACTIONS:
                if action in planner.ACTIONS:
                    return answer("I couldn't match the experiment to your request. Please specify generation or XAI.")
                raise planner.ToolError("Tool call did not match the requested operation")
            args = experiment_args(action, text, args, params, selection.get("latest_batch"))
            online_action = True
            result.update(mode=provider, tools=["project_facts"])
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            result["mode"] = f"Local fallback · {provider} · {planner.failure_reason(exc)}"

    direction = ranking_direction(text)
    if not online_action:
        if ("fid" in text and "kid" in text and not mentions(text)) or (
                re.search(r"^(what (is|does)|define|explain|how is)\b", text) and not mentions(text)
                and not direction and not re.search(r"score|model|\b(its|their|this|that)\b", text)):
            defs = [f"**{k}** — {v}" for k, v in METRICS.items() if re.search(r"\b" + k.split()[0].lower() + r"\b", text)]
            if defs:
                return answer("\n\n".join(defs))
        if re.search(r"\bhow\b", text) and "generate" in text:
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
    seed = number(r"\bseed\s*[:=]?\s*([+-]?\d+)\b", text, args.get("seed", ctx.get("seed", 42)))
    count = number(r"\b(?:generate|make|create|produce|draw)\s+([+-]?\d+)\b", text, args.get("count", 1))
    if action in planner.ACTIONS and (not 1 <= count <= 8 or not 0 <= seed <= 2147483647):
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
        if names == ["Diffusion"]:
            return answer(NOTE)
        # A single named model is the subject of a question, not a comparison group.
        subject = names[0] if len(names) == 1 and action == "recommend_model" and direction else None
        if subject:
            names = []
        scores = tools.get_model_metrics(names)
        name, reason, ranked = tools.recommend_model(scores, metric, direction or "best")
        if subject and subject != name:
            value = scores.loc[scores.Model == subject, metric].iloc[0]
            reason += f" **{subject}** scored {value:.6f}."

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
        if action == "generate_image" and not names and ctx.get("model") in MODELS and not re.search(r"\b(it|same|that)\b", text):
            names = [ctx["model"]]
        name = (names or focus)[0]
    result["models"] = [name]
    if session is None:
        return answer("Open the Streamlit Assistant page to generate images or run XAI.")
    label = args.get("label") or ("Normal" if name == "Diffusion" else ctx.get("label", "Normal"))
    if action == "generate_image":
        result["tools"].append(action)
        try:
            pictures, captions, elapsed = tools.generate_image(name, label, count, seed, session)
        except (FileNotFoundError, ValueError) as exc:
            return answer(str(exc))
        body = f"{reason}\n\nGenerated {count} synthetic image(s) with **{name}** · {label} · Seed {seed} · {elapsed:.3f} s."
    elif action == "run_xai":
        result["tools"].append(action)
        gan = name in ("cGAN", "ACGAN")
        plural = re.search(r"\b(them|these|those|all|both|each|batch|images|samples|x-rays)\b", text)
        default_sample = args.get("sample", None if gan else 1)
        if plural and (gan or name == "FVSBN"):
            # A planner can supply sample 1 even when the user asked for the whole batch.
            default_sample = None
        sample = sample_number(text, default_sample)
        if sample is not None and sample < 1:
            return answer("Sample numbers start at 1.")
        if "interpolation" in text and name not in ("cGAN", "ACGAN"):
            return answer("Choose cGAN or ACGAN for latent interpolation.")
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
        if name == "FVSBN":
            result["columns"] = 3
        body = detail if gan else detail + "\n\n" + tools.explain_model(name)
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
