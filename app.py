import os
import json
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from litellm import completion
import litellm

load_dotenv()

app = Flask(__name__)

PROVIDER_OPTIONS = [
    "openai",
    "google",
    "anthropic",
    "azure",
    "groq",
    "ollama",
]

MODEL_PROVIDER_PREFIXES = {
    "openai": "openai",
    "google": "gemini",
    "anthropic": "anthropic",
    "azure": "azure",
    "groq": "groq",
    "ollama": "ollama",
}

MODEL_DISCOVERY_PROVIDER_PREFIXES = {
    "openai": "openai",
    "google": "gemini",
    "anthropic": "anthropic",
    "azure": "azure",
    "groq": "groq",
    "ollama": "ollama",
}

MODEL_OPTIONS_BY_PROVIDER = {}


def _model_dump(value):
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value


def _normalize_model_id_for_provider(model_name, provider_prefix):
    prefix = f"{provider_prefix}/"
    if model_name.startswith(prefix):
        return model_name[len(prefix):]
    return model_name


def _build_model_name(provider, model_id):
    if "/" not in model_id:
        prefix = MODEL_PROVIDER_PREFIXES.get(provider, provider)
        return f"{prefix}/{model_id}"
    return model_id


def _parse_request_form(form):
    provider = (form.get("provider") or "").strip().lower()
    model_id = (form.get("model_id") or "").strip()
    temperature = (form.get("temperature") or "0.2").strip()
    max_tokens = (form.get("max_tokens") or "512").strip()
    system_prompt = (form.get("system_prompt") or "You are a helpful assistant.").strip()
    user_prompt = (form.get("user_prompt") or "").strip()

    if not provider or not model_id or not user_prompt:
        return None, (_build_error_payload(
            message="Provider, model id, and user prompt are required.",
            code="VALIDATION_ERROR",
        ), 400)

    try:
        temperature_value = float(temperature)
        max_tokens_value = int(max_tokens)
    except ValueError:
        return None, (_build_error_payload(
            message="Temperature must be a number and max_tokens must be an integer.",
            code="VALIDATION_ERROR",
        ), 400)

    payload = {
        "provider": provider,
        "model_id": model_id,
        "model_name": _build_model_name(provider, model_id),
        "temperature": temperature_value,
        "max_tokens": max_tokens_value,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "api_keys": {
            "openai": (form.get("openai_api_key") or "").strip(),
            "google": (form.get("google_api_key") or "").strip(),
            "anthropic": (form.get("anthropic_api_key") or "").strip(),
            "azure": (form.get("azure_api_key") or "").strip(),
            "groq": (form.get("groq_api_key") or "").strip(),
            "ollama": (form.get("ollama_api_key") or "").strip(),
        },
    }
    return payload, None


def _build_completion_auth_kwargs(provider, api_keys):
    key = (api_keys or {}).get(provider)
    if not key:
        return {}
    # If key is provided from the UI, use it for this call only; otherwise LiteLLM falls back to env.
    return {"api_key": key}


def _build_error_payload(message=None, code=None, raw=None, **extra):
    payload = {**extra}
    if code:
        payload["error_code"] = str(code)
    if message:
        payload["error"] = str(message)
    if raw:
        payload["raw_error"] = str(raw)
    return payload


def _extract_exception_fields(exc):
    code = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(exc, "type", None)
        or exc.__class__.__name__
    )
    message = getattr(exc, "message", None) or str(exc)
    raw = str(exc)
    return str(code) if code else None, message or None, raw or None


def _json_response_from_completion(provider, model_name, response):
    first_choice = response.choices[0]
    output = first_choice.message.content
    usage = getattr(response, "usage", None)
    response_dump = response.model_dump()
    return {
        "provider": provider,
        "model": model_name,
        "output": output,
        "response_id": getattr(response, "id", None),
        "finish_reason": getattr(first_choice, "finish_reason", None),
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        },
        "safety_ratings": response_dump.get("safety_ratings"),
        "prompt_feedback": response_dump.get("prompt_feedback"),
        "citation_metadata": response_dump.get("citation_metadata"),
        "_raw": response_dump,
    }


def _extract_chunk_text(chunk_dump):
    choices = chunk_dump.get("choices") or []
    if not choices:
        return ""

    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def _build_stream_summary(provider, model_name, chunk_dump, usage, finish_reason, response_id):
    return {
        "provider": provider,
        "model": model_name,
        "response_id": response_id,
        "finish_reason": finish_reason,
        "usage": {
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
            "total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
        },
        "safety_ratings": chunk_dump.get("safety_ratings"),
        "prompt_feedback": chunk_dump.get("prompt_feedback"),
        "citation_metadata": chunk_dump.get("citation_metadata"),
    }


def _get_models_for_provider(provider):
    provider_prefix = MODEL_DISCOVERY_PROVIDER_PREFIXES.get(provider)
    if not provider_prefix:
        return []

    model_cost_map = litellm.get_model_cost_map("")
    models = []
    seen = set()

    for model_name, model_info in model_cost_map.items():
        if not isinstance(model_info, dict):
            continue
        if model_info.get("litellm_provider") != provider_prefix:
            continue
        if model_info.get("mode") not in {"chat", "completion"}:
            continue

        normalized_model = _normalize_model_id_for_provider(model_name, provider_prefix)
        if normalized_model in seen:
            continue

        seen.add(normalized_model)
        models.append(normalized_model)

    return sorted(models)


def _load_model_options():
    model_options = {}
    for provider in PROVIDER_OPTIONS:
        model_options[provider] = _get_models_for_provider(provider)
    return model_options


MODEL_OPTIONS_BY_PROVIDER = _load_model_options()


@app.route("/")
def index():
    return render_template("index.html", providers=PROVIDER_OPTIONS)


@app.route("/models")
def models():
    provider = (request.args.get("provider") or "").strip().lower()
    return jsonify({
        "provider": provider,
        "models": MODEL_OPTIONS_BY_PROVIDER.get(provider, []),
    })


@app.route("/generate", methods=["POST"])
def generate():
    payload, error = _parse_request_form(request.form)
    if error:
        body, status = error
        return jsonify(body), status

    try:
        response = completion(
            model=payload["model_name"],
            messages=payload["messages"],
            temperature=payload["temperature"],
            max_tokens=payload["max_tokens"],
            **_build_completion_auth_kwargs(payload["provider"], payload.get("api_keys")),
        )
        return jsonify(_json_response_from_completion(payload["provider"], payload["model_name"], response))
    except Exception as exc:  # pragma: no cover - runtime API failures handled here
        error_code, error_message, raw_error = _extract_exception_fields(exc)
        return jsonify(_build_error_payload(
            message=error_message,
            code=error_code,
            raw=raw_error,
            provider=payload["provider"],
            model=payload["model_name"],
        )), 500


@app.route("/generate-stream", methods=["POST"])
def generate_stream():
    payload, error = _parse_request_form(request.form)
    if error:
        body, status = error
        return jsonify(body), status

    try:
        stream = completion(
            model=payload["model_name"],
            messages=payload["messages"],
            temperature=payload["temperature"],
            max_tokens=payload["max_tokens"],
            stream=True,
            stream_options={"include_usage": True},
            **_build_completion_auth_kwargs(payload["provider"], payload.get("api_keys")),
        )
    except Exception as exc:
        error_code, error_message, raw_error = _extract_exception_fields(exc)
        return jsonify(_build_error_payload(
            message=error_message,
            code=error_code,
            raw=raw_error,
            provider=payload["provider"],
            model=payload["model_name"],
        )), 500

    @stream_with_context
    def event_stream():
        finish_reason = None
        response_id = None
        usage = None
        last_chunk_dump = {}

        try:
            for chunk in stream:
                chunk_dump = chunk.model_dump() if hasattr(chunk, "model_dump") else _model_dump(chunk) or {}
                last_chunk_dump = chunk_dump or last_chunk_dump
                response_id = chunk_dump.get("id") or response_id
                usage = getattr(chunk, "usage", None) or usage

                choices = chunk_dump.get("choices") or []
                if choices:
                    finish_reason = choices[0].get("finish_reason") or finish_reason

                text = _extract_chunk_text(chunk_dump)
                if text:
                    yield f"data: {json.dumps({'type': 'delta', 'text': text})}\n\n"

            summary = _build_stream_summary(
                payload["provider"],
                payload["model_name"],
                last_chunk_dump,
                usage,
                finish_reason,
                response_id,
            )
            yield f"data: {json.dumps({'type': 'done', 'meta': summary})}\n\n"
        except Exception as exc:
            error_code, error_message, raw_error = _extract_exception_fields(exc)
            yield f"data: {json.dumps({'type': 'error', 'error_code': error_code, 'error': error_message, 'raw_error': raw_error})}\n\n"

    return Response(event_stream(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
