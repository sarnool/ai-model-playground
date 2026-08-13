import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from litellm import completion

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


@app.route("/")
def index():
    return render_template("index.html", providers=PROVIDER_OPTIONS)


@app.route("/generate", methods=["POST"])
def generate():
    provider = (request.form.get("provider") or "").strip().lower()
    model_id = (request.form.get("model_id") or "").strip()
    temperature = (request.form.get("temperature") or "0.2").strip()
    max_tokens = (request.form.get("max_tokens") or "512").strip()
    system_prompt = (request.form.get("system_prompt") or "You are a helpful assistant.").strip()
    user_prompt = (request.form.get("user_prompt") or "").strip()

    if not provider or not model_id or not user_prompt:
        return jsonify({
            "error": "Provider, model id, and user prompt are required."
        }), 400

    try:
        temperature_value = float(temperature)
        max_tokens_value = int(max_tokens)
    except ValueError:
        return jsonify({
            "error": "Temperature must be a number and max_tokens must be an integer."
        }), 400

    if "/" not in model_id:
        prefix = MODEL_PROVIDER_PREFIXES.get(provider, provider)
        model_name = f"{prefix}/{model_id}"
    else:
        model_name = model_id

    try:
        response = completion(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature_value,
            max_tokens=max_tokens_value,
        )

        output = response.choices[0].message.content
        return jsonify({
            "provider": provider,
            "model": model_name,
            "output": output,
        })
    except Exception as exc:  # pragma: no cover - runtime API failures handled here
        return jsonify({
            "error": f"LLM request failed: {str(exc)}",
            "provider": provider,
            "model": model_name,
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
