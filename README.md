# AI Model Playground

This project is a very simple web app built with Flask. It lets you:

- choose a provider
- enter a model ID
- set temperature
- set max tokens
- write a system prompt
- write a user prompt
- send the request to a model through LiteLLM
- see the output on the page

## Quick start

### 1) Open a terminal in the project folder

```bash
cd to "ai-model-playground"
```

### 2) Create a virtual environment

```bash
python -m venv .venv
```

Then activate it:

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

### 3) Install dependencies

Normal way:

```bash
python -m pip install -r requirements.txt
```

If your machine has SSL certificate issues while installing packages, use this instead:

```bash
python -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt
```
To upgrade:
```bash
pip install --upgrade -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org 
```

If the package install still fails because of the SSL issue, install the packages directly like this:

```bash
python -m pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org Flask litellm
```

### 4) Set environment variables for the LLM provider

Create a `.env` file in the project root. You can copy the example file:

```bash
copy .env.example .env
```

Then edit `.env` and add your API keys, for example:

```env
OPENAI_API_KEY=your_openai_key_here
GOOGLE_API_KEY=your_google_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
AZURE_API_KEY=your_azure_key_here
AZURE_API_BASE=https://your-resource.openai.azure.com/
```

### 5) Run the app

```bash
python app.py
```

### 6) Open it in the browser

Open this URL:

```text
http://127.0.0.1:5000
```

You should see the form page.

## Example usage

Try these values:

- Provider: `openai`
- Model ID: `gpt-4o-mini`
- Temperature: `0.2`
- Max Tokens: `200`
- System Prompt: `You are a helpful assistant.`
- User Prompt: `Explain what machine learning is in 3 lines.`

Then click the Submit button.

## Notes

- This app uses LiteLLM, so it can work with many LLM providers with one code path.
- If a provider does not have the required API key set, the request will fail.
- If your environment has certificate issues, the `--trusted-host` pip option is the easiest workaround.
