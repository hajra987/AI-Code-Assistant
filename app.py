import os
import re
import html
import shutil
from flask import Flask, request, render_template
from PIL import Image, ImageOps
import pytesseract
from agno.agent import Agent
from agno.models.groq import Groq
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
E2B_API_KEY = os.getenv("E2B_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Works locally on Windows and on Linux deployment servers.
tesseract_cmd = os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
if tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

code_agent = None
if GROQ_API_KEY:
    code_agent = Agent(
        model=Groq(id=GROQ_MODEL, api_key=GROQ_API_KEY),
        description=(
            "You are an expert programming assistant. Generate correct, "
            "complete executable code. Prefer Python unless another language "
            "is explicitly requested. Never include explanations outside the code block."
        ),
        markdown=True,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    extracted = None
    solution = None
    result = None

    if request.method == "POST":
        query = request.form.get("query", "").strip()
        image = request.files.get("image")

        if image and image.filename and not query:
            if not tesseract_cmd:
                extracted = "OCR is unavailable on this server."
            else:
                try:
                    img = Image.open(image.stream)
                    img = ImageOps.grayscale(img)
                    extracted_text = pytesseract.image_to_string(img).strip()
                    extracted = extracted_text or "No text detected."
                    if extracted_text:
                        solution, result = process_problem(extracted_text)
                except Exception as exc:
                    extracted = f"Error: {exc}"

        elif query:
            extracted = query
            solution, result = process_problem(query)
        else:
            extracted = "Please provide a text query or upload an image."

    return render_template(
        "index.html",
        extracted=extracted,
        solution=solution,
        result=result,
    )


def process_problem(problem_text: str):
    if not GROQ_API_KEY or code_agent is None:
        return None, create_error_box("GROQ_API_KEY is missing in the server environment.")

    code_prompt = f"""
You are an expert programming assistant.

User request:
{problem_text}

Requirements:
1. Generate a complete executable program.
2. Use the programming language requested by the user. If none is specified, use Python.
3. Define all required functions/classes and call them.
4. Print a clear result.
5. Do not use interactive input(), raw_input(), or sys.stdin unless the user explicitly asks for interactive input.
6. If concrete values are missing, create a small demonstration with sensible values.
7. Return ONLY the code inside one markdown code block.
"""

    try:
        response = code_agent.run(code_prompt)
        raw_response = getattr(response, "content", str(response))
        solution = extract_code_from_markdown(raw_response)
    except Exception as exc:
        return None, create_error_box(f"Groq Error: {exc}")

    if not solution:
        return None, create_error_box("No code was generated.")

    # E2B is used for secure Python execution in the current project.
    if not E2B_API_KEY:
        return solution, create_error_box("E2B_API_KEY is missing in the server environment.")

    try:
        with Sandbox.create() as sandbox:
            execution = sandbox.run_code(solution)

            if execution.error:
                error_msg = getattr(execution.error, "value", str(execution.error))
                return solution, create_execution_error(error_msg)

            output = execution.text or "\n".join(execution.logs.stdout)
            output = output or "Success, but no output was printed."
            return solution, create_execution_output(output)

    except Exception as exc:
        return solution, create_execution_error(f"Sandbox Error: {exc}")


def extract_code_from_markdown(markdown: str) -> str:
    if not markdown:
        return ""

    markdown = html.unescape(markdown).strip()
    match = re.search(r"```(?:python|py)?\s*(.*?)```", markdown, re.DOTALL | re.IGNORECASE)
    code = match.group(1).strip() if match else markdown

    replacements = {
        r"\*": "*", r"\_": "_", r"\#": "#", r"\+": "+",
        r"\-": "-", r"\=": "=", r"\(": "(", r"\)": ")",
        r"\[": "[", r"\]": "]", r"\{": "{", r"\}": "}",
    }
    for escaped, normal in replacements.items():
        code = code.replace(escaped, normal)
    return html.unescape(code).strip()


def create_error_box(message):
    return f"""
    <div class="result-box error-box">
        <strong>⚠ ERROR</strong>
        <pre>{html.escape(str(message))}</pre>
    </div>
    """


def create_execution_error(message):
    return f"""
    <div class="result-box error-box">
        <strong>✕ EXECUTION ERROR</strong>
        <pre>{html.escape(str(message))}</pre>
    </div>
    """


def create_execution_output(output):
    return f"""
    <div class="result-box success-box">
        <strong>✓ SECURE EXECUTION OUTPUT</strong>
        <pre>{html.escape(str(output))}</pre>
    </div>
    """


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
