"""
Qadam: AI Physics Numerical Step-by-Step Tutor
Powered by Grok (xAI API). For Pakistani Matric, FSc / A-Level and BS students.
"""

import json
import os
import re
from datetime import datetime

import streamlit as st

try:
    from openai import OpenAI
    SDK_AVAILABLE = True
except Exception:  # pragma: no cover
    SDK_AVAILABLE = False

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
XAI_BASE_URL = "https://api.x.ai/v1"
PRIMARY_MODEL = "grok-3-mini"      # change here if xAI renames/retires a model
FALLBACK_MODEL = "grok-3"          # used automatically if the first model fails
MODELS_TO_TRY = [PRIMARY_MODEL, FALLBACK_MODEL]
KEY_NAMES = ["GROK_API_KEY", "XAI_API_KEY"]
MAX_INPUT_CHARS = 4000

LANGUAGES = ["Roman Urdu", "English", "Mixed"]
LEVELS = ["Matric", "FSc", "A-Level", "BS"]
TOPICS = [
    "Auto-detect", "Kinematics", "Dynamics", "Work-Energy", "Waves",
    "Optics", "Electricity", "Magnetism", "Thermodynamics", "Modern Physics",
]

EXAMPLES = [
    {
        "label": "🚗 Kinematics: car braking",
        "numerical": "A car moving at 20 m/s applies brakes and stops in 5 seconds. "
                     "Find the deceleration and the distance covered before stopping.",
        "attempt": "",
    },
    {
        "label": "⚡ Electricity: Ohm's law",
        "numerical": "A 12 V battery is connected across two resistors, 4 ohm and 6 ohm, "
                     "in series. Find the current in the circuit and the potential "
                     "difference across the 6 ohm resistor.",
        "attempt": "Step 1: R = 4 x 6 = 24 ohm\nStep 2: I = V/R = 12/24 = 0.5 A\n"
                   "Step 3: V across 6 ohm = 0.5 x 6 = 3 V",
    },
    {
        "label": "🔭 Optics: concave mirror",
        "numerical": "An object 4 cm tall is placed 30 cm in front of a concave mirror "
                     "of focal length 10 cm. Find the position and height of the image.",
        "attempt": "",
    },
]

# JSON shape the model must follow (shown to the model inside the prompt)
JSON_TEMPLATE = """{
  "is_physics": true,
  "message": "",
  "topic_detected": "",
  "given_data": [{"symbol": "", "description": "", "value": "", "unit": ""}],
  "required_quantity": {"symbol": "", "description": ""},
  "formula": {"name": "", "latex": "", "why": ""},
  "steps": [{"title": "", "reasoning": "", "latex": "", "calculation": "", "result": ""}],
  "final_answer": {"value": "", "unit": "", "latex": "", "note": ""},
  "attempt_check": {
    "provided": false,
    "overall_verdict": "",
    "first_wrong_step": "",
    "steps": [{"student_step": "", "is_correct": true, "explanation": "", "correction": ""}]
  },
  "practice": {"question": "", "hint": "", "answer": "", "answer_explanation": ""}
}"""


# ----------------------------------------------------------------------------
# Helpers: secrets, client, prompts
# ----------------------------------------------------------------------------
def load_api_key() -> str:
    """Read the key from st.secrets first, then from the environment."""
    for name in KEY_NAMES:
        try:
            key = str(st.secrets[name]).strip()
            if key:
                return key
        except Exception:
            pass
    for name in KEY_NAMES:
        key = os.environ.get(name, "").strip()
        if key:
            return key
    return ""


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return OpenAI(api_key=api_key, base_url=XAI_BASE_URL, timeout=90.0, max_retries=1)


def build_system_instruction(language: str, level: str, topic: str) -> str:
    if language == "Roman Urdu":
        lang_rule = (
            "Write ALL explanations in Roman Urdu (Urdu written in the Latin script, e.g. "
            "'Pehle hum given data likhte hain'). Keep physics terms, symbols and units in English."
        )
    elif language == "English":
        lang_rule = "Write ALL explanations in simple, clear English."
    else:
        lang_rule = (
            "Write explanations in a natural mix of Roman Urdu and English (the way a "
            "Pakistani teacher speaks in class). Keep physics terms, symbols and units in English."
        )

    level_rule = {
        "Matric": "Matric level: use simple formulas, small steps, no calculus.",
        "FSc": "FSc (intermediate) level: standard FSc textbook formulas, vectors where needed.",
        "A-Level": "A-Level (Cambridge) level: use syllabus notation, show method marks clearly.",
        "BS": "BS Physics level: you may use calculus and derive the formula briefly before using it.",
    }.get(level, "")

    topic_rule = (
        "Detect the physics topic yourself." if topic == "Auto-detect"
        else f"The student says the topic is {topic}; use it unless the problem clearly belongs elsewhere."
    )

    return (
        "You are Qadam, a patient and accurate physics tutor for Pakistani students.\n"
        f"{lang_rule}\n{level_rule}\n{topic_rule}\n\n"
        "RULES\n"
        "1. Output ONLY one JSON object with exactly this structure (same keys, same nesting). "
        "No markdown fences, no extra text:\n"
        f"{JSON_TEMPLATE}\n"
        "2. If the input is not a physics numerical, set is_physics=false, put a short friendly note in "
        "\"message\", and leave other fields empty (\"\" or []).\n"
        "3. given_data: every known quantity with symbol, description, value and SI unit "
        "(convert units to SI when needed).\n"
        "4. required_quantity: what must be found.\n"
        "5. formula: the main formula in LaTeX (no $ signs, no \\[ \\]), its name, and WHY it applies here.\n"
        "6. steps: numbered logical steps. Each has a short title, the reasoning (why we do this), "
        "a LaTeX equation with substitution, a plain-text calculation with units, and the result with units. "
        "Double-check every calculation. Do not skip arithmetic.\n"
        "7. final_answer: value with correct significant figures, SI unit, LaTeX, and a short note.\n"
        "8. attempt_check: if the student wrote an attempt, set provided=true, split it into their steps, "
        "mark each is_correct true/false, explain exactly why a wrong step is wrong, give the correction, "
        "and name the first wrong step in first_wrong_step. If all correct, say so in overall_verdict. "
        "If NO attempt was given, set provided=false, overall_verdict=\"\", first_wrong_step=\"\" and steps=[].\n"
        "9. practice: one similar question (same concept, DIFFERENT numbers), a short hint, the final answer "
        "with unit, and a brief answer_explanation.\n"
        "10. LaTeX strings must be valid KaTeX and properly escaped for JSON (write each backslash as \\\\).\n"
        "11. Use g = 9.8 m/s^2 unless the problem says otherwise."
    )


def build_user_message(numerical: str, attempt: str, strict: bool = False) -> str:
    text = f"PHYSICS NUMERICAL:\n{numerical.strip()}\n\nSTUDENT ATTEMPT:\n"
    text += attempt.strip() if attempt.strip() else "NONE (the student gave no attempt)"
    if strict:
        text += "\n\nIMPORTANT: Reply with valid, complete JSON only. Escape all backslashes."
    return text


# ----------------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------------
def parse_json_text(raw: str):
    """Strip code fences and parse JSON safely. Returns dict or None."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    for candidate in (text, _outer_braces(text)):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _outer_braces(text: str) -> str:
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return ""


def s(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def lst(value) -> list:
    return value if isinstance(value, list) else []


def dct(value) -> dict:
    return value if isinstance(value, dict) else {}


def clean_latex(value) -> str:
    text = s(value)
    text = text.replace("\\[", "").replace("\\]", "").replace("$$", "").replace("$", "")
    return text.strip()


def normalize(data: dict) -> dict:
    """Coerce the model output into a predictable, safe structure."""
    is_physics = data.get("is_physics")
    out = {
        "is_physics": False if is_physics is False else True,
        "message": s(data.get("message")),
        "topic_detected": s(data.get("topic_detected")),
        "given_data": [],
        "required_quantity": {
            "symbol": s(dct(data.get("required_quantity")).get("symbol")),
            "description": s(dct(data.get("required_quantity")).get("description")),
        },
        "formula": {
            "name": s(dct(data.get("formula")).get("name")),
            "latex": clean_latex(dct(data.get("formula")).get("latex")),
            "why": s(dct(data.get("formula")).get("why")),
        },
        "steps": [],
        "final_answer": {
            "value": s(dct(data.get("final_answer")).get("value")),
            "unit": s(dct(data.get("final_answer")).get("unit")),
            "latex": clean_latex(dct(data.get("final_answer")).get("latex")),
            "note": s(dct(data.get("final_answer")).get("note")),
        },
        "attempt_check": {"provided": False, "overall_verdict": "", "first_wrong_step": "", "steps": []},
        "practice": {
            "question": s(dct(data.get("practice")).get("question")),
            "hint": s(dct(data.get("practice")).get("hint")),
            "answer": s(dct(data.get("practice")).get("answer")),
            "answer_explanation": s(dct(data.get("practice")).get("answer_explanation")),
        },
    }
    for row in lst(data.get("given_data")):
        row = dct(row)
        out["given_data"].append({
            "Symbol": s(row.get("symbol")),
            "Quantity": s(row.get("description")),
            "Value": s(row.get("value")),
            "Unit": s(row.get("unit")),
        })
    for step in lst(data.get("steps")):
        step = dct(step)
        out["steps"].append({
            "title": s(step.get("title")),
            "reasoning": s(step.get("reasoning")),
            "latex": clean_latex(step.get("latex")),
            "calculation": s(step.get("calculation")),
            "result": s(step.get("result")),
        })
    ac = dct(data.get("attempt_check"))
    out["attempt_check"]["provided"] = bool(ac.get("provided"))
    out["attempt_check"]["overall_verdict"] = s(ac.get("overall_verdict"))
    out["attempt_check"]["first_wrong_step"] = s(ac.get("first_wrong_step"))
    for item in lst(ac.get("steps")):
        item = dct(item)
        out["attempt_check"]["steps"].append({
            "student_step": s(item.get("student_step")),
            "is_correct": bool(item.get("is_correct")),
            "explanation": s(item.get("explanation")),
            "correction": s(item.get("correction")),
        })
    return out


def is_usable(data: dict) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("is_physics") is False and s(data.get("message")):
        return True
    return bool(lst(data.get("steps"))) or bool(dct(data.get("final_answer")))


def friendly_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if any(k in msg for k in ("api key", "api_key", "incorrect api", "401", "403", "unauthorized",
                              "permission", "invalid")):
        return ("The Grok API key looks invalid or lacks permission. "
                "Please check the key in your Streamlit secrets.")
    if any(k in msg for k in ("429", "quota", "rate limit", "credits", "exhausted", "billing")):
        return ("The Grok API is busy or out of credits right now. "
                "Please wait a minute (or check your xAI credits) and try again.")
    if any(k in msg for k in ("timeout", "timed out", "connect", "network", "unavailable", "503", "502", "500")):
        return "Could not reach the AI service. Please check your internet and try again."
    if any(k in msg for k in ("404", "not found", "model")):
        return "The selected Grok model is not available right now. Please try again shortly."
    return "Something went wrong while contacting the AI service. Please try again."


# ----------------------------------------------------------------------------
# Grok call with retry + model fallback
# ----------------------------------------------------------------------------
def solve_numerical(client, numerical: str, attempt: str, language: str, level: str, topic: str) -> dict:
    """Return {"ok": bool, "data": dict|None, "raw": str, "error": str, "model": str}."""
    system_instruction = build_system_instruction(language, level, topic)
    last_raw = ""
    last_error = ""

    for model in MODELS_TO_TRY:
        for try_no in (1, 2):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": build_user_message(numerical, attempt, strict=(try_no == 2))},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.2,
                )
                raw = ""
                if response and response.choices:
                    raw = response.choices[0].message.content or ""
            except Exception as exc:  # API failure: move on to the next model
                last_error = friendly_error(exc)
                break

            parsed = parse_json_text(raw)
            if parsed is not None and is_usable(parsed):
                return {"ok": True, "data": normalize(parsed), "raw": raw, "error": "", "model": model}
            if raw:
                last_raw = raw
            last_error = "The AI reply could not be read properly."

    if last_raw:
        return {"ok": False, "data": None, "raw": last_raw, "error": last_error, "model": ""}
    return {"ok": False, "data": None, "raw": "", "error": last_error or "No response received.", "model": ""}


# ----------------------------------------------------------------------------
# Export as text
# ----------------------------------------------------------------------------
def build_text_export(result: dict, numerical: str) -> str:
    lines = ["QADAM: AI Physics Numerical Step-by-Step Tutor", "=" * 50,
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", "",
             "PROBLEM", "-" * 50, numerical.strip(), ""]
    if not result.get("ok"):
        lines += ["RAW RESPONSE", "-" * 50, result.get("raw", ""), ""]
        return "\n".join(lines)
    d = result["data"]
    if not d["is_physics"]:
        lines += [d["message"]]
        return "\n".join(lines)
    lines += ["GIVEN DATA", "-" * 50]
    for r in d["given_data"]:
        lines.append(f"{r['Symbol']} = {r['Value']} {r['Unit']}  ({r['Quantity']})")
    rq = d["required_quantity"]
    lines += ["", "REQUIRED QUANTITY", "-" * 50, f"{rq['symbol']}: {rq['description']}", "",
              "FORMULA SELECTED", "-" * 50, f"{d['formula']['name']}: {d['formula']['latex']}",
              f"Why: {d['formula']['why']}", "", "STEP-BY-STEP SOLUTION", "-" * 50]
    for i, stp in enumerate(d["steps"], 1):
        lines += [f"Step {i}: {stp['title']}", f"  Reasoning : {stp['reasoning']}",
                  f"  Equation  : {stp['latex']}", f"  Calculation: {stp['calculation']}",
                  f"  Result    : {stp['result']}", ""]
    fa = d["final_answer"]
    lines += ["FINAL ANSWER", "-" * 50, f"{fa['value']} {fa['unit']}", fa["note"], ""]
    ac = d["attempt_check"]
    if ac["provided"]:
        lines += ["ATTEMPT CHECK", "-" * 50, ac["overall_verdict"]]
        if ac["first_wrong_step"]:
            lines.append(f"First wrong step: {ac['first_wrong_step']}")
        for i, a in enumerate(ac["steps"], 1):
            mark = "CORRECT" if a["is_correct"] else "INCORRECT"
            lines += [f"{i}. [{mark}] {a['student_step']}", f"   {a['explanation']}"]
            if a["correction"]:
                lines.append(f"   Correction: {a['correction']}")
        lines.append("")
    pr = d["practice"]
    lines += ["SIMILAR PRACTICE QUESTION", "-" * 50, pr["question"], f"Hint: {pr['hint']}",
              f"Answer: {pr['answer']}", pr["answer_explanation"], ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def safe_latex(expr: str):
    if expr:
        try:
            st.latex(expr)
        except Exception:
            st.code(expr)


def render_result(result: dict):
    if not result.get("ok"):
        st.warning("I couldn't format the solution neatly, so here is the raw answer from the AI:")
        with st.container(border=True):
            st.text(result.get("raw", "") or "No content.")
        return

    d = result["data"]
    if not d["is_physics"]:
        st.info(d["message"] or "Please enter a physics numerical problem.")
        return

    if d["topic_detected"]:
        st.caption(f"📚 Topic: **{d['topic_detected']}**  •  Model: `{result.get('model', '')}`")

    st.subheader("1️⃣ Given Data")
    if d["given_data"]:
        st.table(d["given_data"])
    else:
        st.write("No explicit data found.")

    st.subheader("2️⃣ Required Quantity")
    rq = d["required_quantity"]
    st.write(f"**{rq['symbol']}**: {rq['description']}" if rq["symbol"] else rq["description"])

    st.subheader("3️⃣ Formula Selected")
    fm = d["formula"]
    if fm["name"]:
        st.markdown(f"**{fm['name']}**")
    safe_latex(fm["latex"])
    if fm["why"]:
        st.markdown(f"*Why this formula?* {fm['why']}")

    st.subheader("4️⃣ Step-by-Step Solution")
    for i, stp in enumerate(d["steps"], 1):
        with st.container(border=True):
            st.markdown(f"**Step {i}: {stp['title']}**")
            if stp["reasoning"]:
                st.write(stp["reasoning"])
            safe_latex(stp["latex"])
            if stp["calculation"]:
                st.code(stp["calculation"], language=None)
            if stp["result"]:
                st.markdown(f"➡️ **{stp['result']}**")

    st.subheader("5️⃣ Final Answer")
    fa = d["final_answer"]
    st.success(f"### ✅ {fa['value']} {fa['unit']}")
    safe_latex(fa["latex"])
    if fa["note"]:
        st.caption(fa["note"])

    ac = d["attempt_check"]
    if ac["provided"]:
        st.subheader("6️⃣ Attempt Check")
        if ac["overall_verdict"]:
            st.info(ac["overall_verdict"])
        for i, a in enumerate(ac["steps"], 1):
            body = f"**Your step {i}:** {a['student_step']}\n\n{a['explanation']}"
            if a["is_correct"]:
                st.success("✅ Correct\n\n" + body)
            else:
                if a["correction"]:
                    body += f"\n\n**Correction:** {a['correction']}"
                st.error("❌ Incorrect\n\n" + body)
        if ac["first_wrong_step"]:
            st.warning(f"First mistake: {ac['first_wrong_step']}")

    st.subheader("7️⃣ Similar Practice Question")
    pr = d["practice"]
    st.write(pr["question"])
    if pr["hint"]:
        st.caption(f"💡 Hint: {pr['hint']}")
    with st.expander("Show practice answer"):
        st.markdown(f"**Answer:** {pr['answer']}")
        if pr["answer_explanation"]:
            st.write(pr["answer_explanation"])


# ----------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------
def load_example(index: int):
    ex = EXAMPLES[index]
    st.session_state["numerical_input"] = ex["numerical"]
    st.session_state["attempt_input"] = ex["attempt"]


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Qadam: AI Physics Tutor", page_icon="⚛️", layout="wide")

    st.session_state.setdefault("numerical_input", "")
    st.session_state.setdefault("attempt_input", "")
    st.session_state.setdefault("result", None)
    st.session_state.setdefault("last_numerical", "")

    st.title("⚛️ Qadam: AI Physics Numerical Step-by-Step Tutor")
    st.caption("Sirf jawab nahi, har qadam samjhein. Understand every step, not just the answer.")

    if not SDK_AVAILABLE:
        st.error("The `openai` package is not installed. Please add it to requirements.txt and redeploy.")
        st.stop()

    api_key = load_api_key()
    if not api_key:
        st.error(
            "🔑 Grok API key not found.\n\n"
            "**Streamlit Cloud:** open *App settings → Secrets* and add:\n\n"
            "`GROK_API_KEY = \"your-xai-key-here\"`\n\n"
            "**Local run:** create `.streamlit/secrets.toml` with the same line, "
            "or set the `GROK_API_KEY` (or `XAI_API_KEY`) environment variable. "
            "Get a key from the xAI console: https://console.x.ai"
        )
        st.stop()

    try:
        client = get_client(api_key)
    except Exception:
        st.error("Could not start the AI client. Please check your API key and try again.")
        st.stop()

    with st.sidebar:
        st.header("⚙️ Settings")
        language = st.selectbox("Explanation language", LANGUAGES, index=0)
        level = st.selectbox("Level", LEVELS, index=1)
        topic = st.selectbox("Topic", TOPICS, index=0)
        st.divider()
        st.subheader("✨ Try an example")
        for i, ex in enumerate(EXAMPLES):
            st.button(ex["label"], key=f"ex_{i}", on_click=load_example, args=(i,), use_container_width=True)
        st.divider()
        st.caption("AI can make mistakes. Always verify important answers with your textbook or teacher.")

    st.text_area(
        "📝 Enter your numerical",
        key="numerical_input",
        height=140,
        placeholder="e.g. A ball is thrown upward with a speed of 15 m/s. Find the maximum height reached.",
    )
    st.text_area(
        "✍️ Your own attempt (optional)",
        key="attempt_input",
        height=120,
        placeholder="Write your steps here and Qadam will check where you went wrong.",
    )

    if st.button("🚀 Solve Step-by-Step", type="primary"):
        numerical = st.session_state["numerical_input"].strip()
        attempt = st.session_state["attempt_input"].strip()
        if not numerical:
            st.warning("Please type a numerical first.")
        elif len(numerical) > MAX_INPUT_CHARS or len(attempt) > MAX_INPUT_CHARS:
            st.warning(f"Please keep each input under {MAX_INPUT_CHARS} characters.")
        else:
            try:
                with st.spinner("Qadam is thinking step by step..."):
                    result = solve_numerical(client, numerical, attempt, language, level, topic)
                st.session_state["result"] = result
                st.session_state["last_numerical"] = numerical
            except Exception:
                st.session_state["result"] = None
                st.error("Something unexpected happened. Please try again.")
                result = None
            if result is not None and not result["ok"] and not result["raw"]:
                st.session_state["result"] = None
                st.error(f"😕 {result['error']}")

    result = st.session_state.get("result")
    if result:
        st.divider()
        try:
            render_result(result)
            export_text = build_text_export(result, st.session_state.get("last_numerical", ""))
            st.download_button(
                "⬇️ Download solution as .txt",
                data=export_text,
                file_name="qadam_solution.txt",
                mime="text/plain",
            )
        except Exception:
            st.error("I couldn't display this result properly. Please try solving again.")


try:
    main()
except Exception:
    st.error("😕 Something went wrong. Please refresh the page and try again.")
