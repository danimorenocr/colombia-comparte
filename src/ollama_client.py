import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:latest"
REQUEST_TIMEOUT = 90
FALLBACK_TIMEOUT = 120
MAX_CONTEXT_CHARS = 1800
MAX_HISTORY_CHARS = 900
MAX_QUESTION_CHARS = 300


def _format_conversation_history(conversation_history):
    if not conversation_history:
        return "No hay historial previo."

    lines = []
    for message in conversation_history:
        role = "Usuario" if message.get("role") == "user" else "Asistente"
        content = message.get("content", "").strip()

        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No hay historial previo."


def _trim_text(text, max_chars):
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text

    return text[: max_chars - 3].rstrip() + "..."


def _build_prompt(question, context_chunks, conversation_history, compact=False):
    history = _format_conversation_history(conversation_history or [])
    context = "\n\n".join(context_chunks)

    if compact:
        history = _trim_text(history, 350)
        context = _trim_text(context, 900)
    else:
        history = _trim_text(history, MAX_HISTORY_CHARS)
        context = _trim_text(context, MAX_CONTEXT_CHARS)

    question = _trim_text(question, MAX_QUESTION_CHARS)

    return f"""
Eres un asesor experto de Colombia Comparte.

Usa SOLO esta información:
{context}

Historial reciente de la conversación:
{history}

Pregunta:
{question}

Responde de forma clara, corta y útil.
No inventes información.
Recuerda y continúa la conversación usando el historial reciente.
Si el usuario habla de un tema de la empresa, responde ese tema y conecta con otro aspecto relacionado de Colombia Comparte, como programas, beneficios, público, aliados o actividades, sin salirte del contexto dado.
No te quedes haciendo siempre la misma repregunta sobre el mismo punto.
Termina con una pregunta breve que abra la conversación hacia otro aspecto relevante de la empresa.
"""


def _request_ollama(prompt, timeout):
    return requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "20m",
            "options": {
                "temperature": 0.4,
                "num_predict": 180
            }
        },
        timeout=timeout
    )


def generate_answer(question, context_chunks, conversation_history=None):
    """
    Genera una respuesta usando Ollama
    """

    try:
        prompt = _build_prompt(question, context_chunks, conversation_history, compact=False)
        response = _request_ollama(prompt, REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.ReadTimeout:
        try:
            short_history = (conversation_history or [])[-2:]
            compact_prompt = _build_prompt(question, context_chunks[:2], short_history, compact=True)
            response = _request_ollama(compact_prompt, FALLBACK_TIMEOUT)
            response.raise_for_status()
            return response.json()["response"]
        except requests.exceptions.ReadTimeout:
            return "Error conectando con Ollama: el modelo tardó demasiado en responder. Intenta de nuevo con una pregunta más corta."
        except Exception as e:
            return f"Error conectando con Ollama: {str(e)}"

    except Exception as e:
        return f"Error conectando con Ollama: {str(e)}"
