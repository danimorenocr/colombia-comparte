import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:latest"


def generate_answer(question, context_chunks):
    """
    Genera una respuesta usando Ollama
    """

    context = "\n\n".join(context_chunks)

    prompt = f"""
Eres un asesor experto de Colombia Comparte.

Usa SOLO esta información:
{context}

Pregunta:
{question}

Responde de forma clara, corta y útil.
No inventes información.
Termina con una pregunta para guiar al usuario.
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=30
        )

        response.raise_for_status()

        return response.json()["response"]

    except Exception as e:
        return f"Error conectando con Ollama: {str(e)}"