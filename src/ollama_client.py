import requests

# =========================
# ⚙️ CONFIGURACIÓN
# =========================
OLLAMA_URL = "http://localhost:11434/api/generate"  # URL local de Ollama
MODEL = "llama3.2:latest"  # Modelo LLM a usar
REQUEST_TIMEOUT = 90  # Tiempo máximo para respuesta normal
FALLBACK_TIMEOUT = 120  # Tiempo máximo para respuesta de fallback
MAX_CONTEXT_CHARS = 1800  # Máx caracteres del contexto
MAX_HISTORY_CHARS = 900  # Máx caracteres del historial
MAX_QUESTION_CHARS = 300  # Máx caracteres de la pregunta

# =========================
# 🔴 PALABRAS PROHIBIDAS
# =========================
# Si menciona estas palabras → rechazar automáticamente
REJECTED_KEYWORDS = [
    "chiste", "cuento", "receta", "cómo hacer", "tutorial",
    "consejo general", "opinión", "música", "película", "deportes",
    "clima", "noticias", "historia", "matemática", "física",
    "programación", "código", "ajedrez", "videojuego", "hora",
    "temperatura", "arroz", "pollo", "comida", "cocina", "dinero",
    "dinero", "prestamo", "deuda", "banco", "impuesto"
]

# =========================
# 🟢 PALABRAS APROBADAS
# =========================
# Si menciona estas palabras → sí responder (es sobre Colombia Comparte)
APPROVED_KEYWORDS = [
    "edifica", "nodus", "top speakers", "colombia comparte",
    "programa", "beneficio", "inscripción", "participante",
    "público", "aliados", "actividades", "requisitos", "costo",
    "fechas", "ubicación", "contacto", "llamada", "sesión",
    "emprendimiento", "emprendedor", "negocio", "empresa", "startup",
    "asesoramiento", "capacitación", "formación", "desarrollo", "taller",
    "mentoring", "coaching", "apoyo", "ayuda", "consulta",
    "sostenible", "productiva", "productivo", "económico", "bienestar"
]


def _should_reject_question(question):
    """
    RECHAZA preguntas que:
    1. Contienen palabras prohibidas O
    2. NO contienen palabras sobre Colombia Comparte
    """
    q_lower = question.lower().strip()
    
    # Rechazar si tiene palabra prohibida
    if any(kw in q_lower for kw in REJECTED_KEYWORDS):
        return True
    
    # Rechazar si NO tiene palabra aprobada
    if not any(kw in q_lower for kw in APPROVED_KEYWORDS):
        return True
    
    return False


def _format_conversation_history(conversation_history):
    """Convierte lista de mensajes a texto legible para el modelo"""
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
    """Limita el texto a máximo de caracteres, agregando ... al final"""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text

    return text[: max_chars - 3].rstrip() + "..."


def _build_prompt(question, context_chunks, conversation_history, compact=False, country=None, language=None):
    """
    Construye el PROMPT que se envía a Ollama
    Combina: instrucciones + contexto + historial + pregunta
    """
    history = _format_conversation_history(conversation_history or [])
    context = "\n\n".join(context_chunks)

    if compact:
        # Versión corta: menos contexto e historial
        history = _trim_text(history, 350)
        context = _trim_text(context, 900)
    else:
        # Versión normal: más contexto e historial
        history = _trim_text(history, MAX_HISTORY_CHARS)
        context = _trim_text(context, MAX_CONTEXT_CHARS)

    question = _trim_text(question, MAX_QUESTION_CHARS)

    prompt = f"""
Eres un asesor experto de {country} Comparte.
"""

    if country and language:
        prompt += f"\nTen en cuenta que el usuario te está escribiendo desde el país {country} y en el idioma {language}. Debes adaptar tu respuesta a ese país y responder estrictamente en ese idioma.\n"
    elif language:
        prompt += f"\nDebes responder estrictamente en el idioma {language}.\n"

    prompt += f"""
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

    if language:
        prompt += f"\n🚨 REGLA CRÍTICA: DEBES TRADUCIR Y RESPONDER EXCLUSIVAMENTE EN EL IDIOMA {language.upper()}. NO RESPONDAS EN ESPAÑOL. 🚨\n"

    return prompt


def _request_ollama(prompt, timeout):
    """
    Envía el prompt a Ollama y obtiene la respuesta
    """
    print("\n" + "="*50)
    print("🚀 PROMPT ENVIADO A OLLAMA:")
    print("="*50)
    print(prompt)
    print("="*50 + "\n")
    
    return requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,  # No streaming: esperar respuesta completa
            "keep_alive": "20m",  # Mantener modelo en memoria 20 minutos
            "options": {
                "temperature": 0.4,  # Baja = respuestas más predecibles
                "num_predict": 180  # Máx tokens a generar
            }
        },
        timeout=timeout
    )


def generate_answer(question, context_chunks, conversation_history=None, country=None, language=None, is_initial=False):
    """
    🎯 FUNCIÓN PRINCIPAL - Genera la respuesta del bot
    
    Flujo:
    1. Checkear si pregunta está permitida
    2. Si SÍ → enviar a Ollama con contexto
    3. Si falla → fallback: enviar a Ollama SIN contexto
    4. Si falla de nuevo → error message
    """
    
    if is_initial:
        # Prompt especial para generar el saludo inicial
        prompt = "Eres un asistente experto de Colombia Comparte.\n"
        if country and language:
            prompt += f"El usuario se conecta desde el país {country} y prefiere comunicarse en el idioma {language}.\n"
        prompt += f"Tu tarea es presentarte muy brevemente y darle una cálida bienvenida a Colombia Comparte en el idioma {language}, preguntándole en qué le puedes ayudar hoy."
        if country:
            prompt += f" Haz referencia a que estás listo para ayudarle desde {country}."
        prompt += "\nNo añadas ninguna otra información. Solo escribe el saludo inicial corto."
        if language:
            prompt += f"\n🚨 REGLA CRÍTICA: DEBES ESCRIBIR EL SALUDO EXCLUSIVAMENTE EN EL IDIOMA {language.upper()}. NO RESPONDAS EN ESPAÑOL. 🚨"
        
        try:
            response = _request_ollama(prompt, REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            return "!Hola! Soy tu asistente de Colombia Comparte. ¿En que puedo ayudarte?"

    # 🚫 FILTRO: Rechazar preguntas que no son sobre Colombia Comparte
    if _should_reject_question(question):
        return "Soy un asistente especializado en Colombia Comparte. No puedo ayudarte con eso. 😊\n\n¿Qué te gustaría saber sobre EDIFICA, NODUS o TOP SPEAKERS?"

    try:
        # Construir prompt NORMAL con contexto
        prompt = _build_prompt(question, context_chunks, conversation_history, compact=False, country=country, language=language)
        response = _request_ollama(prompt, REQUEST_TIMEOUT)
        response.raise_for_status()
        return response.json()["response"]
        
    except requests.exceptions.ReadTimeout:
        # Si Ollama tardó mucho: FALLBACK con versión compacta
        try:
            short_history = (conversation_history or [])[-2:]
            compact_prompt = _build_prompt(question, context_chunks[:2], short_history, compact=True, country=country, language=language)
            response = _request_ollama(compact_prompt, FALLBACK_TIMEOUT)
            response.raise_for_status()
            return response.json()["response"]
            
        except requests.exceptions.ReadTimeout:
            return "El modelo tardó demasiado. Intenta de nuevo con una pregunta más corta."
        except Exception as e:
            return f"Error conectando con Ollama: {str(e)}"

    except Exception as e:
        return f"Error conectando con Ollama: {str(e)}"
