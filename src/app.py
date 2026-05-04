import sys
from pathlib import Path

# Añadir src al path para imports
sys.path.insert(0, str(Path(__file__).parent))

from rag import query_rag, retrieve_memory, save_memory
from ollama_client import generate_answer

# =========================
# 🧠 CONFIG
# =========================
# Guardamos el historial de conversación para que el bot recuerde lo anterior
conversation_history = []
MAX_HISTORY_TURNS = 6  # Cuántos turnos anteriores mostrar al modelo
USER_ID = "user_1"  # ID del usuario (ahora es fijo, pero podría venir de login)

print("🤖 Asistente Colombia Comparte (escribe 'salir' para terminar)\n")

# =========================
# 💬 DETECTOR SMALL TALK
# =========================
def is_small_talk(text):
    """Detecta si el usuario solo saluda (sin preguntar nada importante)"""
    text = text.lower().strip()

    small_talk = [
        "hola", "buenas", "hello",
        "cómo estás", "como estas",
        "qué tal", "que tal"
    ]

    return any(text == s for s in small_talk)

# =========================
# 🔄 LOOP CHAT - El corazón del programa
# =========================
while True:
    question = input("👤 Tú: ").strip()

    if question.lower() in ["salir", "exit", "quit"]:
        print("\n👋 Cerrando conversación...")
        break

    if not question:
        continue

    # =========================
    # 💬 SMALL TALK (NO RAG)
    # =========================
    # Si solo dice "hola", responder amablemente sin buscar en documentos
    if is_small_talk(question):
        print("\n🤖 Bot:\n")
        print("¡Hola! 😊 ¿En qué puedo ayudarte sobre Colombia Comparte?")
        print("\n" + "="*50 + "\n")
        continue

    # =========================
    # 📚 RAG - Buscar en DOCUMENTOS
    # =========================
    # query_rag busca el texto del usuario en Chroma y retorna los 3 documentos más similares
    top_chunks = query_rag(question)

    # =========================
    # 🧠 MEMORIA - Buscar en HISTORIAL DEL USUARIO
    # =========================
    # retrieve_memory busca información que ya haya dicho este usuario antes
    memory_chunks = retrieve_memory(question, USER_ID)

    # =========================
    # 🚨 FALLBACK INTELIGENTE
    # =========================
    # Si no encuentra NADA en documentos ni en memoria, avisar
    if len(top_chunks) == 0 and not memory_chunks:
        print("\n🤖 Bot:\n")
        print("No tengo suficiente información para responder esa pregunta con los datos disponibles.")
        print("\n" + "="*50 + "\n")
        continue

    # =========================
    # 🔥 CONTEXTO COMBINADO
    # =========================
    # Combinar MEMORIA (primero) + DOCUMENTOS (después)
    combined_context = memory_chunks + top_chunks

    # =========================
    # 🧾 HISTORIAL CORTO
    # =========================
    # Dar al modelo solo los últimos 6 turnos para que no se confunda
    recent_history = conversation_history[-MAX_HISTORY_TURNS:]

    # =========================
    # 🤖 GENERAR RESPUESTA
    # =========================
    # Enviar a Ollama: pregunta + contexto relevante + historial reciente
    answer = generate_answer(question, combined_context, recent_history)

    # =========================
    # 💾 GUARDAR HISTORIAL + MEMORIA
    # =========================
    if not answer.startswith("Error conectando con Ollama:"):
        # Guardar en historial para próximas preguntas
        conversation_history.append({
            "role": "user",
            "content": question
        })
        conversation_history.append({
            "role": "assistant",
            "content": answer
        })

        save_memory(USER_ID, question)
        save_memory(USER_ID, answer)

    # =========================
    # 🖥️ OUTPUT
    # =========================
    print("\n🤖 Bot:\n")
    print(answer)
    print("\n" + "="*50 + "\n")