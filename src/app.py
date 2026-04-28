import sys
from pathlib import Path

# Añadir src al path para imports
sys.path.insert(0, str(Path(__file__).parent))

from rag import query_rag
from ollama_client import generate_answer

conversation_history = []
MAX_HISTORY_TURNS = 6
print("🤖 Asistente Colombia Comparte (escribe 'salir' para terminar)\n")

while True:
    question = input("👤 Tú: ")

    if question.lower() in ["salir", "exit", "quit"]:
        print("\n👋 Cerrando conversación...")
        break

    # 🔥 obtener contexto del RAG
    top_chunks = query_rag(question)

    recent_history = conversation_history[-MAX_HISTORY_TURNS:]

    # 🔥 generar respuesta con Ollama
    answer = generate_answer(question, top_chunks, recent_history)

    if not answer.startswith("Error conectando con Ollama:"):
        conversation_history.append({
            "role": "user",
            "content": question
        })
        conversation_history.append({
            "role": "assistant",
            "content": answer
        })

    print("\n🤖 Bot:\n")
    print(answer)
    print("\n" + "="*50 + "\n")
