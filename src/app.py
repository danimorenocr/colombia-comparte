import sys
from pathlib import Path

# Añadir src al path para imports
sys.path.insert(0, str(Path(__file__).parent))

from rag import query_rag
from ollama_client import generate_answer

conversation_history = []
print("🤖 Asistente Colombia Comparte (escribe 'salir' para terminar)\n")

while True:
    question = input("👤 Tú: ")

    if question.lower() in ["salir", "exit", "quit"]:
        print("\n👋 Cerrando conversación...")
        break

    # 🔥 obtener contexto del RAG
    top_chunks = query_rag(question)

    # 🔥 generar respuesta con Ollama
    answer = generate_answer(question, top_chunks)

    print("\n🤖 Bot:\n")
    print(answer)
    print("\n" + "="*50 + "\n")