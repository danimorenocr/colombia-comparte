from typing import Dict, List
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Añadir src al path para imports
sys.path.insert(0, str(Path(__file__).parent))

from ollama_client import generate_answer
from rag import query_rag, retrieve_memory, save_memory


MAX_HISTORY_TURNS = 6
DEFAULT_USER_ID = "user_1"


# In-memory conversation history per user_id.
conversation_histories: Dict[str, List[dict]] = {}


class ChatRequest(BaseModel):
    message: str = Field(default="", description="Mensaje del usuario")
    country: str | None = Field(default=None, description="País del usuario")
    language: str | None = Field(default=None, description="Idioma del usuario")
    action: str | None = Field(default=None, description="Acción (ej: initial)")
    user_id: str = Field(default=DEFAULT_USER_ID, min_length=1)


class ChatResponse(BaseModel):
    reply: str | None = None
    messages: list[str] | None = None
    user_id: str
    used_context_chunks: int = 0
    used_memory_chunks: int = 0


app = FastAPI(title="Colombia Comparte API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def is_small_talk(text: str) -> bool:
    text = text.lower().strip()

    small_talk = [
        "hola",
        "buenas",
        "hello",
        "como estas",
        "cómo estás",
        "que tal",
        "qué tal",
    ]

    return any(text == s for s in small_talk)


def get_history(user_id: str) -> List[dict]:
    return conversation_histories.setdefault(user_id, [])


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    message = payload.message.strip()
    user_id = payload.user_id.strip()
    country = payload.country
    language = payload.language

    if payload.action == "initial":
        # Usar el modelo LLM para que genere el mensaje de bienvenida traducido al idioma solicitado.
        answer = generate_answer("", [], [], country=country, language=language, is_initial=True)
            
        return ChatResponse(
            messages=[answer],
            reply=answer,
            user_id=user_id,
            used_context_chunks=0,
            used_memory_chunks=0,
        )

    if not message:
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacio")

    if is_small_talk(message):
        return ChatResponse(
            reply="!Hola! En que puedo ayudarte sobre Colombia Comparte?",
            user_id=user_id,
            used_context_chunks=0,
            used_memory_chunks=0,
        )

    top_chunks = query_rag(message)
    memory_chunks = retrieve_memory(message, user_id)

    if len(top_chunks) == 0 and not memory_chunks:
        return ChatResponse(
            reply="No tengo suficiente informacion para responder esa pregunta con los datos disponibles.",
            user_id=user_id,
            used_context_chunks=0,
            used_memory_chunks=0,
        )

    combined_context = memory_chunks + top_chunks
    history = get_history(user_id)
    recent_history = history[-MAX_HISTORY_TURNS:]

    answer = generate_answer(message, combined_context, recent_history, country=country, language=language)

    if not answer.startswith("Error conectando con Ollama:"):
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": answer})

        save_memory(user_id, message)
        save_memory(user_id, answer)

    return ChatResponse(
        reply=answer,
        user_id=user_id,
        used_context_chunks=len(top_chunks),
        used_memory_chunks=len(memory_chunks),
    )