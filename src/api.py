from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ollama_client import generate_answer
from rag import query_rag, retrieve_memory, save_memory


MAX_HISTORY_TURNS = 6
DEFAULT_USER_ID = "user_1"


# In-memory conversation history per user_id.
conversation_histories: Dict[str, List[dict]] = {}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    user_id: str = Field(default=DEFAULT_USER_ID, min_length=1)


class ChatResponse(BaseModel):
    answer: str
    user_id: str
    used_context_chunks: int
    used_memory_chunks: int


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
    question = payload.question.strip()
    user_id = payload.user_id.strip()

    if not question:
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacia")

    if not user_id:
        raise HTTPException(status_code=400, detail="El user_id no puede estar vacio")

    if is_small_talk(question):
        return ChatResponse(
            answer="!Hola! En que puedo ayudarte sobre Colombia Comparte?",
            user_id=user_id,
            used_context_chunks=0,
            used_memory_chunks=0,
        )

    top_chunks = query_rag(question)
    memory_chunks = retrieve_memory(question, user_id)

    if len(top_chunks) == 0 and not memory_chunks:
        return ChatResponse(
            answer="No tengo suficiente informacion para responder esa pregunta con los datos disponibles.",
            user_id=user_id,
            used_context_chunks=0,
            used_memory_chunks=0,
        )

    combined_context = memory_chunks + top_chunks
    history = get_history(user_id)
    recent_history = history[-MAX_HISTORY_TURNS:]

    answer = generate_answer(question, combined_context, recent_history)

    if not answer.startswith("Error conectando con Ollama:"):
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})

        save_memory(user_id, question)
        save_memory(user_id, answer)

    return ChatResponse(
        answer=answer,
        user_id=user_id,
        used_context_chunks=len(top_chunks),
        used_memory_chunks=len(memory_chunks),
    )