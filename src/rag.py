import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from docx import Document
import uuid
import os
from pathlib import Path

# =========================
# 0. Rutas relativas
# =========================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"

# =========================
# 1. Modelo embeddings (LOCAL)
# =========================
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

file_path = DATA_DIR / "Colombia_Comparte_contenido_limpio_RAG.docx"

# =========================
# 2. Leer Word
# =========================
def read_docx(file_path):
    doc = Document(file_path)
    return doc.paragraphs

# =========================
# 3. Chunking semántico
# =========================
def semantic_chunk_docx(paragraphs):
    chunks = []
    current_title = None
    current_content = []

    for para in paragraphs:
        text = para.text.strip()

        if not text:
            continue

        is_main_title = text.startswith("🔷")

        is_subtitle = (
            ("EDIFICA" in text or "NODUS" in text or "TOP SPEAKERS" in text)
            and len(text) < 100
        )

        if is_main_title or is_subtitle:
            if current_title and current_content:
                chunks.append({
                    "title": current_title,
                    "content": " ".join(current_content)
                })

            current_title = text
            current_content = []

        else:
            current_content.append(text)

    if current_title and current_content:
        chunks.append({
            "title": current_title,
            "content": " ".join(current_content)
        })

    return chunks

# =========================
# 4. Metadata inteligente
# =========================
def create_metadata(chunk):
    title = chunk["title"].lower()

    if "edifica" in title:
        program = "edifica"
    elif "nodus" in title:
        program = "nodus"
    elif "top speakers" in title:
        program = "top_speakers"
    else:
        program = "general"

    return {
        "title": chunk["title"],
        "program": program
    }

# =========================
# 5. ChromaDB persistente 🔥
# =========================
persist_directory = str(DB_DIR)

client = chromadb.PersistentClient(path=persist_directory)

# 🔥 Control para reiniciar DB
RESET_DB = True

if RESET_DB:
    try:
        client.delete_collection("colombia_comparte")
        print("🗑️ Colección eliminada")
    except:
        pass

collection = client.get_or_create_collection(name="colombia_comparte")

# =========================
# 6. PROCESAMIENTO
# =========================
print("📄 Leyendo documento...")
paragraphs = read_docx(file_path)

print("✂️ Generando chunks semánticos...")
chunks = semantic_chunk_docx(paragraphs)

print(f"✅ Se generaron {len(chunks)} chunks\n")

# DEBUG
for c in chunks[:5]:
    print("TITLE:", c["title"])
    print("CONTENT:", c["content"][:100], "\n")

# =========================
# 7. EMBEDDINGS + GUARDADO
# =========================
documents = []
embeddings = []
metadatas = []
ids = []

print("🧠 Generando embeddings...")

for chunk in chunks:
    text = f"Sección: {chunk['title']}. Información: {chunk['content']}"

    embedding = model.encode(text).tolist()

    documents.append(text)
    embeddings.append(embedding)
    metadatas.append(create_metadata(chunk))
    ids.append(str(uuid.uuid4()))

collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids
)


print(f"\n✅ Listo! Se guardaron {len(documents)} chunks")

# =========================
# 8. QUERY + RANKING
# =========================
def query_rag(question):
    print(f"\n🔎 Pregunta: {question}\n")

    query_lower = question.lower()
    query_embedding = model.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    scored = []

    for doc, meta in zip(docs, metas):
        score = 0
        text = doc.lower()
        title = meta["title"].lower()

        # BOOST PROGRAMAS
        if "edifica" in query_lower and "edifica" in text:
            score += 3

        if "nodus" in query_lower and "nodus" in text:
            score += 3

        if "top speakers" in query_lower and "top speakers" in text:
            score += 3

        # BOOST DEFINICIÓN
        if "qué es" in query_lower or "que es" in query_lower:
            if "qué es" in title or "es un" in text:
                score += 2

        # BOOST AUDIENCIA
        if "quién" in query_lower or "quienes" in query_lower:
            if "ayuda" in title or "acompañ" in text:
                score += 3

        # SUPER BOOST exacto
        if "quién" in query_lower or "quienes" in query_lower:
            if "a quiénes ayuda" in title:
                score += 5

        # PENALIZAR ruido
        if "inscripción" in text:
            score -= 2

        scored.append((score, doc))

    scored.sort(reverse=True, key=lambda x: x[0])

    top_chunks = [d for _, d in scored[:3]]

    return top_chunks

# =========================
# 9. TEST
# =========================
query_rag("qué es edifica")
query_rag("qué hace nodus")
query_rag("a quién ayudan")