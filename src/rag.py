import chromadb
from sentence_transformers import SentenceTransformer
from docx import Document
import uuid
from pathlib import Path
import requests

# =========================
# 0️⃣ RUTAS
# =========================
# Definir dónde están los archivos: datos y base de datos Chroma
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"  # Donde está el Word de contenido
DB_DIR = BASE_DIR / "chroma_db"  # Donde se guarda la BD de embeddings

# =========================
# 1️⃣ MODELO DE EMBEDDINGS
# =========================
# Este modelo convierte texto en vectores numéricos (embeddings)
# Sirve para buscar documentos SIMILARES semánticamente
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

file_path = DATA_DIR / "Colombia_Comparte_contenido_limpio_RAG.docx"

# =========================
# 2️⃣ BASE DE DATOS CHROMA
# =========================
# Chroma es una BD que guarda embeddings para búsqueda rápida
client = chromadb.PersistentClient(path=str(DB_DIR))  # Persistente = no se borra al reiniciar
collection = client.get_or_create_collection(name="colombia_comparte")  # Colección de DOCUMENTOS
memory_collection = client.get_or_create_collection(name="chat_memory")  # Colección de MEMORIA del usuario

# =========================
# 3️⃣ FUNCIONES PARA LEER WORD
# =========================
def read_docx(file_path):
    """Lee el archivo Word y extrae todos los párrafos"""
    doc = Document(file_path)
    return doc.paragraphs


def semantic_chunk_docx(paragraphs):
    """
    Divide el documento en CHUNKS inteligentes:
    - Detecta títulos (empiezan con 🔷)
    - Agrupa contenido bajo cada título
    - Crea chunks coherentes
    """
    chunks = []
    current_title = None
    current_content = []

    for para in paragraphs:
        text = para.text.strip()

        if not text:
            continue

        # Detectar títulos principales
        is_main_title = text.startswith("🔷")
        # Detectar subtítulos (programas)
        is_subtitle = (
            ("EDIFICA" in text or "NODUS" in text or "TOP SPEAKERS" in text)
            and len(text) < 100
        )

        if is_main_title or is_subtitle:
            # Guardar el chunk anterior si existe
            if current_title and current_content:
                chunks.append({
                    "title": current_title,
                    "content": " ".join(current_content)
                })
            # Empezar nuevo chunk
            current_title = text
            current_content = []
        else:
            # Agregar línea al contenido actual
            current_content.append(text)

    # Guardar último chunk
    if current_title and current_content:
        chunks.append({
            "title": current_title,
            "content": " ".join(current_content)
        })

    return chunks


def create_metadata(chunk):
    """
    Crea metadatos para cada chunk
    Sirve para filtrar búsquedas por programa (EDIFICA, NODUS, etc)
    """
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
# 4️⃣ INICIALIZAR DOCUMENTOS (solo 1ª vez)
# =========================
def initialize_documents():
    """
    Carga documentos a Chroma, PERO SOLO SI LA BD ESTÁ VACÍA
    Si ya hay documentos, no hace nada (evita duplicados)
    """
    if collection.count() > 0:
        print(f"✅ Ya hay {collection.count()} documentos\n")
        return

    print("📄 Cargando documento...")
    paragraphs = read_docx(file_path)
    chunks = semantic_chunk_docx(paragraphs)  # Dividir en trozos

    documents, embeddings, metadatas, ids = [], [], [], []

    for chunk in chunks:
        # Combinar título + contenido para mejor búsqueda
        text = f"Sección: {chunk['title']}. Información: {chunk['content']}"
        emb = model.encode(text).tolist()  # Convertir texto a vector

        documents.append(text)
        embeddings.append(emb)
        metadatas.append(create_metadata(chunk))
        ids.append(str(uuid.uuid4()))

    # Guardar todo en Chroma
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    print(f"✅ {len(documents)} documentos cargados\n")


print("⏳ Inicializando DB...")
initialize_documents()  # Ejecutar al importar

# =========================
# 5️⃣ FUNCIÓN PARA EMBEDDINGS
# =========================
def get_embedding(text):
    """Convierte cualquier texto en embedding (vector numérico)"""
    return model.encode(text).tolist()

# =========================
# 6️⃣ FILTRO DE IMPORTANCIA
# =========================
def is_important(text):
    """Decide si guardar un mensaje en memoria del usuario o descartar"""
    text = text.lower().strip()

    # Ignorar mensajes muy cortos
    if len(text) < 25:
        return False

    # Ignorar palabras sin valor
    useless = ["hola", "gracias", "ok", "si", "no"]
    if text in useless:
        return False

    return True

# =========================
# 7️⃣ RESUMIR CON LLM 🔥
# =========================
def summarize(text):
    """
    Usa Ollama para resumir el mensaje del usuario
    Esto hace que la memoria sea más útil
    """
    prompt = f"""
Resume este mensaje como contexto útil del usuario.
Hazlo general y corto (1 línea).

Mensaje:
{text}

Resumen:
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2:latest",
                "prompt": prompt,
                "stream": False
            },
            timeout=25
        )

        return response.json()["response"].strip()

    except Exception:
        # Si falla Ollama, usar los primeros 100 caracteres
        return text[:100]

# =========================
# 8️⃣ EVITAR DUPLICADOS
# =========================
def memory_exists(summary, user_id):
    """Checkea si este resumen ya está guardado para este usuario"""
    results = memory_collection.get()

    for meta in results.get("metadatas", []):
        if meta["user_id"] == user_id and summary in meta["memory"]:
            return True

    return False

# =========================
# 9️⃣ GUARDAR MEMORIA
# =========================
def save_memory(user_id, text):
    """
    Guarda información útil del usuario en memoria
    - Filtra mensajes sin valor
    - Resume con LLM
    - Evita duplicados
    """
    if not is_important(text):
        return

    summary = summarize(text)

    if memory_exists(summary, user_id):
        return

    embedding = get_embedding(summary)

    memory_collection.add(
        ids=[str(uuid.uuid4())],
        embeddings=[embedding],
        metadatas=[{
            "user_id": user_id,
            "memory": summary
        }]
    )

# =========================
# 🔟 RECUPERAR MEMORIA
# =========================
def retrieve_memory(question, user_id, k=2):
    """
    Busca información que el usuario haya dicho antes
    Retorna los 2 resultados más similares
    """
    query_embedding = get_embedding(question)

    results = memory_collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    memories = []
    for meta in results["metadatas"][0]:
        if meta["user_id"] == user_id:
            memories.append(meta["memory"])

    return memories

# =========================
# 1️⃣1️⃣ BUSCAR EN DOCUMENTOS (RAG)
# =========================
def query_rag(question):
    """
    Busca documentos similares en Chroma
    LUEGO aplica RANKING inteligente:
    - Bonus si menciona programas (EDIFICA, NODUS)
    - Bonus si responde "qué es"
    - Penaliza información de inscripción
    Retorna los 3 mejores
    """
    query_lower = question.lower()
    query_embedding = model.encode(question).tolist()

    # Buscar los 5 más similares en Chroma
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    scored = []

    # Aplicar SCORING INTELIGENTE
    for doc, meta in zip(docs, metas):
        score = 0
        text = doc.lower()

        # Bonus si pregunta sobre EDIFICA Y encontramos EDIFICA
        if "edifica" in query_lower and "edifica" in text:
            score += 3
        # Bonus si pregunta sobre NODUS Y encontramos NODUS
        if "nodus" in query_lower and "nodus" in text:
            score += 3            
        # Bonus para TOP SPEAKERS
        if any(word in query_lower for word in ["top speakers", "speakers", "conferencias"]):
            if "top speakers" in text:
                score += 3
        # Bonus para preguntas "qué es"
        if "qué es" in query_lower and "es un" in text:
            score += 2
        # Bonus para "quién puede"
        if "quién" in query_lower and "ayuda" in text:
            score += 3
        # Penalidad: no devolver info de inscripción si no pregunta específicamente
        if "inscripción" in text:
            score -= 2

        scored.append((score, doc))

    # Ordenar por score y retornar los 3 mejores
    scored.sort(reverse=True, key=lambda x: x[0])

    return [d for _, d in scored[:3]]