# 🧠 Proyecto RAG: Sistema de Búsqueda y Generación de Respuestas Local

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Database-orange)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)

Este proyecto es un sistema de **Generación Aumentada por Recuperación (RAG)** que funciona de manera 100% local. Permite procesar documentos Word (`.docx`), convertirlos en fragmentos semánticos (embeddings) usando `sentence-transformers`, almacenarlos en una base de datos vectorial (`ChromaDB`) y luego hacer preguntas sobre estos documentos usando un modelo de lenguaje local a través de `Ollama`.

---

## ✨ Características

- 📄 **Procesamiento de Documentos:** Lee y extrae texto de archivos Word (`.docx`).
- 🧩 **Búsqueda Semántica:** Divide los textos en "chunks" y los almacena vectorialmente para encontrar el contexto más relevante a la pregunta.
- 🤖 **IA 100% Local:** Integración con Ollama para generar respuestas utilizando modelos LLM en tu propia máquina (sin depender de APIs de pago como OpenAI y garantizando la privacidad de tus datos).
- 💬 **Interfaz de Chat por Consola:** Una experiencia de usuario sencilla e interactiva directamente en la terminal.

---

## 🛠️ Requisitos Previos

Antes de comenzar, asegúrate de tener instalado:

1. **Python 3.10+**
2. **[Ollama](https://ollama.com/)** instalado y ejecutándose en tu máquina.
3. Un modelo descargado en Ollama (por ejemplo, `llama3`, `mistral` o el que estés utilizando). Puedes descargarlo ejecutando en tu terminal:
   ```bash
   ollama run llama3
   ```

---

## 🚀 Instalación y Configuración

Sigue estos pasos para configurar el entorno del proyecto:

1. **Clonar o descargar el repositorio** y navegar a la carpeta del proyecto.
   
2. **Crear un entorno virtual:**
   ```bash
   python -m venv .venv
   ```

3. **Activar el entorno virtual:**
   - En **Windows**:
     ```bash
     .\.venv\Scripts\activate
     ```
   - En **macOS/Linux**:
     ```bash
     source .venv/bin/activate
     ```

4. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Uso

El proyecto consta principalmente de los siguientes archivos para su ejecución:

1. **Asegúrate de que Ollama esté corriendo** en el fondo.
2. Ejecuta la aplicación principal para iniciar el chat interactivo:
   ```bash
   python app.py
   ```
3. Escribe tus preguntas en la consola y la IA te responderá basándose en la información contenida en la base de datos de documentos.

---

## 📂 Estructura del Proyecto

```text
📁 Proyecto Integrador
│
├── 📄 app.py              # Punto de entrada principal y lógica de la interfaz de chat.
├── 📄 rag.py              # Lógica de RAG: procesamiento de documentos, embeddings y ChromaDB.
├── 📄 ollama_client.py    # Cliente HTTP para conectarse a la API local de Ollama.
├── 📄 ask.py              # Script adicional para consultas o experimentación.
├── 📄 requirements.txt    # Dependencias del proyecto.
├── 📄 .gitignore          # Archivos y carpetas ignorados por Git.
└── 📁 .venv/              # Entorno virtual (no incluido en el control de versiones).
```

---

## ⚙️ Tecnologías Utilizadas

- **[ChromaDB](https://www.trychroma.com/):** Base de datos vectorial ligera y rápida.
- **[Sentence-Transformers](https://www.sbert.net/):** Para crear los embeddings de los documentos.
- **[Python-docx](https://python-docx.readthedocs.io/):** Para la manipulación y lectura de documentos de Word.
- **[Ollama](https://ollama.com/):** Motor para correr grandes modelos de lenguaje (LLM) de manera local.

---

*Desarrollado con ❤️ para el Proyecto Integrador.*
