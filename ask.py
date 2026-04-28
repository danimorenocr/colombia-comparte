import requests

res = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "mistral",
        "prompt": "Hola, ¿qué puedes hacer?",
        "stream": False
    }
)

print(res.json()["response"])