from sentence_transformers import SentenceTransformer
from google import genai

from valai_backend.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL_NAME,
)


print("Loading embedding model on CPU...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")

print("Initializing Gemini client...")
gemini_client = genai.Client(api_key=GEMINI_API_KEY)
