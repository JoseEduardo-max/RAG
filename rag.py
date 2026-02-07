from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. Carrega modelo local (primeira vez baixa, depois é offline)
modelo = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Função de embedding local
def gerar_embedding(texto):
    return modelo.encode(texto)

# 3. Carrega documentos
with open("data/docs.txt", "r", encoding="utf-8") as f:
    documentos = [linha.strip() for linha in f.readlines() if linha.strip()]

# 4. Gera embeddings dos documentos
embeddings_docs = np.array([gerar_embedding(doc) for doc in documentos])

# 5. Pergunta do usuário
pergunta = input("Pergunta: ")

pergunta_expandida = (
    f"Pergunta do usuário: {pergunta}. "
    "Explique o conceito, definição e funcionamento."
)

embedding_pergunta = gerar_embedding(pergunta_expandida)

# 6. Similaridade
similaridades = cosine_similarity(
    [embedding_pergunta],
    embeddings_docs
)[0]

# 7. Ranking dos documentos (RAG real)
indices_ordenados = np.argsort(similaridades)[::-1]

print("\n📊 Top documentos encontrados:")
for i in indices_ordenados[:3]:
    print(f"- Score: {similaridades[i]:.3f} | {documentos[i]}")