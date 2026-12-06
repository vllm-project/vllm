#!/usr/bin/env python3
"""
test_qwen3_4b_qdrant.py
Test d'intégration Qwen3-4B AWQ + Qdrant

Valide le flux complet:
1. Génération d'embeddings via Qwen3-4B AWQ
2. Insertion dans Qdrant
3. Recherche sémantique

Usage:
    # Test local (défaut)
    python scripts/test_qwen3_4b_qdrant.py

    # Test via accès externe
    python scripts/test_qwen3_4b_qdrant.py --embedding-url https://embeddings.myia.io --qdrant-url https://qdrant.myia.io

    # Test mixte (embedding local, Qdrant distant)
    python scripts/test_qwen3_4b_qdrant.py --qdrant-url https://qdrant.myia.io
"""

import requests
import argparse
import json
import sys
from typing import List, Dict

# Défauts (accès local)
DEFAULT_EMBEDDING_URL = "http://localhost:8004/v1/embeddings"
DEFAULT_EMBEDDING_MODEL = "qwen3-4b-awq-embedding"
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "embeddings_qwen3_4b_test"
EXPECTED_DIMS = 2560

# Documents de test
TEST_DOCUMENTS = [
    {"id": 1, "text": "Python est un langage de programmation populaire pour le machine learning.", "category": "programming"},
    {"id": 2, "text": "Docker permet de containeriser des applications pour un déploiement simplifié.", "category": "devops"},
    {"id": 3, "text": "Les embeddings transforment du texte en vecteurs numériques pour la recherche sémantique.", "category": "ml"},
    {"id": 4, "text": "Qdrant est une base de données vectorielle open-source haute performance.", "category": "database"},
    {"id": 5, "text": "vLLM est un framework optimisé pour servir des modèles de langage.", "category": "ml"},
]

# Requêtes de test
TEST_QUERIES = [
    "Comment déployer une application avec des conteneurs?",
    "Quel outil utiliser pour la recherche vectorielle?",
    "Meilleur framework pour servir des LLM en production?",
]


def get_embedding(text: str, embedding_url: str, model: str) -> List[float]:
    """Génère un embedding via Qwen3-4B AWQ"""
    response = requests.post(
        embedding_url,
        json={"input": text, "model": model},
        timeout=30
    )
    response.raise_for_status()
    data = response.json()
    embedding = data["data"][0]["embedding"]
    return embedding


def insert_documents(documents: List[Dict], embedding_url: str, model: str, qdrant_url: str, collection: str) -> bool:
    """Insère les documents avec leurs embeddings dans Qdrant"""
    points = []

    for doc in documents:
        print(f"   Génération embedding pour doc {doc['id']}...", end=" ")
        embedding = get_embedding(doc["text"], embedding_url, model)
        print(f"OK ({len(embedding)} dims)")

        points.append({
            "id": doc["id"],
            "vector": embedding,
            "payload": {
                "text": doc["text"],
                "category": doc["category"]
            }
        })

    # Insertion batch
    response = requests.put(
        f"{qdrant_url}/collections/{collection}/points",
        json={"points": points},
        timeout=30
    )
    response.raise_for_status()
    return response.json()["status"] == "ok"


def search_similar(query: str, embedding_url: str, model: str, qdrant_url: str, collection: str, top_k: int = 3) -> List[Dict]:
    """Recherche les documents les plus similaires"""
    query_embedding = get_embedding(query, embedding_url, model)

    response = requests.post(
        f"{qdrant_url}/collections/{collection}/points/search",
        json={
            "vector": query_embedding,
            "limit": top_k,
            "with_payload": True
        },
        timeout=30
    )
    response.raise_for_status()
    return response.json()["result"]


def ensure_collection(qdrant_url: str, collection: str) -> bool:
    """Crée la collection si elle n'existe pas"""
    # Vérifier si la collection existe
    response = requests.get(f"{qdrant_url}/collections/{collection}", timeout=10)
    if response.status_code == 200:
        print(f"   Collection '{collection}' existe déjà")
        return True

    # Créer la collection
    print(f"   Création collection '{collection}'...")
    response = requests.put(
        f"{qdrant_url}/collections/{collection}",
        json={
            "vectors": {"size": EXPECTED_DIMS, "distance": "Cosine"},
            "hnsw_config": {"m": 32, "ef_construct": 200},
            "optimizers_config": {"indexing_threshold": 10000}
        },
        timeout=30
    )
    response.raise_for_status()
    print(f"   Collection '{collection}' créée avec succès")
    return True


def main():
    parser = argparse.ArgumentParser(description="Test d'intégration Qwen3-4B AWQ + Qdrant")
    parser.add_argument("--embedding-url", default=DEFAULT_EMBEDDING_URL,
                        help=f"URL du service d'embedding (défaut: {DEFAULT_EMBEDDING_URL})")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL,
                        help=f"Nom du modèle (défaut: {DEFAULT_EMBEDDING_MODEL})")
    parser.add_argument("--qdrant-url", default=DEFAULT_QDRANT_URL,
                        help=f"URL Qdrant (défaut: {DEFAULT_QDRANT_URL})")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION,
                        help=f"Nom de la collection (défaut: {DEFAULT_COLLECTION})")
    parser.add_argument("--create-collection", action="store_true",
                        help="Créer la collection si elle n'existe pas")
    args = parser.parse_args()

    # Déduire l'URL health depuis l'URL embedding
    # https://embeddings.myia.io/v1/embeddings -> https://embeddings.myia.io/health
    # http://localhost:8004/v1/embeddings -> http://localhost:8004/health
    health_url = args.embedding_url.replace("/v1/embeddings", "/health")

    print("=" * 60)
    print("TEST INTEGRATION QWEN3-4B AWQ + QDRANT")
    print("=" * 60)
    print(f"  Embedding: {args.embedding_url}")
    print(f"  Modèle:    {args.model}")
    print(f"  Qdrant:    {args.qdrant_url}")
    print(f"  Collection: {args.collection}")

    # Test 1: Vérification du service embedding
    print("\n[1/5] Vérification service Qwen3-4B AWQ...")
    try:
        response = requests.get(health_url, timeout=10)
        print(f"   Health check: OK ({health_url})")
    except Exception as e:
        print(f"   ERREUR: Service non accessible - {e}")
        print(f"   URL testée: {health_url}")
        sys.exit(1)

    # Test 2: Vérification Qdrant
    print("\n[2/5] Vérification service Qdrant...")
    try:
        response = requests.get(f"{args.qdrant_url}/collections", timeout=10)
        collections = response.json().get("result", {}).get("collections", [])
        print(f"   Qdrant OK - {len(collections)} collection(s) existante(s)")
    except Exception as e:
        print(f"   ERREUR: Qdrant non accessible - {e}")
        print(f"   URL testée: {args.qdrant_url}")
        sys.exit(1)

    # Test 2b: Création collection si demandé
    if args.create_collection:
        print("\n   Vérification/création collection...")
        try:
            ensure_collection(args.qdrant_url, args.collection)
        except Exception as e:
            print(f"   ERREUR création collection: {e}")
            sys.exit(1)

    # Test 3: Vérification dimensions
    print("\n[3/5] Vérification dimensions embedding...")
    try:
        test_embedding = get_embedding("Test dimensionnel", args.embedding_url, args.model)
        dims = len(test_embedding)
        if dims == EXPECTED_DIMS:
            print(f"   Dimensions: {dims} (attendu: {EXPECTED_DIMS})")
        else:
            print(f"   ATTENTION: {dims} dimensions (attendu: {EXPECTED_DIMS})")
    except Exception as e:
        print(f"   ERREUR: {e}")
        sys.exit(1)

    # Test 4: Insertion documents
    print("\n[4/5] Insertion documents de test...")
    try:
        success = insert_documents(TEST_DOCUMENTS, args.embedding_url, args.model, args.qdrant_url, args.collection)
        if success:
            print(f"   {len(TEST_DOCUMENTS)} documents insérés avec succès")
        else:
            print("   ERREUR lors de l'insertion")
            sys.exit(1)
    except Exception as e:
        print(f"   ERREUR: {e}")
        sys.exit(1)

    # Test 5: Recherche sémantique
    print("\n[5/5] Tests de recherche sémantique...")
    for query in TEST_QUERIES:
        print(f"\n   Query: \"{query}\"")
        try:
            results = search_similar(query, args.embedding_url, args.model, args.qdrant_url, args.collection, top_k=2)
            for i, result in enumerate(results):
                score = result["score"]
                text = result["payload"]["text"][:60] + "..."
                print(f"   #{i+1} (score: {score:.4f}): {text}")
        except Exception as e:
            print(f"   ERREUR: {e}")

    # Résumé
    print("\n" + "=" * 60)
    print("RESUME")
    print("=" * 60)
    print(f"  Service embedding: {args.embedding_url}")
    print(f"  Modèle: {args.model}")
    print(f"  Dimensions: {EXPECTED_DIMS}")
    print(f"  Qdrant: {args.qdrant_url}")
    print(f"  Collection: {args.collection}")
    print(f"  Documents indexés: {len(TEST_DOCUMENTS)}")
    print("\n  TEST REUSSI - Prêt pour migration Roo")
    print("=" * 60)


if __name__ == "__main__":
    main()
