#!/usr/bin/env python3
"""
benchmark_embeddings.py
Script de benchmark pour comparer les performances des serveurs d'embedding vLLM.

Teste séquentiellement chaque configuration avec charge asynchrone batchée:
- BGE-M3 (port 8002)
- Qwen3-4B AWQ (port 8004)
- Qwen3-4B GGUF (port 8003)

Usage:
    python scripts/benchmark_embeddings.py
    python scripts/benchmark_embeddings.py --models bge-m3 qwen3-4b-awq
    python scripts/benchmark_embeddings.py --concurrency 8 16 32 64 128
    python scripts/benchmark_embeddings.py --requests 500 --warmup 50
"""

import asyncio
import aiohttp
import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional
import sys

# Configuration des modèles à tester
MODELS_CONFIG = {
    "bge-m3": {
        "name": "BGE-M3",
        "port": 8002,
        "model_id": "bge-m3-embedding",
        "expected_dims": 1024,
        "mteb_score": 63.0,
    },
    "qwen3-4b-awq": {
        "name": "Qwen3-4B AWQ",
        "port": 8004,
        "model_id": "qwen3-4b-awq-embedding",
        "expected_dims": 2560,
        "mteb_score": 69.45,
    },
    "qwen3-4b-gguf": {
        "name": "Qwen3-4B GGUF",
        "port": 8003,
        "model_id": "qwen3-4b-embedding",
        "expected_dims": 4096,
        "mteb_score": 69.45,
    },
}

# Textes de test variés (simulent des requêtes réelles)
TEST_TEXTS = [
    "Comment configurer un serveur d'embeddings avec vLLM?",
    "Machine learning et intelligence artificielle pour l'analyse de données",
    "Les meilleures pratiques de développement Python en 2024",
    "Architecture microservices avec Docker et Kubernetes",
    "Optimisation des requêtes SQL pour les bases de données volumineuses",
    "Introduction au deep learning et aux réseaux de neurones",
    "Sécurité informatique et protection des données personnelles",
    "Développement d'applications web avec React et Node.js",
    "Cloud computing AWS Azure et Google Cloud Platform",
    "DevOps et intégration continue avec Jenkins et GitLab CI",
    "The quick brown fox jumps over the lazy dog",
    "Natural language processing for semantic search applications",
    "Vector databases and similarity search at scale",
    "Transformer architectures and attention mechanisms",
    "Embedding models comparison and benchmarking methodology",
    "Production deployment of ML models with high availability",
]


@dataclass
class RequestResult:
    """Résultat d'une requête individuelle"""
    success: bool
    latency_ms: float
    dimensions: Optional[int] = None
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    """Résultat d'un benchmark pour un modèle"""
    model_name: str
    model_id: str
    port: int
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_time_s: float
    latencies_ms: List[float] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def requests_per_second(self) -> float:
        if self.total_time_s > 0:
            return self.successful_requests / self.total_time_s
        return 0.0

    @property
    def success_rate(self) -> float:
        if self.total_requests > 0:
            return (self.successful_requests / self.total_requests) * 100
        return 0.0

    @property
    def latency_p50(self) -> float:
        if self.latencies_ms:
            return statistics.median(self.latencies_ms)
        return 0.0

    @property
    def latency_p95(self) -> float:
        if self.latencies_ms:
            sorted_latencies = sorted(self.latencies_ms)
            idx = int(len(sorted_latencies) * 0.95)
            return sorted_latencies[min(idx, len(sorted_latencies) - 1)]
        return 0.0

    @property
    def latency_p99(self) -> float:
        if self.latencies_ms:
            sorted_latencies = sorted(self.latencies_ms)
            idx = int(len(sorted_latencies) * 0.99)
            return sorted_latencies[min(idx, len(sorted_latencies) - 1)]
        return 0.0

    @property
    def latency_avg(self) -> float:
        if self.latencies_ms:
            return statistics.mean(self.latencies_ms)
        return 0.0


async def check_server_health(port: int, timeout: int = 5) -> bool:
    """Vérifie si un serveur est accessible"""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"http://localhost:{port}/health",
                timeout=aiohttp.ClientTimeout(total=timeout)
            ) as response:
                return response.status == 200
    except Exception:
        return False


async def send_embedding_request(
    session: aiohttp.ClientSession,
    port: int,
    model_id: str,
    text: str,
    timeout: int = 30
) -> RequestResult:
    """Envoie une requête d'embedding et mesure la latence"""
    start_time = time.perf_counter()

    try:
        payload = {
            "input": text,
            "model": model_id
        }

        async with session.post(
            f"http://localhost:{port}/v1/embeddings",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout)
        ) as response:
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            if response.status == 200:
                data = await response.json()
                dimensions = len(data["data"][0]["embedding"])
                return RequestResult(
                    success=True,
                    latency_ms=elapsed_ms,
                    dimensions=dimensions
                )
            else:
                error_text = await response.text()
                return RequestResult(
                    success=False,
                    latency_ms=elapsed_ms,
                    error=f"HTTP {response.status}: {error_text[:100]}"
                )

    except asyncio.TimeoutError:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return RequestResult(
            success=False,
            latency_ms=elapsed_ms,
            error="Timeout"
        )
    except Exception as e:
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return RequestResult(
            success=False,
            latency_ms=elapsed_ms,
            error=str(e)[:100]
        )


async def run_benchmark(
    model_key: str,
    config: dict,
    num_requests: int,
    concurrency: int,
    warmup_requests: int = 20
) -> Optional[BenchmarkResult]:
    """Exécute un benchmark pour un modèle donné"""

    port = config["port"]
    model_id = config["model_id"]
    model_name = config["name"]

    print(f"\n{'='*60}")
    print(f"🔄 Benchmark: {model_name}")
    print(f"   Port: {port} | Concurrency: {concurrency} | Requests: {num_requests}")
    print(f"{'='*60}")

    # Vérifier la disponibilité du serveur
    print(f"   Vérification du serveur...", end=" ", flush=True)
    if not await check_server_health(port):
        print("❌ NON DISPONIBLE")
        print(f"   ⚠️  Serveur sur port {port} non accessible, skip...")
        return None
    print("✅ OK")

    # Warmup
    print(f"   Warmup ({warmup_requests} requêtes)...", end=" ", flush=True)
    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        warmup_tasks = []
        for i in range(warmup_requests):
            text = TEST_TEXTS[i % len(TEST_TEXTS)]
            warmup_tasks.append(send_embedding_request(session, port, model_id, text))
        await asyncio.gather(*warmup_tasks)
    print("✅ Terminé")

    # Benchmark principal
    print(f"   Benchmark en cours...", flush=True)

    results: List[RequestResult] = []
    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(session: aiohttp.ClientSession, text: str) -> RequestResult:
        async with semaphore:
            return await send_embedding_request(session, port, model_id, text)

    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    async with aiohttp.ClientSession(connector=connector) as session:
        start_time = time.perf_counter()

        tasks = []
        for i in range(num_requests):
            text = TEST_TEXTS[i % len(TEST_TEXTS)]
            tasks.append(bounded_request(session, text))

        # Progress indicator
        completed = 0
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1
            if completed % 100 == 0:
                print(f"      Progression: {completed}/{num_requests} ({100*completed/num_requests:.0f}%)")

        total_time = time.perf_counter() - start_time

    # Compilation des résultats
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    benchmark_result = BenchmarkResult(
        model_name=model_name,
        model_id=model_id,
        port=port,
        concurrency=concurrency,
        total_requests=num_requests,
        successful_requests=len(successful),
        failed_requests=len(failed),
        total_time_s=total_time,
        latencies_ms=[r.latency_ms for r in successful],
        errors=list(set(r.error for r in failed if r.error))[:5]  # Top 5 erreurs uniques
    )

    # Affichage résumé
    print(f"\n   📊 Résultats {model_name}:")
    print(f"      Throughput: {benchmark_result.requests_per_second:.2f} req/s")
    print(f"      Success rate: {benchmark_result.success_rate:.1f}%")
    print(f"      Latency P50: {benchmark_result.latency_p50:.1f} ms")
    print(f"      Latency P95: {benchmark_result.latency_p95:.1f} ms")
    print(f"      Latency P99: {benchmark_result.latency_p99:.1f} ms")

    if benchmark_result.errors:
        print(f"      ⚠️  Erreurs: {benchmark_result.errors[:2]}")

    return benchmark_result


def print_comparison_table(results: List[BenchmarkResult]):
    """Affiche un tableau comparatif des résultats"""

    print("\n" + "="*80)
    print("📈 TABLEAU COMPARATIF")
    print("="*80)

    # Header
    print(f"\n{'Modèle':<20} {'req/s':>10} {'P50 (ms)':>10} {'P95 (ms)':>10} {'P99 (ms)':>10} {'Success':>10}")
    print("-"*80)

    # Trier par throughput
    sorted_results = sorted(results, key=lambda r: r.requests_per_second, reverse=True)

    for i, result in enumerate(sorted_results):
        medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        print(f"{medal} {result.model_name:<17} {result.requests_per_second:>10.2f} "
              f"{result.latency_p50:>10.1f} {result.latency_p95:>10.1f} "
              f"{result.latency_p99:>10.1f} {result.success_rate:>9.1f}%")

    print("-"*80)

    # Analyse
    if len(sorted_results) >= 2:
        best = sorted_results[0]
        second = sorted_results[1]
        improvement = ((best.requests_per_second / second.requests_per_second) - 1) * 100

        print(f"\n🏆 Meilleur: {best.model_name}")
        print(f"   Throughput: {best.requests_per_second:.2f} req/s")
        print(f"   Avantage vs #{2}: +{improvement:.1f}% throughput")

        # Considérations qualité (MTEB)
        for model_key, config in MODELS_CONFIG.items():
            if config["name"] == best.model_name:
                print(f"   MTEB Score: {config['mteb_score']}")
                print(f"   Dimensions: {config['expected_dims']}")
                break


def save_results_json(results: List[BenchmarkResult], filename: str):
    """Sauvegarde les résultats en JSON"""
    data = {
        "timestamp": datetime.now().isoformat(),
        "results": []
    }

    for r in results:
        data["results"].append({
            "model_name": r.model_name,
            "model_id": r.model_id,
            "port": r.port,
            "concurrency": r.concurrency,
            "total_requests": r.total_requests,
            "successful_requests": r.successful_requests,
            "failed_requests": r.failed_requests,
            "total_time_s": r.total_time_s,
            "requests_per_second": r.requests_per_second,
            "success_rate": r.success_rate,
            "latency_p50_ms": r.latency_p50,
            "latency_p95_ms": r.latency_p95,
            "latency_p99_ms": r.latency_p99,
            "latency_avg_ms": r.latency_avg,
            "errors": r.errors,
        })

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"\n💾 Résultats sauvegardés: {filename}")


async def main():
    parser = argparse.ArgumentParser(
        description="Benchmark des serveurs d'embedding vLLM"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS_CONFIG.keys()),
        default=list(MODELS_CONFIG.keys()),
        help="Modèles à tester (défaut: tous)"
    )
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[32],
        help="Niveaux de concurrence à tester (défaut: 32)"
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=500,
        help="Nombre de requêtes par test (défaut: 500)"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Nombre de requêtes de warmup (défaut: 50)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results.json",
        help="Fichier de sortie JSON (défaut: benchmark_results.json)"
    )

    args = parser.parse_args()

    print("="*80)
    print("🚀 BENCHMARK EMBEDDINGS vLLM")
    print("="*80)
    print(f"   Modèles: {', '.join(args.models)}")
    print(f"   Concurrence: {args.concurrency}")
    print(f"   Requêtes/test: {args.requests}")
    print(f"   Warmup: {args.warmup}")
    print(f"   Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_results: List[BenchmarkResult] = []

    # Tester chaque modèle séquentiellement
    for model_key in args.models:
        config = MODELS_CONFIG[model_key]

        for concurrency in args.concurrency:
            result = await run_benchmark(
                model_key=model_key,
                config=config,
                num_requests=args.requests,
                concurrency=concurrency,
                warmup_requests=args.warmup
            )

            if result:
                all_results.append(result)

            # Pause entre les tests pour laisser le GPU respirer
            if len(args.concurrency) > 1 or len(args.models) > 1:
                print("   ⏳ Pause 5s avant le prochain test...")
                await asyncio.sleep(5)

    # Afficher la comparaison
    if all_results:
        print_comparison_table(all_results)
        save_results_json(all_results, args.output)
    else:
        print("\n❌ Aucun serveur disponible pour le benchmark!")
        print("   Vérifiez que les serveurs sont démarrés:")
        for model_key in args.models:
            config = MODELS_CONFIG[model_key]
            print(f"   - {config['name']}: docker-compose -f docker-compose.{model_key.replace('qwen3-4b-', 'qwen3-4b-')}.yml up -d")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
