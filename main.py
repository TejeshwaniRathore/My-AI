#!/usr/bin/env python3
import json
import math
import random
import threading
import time
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

DIMS = 16
OLLAMA_URL = "http://127.0.0.1:11434"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL = "llama3.2"


def euclidean(a, b):
    return math.sqrt(sum((x-y)*(x-y) for x, y in zip(a, b)))


def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = sum(x*x for x in a)
    nb = sum(y*y for y in b)
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - dot / (math.sqrt(na) * math.sqrt(nb))


def manhattan(a, b):
    return sum(abs(x-y) for x, y in zip(a, b))


def distance(name):
    return {"cosine": cosine, "euclidean": euclidean, "manhattan": manhattan}.get(name, euclidean)


class BruteForce:
    def __init__(self):
        self.items = []

    def insert(self, item):
        self.items.append(item)

    def remove(self, item_id):
        self.items = [item for item in self.items if item["id"] != item_id]

    def knn(self, query, k, metric):
        fn = distance(metric)
        results = [(fn(query, item["emb"]), item["id"])
                   for item in self.items]
        results.sort(key=lambda x: (x[0], x[1]))
        return results[:k]


class KDTree:
    def __init__(self, dims):
        self.dims = dims
        self.root = None

    def _insert(self, node, item, depth):
        if node is None:
            return {"item": item, "left": None, "right": None}
        axis = depth % self.dims
        if item["emb"][axis] < node["item"]["emb"][axis]:
            node["left"] = self._insert(node["left"], item, depth + 1)
        else:
            node["right"] = self._insert(node["right"], item, depth + 1)
        return node

    def insert(self, item):
        self.root = self._insert(self.root, item, 0)

    def rebuild(self, items):
        self.root = None
        for item in items:
            self.insert(item)

    def knn(self, query, k, metric):
        fn = distance(metric)
        heap = []

        def visit(node, depth):
            if node is None:
                return
            item = node["item"]
            d = fn(query, item["emb"])
            heap.append((d, item["id"]))
            heap.sort(reverse=True)
            if len(heap) > k:
                heap.pop(0)
            axis = depth % self.dims
            diff = query[axis] - item["emb"][axis]
            closer = node["left"] if diff < 0 else node["right"]
            farther = node["right"] if diff < 0 else node["left"]
            visit(closer, depth + 1)
            if len(heap) < k or abs(diff) < heap[0][0]:
                visit(farther, depth + 1)

        visit(self.root, 0)
        return sorted((d, item_id) for d, item_id in heap)


class HNSW:
    def __init__(self, m=16, ef_build=200):
        self.m = m
        self.ef_build = ef_build
        self.graph = {}
        self.entry = None
        self.top_layer = -1
        self.ml = 1.0 / math.log(m)
        self.rng = random.Random(42)

    def _level(self):
        return int(math.floor(-math.log(max(self.rng.random(), 1e-12)) * self.ml))

    def insert(self, item, metric="cosine"):
        item_id = item["id"]
        level = self._level()
        self.graph[item_id] = {"item": item, "level": level, "neighbors": [[] for _ in range(level + 1)]}
        if self.entry is None:
            self.entry = item_id
            self.top_layer = level
            return

        ep = self.entry
        fn = distance(metric)
        for layer in range(self.top_layer, min(self.top_layer, level) - 1, -1):
            if layer > level:
                continue
            ep = self._search_layer(item["emb"], ep, 1, layer, fn)[0][1]
        for layer in range(min(self.top_layer, level), -1, -1):
            candidates = self._search_layer(item["emb"], ep, self.ef_build, layer, fn)
            max_neighbors = self.m * 2 if layer == 0 else self.m
            selected = [candidate_id for _, candidate_id in candidates[:max_neighbors]]
            self.graph[item_id]["neighbors"][layer] = selected
            for neighbor_id in selected:
                neighbor = self.graph.get(neighbor_id)
                if neighbor:
                    while len(neighbor["neighbors"] ) <= layer:
                        neighbor["neighbors"].append([])
                    if item_id not in neighbor["neighbors"][layer]:
                        neighbor["neighbors"][layer].append(item_id)
                        if len(neighbor["neighbors"][layer]) > max_neighbors:
                            neighbor["neighbors"][layer].pop()

        if level > self.top_layer:
            self.entry = item_id
            self.top_layer = level

    def _search_layer(self, query, entry, ef, layer, fn):
        if entry not in self.graph:
            return []
        visited = {entry}
        candidates = [(fn(query, self.graph[entry]["item"]["emb"]), entry)]
        found = list(candidates)
        while candidates:
            candidates.sort()
            current_distance, current_id = candidates.pop(0)
            if len(found) >= ef:
                worst = max(found)
                if current_distance > worst[0]:
                    break
            node = self.graph.get(current_id)
            if not node or layer >= len(node["neighbors"]):
                continue
            for neighbor_id in node["neighbors"][layer]:
                if neighbor_id in visited or neighbor_id not in self.graph:
                    continue
                visited.add(neighbor_id)
                nd = fn(query, self.graph[neighbor_id]["item"]["emb"])
                if len(found) < ef:
                    found.append((nd, neighbor_id))
                    candidates.append((nd, neighbor_id))
                elif nd < max(found)[0]:
                    found.append((nd, neighbor_id))
                    candidates.append((nd, neighbor_id))
                    found.sort(reverse=True)
                    found.pop(0)
        return sorted(found)

    def knn(self, query, k, ef, metric):
        if not self.graph:
            return []
        fn = distance(metric)
        ep = self.entry
        for layer in range(self.top_layer, 0, -1):
            if layer < len(self.graph[ep]["neighbors"]):
                result = self._search_layer(query, ep, 1, layer, fn)
                if result:
                    ep = result[0][1]
        return self._search_layer(query, ep, max(k, ef), 0, fn)[:k]

    def remove(self, item_id):
        node = self.graph.pop(item_id, None)
        if not node:
            return
        for neighbors in node["neighbors"]:
            for neighbor_id in neighbors:
                neighbor = self.graph.get(neighbor_id)
                if neighbor:
                    for layer_neighbors in neighbor["neighbors"]:
                        if item_id in layer_neighbors:
                            layer_neighbors.remove(item_id)
        if item_id == self.entry:
            self.entry = next(iter(self.graph), None)
            self.top_layer = max((n["level"] for n in self.graph.values()), default=-1)

    def info(self):
        if not self.graph:
            return {"topLayer": -1, "nodeCount": 0, "nodesPerLayer": [], "edgesPerLayer": [], "nodes": [], "edges": []}
        max_layer = max(n["level"] for n in self.graph.values())
        nodes_per_layer = [sum(n["level"] >= layer for n in self.graph.values()) for layer in range(max_layer + 1)]
        edges_per_layer = [sum(len(n["neighbors"][layer]) if len(n["neighbors"]) > layer else 0 for n in self.graph.values()) for layer in range(max_layer + 1)]
        nodes = [{"id": n["item"]["id"], "metadata": n["item"]["metadata"], "category": n["item"]["category"], "maxLyr": n["level"]} for n in self.graph.values()]
        edges = []
        for item_id, node in self.graph.items():
            for layer, neighbors in enumerate(node["neighbors"]):
                for neighbor_id in neighbors:
                    if item_id < neighbor_id:
                        edges.append({"src": item_id, "dst": neighbor_id, "lyr": layer})
        return {"topLayer": max_layer, "nodeCount": len(self.graph), "nodesPerLayer": nodes_per_layer, "edgesPerLayer": edges_per_layer, "nodes": nodes, "edges": edges}


class VectorDB:
    def __init__(self, dims):
        self.dims = dims
        self.store = {}
        self.brute = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.next_id = 1
        self.lock = threading.RLock()

    def insert(self, metadata, category, emb):
        with self.lock:
            item = {"id": self.next_id, "metadata": metadata, "category": category, "emb": emb}
            self.next_id += 1
            self.store[item["id"]] = item
            self.brute.insert(item)
            self.kdt.insert(item)
            self.hnsw.insert(item)
            return item["id"]

    def remove(self, item_id):
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.brute.remove(item_id)
            self.hnsw.remove(item_id)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, query, k, metric, algo):
        with self.lock:
            start = time.perf_counter_ns()
            if algo == "bruteforce":
                raw = self.brute.knn(query, k, metric)
            elif algo == "kdtree":
                raw = self.kdt.knn(query, k, metric)
            else:
                raw = self.hnsw.knn(query, k, 50, metric)
            us = (time.perf_counter_ns() - start) // 1000
            results = [{"id": item_id, "metadata": self.store[item_id]["metadata"], "category": self.store[item_id]["category"], "distance": d, "embedding": self.store[item_id]["emb"]}
                       for d, item_id in raw if item_id in self.store]
            return results, us

    def benchmark(self, query, k, metric):
        with self.lock:
            timings = []
            for fn in (lambda: self.brute.knn(query, k, metric), lambda: self.kdt.knn(query, k, metric), lambda: self.hnsw.knn(query, k, 50, metric)):
                start = time.perf_counter_ns()
                fn()
                timings.append((time.perf_counter_ns() - start) // 1000)
            return timings


DEMO_ITEMS = [
('Linked List: nodes connected by pointers', 'cs', [0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]),
('Binary Search Tree: O(log n) search and insert', 'cs', [0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]),
('Dynamic Programming: memoization overlapping subproblems', 'cs', [0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]),
('Graph BFS and DFS: breadth and depth first traversal', 'cs', [0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]),
('Hash Table: O(1) lookup with collision chaining', 'cs', [0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]),
('Calculus: derivatives integrals and limits', 'math', [0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]),
('Linear Algebra: matrices eigenvalues eigenvectors', 'math', [0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]),
('Probability: distributions random variables Bayes theorem', 'math', [0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]),
('Number Theory: primes modular arithmetic RSA cryptography', 'math', [0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]),
('Combinatorics: permutations combinations generating functions', 'math', [0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]),
('Neapolitan Pizza: wood-fired dough San Marzano tomatoes', 'food', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]),
('Sushi: vinegared rice raw fish and nori rolls', 'food', [0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]),
('Ramen: noodle soup with chashu pork and soft-boiled eggs', 'food', [0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]),
('Tacos: corn tortillas with carnitas salsa and cilantro', 'food', [0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]),
('Croissant: laminated pastry with buttery flaky layers', 'food', [0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]),
('Basketball: fast-paced shooting dribbling slam dunks', 'sports', [0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]),
('Football: tackles touchdowns field goals and strategy', 'sports', [0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]),
('Tennis: racket volleys groundstrokes and Wimbledon serves', 'sports', [0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]),
('Chess: openings endgames tactics strategic board game', 'sports', [0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]),
('Swimming: butterfly freestyle backstroke Olympic competition', 'sports', [0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]),
]


class DocumentDB:
    def __init__(self):
        self.store = {}
        self.hnsw = HNSW(16, 200)
        self.brute = BruteForce()
        self.next_id = 1
        self.dims = 0
        self.lock = threading.RLock()

    def insert(self, title, text, emb):
        with self.lock:
            if not self.dims:
                self.dims = len(emb)
            item = {"id": self.next_id, "title": title, "text": text, "emb": emb,
                    "metadata": title, "category": "doc"}
            self.next_id += 1
            self.store[item["id"]] = item
            self.hnsw.insert(item, "cosine")
            self.brute.insert(item)
            return item["id"]

    def remove(self, item_id):
        with self.lock:
            if item_id not in self.store:
                return False
            del self.store[item_id]
            self.hnsw.remove(item_id)
            self.brute.remove(item_id)
            return True

    def search(self, query, k, max_dist=0.7):
        with self.lock:
            if not self.store:
                return []
            raw = self.brute.knn(query, k, "cosine") if len(self.store) < 10 else self.hnsw.knn(query, k, 50, "cosine")
            return [(d, self.store[item_id]) for d, item_id in raw if item_id in self.store and d <= max_dist]


class OllamaClient:
    def __init__(self):
        self.embed_model = EMBED_MODEL
        self.gen_model = GEN_MODEL

    def is_available(self):
        try:
            with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2) as response:
                return response.status == 200
        except Exception:
            return False

    def _post(self, path, payload, timeout):
        request = urllib.request.Request(
            OLLAMA_URL + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            return None

    def embed(self, text):
        data = self._post("/api/embeddings", {"model": self.embed_model, "prompt": text}, 30)
        return data.get("embedding", []) if data else []

    def generate(self, prompt):
        data = self._post("/api/generate", {"model": self.gen_model, "prompt": prompt, "stream": False}, 180)
        return data.get("response", "ERROR: Ollama unavailable. Run: ollama serve") if data else "ERROR: Ollama unavailable. Run: ollama serve"


def chunk_text(text, chunk_words=250, overlap=30):
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
    return chunks


vector_db = VectorDB(DIMS)
for metadata, category, emb in DEMO_ITEMS:
    vector_db.insert(metadata, category, emb)
doc_db = DocumentDB()
ollama = OllamaClient()


class Handler(BaseHTTPRequestHandler):
    server_version = "VectorDB-Python/1.0"

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args))

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def _json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path == "/":
            try:
                body = (Path(__file__).parent / "index.html").read_bytes()
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except FileNotFoundError:
                self.send_error(404)
            return

        if parsed.path == "/items":
            with vector_db.lock:
                items = [dict(item) for item in vector_db.store.values()]
            self._json(items)
            return

        if parsed.path == "/search":
            try:
                query = [float(value) for value in params.get("v", [""])[0].split(",") if value]
            except ValueError:
                query = []
            if len(query) != DIMS:
                self._json({"error": f"need {DIMS}D vector"})
                return
            k = int(params.get("k", ["5"])[0])
            metric = params.get("metric", ["cosine"])[0]
            algo = params.get("algo", ["hnsw"])[0]
            results, us = vector_db.search(query, k, metric, algo)
            self._json({"results": results, "latencyUs": us, "algo": algo, "metric": metric})
            return

        if parsed.path == "/benchmark":
            try:
                query = [float(value) for value in params.get("v", [""])[0].split(",") if value]
            except ValueError:
                query = []
            if len(query) != DIMS:
                self._json({"error": f"need {DIMS}D vector"})
                return
            k = int(params.get("k", ["5"])[0])
            metric = params.get("metric", ["cosine"])[0]
            bf_us, kd_us, hnsw_us = vector_db.benchmark(query, k, metric)
            self._json({"bruteforceUs": bf_us, "kdtreeUs": kd_us, "hnswUs": hnsw_us, "itemCount": len(vector_db.store)})
            return

        if parsed.path == "/hnsw-info":
            self._json(vector_db.hnsw.info())
            return

        if parsed.path == "/doc/list":
            docs = []
            for item in doc_db.store.values():
                preview = item["text"][:120] + ("…" if len(item["text"] ) > 120 else "")
                docs.append({"id": item["id"], "title": item["title"], "preview": preview, "words": len(item["text"].split())})
            self._json(docs)
            return

        if parsed.path == "/status":
            up = ollama.is_available()
            self._json({"ollamaAvailable": up, "embedModel": ollama.embed_model, "genModel": ollama.gen_model,
                        "docCount": len(doc_db.store), "docDims": doc_db.dims, "demoDims": DIMS, "demoCount": len(vector_db.store)})
            return

        if parsed.path == "/stats":
            self._json({"count": len(vector_db.store), "dims": DIMS,
                        "algorithms": ["bruteforce", "kdtree", "hnsw"],
                        "metrics": ["euclidean", "cosine", "manhattan"]})
            return

        self._json({"error": "not found"}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        body = self._body()

        if parsed.path == "/insert":
            metadata = body.get("metadata", "")
            category = body.get("category", "")
            emb = body.get("embedding", [])
            if len(emb) != DIMS:
                self._json({"error": "invalid body"})
                return
            item_id = vector_db.insert(metadata, category, emb)
            self._json({"id": item_id})
            return

        if parsed.path == "/doc/insert":
            title = body.get("title", "").strip()
            text = body.get("text", "").strip()
            if not title or not text:
                self._json({"error": "need title and text"})
                return
            chunks = chunk_text(text)
            ids = []
            for index, chunk in enumerate(chunks):
                emb = ollama.embed(chunk)
                if not emb:
                    self._json({"error": "Ollama unavailable. Install Ollama, run ollama serve, and pull nomic-embed-text and llama3.2"})
                    return
                chunk_title = f"{title} [{index+1}/{len(chunks)}]" if len(chunks) > 1 else title
                ids.append(doc_db.insert(chunk_title, chunk, emb))
            self._json({"ids": ids, "chunks": len(chunks), "dims": doc_db.dims})
            return

        if parsed.path == "/doc/search":
            question = body.get("question", "").strip()
            k = int(body.get("k", 3))
            if not question:
                self._json({"error": "need question"})
                return
            q_emb = ollama.embed(question)
            if not q_emb:
                self._json({"error": "Ollama unavailable"})
                return
            hits = doc_db.search(q_emb, k)
            self._json({"contexts": [{"id": item["id"], "title": item["title"], "distance": d} for d, item in hits]})
            return

        if parsed.path == "/doc/ask":
            question = body.get("question", "").strip()
            k = int(body.get("k", 3))
            if not question:
                self._json({"error": "need question"})
                return
            q_emb = ollama.embed(question)
            if not q_emb:
                self._json({"error": "Ollama unavailable"})
                return
            hits = doc_db.search(q_emb, k)
            context = "".join(f"[{index+1}] {item['title']}:\n{item['text']}\n\n" for index, (d, item) in enumerate(hits))
            prompt = ("You are a helpful assistant. Answer the user's question directly. "
                      "Use the provided context if it contains relevant information. "
                      "If it doesn't, just use your own general knowledge. "
                      "Do NOT mention the context or say the context doesn't mention anything.\n\n"
                      f"Context:\n{context}Question: {question}\n\nAnswer:")
            answer = ollama.generate(prompt)
            contexts = [{"id": item["id"], "title": item["title"], "text": item["text"], "distance": d} for d, item in hits]
            self._json({"answer": answer, "model": ollama.gen_model, "contexts": contexts, "docCount": len(doc_db.store)})
            return

        self._json({"error": "not found"}, 404)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        if parsed.path.startswith("/delete/"):
            try:
                item_id = int(parsed.path.rsplit("/", 1)[1])
                self._json({"ok": vector_db.remove(item_id)})
            except ValueError:
                self._json({"ok": False})
            return
        if parsed.path.startswith("/doc/delete/"):
            try:
                item_id = int(parsed.path.rsplit("/", 1)[1])
                self._json({"ok": doc_db.remove(item_id)})
            except ValueError:
                self._json({"ok": False})
            return
        self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    ollama_up = ollama.is_available()
    print("=== VectorDB Engine (Python) ===")
    print("http://localhost:8080")
    print(f"{len(vector_db.store)} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print("Ollama:", "ONLINE" if ollama_up else "OFFLINE (install from ollama.com)")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    server.serve_forever()
