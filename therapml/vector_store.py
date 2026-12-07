import uuid
import numpy as np


def _translate_where(where):
    if not where:
        return None
    clauses = []
    for key, cond in where.items():
        if isinstance(cond, dict):
            for op, val in cond.items():
                clauses.append({key: {op: val}})
        else:
            clauses.append({key: {"$eq": cond}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class VectorStore:
    def __init__(self, dim):
        try:
            import pysqlite3, sys

            sys.modules["sqlite3"] = pysqlite3
        except ImportError:
            pass
        import chromadb

        self.client = chromadb.EphemeralClient()
        self.col = self.client.create_collection(
            name=f"col_{uuid.uuid4().hex}",
            metadata={
                "hnsw:space": "cosine",
                "hnsw:M": 24,
                "hnsw:construction_ef": 128,
                "hnsw:search_ef": 80,
            },
        )
        self._empty = True

    def upsert(self, ids, vectors, metadatas=None, batch_size=4000):
        vecs = np.asarray(vectors, dtype=np.float32)
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            kwargs = {
                "ids": list(ids[start:end]),
                "embeddings": vecs[start:end].tolist(),
            }
            if metadatas is not None:
                kwargs["metadatas"] = list(metadatas[start:end])
            self.col.upsert(**kwargs)
        if len(ids) > 0:
            self._empty = False

    def delete(self, ids):
        if ids:
            self.col.delete(ids=list(ids))

    def count(self):
        return self.col.count()

    def search(self, vector, k, where=None):
        if self._empty or k <= 0:
            return []
        res = self.col.query(
            query_embeddings=np.asarray(vector, dtype=np.float32)[None, :],
            n_results=k,
            where=_translate_where(where),
            include=["distances"],
        )
        return [
            (doc_id, 1.0 - float(d))
            for doc_id, d in zip(res["ids"][0], res["distances"][0])
        ]
