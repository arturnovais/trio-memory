"""A Mem0 store for one agent: Gemini extracts the memories, and Qdrant holds their vectors in a temporary folder."""

from __future__ import annotations

import os
import tempfile
import uuid

EXTRACTION_MODEL = 'gemini-3.8-flash'
EMBEDDING_MODEL = 'models/gemini-embedding-001'
EMBEDDING_SIZE = 768


class Mem0Store:
    def __init__(self):
        os.environ.setdefault('MEM0_TELEMETRY', 'False')
        from mem0 import Memory  # an optional dependency, which reads the variable above when imported

        self.user = f'agent-{uuid.uuid4().hex[:8]}'
        self.n_adds = 0
        self.memory = Memory.from_config({
            'llm': {'provider': 'gemini',
                    'config': {'model': EXTRACTION_MODEL, 'temperature': 0.0, 'max_tokens': 2000}},
            'embedder': {'provider': 'gemini',
                         'config': {'model': EMBEDDING_MODEL, 'embedding_dims': EMBEDDING_SIZE}},
            'vector_store': {'provider': 'qdrant',
                             'config': {'collection_name': self.user, 'embedding_model_dims': EMBEDDING_SIZE,
                                        'path': tempfile.mkdtemp(), 'on_disk': False}},
        })

    def add(self, text: str) -> None:
        self.memory.add([{'role': 'user', 'content': text}], user_id=self.user)
        self.n_adds += 1

    def search(self, query: str) -> list[str]:
        """The best memories for a query. Mem0 ignored `limit` in the experiments and returned up to 20."""
        found = self.memory.search(query, filters={'user_id': self.user}, limit=10)
        return [memory['memory'] for memory in found['results']]

    def all(self) -> list[str]:
        found = self.memory.get_all(filters={'user_id': self.user}, top_k=1000)
        return [memory['memory'] for memory in found['results']]
