import os
import time
import logging
from typing import List
import openai

logger = logging.getLogger(__name__)

class Embedder:
    def __init__(self, api_key: str = None, model: str = "text-embedding-3-small", batch_size: int = 50, max_retries: int = 3):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._init_client()

    def _init_client(self):
        if self.api_key:
            self.client = openai.OpenAI(api_key=self.api_key)
        else:
            self.client = None

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates dense vectors for list of strings in batches."""
        if not texts:
            return []
        
        # Lazy initialization if api_key becomes available in environment later
        if not self.client:
            self.api_key = os.getenv("OPENAI_API_KEY")
            if not self.api_key:
                raise ValueError("OpenAI API key missing. Please set OPENAI_API_KEY environment variable.")
            self._init_client()

        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            logger.info(f"Generating embeddings for batch of {len(batch)} chunks...")
            response_data = self._embed_batch_with_retry(batch)
            vectors.extend(response_data)
            
        return vectors

    def _embed_batch_with_retry(self, batch: List[str]) -> List[List[float]]:
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch
                )
                # Sort by element index to guarantee order matches input batch
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return [x.embedding for x in sorted_data]
            except Exception as e:
                logger.warning(f"Embedding batch attempt {attempt} failed: {e}")
                if attempt == self.max_retries:
                    raise e
                time.sleep(2 ** attempt)
        return []
