import os
import logging
from typing import List

logger = logging.getLogger(__name__)

class Embedder:
    def __init__(self, api_key: str = None, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 50):
        # api_key is kept for backward compatibility with orchestrator instantiations
        self.model_name = model_name
        self.batch_size = batch_size
        self.openai_key = api_key or os.getenv("OPENAI_API_KEY")
        self.hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY")
        self.use_local = True
        self.use_hf_api = False
        self.use_openai = False
        
        logger.info(f"Initializing Embedder. Target model: {self.model_name}")
        
        try:
            logger.info("Attempting to load local FastEmbed model...")
            from fastembed import TextEmbedding
            # This will automatically download and cache the model on first use (approx. 100MB)
            self.model = TextEmbedding(model_name=self.model_name)
            logger.info("Local FastEmbed model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load local FastEmbed model: {e}")
            logger.info("Switching to Hugging Face Inference API fallback.")
            self.use_local = False
            self.use_hf_api = True

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates dense vectors for a list of strings with local and remote API fallbacks."""
        if not texts:
            return []
            
        if self.use_local:
            try:
                logger.info(f"Generating local embeddings for {len(texts)} chunks using FastEmbed...")
                # TextEmbedding.embed returns a generator of numpy arrays
                embeddings_generator = self.model.embed(texts, batch_size=self.batch_size)
                return [vector.tolist() for vector in embeddings_generator]
            except Exception as e:
                logger.error(f"Local embedding generation failed: {e}. Trying fallback options...")
                self.use_local = False
                self.use_hf_api = True

        if self.use_hf_api:
            try:
                logger.info(f"Generating embeddings for {len(texts)} chunks via Hugging Face Serverless Inference API...")
                return self._embed_hf_api(texts)
            except Exception as e:
                logger.error(f"Hugging Face Inference API failed: {e}")
                if self.openai_key:
                    logger.info("Switching to OpenAI text-embedding-3-small (dimensions=384) fallback...")
                    self.use_hf_api = False
                    self.use_openai = True
                else:
                    raise RuntimeError("All embedding options failed (Local FastEmbed failed, HF API failed, and no OpenAI API key was provided).") from e

        if self.use_openai:
            logger.info(f"Generating embeddings for {len(texts)} chunks using OpenAI text-embedding-3-small with dimensions=384...")
            return self._embed_openai(texts)
            
        raise RuntimeError("Embedder in invalid state.")

    def _embed_hf_api(self, texts: List[str]) -> List[List[float]]:
        import requests
        url = f"https://api-inference.huggingface.co/models/{self.model_name}"
        headers = {}
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
            
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = requests.post(url, headers=headers, json={"inputs": batch}, timeout=30)
            if response.status_code == 200:
                batch_vectors = response.json()
                if isinstance(batch_vectors, list) and len(batch_vectors) > 0:
                    vectors.extend(batch_vectors)
                else:
                    raise ValueError(f"Unexpected HF API response format: {batch_vectors}")
            else:
                # Hugging Face sometimes returns loading model error
                err_data = response.json()
                if "is currently loading" in err_data.get("error", ""):
                    est_time = err_data.get("estimated_time", 20.0)
                    logger.info(f"Model is currently loading. Waiting {est_time} seconds and retrying...")
                    import time
                    time.sleep(est_time)
                    response = requests.post(url, headers=headers, json={"inputs": batch}, timeout=30)
                    if response.status_code == 200:
                        vectors.extend(response.json())
                        continue
                raise ValueError(f"HF API Error (Status {response.status_code}): {response.text}")
        return vectors

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        import openai
        client = openai.OpenAI(api_key=self.openai_key)
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            response = client.embeddings.create(
                model="text-embedding-3-small",
                input=batch,
                dimensions=384  # explicitly request 384 dimensions to match Qdrant schema
            )
            sorted_data = sorted(response.data, key=lambda x: x.index)
            vectors.extend([x.embedding for x in sorted_data])
        return vectors

