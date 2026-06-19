import os
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, api_key: str = None, tenant: str = None, database: str = None, collection_name: str = "mutual_fund_chunks"):
        self.api_key = api_key or os.getenv("CHROMA_API_KEY")
        self.tenant = tenant or os.getenv("CHROMA_TENANT", "ishitagupta0811")
        self.database = database or os.getenv("CHROMA_DATABASE", "default_database")
        self.collection_name = collection_name
        
        self.collection = None
        self._init_client()

    def _init_client(self):
        import chromadb
        if self.api_key:
            logger.info(f"Initializing Chroma CloudClient for tenant '{self.tenant}', database '{self.database}'...")
            try:
                self.client = chromadb.CloudClient(
                    tenant=self.tenant,
                    database=self.database,
                    api_key=self.api_key
                )
                logger.info("Chroma CloudClient initialized successfully.")
            except Exception as e:
                logger.error(f"Failed to initialize Chroma CloudClient: {e}")
                raise e
        else:
            logger.info("CHROMA_API_KEY is not set. Falling back to local PersistentClient for local development...")
            # Use local persistent Chroma database in the workspace data/ directory
            db_path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), "data", "chroma_db")
            os.makedirs(db_path, exist_ok=True)
            self.client = chromadb.PersistentClient(path=db_path)
            logger.info(f"Local Chroma PersistentClient initialized at {db_path}.")

    def verify_collection(self):
        """Verifies collection exists in Chroma, creates it with proper metadata configuration if missing."""
        try:
            # get_or_create_collection automatically handles fetching or creating
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"} # Use cosine similarity space matching
            )
            logger.info(f"Collection '{self.collection_name}' verified/created in Chroma.")
        except Exception as e:
            logger.error(f"Error verifying collection: {e}")
            raise e

    def get_existing_section_hashes(self, scheme_slug: str) -> Dict[str, str]:
        """
        Queries Chroma for all metadata matching scheme_slug and extracts the map of:
        {section_category: section_hash}
        This is used for state-free delta change checks.
        """
        if not self.collection:
            logger.error("Collection is not initialized. Run verify_collection first.")
            return {}

        try:
            # Query items from Chroma matching scheme_slug
            response = self.collection.get(
                where={"scheme_slug": scheme_slug},
                include=["metadatas"]
            )
            
            hashes = {}
            metadatas = response.get("metadatas") or []
            for meta in metadatas:
                if not meta:
                    continue
                category = meta.get("section_category")
                sec_hash = meta.get("section_hash")
                if category and sec_hash:
                    # In case of multiple chunks, they all share the same section_hash
                    hashes[category] = sec_hash
            return hashes
        except Exception as e:
            logger.warning(f"Could not retrieve existing hashes for scheme {scheme_slug}: {e}")
            return {}

    def delete_section_chunks(self, scheme_slug: str, section_category: str):
        """Deletes all existing items for a given section to avoid orphan chunks on update."""
        if not self.collection:
            logger.error("Collection is not initialized. Run verify_collection first.")
            return

        try:
            # Chroma delete matches exactly where filters
            self.collection.delete(
                where={
                    "$and": [
                        {"scheme_slug": scheme_slug},
                        {"section_category": section_category}
                    ]
                }
            )
            logger.info(f"Deleted old chunks for section '{section_category}' in scheme '{scheme_slug}'")
        except Exception as e:
            logger.error(f"Error deleting old chunks: {e}")
            raise e

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: List[List[float]], 
                      scheme_name: str, scheme_slug: str, source_url: str, section_category: str,
                      section_hash: str, scraped_at: str, scheme_stats: Dict[str, Any]):
        """Upserts a set of vector chunks for a specific section into Chroma."""
        if not self.collection:
            logger.error("Collection is not initialized. Run verify_collection first.")
            return
        if not chunks:
            return

        ids = []
        embeddings = []
        metadatas = []
        documents = []

        for idx, chunk in enumerate(chunks):
            chunk_idx = chunk["chunk_index"]
            point_id = f"{scheme_slug}__{section_category}__{chunk_idx:03d}"
            
            # Combine chunk details, metadata, and flattened scheme stats (Chroma doesn't support nested dict payloads)
            payload = {
                "chunk_id": point_id,
                "source_url": source_url,
                "doc_type": "groww_scheme_page",
                "amc": "HDFC Mutual Fund",
                "scheme_name": scheme_name,
                "scheme_slug": scheme_slug,
                "section_category": section_category,
                "is_table": chunk["is_table"],
                "chunk_index": chunk_idx,
                "total_chunks_in_section": chunk["total_chunks_in_section"],
                "token_count": chunk["token_count"],
                "content_hash": chunk["content_hash"],
                "section_hash": section_hash,
                "last_scraped_date": scraped_at.split("T")[0],
                "created_at": scraped_at,
                "updated_at": scraped_at,
                
                # Flattened scheme stats
                "nav": scheme_stats.get("nav") or 0.0,
                "nav_date": scheme_stats.get("nav_date") or "",
                "min_sip": scheme_stats.get("min_sip") or 0.0,
                "min_lumpsum": scheme_stats.get("min_lumpsum") or 0.0,
                "fund_size_cr": scheme_stats.get("fund_size_cr") or 0.0,
                "groww_rating": scheme_stats.get("groww_rating") or 0,
                "riskometer_rating": scheme_stats.get("riskometer_rating") or ""
            }
            
            # Clean payload: Chroma metadata only supports str, int, float, bool types (no None or nested dicts)
            cleaned_payload = {k: v for k, v in payload.items() if v is not None}
            
            ids.append(point_id)
            embeddings.append(vectors[idx])
            metadatas.append(cleaned_payload)
            documents.append(chunk["text"])

        try:
            logger.info(f"Upserting {len(ids)} chunks for '{section_category}' in scheme '{scheme_slug}' into Chroma...")
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents
            )
        except Exception as e:
            logger.error(f"Failed to upsert points: {e}")
            raise e
