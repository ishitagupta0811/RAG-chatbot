import os
import logging
from typing import Dict, Any, List
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, PayloadSchemaType
)

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, url: str = None, api_key: str = None, collection_name: str = "mutual_fund_chunks"):
        self.url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
        self.api_key = api_key or os.getenv("QDRANT_API_KEY")
        self.collection_name = collection_name
        self.client = QdrantClient(url=self.url, api_key=self.api_key)

    def verify_collection(self):
        """Verifies collection exists, creates it with proper index schemas if missing."""
        try:
            collections_res = self.client.get_collections()
            existing_names = [col.name for col in collections_res.collections]
            
            if self.collection_name not in existing_names:
                logger.info(f"Collection '{self.collection_name}' not found. Creating it...")
                self.client.recreate_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1536,  # text-embedding-3-small dimensions
                        distance=Distance.COSINE
                    )
                )
                self._create_payload_indexes()
            else:
                logger.info(f"Collection '{self.collection_name}' verified.")
        except Exception as e:
            logger.error(f"Error verifying collection: {e}")
            raise e

    def _create_payload_indexes(self):
        """Configures indexes on payload metadata for efficient pre-filtering."""
        try:
            logger.info("Creating payload indexes for collection...")
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="scheme_name",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="scheme_slug",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="section_category",
                field_schema=PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="is_table",
                field_schema=PayloadSchemaType.BOOL,
            )
        except Exception as e:
            logger.warning(f"Failed to create payload indexes: {e}")

    def get_existing_section_hashes(self, scheme_slug: str) -> Dict[str, str]:
        """
        Scrolls points matching scheme_slug and extracts the map of:
        {section_category: section_hash}
        This is used for state-free delta change checks.
        """
        try:
            # Scroll points for this scheme
            scroll_filter = Filter(
                must=[
                    FieldCondition(
                        key="scheme_slug",
                        match=MatchValue(value=scheme_slug)
                    )
                ]
            )
            
            response, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=100,
                with_payload=True,
                with_vector=False
            )
            
            hashes = {}
            for point in response:
                payload = point.payload or {}
                category = payload.get("section_category")
                sec_hash = payload.get("section_hash")
                if category and sec_hash:
                    # In case of multiple chunks, they all share same section_hash
                    hashes[category] = sec_hash
            return hashes
        except Exception as e:
            logger.warning(f"Could not retrieve existing hashes for scheme {scheme_slug}: {e}")
            return {}

    def delete_section_chunks(self, scheme_slug: str, section_category: str):
        """Deletes all existing points for a given section to avoid orphan chunks on update."""
        try:
            delete_filter = Filter(
                must=[
                    FieldCondition(key="scheme_slug", match=MatchValue(value=scheme_slug)),
                    FieldCondition(key="section_category", match=MatchValue(value=section_category)),
                ]
            )
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=delete_filter
            )
            logger.info(f"Deleted old chunks for section '{section_category}' in scheme '{scheme_slug}'")
        except Exception as e:
            logger.error(f"Error deleting old chunks: {e}")
            raise e

    def upsert_chunks(self, chunks: List[Dict[str, Any]], vectors: List[List[float]], 
                      scheme_name: str, scheme_slug: str, source_url: str, section_category: str,
                      section_hash: str, scraped_at: str, scheme_stats: Dict[str, Any]):
        """Upserts a set of vector chunks for a specific section into Qdrant."""
        if not chunks:
            return

        points = []
        for idx, chunk in enumerate(chunks):
            chunk_idx = chunk["chunk_index"]
            # Deterministic point ID
            point_id = f"{scheme_slug}__{section_category}__{chunk_idx:03d}"
            
            # Combine chunk info with scheme info and parsed statistics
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
                "scheme_stats": scheme_stats
            }
            
            points.append(
                PointStruct(
                    id=point_id,
                    vector=vectors[idx],
                    payload=payload
                )
            )

        try:
            logger.info(f"Upserting {len(points)} chunks for '{section_category}' into Qdrant...")
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
        except Exception as e:
            logger.error(f"Failed to upsert points: {e}")
            raise e
