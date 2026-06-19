import os
import sys
import argparse
import hashlib
import logging
import json
import time
from typing import List
from dotenv import load_dotenv

# Ensure the parent directory is in python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.scraper.groww_scraper import GrowwScraper
from src.chunking.section_chunker import SectionChunker
from src.embeddings.embedder import Embedder
from src.database.vector_store import VectorStore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("run_scraper")

# Target Groww mutual fund URLs registry
DEFAULT_URLS = [
    "https://groww.in/mutual-funds/hdfc-silver-etf-fof-direct-growth",
    "https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-defence-fund-direct-growth",
    "https://groww.in/mutual-funds/hdfc-small-cap-fund-direct-growth"
]

def parse_args():
    parser = argparse.ArgumentParser(description="Daily Groww Fund Page Scraper & Indexer")
    parser.add_argument(
        "--urls",
        type=str,
        default="all",
        help="Comma-separated list of URLs to scrape or 'all' to run default 5 HDFC schemes"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run scraper and chunker locally, saving outputs to reports/ without calling OpenAI/Qdrant"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    logger.setLevel(getattr(logging, args.log_level))
    
    # Load environment variables (.env file for local development)
    load_dotenv()
    
    # Parse target URLs
    if args.urls.lower() == "all":
        urls = DEFAULT_URLS
    else:
        urls = [u.strip() for u in args.urls.split(",") if u.strip()]

    logger.info(f"Targeting {len(urls)} mutual fund pages for indexing.")

    # Initialize modules
    scraper = GrowwScraper(headless=True)
    chunker = SectionChunker()
    
    # Check variables
    openai_key = os.getenv("OPENAI_API_KEY")
    chroma_key = os.getenv("CHROMA_API_KEY")
    chroma_tenant = os.getenv("CHROMA_TENANT")
    chroma_database = os.getenv("CHROMA_DATABASE")

    db_enabled = not args.dry_run

    if db_enabled:
        if not openai_key:
            logger.warning("OPENAI_API_KEY is not set. This is acceptable for local BGE embeddings, but will be needed for LLM generation.")

        try:
            embedder = Embedder(api_key=openai_key)
            vector_store = VectorStore(
                api_key=chroma_key,
                tenant=chroma_tenant,
                database=chroma_database
            )
            
            # Verify and prepare vector store collection
            vector_store.verify_collection()
        except Exception as e:
            logger.error(f"Failed to initialize database/embedder connections: {e}")
            sys.exit(1)
    else:
        logger.info("Dry run mode enabled. Data will be scraped and chunked but NOT uploaded to Chroma.")
        embedder = None
        vector_store = None

    # Run statistics tracking
    run_id = f"scrape-run-{int(time.time())}"
    started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    
    stats = {
        "run_id": run_id,
        "trigger_type": "manual_cli",
        "started_at": started_at,
        "completed_at": "",
        "status": "success",
        "total_urls": len(urls),
        "urls_updated": 0,
        "urls_skipped": 0,
        "urls_failed": 0,
        "chunks_upserted": 0,
        "details": []
    }

    # Ensure reports directory exists
    os.makedirs("reports", exist_ok=True)

    for idx, url in enumerate(urls, 1):
        scheme_slug = url.split("/mutual-funds/")[-1].strip("/")
        logger.info(f"[{idx}/{len(urls)}] Processing {scheme_slug}...")
        
        url_detail = {
            "url": url,
            "scheme_slug": scheme_slug,
            "status": "skipped",
            "sections_checked": 0,
            "sections_updated": 0,
            "sections_skipped": 0,
            "chunks_added": 0,
            "error": None
        }

        try:
            # 1. Fetch current hashes from Chroma to perform delta comparison
            existing_hashes = {}
            if db_enabled:
                logger.info(f"Fetching current hashes from Chroma for scheme: {scheme_slug}")
                existing_hashes = vector_store.get_existing_section_hashes(scheme_slug)
            
            # 2. Run scraping module
            scraped_data = scraper.scrape_url(url)
            
            scheme_name = scraped_data["scheme_name"]
            raw_sections = scraped_data["raw_sections"]
            scraped_at = scraped_data["scraped_at"]
            
            # Extract structured statistical fields for direct injection into metadata
            scheme_stats = {
                "nav": scraped_data["nav_value"],
                "nav_date": scraped_data["nav_date"],
                "min_sip": scraped_data["min_sip"],
                "fund_size_cr": scraped_data["fund_size_cr"],
                "expense_ratio": scraped_data["expense_ratio"],
                "groww_rating": scraped_data["groww_rating"],
                "riskometer_rating": scraped_data["riskometer_rating"]
            }

            url_detail["sections_checked"] = len(raw_sections)
            url_updated = False
            dry_run_chunks = []

            # 3. Iterate sections and check hashes
            for category, raw_text in raw_sections.items():
                # Compute hash of raw section content
                current_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
                stored_hash = existing_hashes.get(category)
                
                if db_enabled and stored_hash == current_hash:
                    logger.info(f" -> Section '{category}' is unchanged. Skipping.")
                    url_detail["sections_skipped"] += 1
                    continue
                
                # Content changed or missing in database (or dry-run mode)
                if db_enabled:
                    logger.info(f" -> Section '{category}' changed (stored: {stored_hash[:8] if stored_hash else 'None'} -> current: {current_hash[:8]}). Updating...")
                else:
                    logger.info(f" -> Section '{category}' processed for dry-run.")
                    
                url_updated = True
                
                # A. Chunk section content
                chunks = chunker.chunk_section(scheme_name, category, raw_text)
                if not chunks:
                    continue
                
                if db_enabled:
                    # B. Generate embeddings for the chunks
                    texts_to_embed = [c["text"] for c in chunks]
                    vectors = embedder.embed_texts(texts_to_embed)
                    
                    # C. Clear old chunks for this section to prevent orphans
                    vector_store.delete_section_chunks(scheme_slug, category)
                    
                    # D. Store chunks and vectors into Chroma
                    vector_store.upsert_chunks(
                        chunks=chunks,
                        vectors=vectors,
                        scheme_name=scheme_name,
                        scheme_slug=scheme_slug,
                        source_url=url,
                        section_category=category,
                        section_hash=current_hash,
                        scraped_at=scraped_at,
                        scheme_stats=scheme_stats
                    )
                else:
                    # Collect chunks for local reporting
                    for c in chunks:
                        dry_run_chunks.append({
                            "chunk_index": c["chunk_index"],
                            "section_category": category,
                            "token_count": c["token_count"],
                            "is_table": c["is_table"],
                            "text": c["text"]
                        })
                
                url_detail["sections_updated"] += 1
                url_detail["chunks_added"] += len(chunks)
                stats["chunks_upserted"] += len(chunks)

            # Write dry-run results locally if DB is disabled
            if not db_enabled:
                dry_run_output = {
                    "scheme_name": scheme_name,
                    "scheme_slug": scheme_slug,
                    "scheme_stats": scheme_stats,
                    "scraped_at": scraped_at,
                    "chunks": dry_run_chunks
                }
                dry_run_file = f"reports/dry_run_{scheme_slug}.json"
                with open(dry_run_file, "w") as df:
                    json.dump(dry_run_output, df, indent=2)
                logger.info(f"Saved dry-run chunks to {dry_run_file}")

            if url_updated:
                url_detail["status"] = "updated" if db_enabled else "dry_run_success"
                stats["urls_updated"] += 1
                logger.info(f"Scheme {scheme_slug} completed with {url_detail['chunks_added']} chunk(s).")
            else:
                url_detail["status"] = "skipped"
                stats["urls_skipped"] += 1
                logger.info(f"Scheme {scheme_slug} has no changes. Vector store is in sync.")

        except Exception as e:
            logger.error(f"Failed to process URL {url}: {e}", exc_info=True)
            url_detail["status"] = "failed"
            url_detail["error"] = str(e)
            stats["urls_failed"] += 1
            stats["status"] = "partial_failure"

        stats["details"].append(url_detail)

    stats["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    
    # Save the run report
    report_filename = f"reports/scrape_report_{int(time.time())}.json"
    with open(report_filename, "w") as f:
        json.dump(stats, f, indent=2)
        
    logger.info(f"Scrape execution complete. Report written to {report_filename}")
    logger.info(f"Results Summary: Total URLs={stats['total_urls']}, Updated={stats['urls_updated']}, Skipped={stats['urls_skipped']}, Failed={stats['urls_failed']}, Chunks Processed={stats['chunks_upserted']}.")

if __name__ == "__main__":
    main()
