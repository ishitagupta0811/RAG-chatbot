import re
import hashlib
import logging
from typing import List, Dict, Any
import tiktoken
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Section mapping rules for classification fallback
SECTION_RULES = {
    "fund_overview":       ["fund type", "category", "aum", "launch date", "fund house"],
    "nav":                 ["nav", "net asset value"],
    "returns":             ["return", "1y", "3y", "5y", "annualised", "cagr"],
    "expense_ratio":       ["expense ratio", "ter", "total expense"],
    "exit_load":           ["exit load", "redemption"],
    "minimum_investment":  ["minimum", "sip", "lumpsum", "additional investment"],
    "asset_allocation":    ["asset allocation", "equity", "debt", "cash", "allocation"],
    "fund_manager":        ["fund manager", "managed by"],
    "risk_rating":         ["riskometer", "risk", "very high", "moderately high"],
    "benchmark":           ["benchmark", "index", "nifty", "sensex", "bse"],
    "tax_implications":    ["tax", "stcg", "ltcg", "capital gain"],
    "holdings":            ["top holdings", "portfolio", "stock", "holding"],
}

class SectionChunker:
    def __init__(self, model_name: str = "text-embedding-3-small", max_tokens: int = 800, overlap_tokens: int = 100):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        try:
            self.tokenizer = tiktoken.encoding_for_model(model_name)
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        """Counts the number of tokens in a text block."""
        return len(self.tokenizer.encode(text))

    def clean_text(self, text: str) -> str:
        """Cleans whitespaces, normalizes currency, and strips HTML noise."""
        if not text:
            return ""

        # First, process tables inside HTML comments
        text = self._convert_tables_in_text(text)

        # Collapse whitespace
        text = re.sub(r"[ \t]+", " ", text)
        
        # Normalize Unicode/currency symbol variants (Rs., INR, Rs)
        text = text.replace("\u20b9", "₹")
        text = re.sub(r"\b(Rs\.?|INR)\s*([0-9])", r"₹\2", text, flags=re.IGNORECASE)

        # Clean up double newlines
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        
        # Remove navigation noise lines
        noise_phrases = [
            r"download app", r"explore all funds", r"invest mutual funds online", 
            r"groww website", r"all rights reserved", r"terms and conditions"
        ]
        lines = text.split("\n")
        clean_lines = []
        for line in lines:
            if not any(re.search(phrase, line, re.IGNORECASE) for phrase in noise_phrases):
                clean_lines.append(line)
        
        return "\n".join(clean_lines).strip()

    def _convert_tables_in_text(self, text: str) -> str:
        """Finds table HTML blocks in the text and converts them to markdown."""
        pattern = r"<!-- TABLE_HTML_START -->(.*?)<!-- TABLE_HTML_END -->"
        
        def replace_table(match):
            table_html = match.group(1)
            try:
                soup = BeautifulSoup(table_html, "html.parser")
                rows = soup.find_all("tr")
                if not rows:
                    return ""
                
                md_rows = []
                # Process header
                headers = rows[0].find_all(["th", "td"])
                header_texts = [h.get_text().strip().replace("\n", " ") for h in headers]
                md_rows.append("| " + " | ".join(header_texts) + " |")
                md_rows.append("| " + " | ".join(["---"] * len(header_texts)) + " |")
                
                # Process body
                for row in rows[1:]:
                    cols = row.find_all("td")
                    col_texts = [c.get_text().strip().replace("\n", " ") for c in cols]
                    if col_texts:
                        md_rows.append("| " + " | ".join(col_texts) + " |")
                
                return "\n\n" + "\n".join(md_rows) + "\n\n"
            except Exception as e:
                logger.warning(f"Error converting HTML table to markdown: {e}")
                return ""

        # Substitute HTML tables with Markdown tables
        cleaned_text = re.sub(pattern, replace_table, text, flags=re.DOTALL)
        # Also clean up any other structural table/thead/tbody markup that BeautifulSoup didn't process
        cleaned_text = re.compile(r"<table.*?>.*?</table>", re.DOTALL).sub("", cleaned_text)
        return cleaned_text

    def classify_section(self, text: str) -> str:
        """Fallback classification rules."""
        text_lower = text.lower()
        for category, keywords in SECTION_RULES.items():
            if any(kw in text_lower for kw in keywords):
                return category
        return "general_info"

    def chunk_section(self, scheme_name: str, section_category: str, text: str) -> List[Dict[str, Any]]:
        """Splits a section into retrieval-optimized chunks with context headers."""
        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        # Construct context header
        header = f"[{scheme_name} | {section_category.replace('_', ' ').title()}]\n"
        header_tokens = self.count_tokens(header)
        usable_budget = self.max_tokens - header_tokens

        # Check if table isolation is required
        chunks_data = []
        
        # If there's a markdown table in the cleaned text, isolate it if the section is large
        if "|" in cleaned and "-|-" in cleaned:
            # We split the text by markdown table boundaries
            # Quick split regex on table block
            parts = re.split(r"(\n\|.*?\|\n(?:\|[-:| ]*\|\n)?(?:\|.*?\|\n)+)", cleaned)
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                
                is_table = "|" in part and "-" in part
                part_chunks = self._split_text(part, usable_budget, is_table)
                for txt, is_tb in part_chunks:
                    chunks_data.append((txt, is_tb))
        else:
            part_chunks = self._split_text(cleaned, usable_budget, False)
            for txt, is_tb in part_chunks:
                chunks_data.append((txt, is_tb))

        # Build final chunks with headers and metadata
        final_chunks = []
        total_chunks = len(chunks_data)
        
        for idx, (chunk_text, is_tb) in enumerate(chunks_data, start=1):
            full_text = header + chunk_text
            content_hash = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
            token_count = self.count_tokens(full_text)
            
            final_chunks.append({
                "text": full_text,
                "is_table": is_tb,
                "token_count": token_count,
                "content_hash": content_hash,
                "chunk_index": idx,
                "total_chunks_in_section": total_chunks
            })
            
        return final_chunks

    def _split_text(self, text: str, token_budget: int, is_table: bool) -> List[tuple]:
        """Recursive chunk splitting helper returning tuples of (text, is_table)."""
        tokens = self.count_tokens(text)
        if tokens <= token_budget:
            return [(text, is_table)]

        # If it's a table, try to avoid splitting it if possible, but if we must, split line by line
        if is_table:
            lines = text.split("\n")
            table_header = "\n".join(lines[:2])
            table_header_tokens = self.count_tokens(table_header)
            
            sub_chunks = []
            current_chunk_lines = [table_header]
            current_tokens = table_header_tokens
            
            for line in lines[2:]:
                line_tokens = self.count_tokens(line)
                if current_tokens + line_tokens > token_budget:
                    sub_chunks.append(("\n".join(current_chunk_lines), True))
                    current_chunk_lines = [table_header, line]
                    current_tokens = table_header_tokens + line_tokens
                else:
                    current_chunk_lines.append(line)
                    current_tokens += line_tokens
            
            if len(current_chunk_lines) > 2:
                sub_chunks.append(("\n".join(current_chunk_lines), True))
            return sub_chunks

        # Standard text splitting
        # Split by double newlines first, then single newlines, then spaces
        paragraphs = text.split("\n\n")
        sub_chunks = []
        current_paragraph = []
        current_tokens = 0
        
        for para in paragraphs:
            para_tokens = self.count_tokens(para)
            if para_tokens > token_budget:
                # If a single paragraph is too large, split by line
                if current_paragraph:
                    sub_chunks.append(("\n\n".join(current_paragraph), False))
                    current_paragraph = []
                    current_tokens = 0
                
                lines = para.split("\n")
                for line in lines:
                    line_tokens = self.count_tokens(line)
                    if line_tokens > token_budget:
                        # Split by space if line itself is too large
                        words = line.split(" ")
                        curr_words = []
                        curr_word_tokens = 0
                        for word in words:
                            w_tok = self.count_tokens(word)
                            if curr_word_tokens + w_tok > token_budget:
                                sub_chunks.append((" ".join(curr_words), False))
                                curr_words = [word]
                                curr_word_tokens = w_tok
                            else:
                                curr_words.append(word)
                                curr_word_tokens += w_tok
                        if curr_words:
                            sub_chunks.append((" ".join(curr_words), False))
                    else:
                        if current_tokens + line_tokens > token_budget:
                            sub_chunks.append(("\n".join(current_paragraph), False))
                            current_paragraph = [line]
                            current_tokens = line_tokens
                        else:
                            current_paragraph.append(line)
                            current_tokens += line_tokens
            else:
                if current_tokens + para_tokens > token_budget:
                    sub_chunks.append(("\n\n".join(current_paragraph), False))
                    current_paragraph = [para]
                    current_tokens = para_tokens
                else:
                    current_paragraph.append(para)
                    current_tokens += para_tokens
                    
        if current_paragraph:
            sub_chunks.append(("\n\n".join(current_paragraph), False))
            
        return sub_chunks
