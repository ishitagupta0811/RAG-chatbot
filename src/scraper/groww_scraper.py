import re
import time
import logging
from typing import Dict, Any, List, Optional
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright, Browser, Page

logger = logging.getLogger(__name__)

class GrowwScraper:
    def __init__(self, headless: bool = True, timeout: int = 30000):
        self.headless = headless
        self.timeout = timeout

    def scrape_url(self, url: str) -> Dict[str, Any]:
        """Scrapes a single Groww mutual fund page and returns structured data."""
        logger.info(f"Starting scrape for URL: {url}")
        
        # Determine scheme slug from URL
        scheme_slug = url.split("/mutual-funds/")[-1].strip("/")
        
        data = {
            "source_url": url,
            "scheme_slug": scheme_slug,
            "scheme_name": "",
            "nav_value": None,
            "nav_date": "",
            "expense_ratio": None,
            "exit_load": "",
            "min_sip": None,
            "min_lumpsum": None,
            "fund_size_cr": None,
            "groww_rating": None,
            "riskometer_rating": "Very High",  # Default
            "benchmark": "",
            "tax_implications": "",
            "raw_sections": {},
            "holdings": [],
            "fund_managers": [],
            "scraped_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        }

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            try:
                page = browser.new_page()
                page.set_viewport_size({"width": 1280, "height": 800})
                
                # Navigate to the page
                self._navigate_with_retry(page, url)
                page.wait_for_selector("h1", timeout=self.timeout)
                
                # Extract Scheme Name
                data["scheme_name"] = page.locator("h1").first.inner_text().strip()
                logger.info(f"Scraped Scheme Name: {data['scheme_name']}")
                
                # Attempt to expand Holdings table
                self._expand_holdings(page)
                
                # Extract body text for line-by-line parsing of details grid
                body_text = page.locator("body").inner_text()
                self._parse_details_from_body_text(body_text, data)
                
                # Parse other components dynamically
                self._parse_holdings(page, data)
                self._parse_fund_managers(page, data)
                self._parse_extra_sections(page, data)
                
                # Capture the raw texts of major visible page components for Chunking
                self._capture_raw_sections(page, data)
                
            except Exception as e:
                logger.error(f"Error scraping {url}: {e}", exc_info=True)
                raise e
            finally:
                browser.close()
                
        return data

    def _navigate_with_retry(self, page: Page, url: str, retries: int = 3, delay: int = 2):
        """Navigates to URL with retries and exponential backoff."""
        for attempt in range(1, retries + 1):
            try:
                logger.info(f"Navigation attempt {attempt} to {url}")
                page.goto(url, wait_until="networkidle", timeout=self.timeout)
                return
            except Exception as e:
                if attempt == retries:
                    raise e
                time.sleep(delay * (2 ** (attempt - 1)))

    def _expand_holdings(self, page: Page):
        """Clicks 'See All' button in the holdings section if present to show all holdings."""
        try:
            # Look for button or link that says "See all" or "See All"
            see_all_locator = page.locator("h2:has-text('Holdings')").first.locator("xpath=..").locator("text=/See All/i")
            if see_all_locator.count() > 0 and see_all_locator.first.is_visible():
                logger.info("Found 'See All' holdings button, clicking it...")
                see_all_locator.first.click()
                page.wait_for_timeout(1000)  # Wait for animation/render
            else:
                # General fallback search for "See All" button on the page
                general_see_all = page.locator("text=/See All/i")
                if general_see_all.count() > 0:
                    for i in range(general_see_all.count()):
                        loc = general_see_all.nth(i)
                        if loc.is_visible():
                            loc.click()
                            page.wait_for_timeout(1000)
                            break
        except Exception as e:
            logger.warning(f"Could not click 'See All' holdings button: {e}")

    def _parse_details_from_body_text(self, body_text: str, data: Dict[str, Any]):
        """Parses NAV, SIP, AUM, Expense Ratio, and Rating using the vertical layout sibling logic."""
        try:
            lines = [line.strip() for line in body_text.split("\n") if line.strip()]
            for idx, line in enumerate(lines):
                # 1. NAV and NAV Date
                if line.startswith("NAV:") and idx + 1 < len(lines):
                    data["nav_date"] = line.replace("NAV:", "").strip()
                    val_text = lines[idx + 1]
                    val_match = re.search(r"₹\s*([0-9,.]+)", val_text)
                    if val_match:
                        data["nav_value"] = float(val_match.group(1).replace(",", ""))
                        
                # 2. Min SIP
                elif "Min. for SIP" in line and idx + 1 < len(lines):
                    val_text = lines[idx + 1]
                    val_match = re.search(r"₹\s*([0-9,.]+)", val_text)
                    if val_match:
                        data["min_sip"] = float(val_match.group(1).replace(",", ""))
                        # Groww lumpsum is often equal or near to SIP, default to SIP if not found otherwise
                        data["min_lumpsum"] = float(val_match.group(1).replace(",", ""))
                        
                # 3. Fund Size (AUM)
                elif "Fund size (AUM)" in line and idx + 1 < len(lines):
                    val_text = lines[idx + 1]
                    val_match = re.search(r"₹\s*([0-9,.]+)\s*(Cr)?", val_text)
                    if val_match:
                        data["fund_size_cr"] = float(val_match.group(1).replace(",", ""))
                        
                # 4. Expense Ratio
                elif "Expense ratio" in line and idx + 1 < len(lines):
                    val_text = lines[idx + 1]
                    val_match = re.search(r"([0-9,.]+)\s*%", val_text)
                    if val_match:
                        data["expense_ratio"] = float(val_match.group(1))
                        
                # 5. Rating (Groww Rating 1-5 Stars)
                elif line == "Rating" and idx + 1 < len(lines):
                    val_text = lines[idx + 1]
                    try:
                        data["groww_rating"] = int(val_text)
                    except:
                        pass
                        
            # Fallback for Min Lumpsum (Lump sum minimum)
            lump_match = re.search(r"Minimum Lumpsum Investment is set to ₹\s*([0-9,]+)", body_text, re.IGNORECASE)
            if lump_match:
                data["min_lumpsum"] = float(lump_match.group(1).replace(",", ""))
            else:
                # Check for "Min. lumpsum" or "Min. for 1st investment" lines
                for idx, line in enumerate(lines):
                    if "Min. for 1st investment" in line and idx + 1 < len(lines):
                        val_match = re.search(r"₹\s*([0-9,.]+)", lines[idx + 1])
                        if val_match:
                            data["min_lumpsum"] = float(val_match.group(1).replace(",", ""))
                            break

            # Parse Riskometer
            risk_match = re.search(r"rated\s*([A-Za-z\s]+)\s*risk", body_text, re.IGNORECASE)
            if risk_match:
                data["riskometer_rating"] = risk_match.group(1).strip()

            logger.info(f"Parsed Stats: NAV={data['nav_value']} ({data['nav_date']}), Expense={data['expense_ratio']}, SIP={data['min_sip']}, AUM={data['fund_size_cr']}, Rating={data['groww_rating']}")
        except Exception as e:
            logger.warning(f"Error parsing details from body text: {e}")

    def _parse_holdings(self, page: Page, data: Dict[str, Any]):
        """Parses the holdings table by finding the table containing Name, Sector, and Assets/Instruments."""
        try:
            tables = page.locator("table")
            for i in range(tables.count()):
                table = tables.nth(i)
                # Read headers of this table
                first_row = table.locator("tr").first
                if first_row.count() == 0:
                    continue
                header_cols = first_row.locator("th, td")
                headers = [header_cols.nth(j).inner_text().strip() for j in range(header_cols.count())]
                
                if "Name" in headers and "Sector" in headers and ("Assets" in headers or "Instruments" in headers):
                    logger.info(f"Found Holdings Table (Table #{i})! Parsing holdings...")
                    rows = table.locator("tr")
                    for r_idx in range(1, rows.count()):
                        cols = rows.nth(r_idx).locator("td")
                        if cols.count() >= 3:
                            name = cols.nth(0).inner_text().strip().split("\n")[0]
                            sector = cols.nth(1).inner_text().strip()
                            percentage = cols.nth(cols.count() - 1).inner_text().strip()
                            try:
                                pct_val = float(percentage.replace("%", "").strip())
                            except:
                                pct_val = 0.0
                            data["holdings"].append({
                                "company": name,
                                "sector": sector,
                                "percentage": pct_val
                            })
                    logger.info(f"Extracted {len(data['holdings'])} holdings.")
                    break
        except Exception as e:
            logger.warning(f"Could not parse holdings table: {e}")

    def _parse_fund_managers(self, page: Page, data: Dict[str, Any]):
        """Parses fund managers by scanning H3 blocks containing initials and manager names."""
        try:
            h3s = page.locator("h3")
            for i in range(h3s.count()):
                h3_text = h3s.nth(i).inner_text().strip()
                
                # Case 1: The entire block is inside the H3 (separated by newlines)
                if "View details" in h3_text and "\n" in h3_text:
                    lines = [l.strip() for l in h3_text.split("\n") if l.strip()]
                    if len(lines) >= 3:
                        initials = lines[0]
                        if len(initials) in [2, 3] and initials.isupper() and initials.isalpha():
                            name = lines[1]
                            tenure = lines[2]
                            
                            parent = h3s.nth(i).locator("xpath=..")
                            p_lines = [l.strip() for l in parent.inner_text().split("\n") if l.strip()]
                            education = ""
                            for line in p_lines:
                                if any(kw in line.lower() for kw in ["education", "degree", "mba", "cfa", "graduate"]):
                                    education = line
                                    break
                            
                            if not any(m["name"] == name for m in data["fund_managers"]):
                                data["fund_managers"].append({
                                    "name": name,
                                    "tenure": tenure,
                                    "education": education
                                })
                                logger.info(f"Parsed Manager (Case 1): {name} ({tenure})")
                                continue

                # Case 2: Initials are inside the H3, name and tenure are siblings
                if len(h3_text) in [2, 3] and h3_text.isupper() and h3_text.isalpha():
                    parent = h3s.nth(i).locator("xpath=..")
                    p_lines = [l.strip() for l in parent.inner_text().split("\n") if l.strip()]
                    try:
                        initials_idx = p_lines.index(h3_text)
                        if initials_idx + 2 < len(p_lines):
                            name = p_lines[initials_idx + 1]
                            tenure = p_lines[initials_idx + 2]
                            
                            education = ""
                            for line in p_lines[initials_idx + 3:]:
                                if any(kw in line.lower() for kw in ["education", "degree", "mba", "cfa", "graduate"]):
                                    education = line
                                    break
                            
                            if not any(m["name"] == name for m in data["fund_managers"]):
                                data["fund_managers"].append({
                                    "name": name,
                                    "tenure": tenure,
                                    "education": education
                                })
                                logger.info(f"Parsed Manager (Case 2): {name} ({tenure})")
                    except Exception as ex:
                        pass
        except Exception as e:
            logger.warning(f"Could not parse fund managers: {e}")

    def _parse_extra_sections(self, page: Page, data: Dict[str, Any]):
        """Parses benchmark index and tax implications."""
        try:
            body_text = page.locator("body").inner_text()
            
            # Benchmark
            bench_match = re.search(r"Benchmark\s*[:\-\s]*\s*([A-Za-z0-9\s\(\)]+)\n", body_text, re.IGNORECASE)
            if bench_match:
                data["benchmark"] = bench_match.group(1).strip()
            else:
                bench_loc = page.locator("text=/Benchmark/i").first
                if bench_loc.count() > 0:
                    data["benchmark"] = bench_loc.locator("xpath=..").inner_text().replace("Benchmark", "").strip(": \n")

            # Tax Implications
            tax_loc = page.locator("text=/Tax Implications/i").first
            if tax_loc.count() > 0:
                data["tax_implications"] = tax_loc.locator("xpath=..").inner_text().replace("Tax Implications", "").strip(": \n")
        except Exception as e:
            logger.warning(f"Could not parse extra details: {e}")

    def _capture_raw_sections(self, page: Page, data: Dict[str, Any]):
        """Extracts the entire textual content of sections of interest to feed into the Chunker."""
        # Locate target section headers on Groww
        target_mappings = {
            "fund_overview": ["h3:has-text('About')", "h3:has-text('Overview')"],
            "nav": ["text=/NAV/i"],
            "returns": ["h3:has-text('historic returns')", "h3:has-text('Returns')"],
            "expense_ratio": ["text=/Expense ratio/i"],
            "exit_load": ["h3:has-text('Exit Load')", "text=/Exit load/i"],
            "minimum_investment": ["h3:has-text('Minimum investments')", "text=/Min. for SIP/i"],
            "asset_allocation": ["text=/Equity / Debt / Cash split/i", "text=/Asset Allocation/i"],
            "fund_manager": ["h3:has-text('Fund management')", "text=/Fund Manager/i"],
            "risk_rating": ["text=/Riskometer/i"],
            "benchmark": ["text=/Benchmark/i"],
            "tax_implications": ["text=/Tax Implications/i"],
            "holdings": ["h2:has-text('Holdings')"]
        }
        
        for category, queries in target_mappings.items():
            section_text = ""
            for query in queries:
                try:
                    locator = page.locator(query).first
                    if locator.count() > 0 and locator.is_visible():
                        # Fetch the section block (parent context)
                        parent = locator.locator("xpath=..")
                        parent_text = parent.inner_text().strip()
                        
                        # Climb up another level if block is too small
                        if len(parent_text.split("\n")) < 3:
                            grandparent = parent.locator("xpath=..")
                            section_text = grandparent.inner_text().strip()
                            parent_element = grandparent
                        else:
                            section_text = parent_text
                            parent_element = parent
                        
                        # Capture tables inside this section to preserve structure
                        tables = parent_element.locator("table")
                        if tables.count() > 0:
                            for idx in range(tables.count()):
                                table_html = tables.nth(idx).evaluate("el => el.outerHTML")
                                section_text += f"\n\n<!-- TABLE_HTML_START -->{table_html}<!-- TABLE_HTML_END -->"
                                
                        if section_text:
                            break
                except Exception as e:
                    continue
            
            if section_text:
                data["raw_sections"][category] = section_text
