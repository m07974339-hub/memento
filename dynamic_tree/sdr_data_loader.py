"""
SDR Bench Data Loader
=====================
Loads SDR Bench dataset, filters by target company, scrapes success stories,
performs EDA, and prepares train/test splits.

Usage:
    python sdr_data_loader.py                    # Full EDA + prepare data
    python sdr_data_loader.py --scrape           # Scrape stories after EDA
    python sdr_data_loader.py --company Salesforce  # Override target company
"""

import json
import os
import sys
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import Counter

import yaml

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_SCRAPING = True
except ImportError:
    HAS_SCRAPING = False

# Windows UTF-8 fix
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except:
        pass


def load_config(config_path: str = "experiment_config.yaml") -> Dict:
    """Load experiment configuration."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_dataset_hf(config: Dict) -> Any:
    """Load SDR Bench dataset from HuggingFace."""
    from datasets import load_dataset
    
    ds_name = config['dataset']['name']
    data_file = config['dataset']['data_file']
    
    print(f"[>>] Loading dataset: {ds_name}")
    ds = load_dataset(ds_name, data_files=data_file)
    
    # Get the train split (default when loading single file)
    data = ds['train']
    print(f"[OK] Loaded {len(data)} total samples")
    
    return data


def dataset_to_records(data) -> List[Dict]:
    """Convert HF dataset to list of dicts."""
    records = []
    for i in range(len(data)):
        record = {
            'domain': data[i]['domain'],
            'resolved_domain': data[i]['resolved_domain'],
            'industry': data[i]['industry'],
            'sitemap_url': data[i]['sitemap_url'],
            'story_url': data[i]['story_url'],
            'customer_company': data[i]['customer_company'],
            'seller_company': data[i]['seller_company'],
            'published_date': data[i]['published_date'],
            'products': data[i]['products'],
            'is_valid': data[i]['is_valid'],
        }
        records.append(record)
    return records


def filter_by_company(records: List[Dict], company: str, valid_only: bool = True) -> List[Dict]:
    """Filter records for a specific seller company."""
    company_lower = company.lower()
    
    filtered = []
    for r in records:
        seller = r['seller_company'].lower()
        domain = r['domain'].lower()
        
        # Match by seller_company name or domain
        if company_lower in seller or company_lower in domain:
            if valid_only and not r['is_valid']:
                continue
            filtered.append(r)
    
    print(f"[OK] Found {len(filtered)} samples for '{company}'")
    return filtered


def train_test_split(records: List[Dict], train_ratio: float = 0.8, seed: int = 42) -> Tuple[List[Dict], List[Dict]]:
    """Split records into train and test sets."""
    random.seed(seed)
    shuffled = records.copy()
    random.shuffle(shuffled)
    
    split_idx = int(len(shuffled) * train_ratio)
    train = shuffled[:split_idx]
    test = shuffled[split_idx:]
    
    print(f"[OK] Split: {len(train)} train, {len(test)} test")
    return train, test


# ==================== EDA ====================

def run_eda(records: List[Dict], company_records: List[Dict], target_company: str):
    """Run exploratory data analysis on the full dataset and filtered subset."""
    
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # --- Full dataset stats ---
    print(f"\n{'─' * 40}")
    print("FULL DATASET")
    print(f"{'─' * 40}")
    print(f"Total samples: {len(records)}")
    print(f"Valid samples: {sum(1 for r in records if r['is_valid'])}")
    print(f"Invalid samples: {sum(1 for r in records if not r['is_valid'])}")
    
    # Unique companies
    sellers = set(r['seller_company'] for r in records)
    customers = set(r['customer_company'] for r in records)
    industries = set(r['industry'] for r in records)
    
    print(f"\nUnique seller companies: {len(sellers)}")
    print(f"Unique customer companies: {len(customers)}")
    print(f"Unique industries: {len(industries)}")
    
    # Top sellers by number of deals
    seller_counts = Counter(r['seller_company'] for r in records if r['is_valid'])
    print(f"\nTop 15 seller companies (by deal count):")
    for company, count in seller_counts.most_common(15):
        marker = " <<<" if target_company.lower() in company.lower() else ""
        print(f"  {company}: {count}{marker}")
    
    # Industry distribution
    industry_counts = Counter(r['industry'] for r in records if r['is_valid'])
    print(f"\nTop 10 industries:")
    for ind, count in industry_counts.most_common(10):
        print(f"  {ind}: {count}")
    
    # --- Target company stats ---
    print(f"\n{'─' * 40}")
    print(f"TARGET: {target_company.upper()}")
    print(f"{'─' * 40}")
    
    if not company_records:
        print("[!] No records found for target company!")
        return
    
    print(f"Total deals: {len(company_records)}")
    
    # Customer companies
    customers_list = [r['customer_company'] for r in company_records]
    print(f"Unique customers: {len(set(customers_list))}")
    
    # Products
    all_products = []
    for r in company_records:
        if r['products']:
            all_products.extend(r['products'])
    product_counts = Counter(all_products)
    print(f"Unique products/solutions: {len(product_counts)}")
    
    if product_counts:
        print(f"\nTop 15 products/solutions:")
        for prod, count in product_counts.most_common(15):
            print(f"  {prod}: {count}")
    
    # Date distribution
    dates = [r['published_date'] for r in company_records if r['published_date']]
    print(f"\nDate range: {min(dates) if dates else 'N/A'} to {max(dates) if dates else 'N/A'}")
    
    # Industry of customers
    cust_industries = Counter(r['industry'] for r in company_records)
    print(f"\nIndustries served:")
    for ind, count in cust_industries.most_common(10):
        print(f"  {ind}: {count}")
    
    # Sample records
    print(f"\n{'─' * 40}")
    print("SAMPLE RECORDS")
    print(f"{'─' * 40}")
    for i, r in enumerate(company_records[:3]):
        print(f"\n  Sample {i+1}:")
        print(f"    Customer: {r['customer_company']}")
        print(f"    Seller:   {r['seller_company']}")
        print(f"    Industry: {r['industry']}")
        print(f"    Date:     {r['published_date']}")
        print(f"    Products: {r['products']}")
        print(f"    Story URL: {r['story_url'][:80]}...")
    
    # Products per deal stats
    products_per_deal = [len(r['products']) for r in company_records if r['products']]
    if products_per_deal:
        avg_products = sum(products_per_deal) / len(products_per_deal)
        print(f"\nProducts per deal: avg={avg_products:.1f}, min={min(products_per_deal)}, max={max(products_per_deal)}")


# ==================== STORY SCRAPING ====================

def scrape_story(url: str, max_chars: int = 5000, timeout: int = 15) -> str:
    """Scrape success story text from a URL."""
    if not HAS_SCRAPING:
        print("[!] requests and beautifulsoup4 required for scraping")
        return ""
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Remove unwanted elements
        for elem in soup(['script', 'style', 'nav', 'footer', 'header', 'aside', 'iframe', 'noscript']):
            elem.decompose()
        
        # Try to find main content
        article = soup.find('article') or soup.find('main') or soup.find('body')
        if article:
            text = article.get_text(separator='\n', strip=True)
        else:
            text = soup.get_text(separator='\n', strip=True)
        
        # Clean up
        lines = [line.strip() for line in text.splitlines() if line.strip() and len(line.strip()) > 15]
        text = '\n'.join(lines)
        
        # Truncate
        if len(text) > max_chars:
            text = text[:max_chars]
        
        return text
        
    except Exception as e:
        print(f"[!] Scrape error for {url[:60]}: {e}")
        return ""


def scrape_all_stories(records: List[Dict], config: Dict) -> List[Dict]:
    """Scrape success stories for all records. Uses caching."""
    cache_dir = Path(config['scraping']['cache_dir'])
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    company = config['target_company'].lower().replace(' ', '_')
    cache_file = cache_dir / f"{company}_stories.json"
    
    # Load cache
    cache = {}
    if cache_file.exists():
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        print(f"[OK] Loaded {len(cache)} cached stories from {cache_file}")
    
    max_chars = config['scraping']['max_chars']
    timeout = config['scraping']['timeout']
    delay = config['scraping']['delay_between']
    max_retries = config['scraping']['max_retries']
    
    scraped_count = 0
    failed_count = 0
    cached_count = 0
    
    for i, record in enumerate(records):
        url = record['story_url']
        
        # Check cache
        if url in cache and cache[url]:
            record['story_text'] = cache[url]
            cached_count += 1
            continue
        
        print(f"  [{i+1}/{len(records)}] Scraping: {record['customer_company']} - {url[:60]}...")
        
        # Scrape with retries
        story = ""
        for attempt in range(max_retries):
            story = scrape_story(url, max_chars=max_chars, timeout=timeout)
            if story:
                break
            if attempt < max_retries - 1:
                time.sleep(delay)
        
        if story:
            record['story_text'] = story
            cache[url] = story
            scraped_count += 1
        else:
            record['story_text'] = ""
            cache[url] = ""
            failed_count += 1
        
        # Save cache periodically
        if (i + 1) % 10 == 0:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
        
        time.sleep(delay)
    
    # Final cache save
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    
    print(f"\n[OK] Scraping complete: {scraped_count} new, {cached_count} cached, {failed_count} failed")
    
    # Filter out records with no story
    valid_records = [r for r in records if r.get('story_text')]
    print(f"[OK] {len(valid_records)}/{len(records)} records have story text")
    
    return valid_records


def save_prepared_data(train: List[Dict], test: List[Dict], config: Dict):
    """Save prepared train/test data to JSON."""
    cache_dir = Path(config['scraping']['cache_dir'])
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    company = config['target_company'].lower().replace(' ', '_')
    
    train_file = cache_dir / f"{company}_train.json"
    test_file = cache_dir / f"{company}_test.json"
    
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test, f, ensure_ascii=False, indent=2)
    
    print(f"[OK] Saved train ({len(train)} samples) to {train_file}")
    print(f"[OK] Saved test ({len(test)} samples) to {test_file}")


def print_story_stats(records: List[Dict]):
    """Print statistics about scraped stories."""
    stories = [r for r in records if r.get('story_text')]
    
    if not stories:
        print("[!] No stories scraped yet")
        return
    
    lengths = [len(r['story_text']) for r in stories]
    
    print(f"\n{'─' * 40}")
    print("STORY STATS")
    print(f"{'─' * 40}")
    print(f"Stories scraped: {len(stories)}/{len(records)}")
    print(f"Avg length: {sum(lengths)/len(lengths):.0f} chars")
    print(f"Min length: {min(lengths)} chars")
    print(f"Max length: {max(lengths)} chars")
    
    # Sample story snippet
    sample = stories[0]
    print(f"\nSample story ({sample['customer_company']}):")
    print(f"  {sample['story_text'][:300]}...")


# ==================== MAIN ====================

def main():
    parser = argparse.ArgumentParser(description="SDR Bench Data Loader & EDA")
    parser.add_argument('--config', default='experiment_config.yaml', help='Config file path')
    parser.add_argument('--company', type=str, help='Override target company')
    parser.add_argument('--scrape', action='store_true', help='Also scrape stories')
    parser.add_argument('--list-companies', action='store_true', help='List all seller companies')
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    if args.company:
        config['target_company'] = args.company
    
    target = config['target_company']
    print(f"\n{'=' * 60}")
    print(f"SDR Bench Data Loader")
    print(f"Target Company: {target}")
    print(f"{'=' * 60}")
    
    # Load dataset
    data = load_dataset_hf(config)
    records = dataset_to_records(data)
    
    # List all companies if requested
    if args.list_companies:
        sellers = Counter(r['seller_company'] for r in records if r['is_valid'])
        print(f"\nAll seller companies ({len(sellers)}):")
        for company, count in sellers.most_common():
            print(f"  {company}: {count} deals")
        return
    
    # Filter for target company
    company_records = filter_by_company(
        records, 
        target, 
        valid_only=config['dataset']['filter_valid_only']
    )
    
    # Run EDA
    run_eda(records, company_records, target)
    
    if not company_records:
        print(f"\n[!] No records found for '{target}'. Use --list-companies to see available companies.")
        return
    
    # Scrape stories if requested
    if args.scrape:
        print(f"\n{'─' * 40}")
        print("SCRAPING STORIES")
        print(f"{'─' * 40}")
        company_records = scrape_all_stories(company_records, config)
        print_story_stats(company_records)
    
    # Train/test split
    if company_records:
        train, test = train_test_split(
            company_records,
            train_ratio=config['split']['train_ratio'],
            seed=config['split']['random_seed']
        )
        
        # Save prepared data
        save_prepared_data(train, test, config)
    
    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")
    print(f"\nNext steps:")
    if not args.scrape:
        print(f"  1. Run with --scrape to fetch story content")
    print(f"  2. Check data/ directory for cached data")
    print(f"  3. Run experiment with sdr_experiment.py")


if __name__ == "__main__":
    main()
