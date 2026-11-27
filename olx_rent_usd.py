"""
OLX.uz scraper v3: commercial RENT listings in Tashkent, prices in USD.

How it collects more than one search allows:
  OLX caps one search at 25 pages (~1,000-1,200 ads), and repeating the SAME
  URL returns the same ads. So we run many DIFFERENT searches: 4 sort orders
  (recommended, newest, cheapest, most expensive) x 13 type settings
  (none + type IDs 1-12), and keep every ad not seen before (by ad_id).
  A search is cut short after 5 pages in a row with nothing new.

Install:  pip install requests beautifulsoup4 pandas
Run:      python olx_rent_usd.py --orders newest cheapest --types none --max-pages 2   # quick test
          python olx_rent_usd.py --out data/rent_usd.csv                               # full run (~1-2 h)
          python olx_rent_usd.py --types none --out data/rent_usd.csv                  # 4 sorts only (~10-15 min)
"""

import argparse
import random
import re
import time
from datetime import datetime

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.olx.uz/nedvizhimost/kommercheskie-pomeshcheniya/arenda/tashkent/"
BASE_PARAMS = {"currency": "UYE"}   # UYE = USD on OLX.uz

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,uz;q=0.8,en;q=0.7",
}

SELECTORS = {
    "card": 'div[data-cy="l-card"]',
    "price": '[data-testid="ad-price"]',
    "location_date": '[data-testid="location-date"]',
}


# ----------------------------------------------------------------------------
# Parsing helpers
# ----------------------------------------------------------------------------
def _to_float(s):
    s = re.sub(r"[\s  ]", "", s).rstrip(",")
    # comma + exactly 3 digits = thousands ("50,000"); otherwise decimal ("23,1")
    s = re.sub(r",(?=\d{3}(?:\D|$))", "", s).replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_price(text):
    """'50,000 USD Negotiable' -> (50000.0, 'USD', True)
       '9.5 у.е.'              -> (9.5, 'USD', False)"""
    if not text:
        return None, None, None
    t = text.lower()
    negotiable = any(w in t for w in ["договор", "negotiable", "kelish", "келиш"])
    if any(w in t for w in ["usd", "у.е", "y.e", "$"]):
        currency = "USD"
    elif any(w in t for w in ["сум", "so'm", "so‘m", "sum"]):
        currency = "UZS"
    else:
        currency = None
    # number like 50,000 or 50 000 or 9.5 (dot = decimal)
    m = re.search(r"\d[\d\s  ,]*(?:\.\d+)?", text)
    return (_to_float(m.group(0)) if m else None), currency, negotiable


def parse_area(text):
    # number must not follow a digit/colon (e.g. the "35" of "04:35"),
    # and thousands groups must be exactly 3 digits ("3 409", "4,400")
    m = re.search(r"(?<![\d:.,])(\d{1,3}(?:[\s  ,]\d{3})*(?:[.,]\d+)?)\s*(?:м²|m²)", text)
    return _to_float(m.group(1)) if m else None


def parse_location_date(text):
    if not text:
        return None, None, None
    loc, _, date_text = text.partition(" - ")
    parts = [p.strip() for p in loc.split(",")]
    return (parts[0] if parts else None,
            parts[1] if len(parts) > 1 else None,
            date_text.strip() or None)


def parse_card(card):
    link = card.find("a", href=True)
    url = link["href"] if link else None
    if url and url.startswith("/"):
        url = "https://www.olx.uz" + url
    ad_id = None
    if url:
        m = re.search(r"ID(\w+)\.html", url)
        ad_id = m.group(1) if m else url

    title_tag = card.find(["h4", "h6", "h3"])
    title = title_tag.get_text(" ", strip=True) if title_tag else (
        link.get_text(" ", strip=True) if link else None)

    price_tag = card.select_one(SELECTORS["price"])
    price_text = price_tag.get_text(" ", strip=True) if price_tag else None
    price, currency, negotiable = parse_price(price_text)

    ld_tag = card.select_one(SELECTORS["location_date"])
    city, district, date_text = parse_location_date(
        ld_tag.get_text(" ", strip=True) if ld_tag else None)

    text_all = card.get_text(" ", strip=True)
    return {
        "ad_id": ad_id,
        "title": title,
        "price_usd": price if currency == "USD" else None,
        "currency": currency,
        "negotiable": negotiable,
        "price_raw": price_text,
        "area_m2": parse_area(text_all),
        "is_top": bool(re.search(r"\bТОП\b|\bTOP\b", text_all)),
        "city": city,
        "district": district,
        "date_text": date_text,
        "url": url,
        "scraped_at": datetime.now().isoformat(timespec="seconds"),
    }


# ----------------------------------------------------------------------------
# Scraping
# ----------------------------------------------------------------------------
def fetch(session, params, retries=3):
    for attempt in range(1, retries + 1):
        try:
            r = session.get(BASE_URL, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.text
            print(f"    HTTP {r.status_code} (attempt {attempt})")
        except requests.RequestException as e:
            print(f"    error: {e} (attempt {attempt})")
        time.sleep(5 * attempt)
    return None


def one_pass(session, seen, max_pages, delay, extra_params, patience=5):
    rows, seen_this_pass = [], set()
    dry_pages = 0
    for page in range(1, max_pages + 1):
        params = dict(BASE_PARAMS)
        params.update(extra_params)
        if page > 1:
            params["page"] = page
        html = fetch(session, params)
        if html is None:
            print("    could not load page -> ending this pass")
            break
        soup = BeautifulSoup(html, "html.parser")
        cards = soup.select(SELECTORS["card"])
        if not cards:
            if page == 1:
                with open("debug_page_1.html", "w", encoding="utf-8") as f:
                    f.write(html)
                print("    0 cards on page 1 -> saved debug_page_1.html")
            break

        new_in_pass, new_overall = 0, 0
        for card in cards:
            row = parse_card(card)
            if not row["ad_id"] or row["ad_id"] in seen_this_pass:
                continue
            seen_this_pass.add(row["ad_id"])
            new_in_pass += 1
            if row["ad_id"] not in seen:
                seen.add(row["ad_id"])
                rows.append(row)
                new_overall += 1
        print(f"    page {page}: {len(cards)} cards, {new_overall} new overall")
        if new_in_pass == 0:      # OLX repeats the last page past the end
            break
        # several pages in a row with nothing new overall -> this search is used up
        dry_pages = dry_pages + 1 if new_overall == 0 else 0
        if dry_pages >= patience:
            print(f"    {patience} pages with nothing new, moving on")
            break
        time.sleep(random.uniform(*delay))
    return rows


# Sort orders, from the OLX "Sort by" menu (URLs collected 2026-11-24)
ORDERS = {
    "recommended": None,
    "newest": "created_at:desc",
    "cheapest": "filter_float_price:asc",
    "most_expensive": "filter_float_price:desc",
}
# Property-type IDs: the filter doesn't really filter, but each one returns a
# different set of ads, so it still helps coverage. None = no type param.
TYPE_IDS = [None] + list(range(1, 13))


def build_searches(orders, types):
    searches = []
    for t in types:                      # all sorts without type first
        for name in orders:
            params = {}
            if ORDERS[name]:
                params["search[order]"] = ORDERS[name]
            if t is not None:
                params["search[filter_enum_premise_type][0]"] = t
            searches.append((f"{name} | type={t}", params))
    return searches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orders", nargs="+", default=list(ORDERS), choices=list(ORDERS))
    ap.add_argument("--types", nargs="+", default=["none"] + [str(i) for i in range(1, 13)],
                    help='type IDs 1-12, and/or "none" for no type filter')
    ap.add_argument("--max-pages", type=int, default=25)
    ap.add_argument("--out", default=f"data/rent_usd_{datetime.now():%Y%m%d}.csv")
    args = ap.parse_args()

    types = [None if t == "none" else int(t) for t in args.types]
    searches = build_searches(args.orders, types)

    session = requests.Session()
    seen, all_rows = set(), []

    for i, (label, extra) in enumerate(searches, 1):
        print(f"\n== Search {i}/{len(searches)}: {label} ==")
        rows = one_pass(session, seen, args.max_pages, (2.0, 4.0), extra)
        all_rows.extend(rows)
        print(f"   +{len(rows)} new ads, total {len(all_rows)}")
        pd.DataFrame(all_rows).to_csv(args.out, index=False, encoding="utf-8-sig")
        time.sleep(random.uniform(4.0, 8.0))

    df = pd.DataFrame(all_rows)
    print(f"\nSaved {len(df)} rows -> {args.out}")
    if not df.empty:
        print(df["currency"].value_counts(dropna=False).to_string())
        print(df["price_usd"].describe().to_string())


if __name__ == "__main__":
    main()
