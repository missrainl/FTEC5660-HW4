"""FTEC5660 Homework 4: the retrieval half of a RAG assistant over company reports.

Fill in the five functions marked ### YOUR CODE HERE. You may add imports, constants and helper
functions above them, but do not change the provided code below them (the models, the generator,
the loaders, the runner and the scoring).

    python3 hw4.py --data-folder public_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from bs4 import BeautifulSoup


from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek

load_dotenv()


# =============================================================================
# Your code: add imports, constants and helper functions here.
# =============================================================================
KNOWN_COMPANIES = set()
QUERY_LLM = None
import math
from collections import Counter



_STOPWORDS = set("""
a an the is are was were be been being do does did
what which who whom whose when where why how much many
of for in on at to from by with and or as than more less
its their his her this that these those
company companies held set give gave has have had
end ended year fiscal fy annual report research review
results earnings call broker usd million millions
december january february march april may june july
august september october november
share shares stock month months number total
large announce generate generated generates
city percent management fourth quarter value hold
spend spent earn earned meridian
""".split())



_SYNONYM_GROUPS = [
    {"cash", "equivalent", "equivalents"},
    {"account", "accounts", "receivable", "receivables"},
    {"cfo", "chief", "financial", "officer"},
    {"employee", "employees", "headcount", "staff", "personnel"},
    {"revenue", "sales", "turnover"},
    {"target", "price"},
    {"auditor", "audit", "auditing"},
    {"headquarters", "headquarter", "headquartered"},
    {"borrowings", "borrowing", "debt", "loans"},

    # Additional financial and semantic synonyms
    {"guide", "guidance", "outlook", "expect", "expects", "expected"},
    {"forecast", "forecasts", "estimate", "estimates",
     "estimated", "projection", "projected"},
    {"repurchase", "repurchases", "programme", "program",
     "buyback", "buybacks"},
    {"inventory", "inventories"},
]



def _hw4_tokens(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.findall(r"[a-z]+|[0-9]+(?:[,.][0-9]+)*", text)


def _hw4_company_tokens(companies):
    result = set()
    for company in companies:
        result.update(_hw4_tokens(company_key(company)))
    return result


def _hw4_query_concepts(question, companies):
    company_tokens = _hw4_company_tokens(companies)

    terms = [
        token for token in _hw4_tokens(question)
        if token not in _STOPWORDS
        and token not in company_tokens
        and not token.isdigit()
        and len(token) > 1
    ]

    concepts = []
    used = set()

    for token in terms:
        if token in used:
            continue

        group = next(
            (g for g in _SYNONYM_GROUPS if token in g),
            None
        )

        if group:
            concepts.append(group)
            used.update(group.intersection(terms))
        else:
            concepts.append({token})
            used.add(token)

    return concepts


def _hw4_bm25_score(index, doc_id, query_tokens):
    tf = index["term_freqs"][doc_id]
    dl = index["lengths"][doc_id]
    avgdl = index["avgdl"]
    idf = index["idf"]

    if avgdl <= 0:
        return 0.0

    k1 = 1.5
    b = 0.75
    score = 0.0

    for token in set(query_tokens):
        freq = tf.get(token, 0)

        if freq == 0:
            continue

        denominator = freq + k1 * (
            1 - b + b * dl / avgdl
        )

        score += (
            idf.get(token, 0)
            * freq * (k1 + 1)
            / denominator
        )

    return score


def table_to_text(table_html: str) -> str:
    """Task 1.1: turn one HTML <table> into text that keeps every value with its row and its column.

    Put each value on a line (at most 400 characters) together with its row label and its column
    header, e.g. "Revenue | 2025: 2,710.4 | 2024: 2,629.1", one table row per line, keep the text of
    every cell unchanged, and include the caption (it holds the unit) in the output. Do not call the
    LLM here.
    """
    ### YOUR CODE HERE

    soup = BeautifulSoup(table_html, "lxml")
    table = soup.find("table")

    if table is None:
        return ""

    # Extract the table caption (usually contains units).
    caption_tag = table.find("caption")
    caption = caption_tag.get_text(" ", strip=True) if caption_tag else ""

    # Extract column headers.
    headers = []
    thead = table.find("thead")

    if thead:
        header_rows = thead.find_all("tr")
        if header_rows:
            headers = [
                cell.get_text(" ", strip=True)
                for cell in header_rows[-1].find_all(
                    ["th", "td"], recursive=False
                )
            ]

    if not headers:
        for tr in table.find_all("tr"):
            cells = tr.find_all(["th", "td"], recursive=False)
            if any(cell.name == "th" for cell in cells):
                headers = [
                    cell.get_text(" ", strip=True)
                    for cell in cells
                ]
                break

    lines = []

    if caption:
        lines.append(caption)

    # Process each data row.
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"], recursive=False)

        if len(cells) < 2:
            continue

        # Skip section headings spanning the entire table.
        if all(cell.name == "th" for cell in cells) and any(
            cell.get("colspan") for cell in cells
        ):
            continue

        row_label = cells[0].get_text(" ", strip=True)

        if not row_label:
            continue

        parts = [row_label]

        for i, cell in enumerate(cells[1:], start=1):
            value = cell.get_text(" ", strip=True)

            if not value:
                continue

            header = headers[i] if i < len(headers) else ""

            if not header:
                header = f"Column {i + 1}"

            parts.append(f"{header}: {value}")

        if len(parts) > 1:
            lines.append(" | ".join(parts))

    return "\n".join(lines)



def chunk_document(file_name: str, html: str) -> list[Document]:
    """Task 1.2: split one document into chunks of at most MAX_CHUNK_CHARS characters.

    Every chunk needs the metadata "source" (= file_name), "company", "fiscal_year" (an int) and
    "doc_type" (one of DOC_TYPES). Do not call the LLM here.
    """
    ### YOUR CODE HERE

    soup = BeautifulSoup(html, "lxml")

    # Remove navigation, scripts, styles and footers.
    for tag in soup.find_all(["nav", "script", "style", "footer"]):
        tag.decompose()

    # Extract company name from the document heading.
    h1 = soup.find("h1")
    company = h1.get_text(" ", strip=True) if h1 else ""
    if company:
        KNOWN_COMPANIES.add(company)
    company = re.sub(r"\s*\([^)]*\)\s*$", "", company).strip()

    # Read the document's opening text to identify its type and year.
    header_text = " ".join(list(soup.stripped_strings)[:30])

    annual_match = re.search(
        r"\bAnnual Report\s+(20\d{2})\b",
        header_text,
        re.I
    )

    earnings_match = re.search(
        r"Full Year\s+(20\d{2})\s+Earnings Conference Call",
        header_text,
        re.I
    )

    research_match = re.search(
        r"FY\s*(20\d{2})\s+results review",
        header_text,
        re.I
    )

    if annual_match:
        doc_type = "annual_report"
        fiscal_year = int(annual_match.group(1))

    elif earnings_match:
        doc_type = "earnings_call"
        fiscal_year = int(earnings_match.group(1))

    elif research_match or "Equity Research" in header_text:
        doc_type = "research_report"
        match = research_match or re.search(
            r"\b(20\d{2})\b", header_text
        )
        fiscal_year = int(match.group(1)) if match else None

    else:
        return []

    # Extract document content in its original order.
    body = soup.body or soup
    blocks = []

    for element in body.find_all(
        ["h1", "h2", "h3", "p", "li", "table"]
    ):
        if element.name == "table":
            text = table_to_text(str(element))

            # Keep each table row together.
            if text:
                blocks.extend(text.splitlines())
        else:
            text = element.get_text(" ", strip=True)
            if text:
                blocks.append(text)

    # Split exceptionally long paragraphs without losing text.
    def split_long_text(text, limit=1300):
        parts = []
        remaining = text.strip()

        while len(remaining) > limit:
            cut = max(
                remaining.rfind(". ", 0, limit + 1),
                remaining.rfind("; ", 0, limit + 1),
                remaining.rfind(" ", 0, limit + 1)
            )

            if cut < limit * 0.55:
                cut = limit
            elif remaining[cut:cut + 2] in (". ", "; "):
                cut += 1

            parts.append(remaining[:cut].strip())
            remaining = remaining[cut:].strip()

        if remaining:
            parts.append(remaining)

        return parts

    small_blocks = []

    for block in blocks:
        small_blocks.extend(split_long_text(block))

    # Combine blocks into chunks of at most MAX_CHUNK_CHARS.
    chunks = []
    current_blocks = []
    current_length = 0

    for block in small_blocks:
        added_length = len(block) + (1 if current_blocks else 0)

        if current_blocks and (
            current_length + added_length > MAX_CHUNK_CHARS
        ):
            chunks.append(
                Document(
                    page_content="\n".join(current_blocks),
                    metadata={
                        "source": file_name,
                        "company": company,
                        "fiscal_year": fiscal_year,
                        "doc_type": doc_type
                    }
                )
            )

            current_blocks = [block]
            current_length = len(block)

        else:
            current_blocks.append(block)
            current_length += added_length

    # Save the final chunk.
    if current_blocks:
        chunks.append(
            Document(
                page_content="\n".join(current_blocks),
                metadata={
                    "source": file_name,
                    "company": company,
                    "fiscal_year": fiscal_year,
                    "doc_type": doc_type
                }
            )
        )

    return chunks



def parse_query(question: str) -> dict:
    """Task 2.2: {"companies": [names], "fiscal_year": int or None, "doc_type": one of DOC_TYPES}.

    The rules for each field are under Task 2.2 in the handout. You may use make_llm() here.
    """
    ### YOUR CODE HERE

    global QUERY_LLM

    # 1. Extract companies already found in the corpus.
    matches = []

    for name in KNOWN_COMPANIES:
        base_name = company_key(name)

        if not base_name:
            continue

        words = base_name.split()
        pattern = (
            r"(?<![a-z0-9])"
            + r"[\W_]+".join(re.escape(w) for w in words)
            + r"(?:[\W_]+(?:inc|corp|corporation|ltd|limited|plc|llc|co)\.?)?"
            + r"(?![a-z0-9])"
        )

        for match in re.finditer(pattern, question, re.I):
            matches.append((match.start(), match.group(0)))

    matches.sort(key=lambda x: x[0])

    companies = []
    seen = set()

    for _, name in matches:
        key = company_key(name)

        if key not in seen:
            companies.append(name.strip())
            seen.add(key)

    # 2. Use DeepSeek when an unknown company may be present.
    lower = question.lower()

    is_comparison = (
        " or " in lower
        and (
            "which company" in lower
            or "which of" in lower
        )
    )

    if not companies or (is_comparison and len(companies) < 2):
        if QUERY_LLM is None:
            QUERY_LLM = make_llm(
                temperature=0.0,
                thinking=False,
                max_tokens=256
            )

        prompt = f"""
Extract company names from this financial research question.

Return ONLY valid JSON:
{{"companies": ["Company A", "Company B"]}}

Rules:
- Include every company asked about, in order of appearance.
- Include companies even if they are absent from the document collection.
- For comparison questions, include both companies.
- Do not include brokers, research firms or audit firms.
- Do not include people, products or business segments.
- Preserve company names as written.
- If no company is mentioned, return an empty list.

Question:
{question}
"""

        response = QUERY_LLM.invoke(prompt)
        content = response.content

        if isinstance(content, list):
            content = " ".join(
                item.get("text", "") if isinstance(item, dict)
                else str(item)
                for item in content
            )

        json_match = re.search(r"\{[\s\S]*\}", str(content))

        if json_match:
            try:
                data = json.loads(json_match.group(0))
                llm_companies = data.get("companies", [])

                if isinstance(llm_companies, list):
                    companies = [
                        str(name).strip()
                        for name in llm_companies
                        if isinstance(name, str) and name.strip()
                    ]
            except (ValueError, TypeError):
                pass

    # 3. Extract fiscal year.
    year_match = re.search(
        r"\b(?:FY\s*)?(20\d{2})\b",
        question,
        re.I
    )

    fiscal_year = (
        int(year_match.group(1))
        if year_match else None
    )

    # 4. Identify document type.
    if re.search(
        r"\b(earnings call|conference call)\b",
        lower
    ):
        doc_type = "earnings_call"

    elif re.search(
        r"\b(results review|target price|price target|"
        r"investment rating|forecast|broker)\b",
        lower
    ):
        doc_type = "research_report"

    else:
        doc_type = "annual_report"

    return {
        "companies": companies,
        "fiscal_year": fiscal_year,
        "doc_type": doc_type
    }



def build_index(chunks: list[Document]) -> Any:
    """Task 2: index the chunks of the whole corpus (the output of chunk_document), once per run.

    Return anything retrieve() needs: a BM25 or TF-IDF index, the chunks grouped by metadata, ...
    """
    ### YOUR CODE HERE
 
    chunks = list(chunks or [])

    tokenized = [
        _hw4_tokens(chunk.page_content)
        for chunk in chunks
    ]

    term_freqs = [
        Counter(tokens)
        for tokens in tokenized
    ]

    document_frequency = Counter()

    for tokens in tokenized:
        document_frequency.update(set(tokens))

    total_docs = len(chunks)

    idf = {}

    for term, frequency in document_frequency.items():
        idf[term] = math.log(
            1 + (
                total_docs - frequency + 0.5
            ) / (frequency + 0.5)
        )

    lengths = [len(tokens) for tokens in tokenized]

    avgdl = (
        sum(lengths) / total_docs
        if total_docs else 0.0
    )

    return {
        "chunks": chunks,
        "tokens": tokenized,
        "term_freqs": term_freqs,
        "lengths": lengths,
        "avgdl": avgdl,
        "idf": idf,
    }



def retrieve(index: Any, question: str) -> list[Document]:
    """Tasks 2 and 3: at most MAX_RETRIEVED of the chunks given to build_index, best first.

    Return [] when the corpus cannot answer the question: the generator then answers NOT_FOUND.
    """
    ### YOUR CODE HERE

    if not isinstance(index, dict) or not index.get("chunks"):
        return []

    parsed = parse_query(question)

    if not isinstance(parsed, dict):
        return []

    companies = parsed.get("companies", [])

    if isinstance(companies, str):
        companies = [companies]

    if not companies:
        return []

    # Remove duplicate company names.
    unique_companies = []
    seen = set()

    for company in companies:
        key = company_key(company)
        if key and key not in seen:
            unique_companies.append(company)
            seen.add(key)

    companies = unique_companies

    doc_type = parsed.get("doc_type")
    year = as_year(parsed.get("fiscal_year"))

    if doc_type not in DOC_TYPES:
        return []

    chunks = index["chunks"]

    # Filter documents by company, year and document type.
    company_candidates = {}

    for company in companies:
        key = company_key(company)
        candidates = []

        for i, chunk in enumerate(chunks):
            meta = chunk.metadata or {}

            if company_key(meta.get("company", "")) != key:
                continue

            if meta.get("doc_type") != doc_type:
                continue

            if year is not None:
                doc_year = as_year(meta.get("fiscal_year"))

                if doc_year is None:
                    continue

                if doc_type == "annual_report":
                    # Annual reports contain current and previous
                    # fiscal-year figures.
                    if doc_year not in (year, year + 1):
                        continue
                else:
                    # FY2025 earnings calls and research reports
                    # may discuss FY2026 forecasts.
                    if doc_year not in (year, year - 1):
                        continue

            candidates.append(i)

        if not candidates:
            return []

        company_candidates[key] = candidates

    # Check whether the corpus contains the requested concepts.
    concepts = _hw4_query_concepts(question, companies)

    for key, candidates in company_candidates.items():
        available_terms = set()

        for i in candidates:
            available_terms.update(index["tokens"][i])

        if concepts:
            matched = sum(
                bool(concept.intersection(available_terms))
                for concept in concepts
            )

            coverage = matched / len(concepts)

            # Reject questions about information not disclosed.
            if coverage < 0.80:
                return []

    # Build an expanded lexical query.
    company_tokens = _hw4_company_tokens(companies)

    query_tokens = [
        token for token in _hw4_tokens(question)
        if token not in _STOPWORDS
        and token not in company_tokens
        and (not token.isdigit() or len(token) == 4)
    ]

    for concept in concepts:
        query_tokens.extend(concept)

    query_tokens = list(dict.fromkeys(query_tokens))

    if not query_tokens:
        return []

    # Rank chunks separately for each company.
    ranked_by_company = {}

    for key, candidates in company_candidates.items():
        ranked = []

        for i in candidates:
            score = _hw4_bm25_score(
                index, i, query_tokens
            )

            if score > 0:
                ranked.append((score, i))

        ranked.sort(reverse=True)

        if not ranked:
            return []

        ranked_by_company[key] = ranked

    # First select the best chunk for every requested company.
    selected = []
    selected_scores = {}

    for key in company_candidates:
        score, doc_id = ranked_by_company[key][0]

        if doc_id not in selected:
            selected.append(doc_id)
            selected_scores[doc_id] = score

    # Then fill remaining positions with the highest-scoring chunks.
    remaining = []

    for ranked in ranked_by_company.values():
        remaining.extend(ranked)

    remaining.sort(reverse=True)

    for score, doc_id in remaining:
        if len(selected) >= MAX_RETRIEVED:
            break

        if doc_id not in selected:
            selected.append(doc_id)
            selected_scores[doc_id] = score

    # Best first, with at least one chunk per requested company.
    selected.sort(
        key=lambda i: selected_scores[i],
        reverse=True
    )

    return [chunks[i] for i in selected[:MAX_RETRIEVED]]



# =============================================================================
# Provided code below. Do not change it.
# =============================================================================

LLM_MODEL = "deepseek-v4-flash"
DOC_TYPES = ("annual_report", "earnings_call", "research_report")

MAX_CHUNK_CHARS = 1500  # characters per chunk
MAX_RETRIEVED = 5       # chunks per question
TIME_LIMIT_SECONDS = 30 * 60

# USD per 1M tokens, only for the cost estimate that the runner prints.
PRICE_LLM_INPUT, PRICE_LLM_OUTPUT = 0.15, 0.60

# Points (Section 2 of the handout).
POINTS = {"1.1": 8, "1.2": 7, "2.1": 5, "2.2": 10, "2.3": 15, "3": 10, "4": 20}
RECALL_ZERO, RECALL_FULL = 0.50, 0.90  # Task 2.3: 0 points at or below RECALL_ZERO, full points from RECALL_FULL
MAX_LINE_CHARS = 400                   # Task 1.1
MIN_PROBES_FOUND = 0.9                 # Task 1.2


class UsageTracker(BaseCallbackHandler):
    """Counts LLM tokens, for the cost estimate. There is no budget."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.llm_calls = self.llm_input_tokens = self.llm_output_tokens = 0

    def on_llm_end(self, response, **kwargs) -> None:
        tokens_in = tokens_out = 0
        for generations in response.generations:
            for generation in generations:
                usage = getattr(getattr(generation, "message", None), "usage_metadata", None) or {}
                tokens_in += usage.get("input_tokens", 0)
                tokens_out += usage.get("output_tokens", 0)
        with self._lock:
            self.llm_calls += 1
            self.llm_input_tokens += tokens_in
            self.llm_output_tokens += tokens_out

    def cost(self) -> float:
        return (self.llm_input_tokens * PRICE_LLM_INPUT + self.llm_output_tokens * PRICE_LLM_OUTPUT) / 1e6

    def summary(self) -> dict:
        return {"llm_calls": self.llm_calls, "llm_input_tokens": self.llm_input_tokens,
                "llm_output_tokens": self.llm_output_tokens, "cost_usd": round(self.cost(), 4)}


USAGE = UsageTracker()            # your calls
GENERATOR_USAGE = UsageTracker()  # the generator's calls


def _chat(usage: UsageTracker, temperature: float, thinking: bool, max_tokens: int | None) -> ChatDeepSeek:
    return ChatDeepSeek(
        model=LLM_MODEL,
        api_key=os.environ["DEEPSEEK_API_KEY"],
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=3,
        # Thinking mode ignores `temperature` and its tokens count as output.
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}},
        callbacks=[usage],
    )


def make_llm(temperature: float = 0.0, thinking: bool = False, max_tokens: int | None = None) -> ChatDeepSeek:
    """deepseek-v4-flash. Use it for every LLM call you make (only in parse_query, build_index and retrieve)."""
    return _chat(USAGE, temperature, thinking, max_tokens)


# ----------------------------------------------------------------------------- the generator

GENERATOR_PROMPT = """You answer questions about company reports, using only the context below.

Context:
{context}

Question: {question}

Rules:
- Use only the context. The header of each passage says which document it comes from.
- Check that the passage you use is about the company and the fiscal year that the question asks about.
- If the context does not contain the answer, reply exactly NOT_FOUND.
- For a number, reply with that one number only, in the unit the question asks for, without units, words or other numbers (for example: 1913.4).
- For a name (a person, a company, a city, an audit firm or a rating), reply with the name only.

Answer:"""

_generator: ChatDeepSeek | None = None


def format_context(chunks: list[Document]) -> str:
    """The retrieved chunks as the generator sees them: a header from the metadata, then the text."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk.metadata or {}
        header = " | ".join(f"{key}: {str(meta[key])[:100]}"
                            for key in ("source", "company", "fiscal_year", "doc_type") if meta.get(key) not in (None, ""))
        parts.append(f"[{i}] {header}\n{chunk.page_content}")
    return "\n\n".join(parts)


def generate(question: str, chunks: list[Document]) -> str:
    """The fixed generator: deepseek-v4-flash answers from the retrieved chunks only."""
    global _generator
    if not chunks:
        return "NOT_FOUND"
    if _generator is None:
        _generator = _chat(GENERATOR_USAGE, 0.0, False, 64)
    prompt = GENERATOR_PROMPT.format(context=format_context(chunks), question=question)
    return str(_generator.invoke(prompt).content).strip()


# ----------------------------------------------------------------------------- loaders

def load_corpus(folder: str | Path) -> dict[str, str]:
    """{file name: raw HTML} for every .html file in the folder."""
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(folder).glob("*.html"))}


def load_json(path: str | Path) -> Any:
    """The parsed file, or None if it does not exist (the private set has no answers)."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- scoring

# One number: optional minus sign, optional thousands separators, optional decimals.
NUMBER_RE = re.compile(r"(?<![\d.,])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir"}
LEGAL_SUFFIXES = {"inc", "corp", "corporation", "ltd", "limited", "plc", "llc", "co"}


def parse_number(text: str) -> float | None:
    """The single number in the text, or None if there is not exactly one."""
    found = NUMBER_RE.findall(text.replace("\u2212", "-"))
    if len(found) != 1:
        return None
    return float(found[0].replace(",", ""))


def normalize(text: str) -> str:
    """Lower case, no punctuation, no titles, padded with spaces for whole-word matching."""
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("_", " ")
    words = [w for w in re.sub(r"[^a-z0-9]+", " ", text).split() if w not in TITLES]
    return " " + " ".join(words) + " "


def company_key(name: Any) -> str:
    """A company name without case, punctuation or legal suffix: 'Northgate Robotics Inc.' -> 'northgate robotics'."""
    return " ".join(w for w in normalize(name).split() if w not in LEGAL_SUFFIXES)


def squash(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip().casefold()


def as_year(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def answer_correct(answer: str, gold: dict) -> bool:
    answer = str(answer or "")
    said_not_found = " not found " in normalize(answer)
    if gold["type"] == "not_found":
        return said_not_found
    if said_not_found:
        return False
    if gold["type"] == "number":
        value = parse_number(answer)
        if value is None:
            return False
        return abs(value - gold["answer"]) <= max(0.01 * abs(gold["answer"]), 0.05)
    names = [gold["answer"], *gold.get("aliases", [])]
    if not any(normalize(name) in normalize(answer) for name in names):
        return False
    return not any(normalize(other) in normalize(answer) for other in gold.get("reject", []))


def table_score(output: Any, table: dict) -> float:
    """Task 1.1, one table: the share of cells found on a line with their row and column labels and
    without the label of another row, halved if the caption is missing."""
    if not isinstance(output, str) or not table["cells"]:
        return 0.0
    lines = [squash(line) for line in output.splitlines()]
    lines = [line for line in lines if line and len(line) <= MAX_LINE_CHARS]
    labels = {squash(row) for row, _, _ in table["cells"]}

    def kept(row: str, col: str, value: str) -> bool:
        row, col, value = squash(row), squash(col), squash(value)
        others = [o for o in labels if o not in row]  # e.g. "total liabilities" may be in "total liabilities and equity"
        return any(row in line and col in line and value in line and not any(o in line for o in others)
                   for line in lines)

    share = sum(kept(*cell) for cell in table["cells"]) / len(table["cells"])
    return share if squash(table["caption"]) in squash(output) else share / 2


def document_problems(chunks: Any, error: str | None, meta: dict, file_name: str) -> list[str]:
    """Task 1.2, one document: why its chunks fail the checks (an empty list means they pass)."""
    if error:
        return [f"error: {error}"]
    if not isinstance(chunks, list) or not chunks:
        return ["no chunks"]
    if not all(isinstance(c, Document) for c in chunks):
        return ["not a list of Document"]
    problems = []
    longest = max(len(c.page_content) for c in chunks)
    if longest > MAX_CHUNK_CHARS:
        problems.append(f"a chunk has {longest} characters")
    for key, ok in (("source", lambda v: v == file_name),
                    ("company", lambda v: company_key(v) == company_key(meta["company"])),
                    ("fiscal_year", lambda v: as_year(v) == meta["fiscal_year"]),
                    ("doc_type", lambda v: v == meta["doc_type"])):
        wrong = [c.metadata.get(key) for c in chunks if not ok(c.metadata.get(key))]
        if wrong:
            problems.append(f"{key} {wrong[0]!r} (expected {meta.get(key, file_name)!r}) on {len(wrong)} chunk(s)")
    text = squash("\n".join(c.page_content for c in chunks))
    missing = [p for p in meta["probes"] if squash(p) not in text]
    if len(missing) > (1 - MIN_PROBES_FOUND) * len(meta["probes"]):
        problems.append(f"text missing from the chunks: {missing[:3]}")
    return problems


def parse_score(parsed: Any, gold: dict) -> float:
    """Task 2.2, one question: the share of the three fields that are right."""
    if not isinstance(parsed, dict):
        return 0.0
    expected = gold["query"]
    companies = parsed.get("companies")
    if isinstance(companies, str):
        companies = [companies]
    right = 0
    if isinstance(companies, (list, tuple)) and {company_key(c) for c in companies} == {company_key(c) for c in expected["companies"]}:
        right += 1
    if "fiscal_year" in parsed and as_year(parsed["fiscal_year"]) == expected["fiscal_year"] and \
            (parsed["fiscal_year"] is None) == (expected["fiscal_year"] is None):
        right += 1
    if parsed.get("doc_type") == expected["doc_type"]:
        right += 1
    return right / 3


def contains(chunk_text: str, printed: str) -> bool:
    """The fact as printed in the document is in the chunk (a number only as a whole number)."""
    text, printed = squash(chunk_text), squash(printed)
    if re.fullmatch(r"[\d,.%-]+", printed):
        return re.search(rf"(?<![\d.,]){re.escape(printed)}(?![\d]|[.,]\d)", text) is not None
    return printed in text


def retrieval_hit(chunks: list[Document], gold: dict) -> bool:
    """For every fact the question needs, a retrieved chunk of a document that states it contains it."""
    return bool(gold["evidence"]) and all(
        any(c.metadata.get("source") == file and contains(c.page_content, printed)
            for c in chunks for file, printed in group)
        for group in gold["evidence"])


def clip(x: float) -> float:
    return max(0.0, min(1.0, x))


# ----------------------------------------------------------------------------- runner

def main() -> None:
    parser = argparse.ArgumentParser(description="FTEC5660 HW4: retrieval for RAG over company reports")
    parser.add_argument("--data-folder", default="public_test",
                        help="folder with corpus/, questions.json and (optionally) the answer files")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()

    folder = Path(args.data_folder)
    corpus = load_corpus(folder / "corpus")
    questions = load_json(folder / "questions.json")
    ground_truth = load_json(folder / "ground_truth.json")
    docs_meta = load_json(folder / "docs.json")
    tables = load_json(folder / "tables.json")
    print(f"{len(corpus)} documents, {len(questions)} questions")
    start = time.perf_counter()
    points: dict[str, float] = {}

    # Task 1.1: tables (no model calls allowed)
    if tables:
        before = USAGE.llm_calls
        scores = []
        for table in tables:
            try:
                scores.append(table_score(table_to_text(table["html"]), table))
            except Exception as e:
                print(f"table_to_text failed on a table of {table['source']}: {e!r}")
                scores.append(0.0)
        if USAGE.llm_calls != before:
            print("WARNING: table_to_text called the LLM, which is not allowed (Task 1.1 = 0).")
            scores = [0.0]
        points["1.1"] = POINTS["1.1"] * sum(scores) / len(scores)
        print(f"\nTask 1.1 table_to_text: {sum(scores) / len(scores):.1%} of the table cells kept with their labels")

    # Task 1.2: chunks (no model calls allowed)
    before = USAGE.llm_calls
    chunks_by_file: dict[str, list] = {}
    errors: dict[str, str] = {}
    for file_name, html in corpus.items():
        try:
            chunks_by_file[file_name] = list(chunk_document(file_name, html) or [])
        except Exception as e:
            traceback.print_exc()
            chunks_by_file[file_name], errors[file_name] = [], repr(e)
    called_models = USAGE.llm_calls != before
    if called_models:
        print("WARNING: chunk_document called the LLM, which is not allowed (Task 1.2 = 0).")
    if docs_meta:
        problems = {f: document_problems(chunks_by_file.get(f), errors.get(f), m, f) for f, m in docs_meta.items()}
        passed = sum(not p for p in problems.values()) / len(problems)
        points["1.2"] = 0.0 if called_models else POINTS["1.2"] * passed
        print(f"Task 1.2 chunk_document: {passed:.1%} of the documents pass")
        for f, p in [(f, p) for f, p in problems.items() if p][:5]:
            print(f"  {f}: {'; '.join(p)}")

    # the chunks that retrieve() may return
    all_chunks = [c for f in sorted(chunks_by_file) for c in chunks_by_file[f]
                  if isinstance(c, Document) and len(c.page_content) <= MAX_CHUNK_CHARS]
    by_text: dict[str, list[Document]] = {}
    for c in all_chunks:
        by_text.setdefault(c.page_content, []).append(c)
    print(f"{len(all_chunks)} chunks to index")

    # Task 2.2: query parsing
    parsed: dict[str, Any] = {}
    for qid, question in questions.items():
        try:
            parsed[qid] = parse_query(question)
        except Exception as e:
            parsed[qid] = f"error: {e!r}"

    # Tasks 2.1, 2.3 and 3: retrieval
    index = build_index(all_chunks)
    index_seconds = time.perf_counter() - start
    print(f"Index built in {index_seconds:.1f}s | {USAGE.summary()}")
    retrieved: dict[str, list[Document]] = {}
    valid: dict[str, bool] = {}
    for qid, question in questions.items():
        try:
            result = retrieve(index, question)
            ok = isinstance(result, (list, tuple)) and len(result) <= MAX_RETRIEVED
            kept = []
            for chunk in list(result or []) if isinstance(result, (list, tuple)) else []:
                matches = by_text.get(getattr(chunk, "page_content", None), [])
                if not matches:
                    ok = False
                    continue
                source = (getattr(chunk, "metadata", None) or {}).get("source")
                kept.append(next((m for m in matches if m.metadata.get("source") == source), matches[0]))
            retrieved[qid], valid[qid] = kept[:MAX_RETRIEVED], ok
        except Exception:
            traceback.print_exc()
            retrieved[qid], valid[qid] = [], False
    retrieval_seconds = time.perf_counter() - start - index_seconds

    # Task 4: the fixed generator
    def answer(qid: str) -> str:
        try:
            return generate(questions[qid], retrieved[qid])
        except Exception as e:
            print(f"Generator failed on {qid}: {e!r}")
            return ""

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = dict(zip(questions, pool.map(answer, questions)))
    total_seconds = time.perf_counter() - start

    rows = []
    for qid, question in questions.items():
        sources = sorted({c.metadata.get("source", "") for c in retrieved[qid]})
        row = {"id": qid, "category": "", "question": question, "parsed": json.dumps(parsed[qid], default=str),
               "parse_score": "", "retrieved": ";".join(sources), "valid": valid[qid], "retrieval_hit": "",
               "answer": answers[qid], "correct": "", "expected": ""}
        if ground_truth and qid in ground_truth:
            gold = ground_truth[qid]
            row["category"] = gold["category"]
            row["parse_score"] = round(parse_score(parsed[qid], gold), 3)
            row["retrieval_hit"] = retrieval_hit(retrieved[qid], gold) if gold["evidence"] else ""
            row["correct"] = answer_correct(answers[qid], gold)
            if not row["correct"]:
                row["expected"] = gold["answer"]
        rows.append(row)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output}")

    if ground_truth:
        graded = [r for r in rows if r["id"] in ground_truth]
        answerable = [r for r in graded if ground_truth[r["id"]]["evidence"]]
        unanswerable = [r for r in graded if not ground_truth[r["id"]]["evidence"]]
        parse_mean = sum(r["parse_score"] for r in graded) / len(graded)
        non_empty = sum(r["valid"] and bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        recall = sum(r["retrieval_hit"] for r in answerable) / max(len(answerable), 1)
        kept = sum(bool(r["retrieved"]) for r in answerable) / max(len(answerable), 1)
        rejected = sum(not r["retrieved"] for r in unanswerable) / max(len(unanswerable), 1)
        accuracy = sum(r["correct"] for r in graded) / len(graded)
        points["2.1"] = POINTS["2.1"] * non_empty
        points["2.2"] = POINTS["2.2"] * parse_mean
        points["2.3"] = POINTS["2.3"] * clip((recall - RECALL_ZERO) / (RECALL_FULL - RECALL_ZERO))
        points["3"] = POINTS["3"] * clip(kept + rejected - 1)
        points["4"] = POINTS["4"] * accuracy
        print(f"Task 2.1 valid, non-empty retrieval on answerable questions: {non_empty:.1%}")
        print(f"Task 2.2 parse_query fields right: {parse_mean:.1%}")
        print(f"Task 2.3 retrieval recall@{MAX_RETRIEVED} on answerable questions: {recall:.1%}")
        print(f"Task 3   answerable questions with chunks: {kept:.1%} | unanswerable questions with []: {rejected:.1%}")
        print(f"Task 4   answer accuracy: {accuracy:.1%}")
        by_category: dict[str, list[tuple]] = {}
        for r in graded:
            by_category.setdefault(r["category"], []).append((r["correct"], r["retrieval_hit"]))
        print("\nBy category       accuracy   recall")
        for category, results in sorted(by_category.items()):
            hits = [h for _, h in results if h != ""]
            recall_text = f"{sum(hits) / len(hits):.1%}" if hits else "-"
            print(f"  {category:<14}{sum(c for c, _ in results) / len(results):>9.1%}{recall_text:>9}")

    if points:
        print("\nEstimated points (the grade uses the private set):")
        for task in POINTS:
            if task in points:
                print(f"  Task {task:<4}{points[task]:6.2f} / {POINTS[task]}")
        print(f"  Total    {sum(points.values()):6.2f} / {sum(POINTS[t] for t in points)}")

    print(f"\nYour usage: {USAGE.summary()}")
    print(f"Generator usage: {GENERATOR_USAGE.summary()}")
    print(f"Time: {total_seconds:.1f}s (index {index_seconds:.1f}s, retrieval {retrieval_seconds:.1f}s)")
    if total_seconds > TIME_LIMIT_SECONDS:
        print(f"WARNING: the run took longer than the {TIME_LIMIT_SECONDS // 60}-minute limit.")


if __name__ == "__main__":
    main()
