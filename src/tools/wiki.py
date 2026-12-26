import re
import warnings

from common import BOT_NAME, SENT_SPLIT, truncate_text

WIKI_CALL_OPEN = "<wiki>"
WIKI_CALL_CLOSE = "</wiki>"
WIKI_RESULT_OPEN = "<wiki_result>"
WIKI_RESULT_CLOSE = "</wiki_result>"
WIKI_CALL_RE = re.compile(r"<wiki>\s*([^<>]{1,300}?)\s*</wiki>", re.DOTALL)

TAIL_HEADINGS = {
    "see also", "references", "external links", "further reading", "notes",
    "sources", "bibliography", "works cited", "footnotes", "citations",
    "notes and references", "explanatory notes", "general references",
    "cited sources", "sources and further reading", "references and notes",
    "references and further reading", "external links and references",
    "other websites", "related pages", "gallery",
}
BAD_HEADING_END = (".", ",", ";", ":", "?", "!", "-")
HEADING_RE = re.compile(r"^={2,4}\s*([^=\n]+?)\s*={2,4}\s*$")
HEADING_SPLIT_RE = re.compile(r"(?m)^(={2,4}\s*[^=\n]+?\s*={2,4})\s*$")

IMAGE_LINE_RE = re.compile(
    r"^(?:upright=[\d.]+\|)?(?:thumb|thumbnail|frame|frameless|right|left|center|none|\d+px|alt=|border\|).*\|.*$",
    re.IGNORECASE,
)
INLINE_THUMB_RE = re.compile(
    r"(?:upright(?:=[\d.]+)?\|)?(?:thumb|thumbnail|frameless)\|[^\n]{0,160}?\|",
    re.IGNORECASE,
)
IPA_PAREN_RE = re.compile(r"\(\s*[^()]*\b[A-Z]{2,}-[a-z]+[^()]*\)")
BROKEN_DICT_PAREN_RE = re.compile(r";\s*[^();]{0,180}?(?:Dictionary|pronunciation|listen)[^();]*;\s*", re.IGNORECASE)
LEAD_SEMI_PAREN_RE = re.compile(r"\(\s*;\s*")
EMPTY_PAREN_RE = re.compile(r"\(\s*[,;:\s–—-]*\)")
PAREN_JUNK_RE = re.compile(r"\(\s*[,;:][^()]*\)|\(\s*\)")
SQUISHED_DATES_RE = re.compile(
    r"(\b\d{4})(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b)"
)
GLUED_CITATION_RE = re.compile(
    r"(\b\d{4})([A-Z][a-z]+,\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s*\(\d{4}\)[^.\n]{0,200}\.?)"
)


def wiki_system(model_name=BOT_NAME):
    return (
        f"You are {model_name}, an AI assistant with access to Wikipedia. "
        "When you need facts from Wikipedia, output exactly <wiki>search query</wiki> and nothing else. "
        "After the user provides a <wiki_result>, use it to give a clear answer in English. "
        "Do not invent facts from a missing or unsuccessful result. "
        "Do not use Wikipedia for greetings, questions about yourself, casual conversation, or creative writing."
    )


def wiki_call(query):
    return f"{WIKI_CALL_OPEN}{query.strip()}{WIKI_CALL_CLOSE}"


def format_wiki_result(title, text):
    clean_title = title.strip()
    if clean_title:
        return f"{WIKI_RESULT_OPEN}\n{clean_title}\n{text.strip()}\n{WIKI_RESULT_CLOSE}"
    return f"{WIKI_RESULT_OPEN}\n{text.strip()}\n{WIKI_RESULT_CLOSE}"


def format_wiki_error(message):
    return f"{WIKI_RESULT_OPEN}\nSearch failed: {message.strip()}\n{WIKI_RESULT_CLOSE}"


def extract_wiki_call(text):
    match = WIKI_CALL_RE.search(text)
    if not match:
        return None
    query = match.group(1).strip()
    return query or None


def clean_wiki_block(raw):
    if not raw:
        return ""
    out = []
    for raw_blk in raw.split("\n\n"):
        lines = []
        for ln in raw_blk.splitlines():
            s = ln.strip()
            if not s or IMAGE_LINE_RE.match(s):
                continue
            if s.startswith(("File:", "Image:", "Category:", "thumb|", "upright=")):
                continue
            lines.append(s)
        if not lines:
            continue
        blk = "\n".join(lines) if lines[0].startswith("## ") else " ".join(lines)
        blk = INLINE_THUMB_RE.sub("", blk)
        blk = re.sub(r"\[\s*\]", "", blk)
        blk = IPA_PAREN_RE.sub("", blk)
        blk = BROKEN_DICT_PAREN_RE.sub("", blk)
        blk = LEAD_SEMI_PAREN_RE.sub("(", blk)
        blk = PAREN_JUNK_RE.sub("", blk)
        blk = EMPTY_PAREN_RE.sub("", blk)
        blk = SQUISHED_DATES_RE.sub(r"\1 – \2", blk)
        blk = GLUED_CITATION_RE.sub(r"\1.", blk)
        blk = re.sub(r"[ \t]{2,}", " ", blk)
        blk = re.sub(r" ([,.;:!?])", r"\1", blk).strip()
        if blk:
            out.append(blk)
    return "\n\n".join(out)


def _is_category_block(block):
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    if len(lines) < 2:
        return False
    return all(len(ln) <= 85 and not ln.endswith((".", "!", "?")) for ln in lines)


def _is_plain_heading(block):
    if "\n" in block:
        return False
    s = block.strip()
    if len(s) < 2 or len(s) > 80 or s.endswith(BAD_HEADING_END):
        return False
    return (s[0].isupper() or s[0].isdigit()) and len(s.split()) <= 10


def clean_wiki_article(raw_text, max_chars=None, preserve_headings=True):
    if not raw_text:
        return ""
    normalized = HEADING_SPLIT_RE.sub(r"\n\n\1\n\n", raw_text)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", normalized) if b.strip()]
    if not blocks:
        return ""
    while len(blocks) > 1 and _is_category_block(blocks[-1]):
        blocks.pop()
    out_parts = []
    total = 0
    for idx, block in enumerate(blocks):
        hm = HEADING_RE.match(block)
        is_heading = hm is not None or (idx > 0 and _is_plain_heading(block))
        first = hm.group(1).strip() if hm else block.split("\n", 1)[0].strip()
        if idx > 0 and first.lower() in TAIL_HEADINGS:
            break
        if is_heading:
            heading = clean_wiki_block(first)
            if not heading or heading.lower() in TAIL_HEADINGS:
                break
            if not preserve_headings:
                continue
            if idx + 1 < len(blocks):
                nxt_m = HEADING_RE.match(blocks[idx + 1])
                nxt = (nxt_m.group(1) if nxt_m else blocks[idx + 1].split("\n", 1)[0]).strip().lower()
                if nxt in TAIL_HEADINGS:
                    break
            part = f"## {heading}"
            if max_chars is not None and total + len(part) + 2 > max_chars:
                break
            out_parts.append(part)
            total += len(part) + 2
            continue
        cleaned = clean_wiki_block(block)
        if not cleaned:
            continue
        if max_chars is not None and total + len(cleaned) + 2 > max_chars:
            rem = max_chars - total
            if rem > 160:
                out_parts.append(truncate_text(cleaned, rem))
            break
        out_parts.append(cleaned)
        total += len(cleaned) + 2
    while out_parts and out_parts[-1].startswith("## "):
        out_parts.pop()
    return "\n\n".join(out_parts)


def _is_title_relevant(query, title):
    q_norm = re.sub(r"[^\w]+", " ", query.lower()).strip()
    t_norm = re.sub(r"[^\w]+", " ", title.lower()).strip()
    if not q_norm or not t_norm:
        return False
    if q_norm in t_norm or t_norm in q_norm:
        return True
    stop = {"the", "and", "for", "with", "from", "about", "what", "who", "of", "in", "on", "to", "a", "an"}
    q_words = [w for w in q_norm.split() if len(w) >= 3 and w not in stop]
    t_words = set(w for w in t_norm.split() if len(w) >= 3 and w not in stop)
    if not q_words:
        return any(w in t_norm for w in q_norm.split())
    return any(w in t_words or any(w in tw or tw in w for tw in t_words if len(tw) >= 4) for w in q_words)


def search_wikipedia(query, language="en", sentences=6, max_chars=1800):
    import wikipedia
    from bs4 import GuessedAtParserWarning
    from requests import RequestException

    warnings.filterwarnings("ignore", category=GuessedAtParserWarning)
    request_errors = (wikipedia.exceptions.WikipediaException, RequestException, OSError, KeyError, ValueError)

    wikipedia.set_lang(language)
    wikipedia.set_user_agent("PRoX-AI/1.0 (https://github.com/PRoX2011/PRoX-AI; local educational chatbot)")

    def fetch_page(title):
        page = wikipedia.page(title, auto_suggest=False, redirect=True)
        if max_chars > 2500 and page.content:
            cleaned = clean_wiki_article(page.content, max_chars=max_chars)
            if cleaned:
                return page, cleaned
        return page, clean_wiki_block(page.summary)

    def resolve_query():
        try:
            return fetch_page(query)
        except wikipedia.exceptions.DisambiguationError as exc:
            options = [o for o in exc.options if not o.lower().startswith("list of")]
            if not options:
                raise RuntimeError("the query is ambiguous and has no specific article") from exc
            try:
                return fetch_page(options[0])
            except request_errors as second_exc:
                choices = ", ".join(exc.options[:5])
                raise RuntimeError(f"the query is ambiguous; try one of: {choices}") from second_exc
        except wikipedia.exceptions.PageError as exc:
            results = wikipedia.search(query, results=5)
            last_exc = exc
            for candidate in (c for c in results if _is_title_relevant(query, c)):
                try:
                    return fetch_page(candidate)
                except request_errors as cand_exc:
                    last_exc = cand_exc
            raise RuntimeError(f"no Wikipedia article found for '{query}'") from last_exc

    try:
        page, text = resolve_query()
    except request_errors as exc:
        raise RuntimeError(f"Wikipedia request failed: {exc}") from exc

    if not text:
        raise RuntimeError(f"the article '{page.title}' has no summary")
    if max_chars <= 2500:
        parts = SENT_SPLIT.split(text)
        text = truncate_text(" ".join(parts[:max(1, sentences)]), max_chars)
    else:
        text = truncate_text(text, max_chars)
    return {"title": page.title, "text": text, "url": page.url, "result": format_wiki_result(page.title, text)}
