from collections import Counter
import html
import re
from typing import Iterable, Optional, Set, Tuple
from urllib.parse import parse_qs, unquote, urlsplit

from .. import constants as c

import numpy as np
import pandas as pd


ALIASES = {
  "twitter.com": "x.com",
  "fxtwitter.com": "x.com",
  "vxtwitter.com": "x.com",
  "fixupx.com": "x.com",
  "youtu.be": "youtube.com",
}
SEARCH_SEGMENTS = {"search", "hashtag", "explore", "results", "tag", "tags"}
STATUS_RE = re.compile(r"/status(?:es)?/(\d+)")
LINK_RE = re.compile(
  r"(?i)(?P<url>https?://[^\s<>\"')\]]+)"
  r"|(?<![\w@./-])(?P<host>(?:[a-z0-9-]+\.)+[a-z]{2,24})(?P<path>/[^\s<>\"')\]]*)?(?![\w@-])"
)
CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")
WORD_RE = re.compile(r"(?<![\w'])([A-Za-z]+)(?![\w'])")
TRAILING_PUNCTUATION = ".,;:!?…"

_COUNTRY_SECOND_LEVEL_LABELS = frozenset(
  {"ac", "co", "com", "edu", "go", "gob", "gov", "govt", "mil", "ne", "net", "nic", "or", "org"}
)


def registered_domain(host: str) -> Optional[str]:
  labels = [label for label in host.lower().strip(".").split(".") if label]
  if len(labels) < 2:
    return None
  tld = labels[-1]
  if not (tld.isalpha() or tld.startswith("xn--")):
    return None
  countrySecondLevel = len(tld) == 2 and labels[-2] in _COUNTRY_SECOND_LEVEL_LABELS
  keep = 3 if countrySecondLevel and len(labels) >= 3 else 2
  return ".".join(labels[-keep:])


def dictionary_common_words(words: Iterable[str]) -> Set[str]:
  words = list(words)
  return {w for w in words if w.islower()} - {w.lower() for w in words if w[0].isupper()}


def corpus_common_words(texts: Iterable[str], minCount: int = 20, minLowerShare: float = 0.8) -> Set[str]:
  lower, total = Counter(), Counter()
  for text in texts:
    for m in WORD_RE.finditer(text):
      prefix = text[: m.start()].rstrip()
      if not prefix or prefix[-1] in ".!?:":
        continue
      word = m.group(1)
      key = word.lower()
      total[key] += 1
      if word.islower():
        lower[key] += 1
  return {w for w, n in total.items() if n >= minCount and lower[w] >= minLowerShare * n}


def is_wiki_concept(host: Optional[str], segments, commonWords: Set[str]) -> bool:
  if (host or "").lower().split(".")[0] not in ("en", "www"):
    return False
  if len(segments) != 2 or segments[0] != "wiki":
    return False
  title = unquote(segments[1])
  return title.isalpha() and title.isascii() and title.lower() in commonWords


def url_entity(url: str, tweetId: Optional[str], commonWords: Set[str]) -> Optional[str]:
  try:
    parts = urlsplit(url)
    hostname = parts.hostname
  except ValueError:
    return None
  domain = registered_domain(hostname or "")
  if domain is None:
    return None
  domain = ALIASES.get(domain, domain)
  segments = [s for s in parts.path.split("/") if s]
  query = parse_qs(parts.query)
  status = STATUS_RE.search(parts.path)
  if domain == "x.com" and status and tweetId and status.group(1) == tweetId:
    structure = "selfpost"
  elif (
    (segments and segments[0].lower() in SEARCH_SEGMENTS) or "q" in query or "search_query" in query
  ):
    structure = "search"
  elif domain == "wikipedia.org" and is_wiki_concept(hostname, segments, commonWords):
    structure = "wikiconcept"
  elif not segments:
    structure = "root"
  elif len(segments) == 1 and domain != "youtube.com":
    structure = "depth1"
  else:
    structure = "deep"
  return f"{domain}|{structure}"


def parse_note(text: str, tweetId: Optional[str], commonWords: Set[str]):
  links, bare = [], []
  for m in LINK_RE.finditer(text):
    if m.group("url") or m.group("path"):
      url = m.group("url") or "https://" + m.group("host") + m.group("path")
      links.append((m.start(), m.end(), url.rstrip(TRAILING_PUNCTUATION)))
    else:
      bare.append((m.start(), m.end(), m.group("host")))
  lastLinkStart = links[-1][0] if links else -1
  entities, removed, proseMentions = [], [], 0
  for start, end, url in links:
    entity = url_entity(url, tweetId, commonWords)
    if entity is not None:
      entities.append(entity)
    removed.append((start, end))
  for start, end, host in bare:
    domain = registered_domain(host)
    if domain is None:
      continue
    if start < lastLinkStart:
      proseMentions += 1
    else:
      entities.append(f"{ALIASES.get(domain, domain)}|bare")
      removed.append((start, end))
  prose, previous = [], 0
  for start, end in sorted(removed):
    prose.append(text[previous:start])
    previous = end
  prose.append(text[previous:])
  prose = re.sub(r"\s+", " ", "".join(prose)).strip()
  return entities, len(prose) + len(CJK_RE.findall(prose)), proseMentions


def unescape(text: str) -> str:
  return html.unescape(html.unescape(text))


def extract_link_entities(
  notes: pd.DataFrame, commonWords: Set[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
  notes = notes[notes[c.summaryKey].notna()]
  noteIds = notes[c.noteIdKey].to_numpy(np.int64)
  tweetIds = notes[c.tweetIdKey].astype(str).to_numpy()
  pairNotes, pairEntities = [], []
  proseChars = np.zeros(len(notes), np.int32)
  proseMentions = np.zeros(len(notes), np.int32)
  for i, summary in enumerate(notes[c.summaryKey].astype(str).to_numpy()):
    entities, proseChars[i], proseMentions[i] = parse_note(unescape(summary), tweetIds[i], commonWords)
    for entity in entities or ["none|none"]:
      pairNotes.append(i)
      pairEntities.append(entity)
  linkEntities = pd.DataFrame(
    {c.noteIdKey: noteIds[pairNotes], "entity": np.array(pairEntities, dtype=object)}
  ).drop_duplicates()
  split = linkEntities["entity"].str.split("|")
  linkEntities["domain"] = split.str[0]
  linkEntities["structure"] = split.str[1]
  proseLength = pd.DataFrame(
    {c.noteIdKey: noteIds, "proseChars": proseChars, "proseMentions": proseMentions}
  )
  return linkEntities.reset_index(drop=True), proseLength
