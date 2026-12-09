from dataclasses import dataclass, field
import re
import time
from typing import Callable, Optional

from .constants import REWRITER_DETAILS_MAX_CHARS, LiveNoteVersion


_URL_RE = re.compile(r"https?://[^\s\"'<>\]\)]+")


def _clean_url(url: str) -> str:
  return url.rstrip(".,;:!?")


def _urls(text: str) -> set[str]:
  return {_clean_url(u) for u in _URL_RE.findall(text or "")}


def details_length(text: str) -> int:
  """Characters in the details, not counting URLs."""
  return len(_URL_RE.sub("", text or "").strip())


def is_note_not_needed(note: str) -> bool:
  return (note or "").strip().lower().startswith("note not needed")


@dataclass
class RewriterFindings:
  post_text: Optional[str]
  classification: str
  category: str
  note: str
  details: str
  sources: list[dict]
  allowed_urls: set[str]
  sources_considered: str = ""
  story_assessment: Optional[str] = None
  rejected_attempts: list = field(default_factory=list)


def findings_from_research(
  response: str,
  result: LiveNoteVersion,
  post_text: Optional[str] = None,
  rejected_attempts=None,
) -> RewriterFindings:
  from .live_note_generator import _parse_json_response

  try:
    data = _parse_json_response(response)
  except ValueError:
    data = {}
  if not isinstance(data, dict):
    data = {}
  sources = [
    {
      "url": s.get("url"),
      "type": s.get("source_type"),
      "detail": str(s.get("source_detail") or "")[:200],
      "explanation": str(s.get("summary_and_impact_on_analysis") or s.get("explanation") or "")[
        :600
      ],
      "date": s.get("date"),
    }
    for s in data.get("sources_considered") or data.get("sources") or []
    if isinstance(s, dict)
  ]
  if not sources:
    sources = [
      {
        "url": getattr(s, "url", None),
        "type": getattr(s, "source_type", None),
        "detail": str(getattr(s, "source_detail", None) or "")[:200],
        "explanation": str(getattr(s, "explanation", None) or "")[:600],
        "date": None,
      }
      for s in (result.parsed_sources or [])
    ]
  note, details = result.short_live_note or "", result.long_live_note or ""
  allowed = _urls(response) | _urls(f"{note} {details}")
  allowed |= {_clean_url(s.url) for s in result.parsed_sources or [] if getattr(s, "url", None)}
  sources_considered = result.sources_considered or ""
  if not isinstance(sources_considered, str):
    sources_considered = str(sources_considered)
  return RewriterFindings(
    post_text=post_text,
    classification=result.live_note_classification or "",
    category=result.category or "",
    note=note,
    details=details,
    sources=sources,
    allowed_urls=allowed,
    sources_considered=sources_considered,
    story_assessment=result.story_assessment,
    rejected_attempts=list(rejected_attempts or []),
  )


def hard_rule_problems(
  findings: RewriterFindings, note: str, details: str, note_fits: Callable[[str], bool]
) -> list[str]:
  problems = []
  if not note.strip():
    problems.append("the note is empty")
  elif not note_fits(note):
    problems.append(
      "the note is over the character limit (URLs count 1 each); shorten it and move "
      "secondary facts to the details"
    )
  if is_note_not_needed(note) and not is_note_not_needed(findings.note):
    problems.append("do not replace the researcher's note with a Note not needed abstention")
  if (
    (findings.category or "").upper() != "NM"
    and not is_note_not_needed(note)
    and not _URL_RE.search(note)
  ):
    problems.append("the note must include at least one source URL")
  if not details.strip():
    problems.append("the details are empty")
  elif details_length(details) > REWRITER_DETAILS_MAX_CHARS:
    problems.append(
      f"the details are {details_length(details)} characters without URLs; they must be at "
      f"most {REWRITER_DETAILS_MAX_CHARS}"
    )
  new_urls = sorted(_urls(f"{note} {details}") - findings.allowed_urls)
  if new_urls:
    problems.append(
      "these URLs are not in the researcher's findings and must not be cited: "
      + ", ".join(new_urls)
    )
  if "**" in note + details:
    problems.append("no markdown or asterisks")
  return problems


@dataclass
class RewriterCall:
  subject: str
  response_id: Optional[str]
  ms: int
  usage: Optional[dict] = None


@dataclass
class Rewrite:
  note: Optional[str] = None
  details: Optional[str] = None
  intended_answer: Optional[str] = None
  call_log: list[RewriterCall] = field(default_factory=list)
  problems: list[list[str]] = field(default_factory=list)
  error: Optional[str] = None
  timed_out: bool = False
  last_text: Optional[str] = None

  @property
  def calls(self) -> int:
    return len(self.call_log)

  @property
  def response_ids(self) -> list[str]:
    return [c.response_id for c in self.call_log if c.response_id]

  @property
  def total_ms(self) -> int:
    return sum(c.ms for c in self.call_log)


def rewrite(
  client,
  findings: RewriterFindings,
  note_fits: Callable[[str], bool],
  max_fix_calls: int,
  temperature: float,
) -> Rewrite:
  from . import prompts
  from .live_note_generator import _parse_json_response

  outcome = Rewrite()

  def call(prompt: str) -> str:
    subject = f"fix {outcome.calls}" if outcome.calls else "rewrite"
    start = time.monotonic()
    try:
      text = client.call(prompt, temperature=temperature)
    except Exception:
      outcome.call_log.append(RewriterCall(subject, None, _ms_since(start)))
      raise
    usage = getattr(client, "last_usage", None)
    outcome.call_log.append(
      RewriterCall(
        subject,
        getattr(client, "last_response_id", None),
        _ms_since(start),
        usage if isinstance(usage, dict) else None,
      )
    )
    return text or ""

  try:
    text = call(prompts.build_rewriter_prompt(findings))
    for attempt in range(max_fix_calls + 1):
      outcome.last_text = text
      try:
        out = _parse_json_response(text)
        if not isinstance(out, dict):
          raise ValueError("expected a JSON object")
        note, details = str(out.get("note") or "").strip(), str(out.get("details") or "").strip()
        problems = hard_rule_problems(findings, note, details, note_fits)
      except ValueError as error:
        out, problems = {"raw": text[:2000]}, [f"output was not valid JSON ({error})"]
      outcome.problems.append(problems)
      if not problems:
        outcome.note, outcome.details = note, details
        outcome.intended_answer = out.get("intended_answer")
        return outcome
      if attempt == max_fix_calls:
        return outcome
      text = call(prompts.build_rewriter_fix_prompt(problems, out))
  except Exception as error:
    outcome.error = f"{type(error).__name__}: {str(error)[:300]}"
    outcome.timed_out = "timeout" in type(error).__name__.lower()
  return outcome


def _ms_since(start: float) -> int:
  return int(1000 * (time.monotonic() - start))
