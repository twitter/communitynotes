from dataclasses import dataclass
import functools
import logging
import operator
from typing import Iterable, Optional, Set, Tuple, Union

from .. import constants as c

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds


logger = logging.getLogger("quality_signals.link_quality")

CLAIM_RELAXED_STRUCTURES = frozenset({"selfpost", "search", "none"})
TAU_ENTITY, TAU_DOMAIN, TAU_NOTE = 20.0, 50.0, 10.0
K_BASELINE, K_CREDIBILITY = 5.0, 10.0
ORGANIC_WEIGHT = 0.2
MAX_ABS_NOTE_FACTOR = 0.4
LENGTH_RANGE = (20, 320)
MIN_RATINGS_FOR_SD = 10
TARGETED_RATING_COLUMNS = [
  c.noteIdKey,
  c.raterParticipantIdKey,
  c.helpfulnessLevelKey,
  c.helpfulGoodSourcesKey,
  c.ratingSourceBucketedKey,
] + c.notHelpfulSourceFlagKeys


@dataclass
class LinkQualityParams:
  delta: float = 0.15
  tauSuspect: float = 2000.0
  lengthExponent: float = 0.5
  claimRelaxation: bool = True
  iterations: int = 5


@dataclass
class TargetedRatings:
  noteIndex: np.ndarray
  raterIndex: np.ndarray
  y: np.ndarray
  populationSampled: np.ndarray
  raters: np.ndarray


def is_nmr_due_to_stable_crh(decidedBy: pd.Series) -> pd.Series:
  return decidedBy.fillna("").astype(str).str.startswith(c.nmrDueToMinStableCrhTimePrefix)


def _in_scope(scoringOutput: pd.DataFrame, notes: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
  st = scoringOutput
  noteFactor = st[c.noteFactorKeys[0]]
  for key in c.noteFactorKeys[1:]:
    noteFactor = noteFactor.fillna(st[key])
  st = st.assign(noteFactor=noteFactor).merge(
    notes[[c.noteIdKey, c.classificationKey, c.createdAtMillisKey]], on=c.noteIdKey
  )
  return st, (st[c.classificationKey] == c.misleading) & st[c.noteTopicKey].isna()


def note_scopes(scoringOutput: pd.DataFrame, notes: pd.DataFrame) -> Tuple[Set[int], Set[int]]:
  st, inScope = _in_scope(scoringOutput, notes)
  fit = set(st.loc[inScope & ~(st.noteFactor.abs() >= MAX_ABS_NOTE_FACTOR), c.noteIdKey])
  helpfulOrStabilizing = (st[c.finalRatingStatusKey] == c.currentlyRatedHelpful) | (
    is_nmr_due_to_stable_crh(st[c.decidedByKey])
  )
  evaluation = set(st.loc[inScope & helpfulOrStabilizing, c.noteIdKey])
  return fit, evaluation


def recent_scope_notes(scoringOutput: pd.DataFrame, notes: pd.DataFrame, days: float) -> Set[int]:
  st, inScope = _in_scope(scoringOutput, notes)
  created = st[c.createdAtMillisKey]
  return set(st.loc[inScope & (created >= created.max() - days * 86400000), c.noteIdKey])


def scope_entities(
  linkEntities: pd.DataFrame,
  scope: Set[int],
  claimTypes: Optional[pd.DataFrame],
) -> pd.DataFrame:
  ne = linkEntities[
    (linkEntities.entity.str.count(r"\|") == 1) & linkEntities[c.noteIdKey].isin(scope)
  ].reset_index(drop=True)
  if claimTypes is not None:
    claimNotes = set(claimTypes.loc[claimTypes.claimType != "None", c.noteIdKey])
    xSuspect = (ne.domain == "x.com") & ne.structure.isin(c.suspectStructures - {"wikiconcept"})
    relaxed = ne[c.noteIdKey].isin(claimNotes) & (
      ne.structure.isin(CLAIM_RELAXED_STRUCTURES) | xSuspect
    )
    ne.loc[relaxed, "structure"] = ne.loc[relaxed, "structure"] + "_claim"
    ne.loc[relaxed, "entity"] = ne.loc[relaxed, "domain"] + "|" + ne.loc[relaxed, "structure"]
  return ne


def rater_hashes(raterIds) -> np.ndarray:
  return pd.util.hash_array(np.asarray(raterIds, dtype=object))


def structure_kinds(structures: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
  suspect = np.isin(structures, list(c.suspectStructures))
  claimRelaxed = np.char.endswith(structures.astype(str), "_claim")
  return suspect, ~suspect & ~claimRelaxed


def _equals(column: pa.ChunkedArray, value) -> pa.ChunkedArray:
  return pc.fill_null(pc.equal(column, value), False)


TARGETED_RATING_FILTER = (
  (ds.field(c.helpfulnessLevelKey) == c.helpful) & (ds.field(c.helpfulGoodSourcesKey) == 1)
) | (
  (ds.field(c.helpfulnessLevelKey) == c.notHelpful)
  & functools.reduce(operator.or_, [ds.field(k) == 1 for k in c.notHelpfulSourceFlagKeys])
)


def targeted_ratings(
  ratingChunks: Iterable[Union[pa.Table, pd.DataFrame]], noteIds: np.ndarray
) -> TargetedRatings:
  parts = []
  for g in ratingChunks:
    if isinstance(g, pd.DataFrame):
      g = pa.Table.from_pandas(g, preserve_index=False)
    flagged = functools.reduce(pc.or_, [_equals(g[k], 1) for k in c.notHelpfulSourceFlagKeys])
    level = g[c.helpfulnessLevelKey]
    endorse = pc.and_(_equals(level, c.helpful), _equals(g[c.helpfulGoodSourcesKey], 1))
    bad = pc.and_(_equals(level, c.notHelpful), flagged)
    nid = g[c.noteIdKey].to_numpy().astype(np.int64)
    pos = np.searchsorted(noteIds, nid)
    pos[pos >= len(noteIds)] = 0
    keep = (noteIds[pos] == nid) & pc.or_(endorse, bad).to_numpy()
    if not keep.any():
      continue
    t = g.filter(pa.array(keep))
    raters = pc.cast(t[c.raterParticipantIdKey], pa.string()).to_numpy()
    parts.append(
      pd.DataFrame(
        {
          "n": pos[keep].astype(np.int32),
          "rater": rater_hashes(raters),
          "y": bad.to_numpy()[keep].astype(np.float32),
          "ps": _equals(t[c.ratingSourceBucketedKey], c.populationSampled).to_numpy(),
        }
      )
    )
  ratings = pd.concat(parts, ignore_index=True)
  u, raters = pd.factorize(ratings.rater)
  return TargetedRatings(
    noteIndex=ratings.n.to_numpy(),
    raterIndex=u.astype(np.int32),
    y=ratings.y.to_numpy(np.float64),
    populationSampled=ratings.ps.to_numpy(),
    raters=np.asarray(raters),
  )


@dataclass
class LinkModel:

  entities: pd.DataFrame
  domains: pd.DataFrame
  notes: pd.DataFrame
  noteEntities: pd.DataFrame
  raters: pd.DataFrame
  yMean: float
  lengthNorm: float
  params: LinkQualityParams
  runId: Optional[str] = None
  cutoff: Optional[float] = None
  ratingsThroughMillis: Optional[int] = None


def fit_link_quality(
  linkEntities: pd.DataFrame,
  proseLength: pd.DataFrame,
  claimTypes: Optional[pd.DataFrame],
  ratingChunks: Iterable[Union[pa.Table, pd.DataFrame]],
  fitNotes: Set[int],
  evalNotes: Set[int],
  params: LinkQualityParams = LinkQualityParams(),
  modelNotes: Set[int] = frozenset(),
) -> Tuple[pd.DataFrame, pd.DataFrame, LinkModel]:
  allNe = scope_entities(
    linkEntities,
    fitNotes | evalNotes | set(modelNotes),
    claimTypes if params.claimRelaxation else None,
  )
  ne = allNe[allNe[c.noteIdKey].isin(fitNotes | evalNotes)].reset_index(drop=True)
  noteIds = np.array(sorted(set(ne[c.noteIdKey])), dtype=np.int64)
  eIdx, entities = pd.factorize(ne.entity)
  dIdx, domains = pd.factorize(ne.domain)
  entDomain = np.zeros(len(entities), np.int64)
  entDomain[eIdx] = dIdx
  entStructure = np.empty(len(entities), object)
  entStructure[eIdx] = ne.structure.to_numpy()
  suspect, specific = structure_kinds(entStructure)
  pairN, pairE = np.searchsorted(noteIds, ne[c.noteIdKey].to_numpy()), eIdx
  pairW = 1.0 / np.bincount(pairN, minlength=len(noteIds))[pairN]
  inFit = np.isin(noteIds, np.array(sorted(fitNotes), dtype=np.int64))
  isEval = np.isin(noteIds, np.array(sorted(evalNotes), dtype=np.int64))

  prose = proseLength.set_index(c.noteIdKey).proseChars
  prose = np.clip(prose.reindex(noteIds).fillna(LENGTH_RANGE[1]).to_numpy(), *LENGTH_RANGE)
  lengthScale = prose.astype(np.float64) ** -params.lengthExponent
  suspectFitPairs = suspect[pairE] & inFit[pairN]
  lengthNorm = lengthScale[pairN[suspectFitPairs]].mean()
  lengthScale /= lengthNorm
  pairPrior = params.delta * suspect[pairE] * lengthScale[pairN]
  tau = np.where(suspect, params.tauSuspect, TAU_ENTITY)
  logger.info(
    f"notes {len(noteIds):,} (fit {inFit.sum():,}, eval {isEval.sum():,}),"
    f" entities {len(entities):,}"
  )

  tr = targeted_ratings(ratingChunks, noteIds)
  n_, u_, y_, ps_ = tr.noteIndex, tr.raterIndex, tr.y, tr.populationSampled
  fitRating = inFit[n_]
  U = len(tr.raters)
  nU = np.bincount(u_, minlength=U)
  baseline = (np.bincount(u_, weights=y_, minlength=U) + K_BASELINE * y_.mean()) / (nU + K_BASELINE)
  residual = y_ - baseline[u_]
  logger.info(f"targeted ratings {len(y_):,} (population-sampled {ps_.sum():,}), raters {U:,}")

  def entity_evidence(omega):
    om = np.where(fitRating, omega, 0.0)
    Sn = np.bincount(n_, weights=om * residual, minlength=len(noteIds))
    Wn = np.bincount(n_, weights=om, minlength=len(noteIds))
    Se = np.bincount(pairE, weights=Sn[pairN] * pairW, minlength=len(entities))
    We = np.bincount(pairE, weights=Wn[pairN] * pairW, minlength=len(entities))
    domainS = np.bincount(entDomain, weights=np.where(specific, Se, 0.0), minlength=len(domains))
    domainW = np.bincount(entDomain, weights=np.where(specific, We, 0.0), minlength=len(domains))
    return Se, We, (domainS / (domainW + TAU_DOMAIN))[entDomain], Sn, Wn, domainS, domainW

  def pair_scores(Se, We, domainEffect):
    w = We / (We + tau)
    prior = (1 - w[pairE]) * pairPrior
    domain = (1 - w[pairE]) * domainEffect[pairE]
    evidence = Se[pairE] / (We[pairE] + tau[pairE])
    return prior + domain + evidence, prior, domain, evidence

  weight = np.ones(U)
  for it in range(params.iterations):
    evidenceWeight = weight
    omega = np.where(ps_, 1.0, ORGANIC_WEIGHT * weight[u_])
    Se, We, domainEffect, fitSn, fitWn, domainS, domainW = entity_evidence(omega)
    qPair = pair_scores(Se, We, domainEffect)[0]
    L = np.bincount(pairN, weights=qPair * pairW, minlength=len(noteIds))
    agreement = (2 * y_ - 1) * (L[n_] - L[n_].mean())
    credibility = np.bincount(u_, weights=agreement, minlength=U) / (nU + K_CREDIBILITY)
    sd = credibility[nU >= MIN_RATINGS_FOR_SD].std()
    newWeight = 2.0 / (1.0 + np.exp(-credibility / sd))
    logger.info(f"iteration {it}: mean |weight change| {np.abs(newWeight - weight).mean():.4f}")
    weight = newWeight

  omega = np.where(ps_, 1.0, ORGANIC_WEIGHT * weight[u_])
  Sn = np.bincount(n_, weights=omega * residual, minlength=len(noteIds))
  Wn = np.bincount(n_, weights=omega, minlength=len(noteIds))
  qPair, priorPart, domainPart, evidencePart = pair_scores(Se, We, domainEffect)
  noteScores = pd.DataFrame(
    {
      c.noteIdKey: noteIds,
      "linkBadness": L,
      "noteBadness": (TAU_NOTE * L + Sn) / (TAU_NOTE + Wn),
      "eval": isEval,
      "fit": inFit,
    }
  )
  ev = isEval[pairN]
  pairs = pd.DataFrame(
    {
      c.noteIdKey: noteIds[pairN[ev]],
      "entity": entities[pairE[ev]],
      "q": qPair[ev],
      "priorPart": priorPart[ev],
      "domainPart": domainPart[ev],
      "evidencePart": evidencePart[ev],
    }
  )

  modelNe = allNe[allNe[c.noteIdKey].isin(set(modelNotes))].reset_index(drop=True)
  modelIds = np.array(sorted(set(modelNe[c.noteIdKey])), dtype=np.int64)
  pos = np.minimum(np.searchsorted(noteIds, modelIds), len(noteIds) - 1)
  counted = noteIds[pos] == modelIds
  ownFit = counted & inFit[pos]
  rawProse = proseLength.set_index(c.noteIdKey).proseChars.reindex(modelIds).to_numpy()
  modelEntities = pd.Index(entities).get_indexer(pd.unique(modelNe.entity))
  modelEntities = modelEntities[modelEntities >= 0]
  modelDomains = pd.Index(domains).get_indexer(pd.unique(modelNe.domain))
  modelDomains = modelDomains[modelDomains >= 0]
  model = LinkModel(
    entities=pd.DataFrame(
      {
        "entity": entities[modelEntities],
        "evidenceSum": Se[modelEntities],
        "evidenceWeight": We[modelEntities],
      }
    ),
    domains=pd.DataFrame(
      {
        "domain": domains[modelDomains],
        "evidenceSum": domainS[modelDomains],
        "evidenceWeight": domainW[modelDomains],
      }
    ),
    notes=pd.DataFrame(
      {
        c.noteIdKey: modelIds,
        "counted": counted,
        "fit": ownFit,
        "residualSum": np.where(ownFit, fitSn[pos], 0.0),
        "residualWeight": np.where(ownFit, fitWn[pos], 0.0),
        "proseChars": rawProse,
      }
    ),
    noteEntities=modelNe[[c.noteIdKey, "entity", "domain", "structure"]],
    raters=pd.DataFrame(
      {
        "rater": tr.raters,
        "ySum": np.bincount(u_, weights=y_, minlength=U),
        "n": nU,
        "weight": evidenceWeight,
      }
    ),
    yMean=float(y_.mean()),
    lengthNorm=float(lengthNorm),
    params=params,
  )
  return noteScores, pairs, model


@dataclass
class LinkScore:
  linkBadness: float
  fit: bool
  newRatings: int
  pairs: pd.DataFrame


class LinkScorer:

  def __init__(self, model: LinkModel):
    self.model = model
    self.entityIndex = pd.Index(model.entities.entity)
    self.entitySum = model.entities.evidenceSum.to_numpy()
    self.entityWeight = model.entities.evidenceWeight.to_numpy()
    self.domainIndex = pd.Index(model.domains.domain)
    self.domainSum = model.domains.evidenceSum.to_numpy()
    self.domainWeight = model.domains.evidenceWeight.to_numpy()
    self.notes = model.notes.set_index(c.noteIdKey)
    self.noteEntities = model.noteEntities.sort_values(c.noteIdKey, kind="stable")
    self.noteEntityIds = self.noteEntities[c.noteIdKey].to_numpy()
    self.raterIndex = pd.Index(model.raters.rater)
    self.raterYSum = model.raters.ySum.to_numpy()
    self.raterN = model.raters.n.to_numpy()
    self.raterWeight = model.raters.weight.to_numpy()

  def residuals(self, ratings: pd.DataFrame, seen: np.ndarray) -> Tuple[float, float]:
    if not len(ratings):
      return 0.0, 0.0
    r = self.raterIndex.get_indexer(ratings.rater.to_numpy())
    known = r >= 0
    y = ratings.y.to_numpy(np.float64)
    new = (~seen).astype(np.float64)
    ySum = np.where(known, self.raterYSum[r], 0.0) + new * y
    n = np.where(known, self.raterN[r], 0) + new
    baseline = (ySum + K_BASELINE * self.model.yMean) / (n + K_BASELINE)
    weight = np.where(known, self.raterWeight[r], 1.0)
    omega = np.where(ratings.populationSampled.to_numpy(bool), 1.0, ORGANIC_WEIGHT * weight)
    return float((omega * (y - baseline)).sum()), float(omega.sum())

  def score(self, noteId: int, ratings: pd.DataFrame) -> Optional[LinkScore]:
    if noteId not in self.notes.index:
      return None
    note = self.notes.loc[noteId]
    lo = np.searchsorted(self.noteEntityIds, noteId, side="left")
    hi = np.searchsorted(self.noteEntityIds, noteId, side="right")
    ne = self.noteEntities.iloc[lo:hi]
    suspect, specific = structure_kinds(ne.structure.to_numpy())
    e = self.entityIndex.get_indexer(ne.entity.to_numpy())
    Se = np.where(e >= 0, self.entitySum[e], 0.0)
    We = np.where(e >= 0, self.entityWeight[e], 0.0)
    d = self.domainIndex.get_indexer(ne.domain.to_numpy())
    dS = np.where(d >= 0, self.domainSum[d], 0.0)
    dW = np.where(d >= 0, self.domainWeight[d], 0.0)
    through = self.model.ratingsThroughMillis
    if not note.counted:
      seen = np.zeros(len(ratings), bool)
    elif through is None:
      seen = np.ones(len(ratings), bool)
    else:
      seen = ratings[c.createdAtMillisKey].to_numpy() <= through
    if note.fit:
      Sn, Wn = self.residuals(ratings, seen)
      pairW = 1.0 / len(ne)
      dSe = (Sn - note.residualSum) * pairW
      dWe = (Wn - note.residualWeight) * pairW
      domains = ne.domain.to_numpy()
      specificInDomain = ((domains[:, None] == domains[None, :]) & specific[None, :]).sum(axis=1)
      Se, We = Se + dSe, We + dWe
      dS, dW = dS + specificInDomain * dSe, dW + specificInDomain * dWe
    p = self.model.params
    prose = note.proseChars if pd.notna(note.proseChars) else LENGTH_RANGE[1]
    lengthScale = float(np.clip(prose, *LENGTH_RANGE)) ** -p.lengthExponent / self.model.lengthNorm
    tau = np.where(suspect, p.tauSuspect, TAU_ENTITY)
    w = We / (We + tau)
    priorPart = (1 - w) * p.delta * suspect * lengthScale
    domainPart = (1 - w) * dS / (dW + TAU_DOMAIN)
    evidencePart = Se / (We + tau)
    q = priorPart + domainPart + evidencePart
    return LinkScore(
      linkBadness=float(q.mean()),
      fit=bool(note.fit),
      newRatings=int((~seen).sum()),
      pairs=pd.DataFrame(
        {
          "entity": ne.entity.to_numpy(),
          "q": q,
          "priorPart": priorPart,
          "domainPart": domainPart,
          "evidencePart": evidencePart,
        }
      ),
    )


def flag_bad_links(
  noteScores: pd.DataFrame,
  notes: pd.DataFrame,
  scoringOutput: pd.DataFrame,
  topFraction: float = 0.05,
  windowMonths: int = 3,
) -> pd.DataFrame:
  ev = noteScores[noteScores["eval"]][[c.noteIdKey, "linkBadness"]]
  ev = ev.merge(notes[[c.noteIdKey, c.createdAtMillisKey]], on=c.noteIdKey).merge(
    scoringOutput[[c.noteIdKey, c.finalRatingStatusKey]], on=c.noteIdKey
  )
  created = pd.to_datetime(ev[c.createdAtMillisKey], unit="ms")
  windowStart = created.max() - pd.DateOffset(months=windowMonths)
  reference = ev[(created >= windowStart) & (ev[c.finalRatingStatusKey] == c.currentlyRatedHelpful)]
  cutoff = reference.linkBadness.quantile(1 - topFraction)
  flagged = ev[ev.linkBadness >= cutoff][[c.noteIdKey, "linkBadness"]]
  return flagged.assign(linkBadnessCutoff=cutoff).reset_index(drop=True)
