from dataclasses import dataclass
import math
from typing import Optional

from .. import constants as c

import numpy as np
import pandas as pd


raterIdKey = "raterId"
followeeIdKey = "followeeId"


@dataclass
class FollowHubParams:
  minFollowers: int = 8
  minFraction: float = 0.2
  minLift: float = 3.0
  minLeftover: int = 12
  minDelta: float = 0.15
  minSignificantDelta: float = 0.12
  maxSignificantDeltaPValue: float = 0.01
  minSmallLeftover: int = 3
  minSmallLeftoverNotHelpful: int = 2
  maxSmallLeftoverPValue: float = 0.05
  minConcentrationFollowers: int = 12
  minConcentrationFraction: float = 0.70
  minConcentrationLift: float = 50.0

  def min_scan_ratings(self) -> int:
    return min(
      self.minFollowers + self.minLeftover,
      self.minFollowers + self.minSmallLeftover,
      max(self.minFollowers, self.minConcentrationFollowers),
    )


def _log_combinations(total: int, chosen: int) -> float:
  return math.lgamma(total + 1) - math.lgamma(chosen + 1) - math.lgamma(total - chosen + 1)


def fisher_exact_greater_pvalue(
  helpfulFollowers: int,
  notHelpfulFollowers: int,
  helpfulNonFollowers: int,
  notHelpfulNonFollowers: int,
) -> float:
  if (
    helpfulFollowers < 0
    or notHelpfulFollowers < 0
    or helpfulNonFollowers < 0
    or notHelpfulNonFollowers < 0
  ):
    return 1.0
  followerRatings = helpfulFollowers + notHelpfulFollowers
  nonFollowerRatings = helpfulNonFollowers + notHelpfulNonFollowers
  if followerRatings == 0 or nonFollowerRatings == 0:
    return 1.0
  totalHelpful = helpfulFollowers + helpfulNonFollowers
  totalNotHelpful = notHelpfulFollowers + notHelpfulNonFollowers
  totalRatings = followerRatings + nonFollowerRatings
  maxHelpfulFollowers = min(followerRatings, totalHelpful)
  logDenominator = _log_combinations(totalRatings, followerRatings)
  tailProbability = 0.0
  for count in range(helpfulFollowers, maxHelpfulFollowers + 1):
    logProbability = (
      _log_combinations(totalHelpful, count)
      + _log_combinations(totalNotHelpful, followerRatings - count)
      - logDenominator
    )
    tailProbability += math.exp(logProbability)
  return min(1.0, tailProbability)


def hub_follower_counts(
  ratings: pd.DataFrame, follows: pd.DataFrame, minFollowers: int
) -> pd.DataFrame:
  joined = ratings[[c.noteIdKey, raterIdKey, c.helpfulnessLevelKey]].merge(follows, on=raterIdKey)
  joined["isHelpful"] = joined[c.helpfulnessLevelKey] == c.helpful
  joined["isNotHelpful"] = joined[c.helpfulnessLevelKey] == c.notHelpful
  counts = (
    joined.groupby([c.noteIdKey, followeeIdKey])
    .agg(
      nFollowers=("isHelpful", "size"),
      nHelpfulFollowers=("isHelpful", "sum"),
      nNotHelpfulFollowers=("isNotHelpful", "sum"),
    )
    .reset_index()
  )
  return counts[counts.nFollowers >= minFollowers].reset_index(drop=True)


def follow_hub_baseline(hubCounts: pd.DataFrame, nRatings: pd.Series) -> pd.Series:
  counts = hubCounts.merge(nRatings.rename("nRatings"), left_on=c.noteIdKey, right_index=True)
  share = counts.nFollowers / counts.nRatings
  return share.groupby(counts[followeeIdKey]).sum() / max(len(nRatings), 1)


def detect_follow_hubs(
  ratings: pd.DataFrame,
  hubCounts: pd.DataFrame,
  params: FollowHubParams = FollowHubParams(),
  baseline: Optional[pd.Series] = None,
) -> pd.DataFrame:
  ratings = ratings[ratings[c.helpfulnessLevelKey].isin([c.helpful, c.notHelpful])]
  totals = (
    ratings.assign(isHelpful=ratings[c.helpfulnessLevelKey] == c.helpful)
    .groupby(c.noteIdKey)
    .agg(nRatings=("isHelpful", "size"), nHelpful=("isHelpful", "sum"))
  )
  if baseline is None:
    baseline = follow_hub_baseline(hubCounts, totals.nRatings)
  hubs = hubCounts.merge(totals.reset_index(), on=c.noteIdKey)
  hubs["followerFraction"] = hubs.nFollowers / hubs.nRatings
  hubs["lift"] = hubs.followerFraction / hubs[followeeIdKey].map(baseline).clip(lower=1e-6)
  hubs = hubs[
    (hubs.followerFraction >= params.minFraction)
    & (hubs.nFollowers >= params.minFollowers)
    & (hubs.lift >= params.minLift)
  ].copy()
  hubs["leftover"] = hubs.nRatings - hubs.nHelpfulFollowers - hubs.nNotHelpfulFollowers
  hubs["helpfulRate"] = hubs.nHelpful / hubs.nRatings
  hubFollowerRatings = hubs.nHelpfulFollowers + hubs.nNotHelpfulFollowers
  hubs["hubHelpfulRate"] = hubs.nHelpfulFollowers / hubFollowerRatings.where(hubFollowerRatings > 0)
  nonFollowerHelpful = hubs.nHelpful - hubs.nHelpfulFollowers
  nonFollowerNotHelpful = hubs.leftover - nonFollowerHelpful
  hubs["nonFollowerHelpfulRate"] = nonFollowerHelpful / hubs.leftover.where(hubs.leftover > 0)
  hubs["delta"] = hubs.helpfulRate - hubs.nonFollowerHelpfulRate

  flaggedByStandardDelta = (hubs.leftover >= params.minLeftover) & (hubs.delta >= params.minDelta)
  needsFisherTest = ~flaggedByStandardDelta & (
    ((hubs.leftover >= params.minLeftover) & (hubs.delta >= params.minSignificantDelta))
    | (
      (hubs.leftover >= params.minSmallLeftover)
      & (hubs.leftover < params.minLeftover)
      & (nonFollowerNotHelpful >= params.minSmallLeftoverNotHelpful)
      & (hubs.delta >= params.minDelta)
    )
  )
  fisherPValues = np.ones(len(hubs), dtype=float)
  if needsFisherTest.any():
    fisherPositions = np.flatnonzero(needsFisherTest.to_numpy())
    helpfulFollowersArray = hubs.nHelpfulFollowers.to_numpy()
    notHelpfulFollowersArray = hubs.nNotHelpfulFollowers.to_numpy()
    nonFollowerHelpfulArray = nonFollowerHelpful.to_numpy()
    nonFollowerNotHelpfulArray = nonFollowerNotHelpful.to_numpy()
    for position in fisherPositions:
      fisherPValues[position] = fisher_exact_greater_pvalue(
        int(helpfulFollowersArray[position]),
        int(notHelpfulFollowersArray[position]),
        int(nonFollowerHelpfulArray[position]),
        int(nonFollowerNotHelpfulArray[position]),
      )

  flaggedBySignificantDelta = (
    (hubs.leftover >= params.minLeftover)
    & (hubs.delta >= params.minSignificantDelta)
    & (fisherPValues <= params.maxSignificantDeltaPValue)
  )
  flaggedBySmallLeftover = (
    (hubs.leftover >= params.minSmallLeftover)
    & (hubs.leftover < params.minLeftover)
    & (nonFollowerNotHelpful >= params.minSmallLeftoverNotHelpful)
    & (hubs.delta >= params.minDelta)
    & (fisherPValues <= params.maxSmallLeftoverPValue)
  )
  flaggedByConcentration = (
    (hubs.nFollowers >= params.minConcentrationFollowers)
    & (hubs.followerFraction >= params.minConcentrationFraction)
    & (hubs.lift >= params.minConcentrationLift)
  )
  flaggedByDelta = flaggedByStandardDelta | flaggedBySignificantDelta | flaggedBySmallLeftover
  hubs["flagged"] = flaggedByDelta | flaggedByConcentration
  hubs["flaggedByDelta"] = flaggedByDelta
  hubs["rankingDelta"] = hubs.delta.where(flaggedByDelta | ~hubs.flagged)
  hubs = hubs[hubs.flagged | (hubs.leftover >= params.minLeftover)].copy()
  best = hubs.sort_values(
    [c.noteIdKey, "flagged", "flaggedByDelta", "rankingDelta", "followerFraction", "lift"],
    ascending=[True, False, False, False, False, False],
    na_position="last",
  ).drop_duplicates(c.noteIdKey)
  columns = [
    c.noteIdKey,
    followeeIdKey,
    "nRatings",
    "nFollowers",
    "followerFraction",
    "lift",
    "helpfulRate",
    "hubHelpfulRate",
    "nonFollowerHelpfulRate",
    "delta",
    "leftover",
    "flagged",
  ]
  return best[columns].reset_index(drop=True)
