# Std libraries
import logging
import os
from typing import Dict, Iterator, List, Optional, Set, Tuple

# Project libraries
from . import constants as c
from .post_selection_similarity import _ID_MASK, _ShardedPairCounter, is_excluded_note_author

# 3rd-party libraries
import numpy as np
import pandas as pd


logger = logging.getLogger("birdwatch.quasi_clique_detection")
logger.setLevel(logging.INFO)


def _iter_all_pairs_packed(
  raters: np.ndarray,
  max_chunk_pairs: int = 2_000_000,
) -> Iterator[np.ndarray]:
  """Yield all unordered packed ``(lo << 32) | hi`` pairs from a sorted unique uint64 slice."""
  n = len(raters)
  if n <= 1:
    return
  raters_u64 = raters.astype(np.uint64, copy=False)
  total = n * (n - 1) // 2
  if total <= max_chunk_pairs:
    i_idx, j_idx = np.triu_indices(n, k=1)
    yield (raters_u64[i_idx] << np.uint64(32)) | raters_u64[j_idx]
    return

  counts = np.arange(n - 1, -1, -1, dtype=np.int64)
  cum = np.cumsum(counts, dtype=np.int64)
  start_i = 0
  base_cum = 0
  while start_i < n - 1:
    end_i = int(np.searchsorted(cum, base_cum + max_chunk_pairs, side="right"))
    if end_i <= start_i:
      end_i = start_i + 1
    end_i = min(end_i, n - 1)
    sub_counts = counts[start_i:end_i]
    sub_total = int(cum[end_i - 1] - base_cum)
    if sub_total > 0:
      i_idx = np.repeat(np.arange(start_i, end_i, dtype=np.int64), sub_counts)
      sub_cum = np.cumsum(sub_counts, dtype=np.int64)
      group_starts = np.repeat(sub_cum - sub_counts, sub_counts)
      j_idx = i_idx + 1 + (np.arange(sub_total, dtype=np.int64) - group_starts)
      yield (raters_u64[i_idx] << np.uint64(32)) | raters_u64[j_idx]
    base_cum = int(cum[end_i - 1])
    start_i = end_i


class _CliqueRatingsIndex:
  """Compact CSR adjacency index between raters and ``(tweetId, noteId, helpfulNum)`` actions."""

  def __init__(self, raterRatings: pd.DataFrame):
    if len(raterRatings) == 0:
      self.rater_to_idx: Dict = {}
      self.idx_to_rater = np.empty(0)
      self.idx_to_tweet = np.empty(0)
      self.action_to_tweet = np.empty(0, dtype=np.int32)
      self.rater_indptr = np.zeros(1, dtype=np.int64)
      self.rater_actions = np.empty(0, dtype=np.int32)
      self.action_indptr = np.zeros(1, dtype=np.int64)
      self.action_raters = np.empty(0, dtype=np.int32)
      self.num_actions = 0
      self.num_raters = 0
      return

    rater_codes, idx_to_rater = pd.factorize(raterRatings[c.raterParticipantIdKey], sort=False)
    tweet_codes, idx_to_tweet = pd.factorize(raterRatings[c.tweetIdKey], sort=False)
    action_keys = pd.MultiIndex.from_arrays(
      [
        tweet_codes,
        raterRatings[c.noteIdKey].to_numpy(copy=False),
        raterRatings[c.helpfulNumKey].to_numpy(copy=False),
      ]
    )
    action_codes, _ = pd.factorize(action_keys, sort=False)

    rater_codes = rater_codes.astype(np.int32, copy=False)
    tweet_codes = tweet_codes.astype(np.int32, copy=False)
    action_codes = action_codes.astype(np.int32, copy=False)

    num_raters = len(idx_to_rater)
    num_actions = int(action_codes.max()) + 1

    action_to_tweet = np.empty(num_actions, dtype=np.int32)
    action_to_tweet[action_codes] = tweet_codes

    # Build rater -> actions CSR (preserving exact row multiplicity if any, though
    # ratings are unique per (noteId, raterParticipantId)).
    r_order = np.argsort(rater_codes, kind="mergesort")
    r_sorted = rater_codes[r_order]
    r_actions = action_codes[r_order]
    r_counts = np.bincount(r_sorted, minlength=num_raters)
    r_indptr = np.empty(num_raters + 1, dtype=np.int64)
    r_indptr[0] = 0
    np.cumsum(r_counts, out=r_indptr[1:])

    # Build action -> raters CSR.
    a_order = np.argsort(action_codes, kind="mergesort")
    a_sorted = action_codes[a_order]
    a_raters = rater_codes[a_order]
    a_counts = np.bincount(a_sorted, minlength=num_actions)
    a_indptr = np.empty(num_actions + 1, dtype=np.int64)
    a_indptr[0] = 0
    np.cumsum(a_counts, out=a_indptr[1:])

    self.idx_to_rater = idx_to_rater.to_numpy()
    self.rater_to_idx = {r: i for i, r in enumerate(self.idx_to_rater)}
    self.idx_to_tweet = idx_to_tweet.to_numpy()
    self.action_to_tweet = action_to_tweet
    self.rater_indptr = r_indptr
    self.rater_actions = r_actions
    self.action_indptr = a_indptr
    self.action_raters = a_raters
    self.num_actions = num_actions
    self.num_raters = num_raters


class QuasiCliqueDetection:
  def __init__(
    self,
    recencyCutoff: int = (1000 * 60 * 60 * 24 * 7 * 13),
    noteInclusionThreshold: float = 0.25,
    raterInclusionThreshold: float = 0.25,
    minCliqueTweets: int = 25,
    minCliqueRaters: int = 5,
    maxCliqueSize: int = 2000,
    minInclusionRatings: int = 4,
    minRaterPairCount: int = 50,
  ):
    """Initialize QuasiCliqueDetection.

    Args:
      recencyCutoff:
      noteInclusionThreshold: At least noteInclusionThreshold must rate a given note in the same way for the note to be included
      raterInclusionThreshold: Each rater must rate at least this fraction of posts in the common way for the rater to be included
      minCliqueTweets: Each quasi-clique must have at least this many posts
      minCliqueRaters: Each clique must have at least this many raters.
      maxCliqueSize: Each quasi-clique can have at most this many raters
      minInclusionRatings: In addition to meeting the noteInclusionThreshold, included notes must get at
        least this many ratings from included raters (or be rated by all included raters, whichever is
        fewer)
      minRaterPairCount: Raters must have at least this many matching ratings (roughly 1/day) to be considered
    """
    self._recencyCutoff = recencyCutoff
    self._minCliqueTweets = minCliqueTweets
    self._minCliqueRaters = minCliqueRaters
    self._maxCliqueSize = maxCliqueSize
    self._noteInclusionThreshold = noteInclusionThreshold
    self._raterInclusionThreshold = raterInclusionThreshold
    self._minInclusionRatings = minInclusionRatings
    self._minRaterPairCount = minRaterPairCount

  def _get_pair_counts(
    self,
    ratings: pd.DataFrame,
    notes: pd.DataFrame,
    cutoff: int,
    minAlignedRatings: int = 5,
  ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return counts of how many times raters rate notes in the same way, and all ratings for raters who do so >= minAlignedRatings times."""
    # Identify ratings that are in scope.
    logger.info(f"initial rating length: {len(ratings)}")
    ratings = ratings[[c.noteIdKey, c.raterParticipantIdKey, c.helpfulNumKey]]
    notes = notes[~is_excluded_note_author(notes[c.noteAuthorParticipantIdKey])][
      [c.noteIdKey, c.tweetIdKey, c.classificationKey, c.createdAtMillisKey]
    ]

    # Compute the exact max noteMillis among non-excluded notes that have at least one
    # rating before filtering notes by tweetId/classification, matching the original
    # merge-then-max semantics without merging all 230M+ ratings first.
    ratedNoteIds = pd.unique(ratings[c.noteIdKey])
    ratedNotesMask = notes[c.noteIdKey].isin(ratedNoteIds)
    if not ratedNotesMask.any():
      emptyCounts = pd.DataFrame(columns=["left", "right", "count"])
      emptyRatings = pd.DataFrame(
        columns=[c.tweetIdKey, c.noteIdKey, c.helpfulNumKey, c.raterParticipantIdKey]
      )
      return emptyCounts, emptyRatings
    maxNoteMillis = notes.loc[ratedNotesMask, c.createdAtMillisKey].max()

    inScopeNotes = notes[
      (notes[c.createdAtMillisKey] > (maxNoteMillis - cutoff))
      & (notes[c.tweetIdKey] != "-1")
      & (notes[c.classificationKey] == c.notesSaysTweetIsMisleadingKey)
    ][[c.noteIdKey, c.tweetIdKey]]

    ratings = ratings[ratings[c.noteIdKey].isin(inScopeNotes[c.noteIdKey])]
    ratings = ratings.merge(inScopeNotes, on=c.noteIdKey, how="inner")
    ratings = ratings[[c.tweetIdKey, c.noteIdKey, c.helpfulNumKey, c.raterParticipantIdKey]]
    logger.info(f"ratings on recent misleading non-deleted posts: {len(ratings)}")

    if len(ratings) == 0:
      emptyCounts = pd.DataFrame(columns=["left", "right", "count"])
      return emptyCounts, ratings

    # Any rater with fewer than minAlignedRatings total ratings in scope cannot
    # reach minAlignedRatings collisions with any other rater (each tweet
    # contributes at most 1 collision per pair).
    raterCounts = ratings[c.raterParticipantIdKey].value_counts()
    eligibleRaters = raterCounts.index[raterCounts >= minAlignedRatings]
    ratingsForPairs = ratings[ratings[c.raterParticipantIdKey].isin(eligibleRaters)]

    if len(ratingsForPairs) <= 1:
      emptyCounts = pd.DataFrame(columns=["left", "right", "count"])
      return emptyCounts, ratings.iloc[0:0]

    # Sort unique rater IDs during factorization so code_a < code_b iff rater_a < rater_b.
    rater_codes, unique_raters = pd.factorize(ratingsForPairs[c.raterParticipantIdKey], sort=True)
    rater_codes = rater_codes.astype(np.int64, copy=False)
    tweet_codes = pd.factorize(ratingsForPairs[c.tweetIdKey], sort=False)[0].astype(
      np.int64, copy=False
    )
    note_col = ratingsForPairs[c.noteIdKey]
    if pd.api.types.is_integer_dtype(note_col):
      note_ids = note_col.to_numpy(dtype=np.int64, copy=False)
    else:
      note_ids = pd.factorize(note_col, sort=False)[0].astype(np.int64, copy=False)
    helpful_vals = ratingsForPairs[c.helpfulNumKey].to_numpy(copy=False)

    order = np.lexsort((rater_codes, helpful_vals, note_ids, tweet_codes))
    tweet_codes = tweet_codes[order]
    note_ids = note_ids[order]
    helpful_vals = helpful_vals[order]
    rater_codes = rater_codes[order]
    del order

    n_rows = len(rater_codes)
    tweet_change = np.empty(n_rows + 1, dtype=bool)
    tweet_change[0] = True
    tweet_change[1:n_rows] = tweet_codes[1:] != tweet_codes[:-1]
    tweet_change[n_rows] = True
    tweet_bounds = np.flatnonzero(tweet_change)

    group_change = tweet_change.copy()
    group_change[1:n_rows] |= (note_ids[1:] != note_ids[:-1]) | (
      helpful_vals[1:] != helpful_vals[:-1]
    )
    group_bounds = np.flatnonzero(group_change)
    del tweet_codes, note_ids, helpful_vals, tweet_change, group_change

    n_tweets = len(tweet_bounds) - 1
    n_groups = len(group_bounds) - 1
    logger.info(f"Preparing pairs for {n_tweets} tweets")

    num_shards = 32 if n_rows >= 200_000 else 1
    max_workers = min(8, os.cpu_count() or 1)
    counter = _ShardedPairCounter(num_shards=num_shards, max_workers=max_workers)

    small_pairs: List[int] = []
    max_small_buf = 1_000_000
    max_tweet_raw = 16_000_000
    group_ptr = 0

    for t_idx in range(n_tweets):
      t_start = int(tweet_bounds[t_idx])
      t_end = int(tweet_bounds[t_idx + 1])
      t_group_start = group_ptr
      while group_ptr < n_groups and int(group_bounds[group_ptr]) < t_end:
        group_ptr += 1
      t_group_end = group_ptr

      if t_end - t_start <= 1:
        continue

      if t_group_end - t_group_start == 1:
        r = rater_codes[t_start:t_end]
        n = len(r)
        if n == 2:
          a = int(r[0])
          b = int(r[1])
          assert a < b
          small_pairs.append((a << 32) | b)
          if len(small_pairs) >= max_small_buf:
            counter.add(np.array(small_pairs, dtype=np.uint64))
            small_pairs.clear()
        else:
          # r is already sorted ascending by lexsort; verify strictly increasing.
          assert bool(np.all(r[1:] > r[:-1]))
          for chunk in _iter_all_pairs_packed(r):
            counter.add(chunk)
      else:
        tweet_chunks: List[np.ndarray] = []
        tweet_raw_len = 0
        for gi in range(t_group_start, t_group_end):
          gs = int(group_bounds[gi])
          ge = int(group_bounds[gi + 1])
          if ge - gs <= 1:
            continue
          r = rater_codes[gs:ge]
          assert bool(np.all(r[1:] > r[:-1]))
          for chunk in _iter_all_pairs_packed(r):
            tweet_chunks.append(chunk)
            tweet_raw_len += len(chunk)
            if tweet_raw_len >= max_tweet_raw:
              deduped = np.unique(np.concatenate(tweet_chunks))
              tweet_chunks = [deduped]
              tweet_raw_len = len(deduped)
        if tweet_chunks:
          combined = tweet_chunks[0] if len(tweet_chunks) == 1 else np.concatenate(tweet_chunks)
          counter.add(np.unique(combined))

    if small_pairs:
      counter.add(np.array(small_pairs, dtype=np.uint64))
      small_pairs.clear()

    id_mask = np.uint64(_ID_MASK)

    def _filter_shard(
      keys: np.ndarray, cnts: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
      if len(keys) == 0:
        empty64 = np.empty(0, dtype=np.int64)
        return empty64, empty64, np.empty(0, dtype=np.int32)
      keep = cnts >= minAlignedRatings
      if not np.any(keep):
        empty64 = np.empty(0, dtype=np.int64)
        return empty64, empty64, np.empty(0, dtype=np.int32)
      kept_keys = keys[keep]
      return (
        (kept_keys >> np.uint64(32)).astype(np.int64),
        (kept_keys & id_mask).astype(np.int64),
        cnts[keep],
      )

    shard_results = counter.map_shards(_filter_shard)
    left_codes = np.concatenate([r[0] for r in shard_results])
    right_codes = np.concatenate([r[1] for r in shard_results])
    pair_cnts = np.concatenate([r[2] for r in shard_results]).astype(np.int64)

    if len(left_codes) == 0:
      emptyCounts = pd.DataFrame(columns=["left", "right", "count"])
      return emptyCounts, ratings.iloc[0:0]

    unique_raters_arr = unique_raters.to_numpy()
    left = unique_raters_arr[left_codes]
    right = unique_raters_arr[right_codes]
    counts = pd.DataFrame({"left": left, "right": right, "count": pair_cnts})

    includedRaterCodes = np.unique(np.concatenate((left_codes, right_codes)))
    includedRaters = unique_raters_arr[includedRaterCodes]
    ratings = ratings[ratings[c.raterParticipantIdKey].isin(includedRaters)].reset_index(drop=True)
    logger.info(f"ratings after filter to raters included in pair counts: {len(ratings)}")
    return counts, ratings

  def _grow_clique(
    self,
    includedRaters: Set,
    raterRatings: pd.DataFrame,
    _index: Optional[_CliqueRatingsIndex] = None,
  ):
    """Grow a clique from an initial set of raters.  Return all included raters and tweets.

    Given a clique seed containing two raters, greedily grow the clique one rater at a time
    by adding the excluded rater that has the most ratings in common with the actions of the
    clique.  Before each addition, verify that adding the rater will not violate the minimum
    density requirements of the clique.

    Args:
      includedRaters: Set of raters to use to initialize a clique
      raterRatings: DF containing ratings from all raters with 5 or more rating collisions

    Returns:
      Set of raters and tweets that meet density criteria.
    """
    index = _index if _index is not None else _CliqueRatingsIndex(raterRatings)
    includedRaters = set(includedRaters)
    includedIdx = {index.rater_to_idx[r] for r in includedRaters if r in index.rater_to_idx}

    action_counts = np.zeros(index.num_actions, dtype=np.int32)
    for r_idx in includedIdx:
      s = int(index.rater_indptr[r_idx])
      e = int(index.rater_indptr[r_idx + 1])
      np.add.at(action_counts, index.rater_actions[s:e], 1)

    includedMask = np.zeros(index.num_raters, dtype=bool)
    for r_idx in includedIdx:
      includedMask[r_idx] = True

    includedTweets: Set = set()
    # Expand cliques 1 rater at a time, checking to see if density thresholds are satisfied after expansion
    for _ in range(self._maxCliqueSize):
      cur_size = len(includedRaters)
      min_count = max(
        cur_size * self._noteInclusionThreshold,
        min(cur_size, self._minInclusionRatings),
      )
      group_actions = np.flatnonzero(action_counts >= min_count)
      includedTweets = set(index.idx_to_tweet[np.unique(index.action_to_tweet[group_actions])])

      if len(group_actions) == 0:
        return includedRaters, includedTweets

      # Find the rater not in the group that most aligned with the group rating events.
      # Count distinct tweets per excluded rater over actions in group_actions.
      pair_chunks: List[np.ndarray] = []
      for a_id in group_actions:
        a_s = int(index.action_indptr[a_id])
        a_e = int(index.action_indptr[a_id + 1])
        a_raters = index.action_raters[a_s:a_e]
        excl = a_raters[~includedMask[a_raters]]
        if len(excl) > 0:
          t_code = np.int64(index.action_to_tweet[a_id])
          pair_chunks.append((excl.astype(np.int64) << np.int64(32)) | t_code)

      if not pair_chunks:
        return includedRaters, includedTweets

      rt_pairs = pair_chunks[0] if len(pair_chunks) == 1 else np.concatenate(pair_chunks)
      unique_rt = np.unique(rt_pairs)
      cand_raters = (unique_rt >> np.int64(32)).astype(np.int32)
      cand_counts = np.bincount(cand_raters)
      best_idx = int(np.argmax(cand_counts))
      candidate = index.idx_to_rater[best_idx]

      # Tentatively add candidate and check tweet count + per-rater density thresholds.
      cand_s = int(index.rater_indptr[best_idx])
      cand_e = int(index.rater_indptr[best_idx + 1])
      cand_actions = index.rater_actions[cand_s:cand_e]
      np.add.at(action_counts, cand_actions, 1)

      new_size = cur_size + 1
      new_min_count = max(
        new_size * self._noteInclusionThreshold,
        min(new_size, self._minInclusionRatings),
      )
      new_group_actions = np.flatnonzero(action_counts >= new_min_count)
      satisfiedTweets = int(len(np.unique(index.action_to_tweet[new_group_actions])))

      if satisfiedTweets < self._minCliqueTweets:
        np.add.at(action_counts, cand_actions, -1)
        return includedRaters, includedTweets

      # Calculate how many raters in candidateRaters with >= 1 matching rating are below threshold.
      min_rater_tweets = self._raterInclusionThreshold * satisfiedTweets
      ratersBelowThreshold = 0
      for r_idx in includedIdx | {best_idx}:
        rs = int(index.rater_indptr[r_idx])
        re = int(index.rater_indptr[r_idx + 1])
        r_acts = index.rater_actions[rs:re]
        matched = r_acts[action_counts[r_acts] >= new_min_count]
        if len(matched) == 0:
          continue
        n_tweets = len(np.unique(index.action_to_tweet[matched]))
        if n_tweets < min_rater_tweets:
          ratersBelowThreshold += 1
          break

      if ratersBelowThreshold == 0:
        includedRaters.add(candidate)
        includedIdx.add(best_idx)
        includedMask[best_idx] = True
      else:
        np.add.at(action_counts, cand_actions, -1)
        return includedRaters, includedTweets

    return includedRaters, includedTweets

  def _build_clusters(
    self,
    raterPairCounts: pd.DataFrame,
    raterPairRatings: pd.DataFrame,
  ):
    """Identify disjoint quasi-cliques using a greedy clustering approach.

    Args:
      raterPairCounts: DF containing counts of how often pairs of raters colide.
      raterPairRatings: All ratings from raters with >= 5 collisions with another rater
    """
    cliques: List[Tuple[Set, Set]] = []
    # Attempt to cluster every rater with at least minRaterPairCount collisions
    logger.info(f"orig raterPairCounts: {len(raterPairCounts)}")
    raterPairCounts = raterPairCounts[raterPairCounts["count"] > self._minRaterPairCount]
    logger.info(f"pruned raterPairCounts: {len(raterPairCounts)}")
    if len(raterPairCounts) == 0:
      return cliques

    # Sort once descending and build the ratings index once for all clique expansions.
    sortedPairs = raterPairCounts.sort_values("count", ascending=False, kind="mergesort")
    leftArr = sortedPairs["left"].to_numpy()
    rightArr = sortedPairs["right"].to_numpy()
    ratingsIndex = _CliqueRatingsIndex(raterPairRatings)

    removedRaters: Set = set()
    n_pairs = len(leftArr)
    for idx in range(n_pairs):
      leftRater = leftArr[idx]
      rightRater = rightArr[idx]
      if leftRater in removedRaters or rightRater in removedRaters:
        continue
      cliqueRaters, cliquePosts = self._grow_clique(
        {leftRater, rightRater}, raterPairRatings, _index=ratingsIndex
      )
      removedRaters.update(cliqueRaters)
      # Augment results if clique is large enough
      if len(cliqueRaters) >= self._minCliqueRaters:
        logger.info(f"Adding clique  (raters={len(cliqueRaters)}, tweets={len(cliquePosts)}).")
        cliques.append((cliqueRaters, cliquePosts))
      else:
        logger.info(f"Skipping clique  (raters={len(cliqueRaters)}, tweets={len(cliquePosts)}).")
    # Order from largest to smallest and return
    cliques.sort(key=lambda clique: len(clique[0]))
    return cliques

  def get_quasi_cliques(
    self,
    notes: pd.DataFrame,
    ratings: pd.DataFrame,
  ) -> pd.DataFrame:
    """Obtain quasi-cliques in the rating graph.

    Each clique is defined by a list of raters and posts, and must meet minimum
    size and density requirements with respect to the number of raters, number of
    posts and minium density of ratings connecting the raters and posts.
    """
    # Obtain quasi-cliques
    raterPairCounts, raterPairRatings = self._get_pair_counts(ratings, notes, self._recencyCutoff)
    quasiCliques = self._build_clusters(raterPairCounts, raterPairRatings)
    # Convert to data frame
    cliqueIds = []
    raterIds = []
    for i, (raters, _) in enumerate(quasiCliques):
      for rater in raters:
        cliqueIds.append((i + 1))  # To align with PSS, by convention clique IDs begin at 1
        raterIds.append(rater)
    return pd.DataFrame(
      {
        c.raterParticipantIdKey: raterIds,
        c.quasiCliqueValueKey: cliqueIds,
      }
    )
