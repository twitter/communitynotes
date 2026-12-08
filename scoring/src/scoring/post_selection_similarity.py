from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import sys
from typing import Callable, Dict, Iterator, List, Tuple, TypeVar

from . import constants as c

import numpy as np
import pandas as pd


logger = logging.getLogger("birdwatch.post_selection_similarity")
logger.setLevel(logging.INFO)

_ID_MASK = (1 << 32) - 1
_T = TypeVar("_T")


def _unique_counts_packed(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
  """Sort a 1D uint64 array in-place and return ``(unique_keys, int32_counts)``."""
  if len(arr) == 0:
    return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.int32)
  arr.sort()
  change = np.empty(len(arr), dtype=bool)
  change[0] = True
  change[1:] = arr[1:] != arr[:-1]
  starts = np.flatnonzero(change)
  keys = arr[starts]
  counts = np.diff(np.append(starts, len(arr))).astype(np.int32)
  return keys, counts


def _merge_sorted_counts(
  keys_a: np.ndarray,
  counts_a: np.ndarray,
  keys_b: np.ndarray,
  counts_b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
  """Merge two strictly increasing ``(keys, counts)`` arrays by summing duplicate keys."""
  if len(keys_a) == 0:
    return keys_b, counts_b
  if len(keys_b) == 0:
    return keys_a, counts_a
  all_keys = np.concatenate((keys_a, keys_b))
  all_counts = np.concatenate((counts_a, counts_b))
  # Both halves are already sorted, so timsort/mergesort merges in O(n) time.
  order = np.argsort(all_keys, kind="mergesort")
  sorted_keys = all_keys[order]
  sorted_counts = all_counts[order]
  del all_keys, all_counts, order
  change = np.empty(len(sorted_keys), dtype=bool)
  change[0] = True
  change[1:] = sorted_keys[1:] != sorted_keys[:-1]
  starts = np.flatnonzero(change)
  del change
  merged_keys = sorted_keys[starts]
  merged_counts = np.add.reduceat(sorted_counts, starts, dtype=np.int32)
  return merged_keys, merged_counts


class _ShardedPairCounter:
  """Accumulates packed int64 pair keys into hash-partitioned sorted arrays.

  Stores each shard as sorted unique ``int64`` keys paired with ``int32`` counts
  (~12 bytes/unique pair) rather than a single Python ``dict`` of boxed ints
  (~165 bytes/entry). Buffers are compacted geometrically so memory stays
  bounded and NumPy sort/merge kernels release the GIL across shards.
  """

  def __init__(
    self,
    num_shards: int = 64,
    batch_size: int = 16_000_000,
    min_compact_size: int = 4_000_000,
    max_workers: int = 8,
  ):
    assert num_shards >= 1 and (num_shards & (num_shards - 1)) == 0
    self._num_shards = num_shards
    self._shard_mask = np.uint64(num_shards - 1)
    self._batch_size = batch_size
    self._min_compact_size = min_compact_size
    self._max_workers = max(1, min(max_workers, num_shards))
    self._pending: List[np.ndarray] = []
    self._pending_len = 0
    self._acc_keys: List[np.ndarray] = [np.empty(0, dtype=np.uint64) for _ in range(num_shards)]
    self._acc_counts: List[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(num_shards)]
    self._shard_bufs: List[List[np.ndarray]] = [[] for _ in range(num_shards)]
    self._shard_buf_lens: List[int] = [0] * num_shards

  def add(self, pairs: np.ndarray) -> None:
    if len(pairs) == 0:
      return
    self._pending.append(pairs)
    self._pending_len += len(pairs)
    if self._pending_len >= self._batch_size:
      self._flush_pending()

  def _compact_shard(self, shard: int) -> None:
    bufs = self._shard_bufs[shard]
    if not bufs:
      return
    raw = bufs[0].copy() if len(bufs) == 1 else np.concatenate(bufs)
    bufs.clear()
    self._shard_buf_lens[shard] = 0
    new_keys, new_counts = _unique_counts_packed(raw)
    del raw
    self._acc_keys[shard], self._acc_counts[shard] = _merge_sorted_counts(
      self._acc_keys[shard], self._acc_counts[shard], new_keys, new_counts
    )

  def _append_to_shard(self, shard: int, chunk: np.ndarray) -> None:
    if len(chunk) == 0:
      return
    self._shard_bufs[shard].append(chunk)
    self._shard_buf_lens[shard] += len(chunk)
    threshold = max(self._min_compact_size, len(self._acc_keys[shard]) // 2)
    if self._shard_buf_lens[shard] >= threshold:
      self._compact_shard(shard)

  def _flush_pending(self) -> None:
    if not self._pending:
      return
    batch = self._pending[0] if len(self._pending) == 1 else np.concatenate(self._pending)
    self._pending.clear()
    self._pending_len = 0
    if self._num_shards == 1:
      self._append_to_shard(0, batch)
      return
    shards = (((batch >> np.uint64(32)) ^ batch) & self._shard_mask).astype(np.int32)
    counts = np.bincount(shards, minlength=self._num_shards)
    order = np.argsort(shards, kind="quicksort")
    sorted_batch = batch[order]
    del batch, shards, order
    offsets = np.cumsum(counts)
    start = 0
    for s in range(self._num_shards):
      end = int(offsets[s])
      if end > start:
        # Copy each slice so sorted_batch can be freed immediately after scattering.
        self._append_to_shard(s, sorted_batch[start:end].copy())
      start = end

  def _finalize_shard(self, shard: int) -> Tuple[np.ndarray, np.ndarray]:
    self._compact_shard(shard)
    keys = self._acc_keys[shard]
    counts = self._acc_counts[shard]
    self._acc_keys[shard] = np.empty(0, dtype=np.uint64)
    self._acc_counts[shard] = np.empty(0, dtype=np.int32)
    return keys, counts

  def map_shards(self, fn: Callable[[np.ndarray, np.ndarray], _T]) -> List[_T]:
    """Finalize all shards and apply ``fn(keys, counts)`` to each shard."""
    self._flush_pending()
    if self._num_shards == 1 or self._max_workers == 1:
      return [fn(*self._finalize_shard(s)) for s in range(self._num_shards)]

    def _run_shard(s: int) -> _T:
      keys, counts = self._finalize_shard(s)
      return fn(keys, counts)

    with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
      return list(executor.map(_run_shard, range(self._num_shards)))


def _min_co_ratings_for_thresholds(
  N: int,
  minRaterTotal: int,
  pmiPseudocounts: int,
  minSimPseudocounts: int,
  smoothedNpmiThreshold: float,
  minimumRatingProportionThreshold: float,
) -> int:
  """Conservative analytical lower bound on co-ratings needed to pass either threshold."""
  if (
    N <= 1
    or minRaterTotal < 1
    or smoothedNpmiThreshold <= 0
    or minimumRatingProportionThreshold <= 0
    or pmiPseudocounts < 0
    or minSimPseudocounts < 0
  ):
    return 1

  min_c_minsim = math.ceil(
    minimumRatingProportionThreshold * (minRaterTotal + minSimPseudocounts) - 1e-9
  )

  log_denom_min = 2.0 * math.log(minRaterTotal + pmiPseudocounts)
  rhs = (log_denom_min - (1.0 - smoothedNpmiThreshold) * math.log(N)) / (
    1.0 + smoothedNpmiThreshold
  )
  if rhs > 50.0:
    min_c_npmi = N
  else:
    min_c_npmi = min(N, math.ceil(math.exp(rhs) - 1e-9))

  return max(1, min(min_c_minsim, min_c_npmi))


def _sort_ratings_by_tweet_note_time(
  ratings: pd.DataFrame,
  pack_raters: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Sort ratings once by ``(tweetId, noteId, createdAtMillis)`` as flat arrays."""
  tweet_codes = pd.factorize(ratings[c.tweetIdKey], sort=False)[0].astype(np.int64, copy=False)
  note_col = ratings[c.noteIdKey]
  if pd.api.types.is_integer_dtype(note_col):
    note_ids = note_col.to_numpy(dtype=np.int64, copy=False)
  else:
    note_ids = pd.factorize(note_col, sort=False)[0].astype(np.int64, copy=False)
  times = ratings[c.createdAtMillisKey].to_numpy(dtype=np.int64, copy=False)
  if pack_raters:
    raters = ratings[c.raterParticipantIdKey].to_numpy(dtype=np.int64, copy=False)
  else:
    raters = ratings[c.raterParticipantIdKey].to_numpy(copy=False)
  order = np.lexsort((times, note_ids, tweet_codes))
  return tweet_codes[order], note_ids[order], times[order], raters[order]


def _iter_note_window_pairs(
  raters: np.ndarray,
  times: np.ndarray,
  windowMillis: int,
  has_duplicate_raters: bool,
  max_chunk_pairs: int = 2_000_000,
) -> Iterator[np.ndarray]:
  """Yield packed int64 pairs within ``windowMillis`` for one time-sorted note slice."""
  n = len(raters)
  if n <= 1:
    return
  window_ends = np.searchsorted(times, times + windowMillis, side="right")
  counts = window_ends - np.arange(n, dtype=np.int64) - 1
  cum = np.cumsum(counts, dtype=np.int64)
  total = int(cum[-1])
  if total == 0:
    return

  start_j = 0
  base_cum = 0
  while start_j < n:
    if total - base_cum <= max_chunk_pairs:
      end_j = n
    else:
      end_j = int(np.searchsorted(cum, base_cum + max_chunk_pairs, side="right"))
      if end_j <= start_j:
        end_j = start_j + 1
    sub_counts = counts[start_j:end_j]
    sub_total = int(cum[end_j - 1] - base_cum)
    if sub_total > 0:
      j_idx = np.repeat(np.arange(start_j, end_j, dtype=np.int64), sub_counts)
      sub_cum = np.cumsum(sub_counts, dtype=np.int64)
      group_starts = np.repeat(sub_cum - sub_counts, sub_counts)
      i_idx = j_idx + 1 + (np.arange(sub_total, dtype=np.int64) - group_starts)
      a = raters[j_idx]
      b = raters[i_idx]
      if has_duplicate_raters:
        mask = a != b
        a = a[mask]
        b = b[mask]
      if len(a) > 0:
        lo = np.minimum(a, b).astype(np.uint64, copy=False)
        hi = np.maximum(a, b).astype(np.uint64, copy=False)
        yield (lo << np.uint64(32)) | hi
    base_cum = int(cum[end_j - 1])
    start_j = end_j


def _emit_packed_pairs_to_counter(
  ratings: pd.DataFrame,
  windowMillis: int,
  counter: _ShardedPairCounter,
) -> None:
  """Generate per-tweet deduplicated packed int64 pairs and feed them into ``counter``."""
  if len(ratings) <= 1:
    return

  tweet_codes, note_ids, times, raters = _sort_ratings_by_tweet_note_time(ratings, pack_raters=True)
  n_rows = len(raters)

  tweet_change = np.empty(n_rows + 1, dtype=bool)
  tweet_change[0] = True
  tweet_change[1:n_rows] = tweet_codes[1:] != tweet_codes[:-1]
  tweet_change[n_rows] = True
  tweet_bounds = np.flatnonzero(tweet_change)

  note_change = tweet_change.copy()
  note_change[1:n_rows] |= note_ids[1:] != note_ids[:-1]
  note_bounds = np.flatnonzero(note_change)
  del tweet_codes, note_ids, tweet_change, note_change

  small_pairs: List[int] = []
  max_small_buf = 1_000_000
  max_tweet_raw = 16_000_000

  note_ptr = 0
  n_notes = len(note_bounds) - 1
  n_tweets = len(tweet_bounds) - 1

  for t_idx in range(n_tweets):
    t_start = int(tweet_bounds[t_idx])
    t_end = int(tweet_bounds[t_idx + 1])

    # Advance note_ptr to cover all notes in [t_start, t_end).
    t_note_start = note_ptr
    while note_ptr < n_notes and int(note_bounds[note_ptr]) < t_end:
      note_ptr += 1
    t_note_end = note_ptr

    if t_end - t_start <= 1:
      continue

    if t_note_end - t_note_start == 1:
      # Single-note tweet.
      n = t_end - t_start
      if n == 2:
        if int(times[t_start + 1]) - int(times[t_start]) <= windowMillis:
          a = int(raters[t_start])
          b = int(raters[t_start + 1])
          if a != b:
            small_pairs.append((a << 32) | b if a < b else (b << 32) | a)
            if len(small_pairs) >= max_small_buf:
              counter.add(np.array(small_pairs, dtype=np.uint64))
              small_pairs.clear()
        continue

      r = raters[t_start:t_end]
      t = times[t_start:t_end]
      r_sorted = np.sort(r)
      has_dups = bool(np.any(r_sorted[1:] == r_sorted[:-1]))
      if not has_dups:
        # All raters on this single-note tweet are distinct, so every (j, i) pair is unique.
        for chunk in _iter_note_window_pairs(r, t, windowMillis, has_duplicate_raters=False):
          counter.add(chunk)
      else:
        tweet_chunks: List[np.ndarray] = []
        tweet_raw_len = 0
        for chunk in _iter_note_window_pairs(r, t, windowMillis, has_duplicate_raters=True):
          tweet_chunks.append(chunk)
          tweet_raw_len += len(chunk)
          if tweet_raw_len >= max_tweet_raw:
            deduped = np.unique(np.concatenate(tweet_chunks))
            tweet_chunks = [deduped]
            tweet_raw_len = len(deduped)
        if tweet_chunks:
          combined = tweet_chunks[0] if len(tweet_chunks) == 1 else np.concatenate(tweet_chunks)
          counter.add(np.unique(combined))
    else:
      # Multi-note tweet: deduplicate pairs across all notes on this tweet.
      tweet_chunks = []
      tweet_raw_len = 0
      for ni in range(t_note_start, t_note_end):
        ns = int(note_bounds[ni])
        ne = int(note_bounds[ni + 1])
        if ne - ns <= 1:
          continue
        r = raters[ns:ne]
        t = times[ns:ne]
        for chunk in _iter_note_window_pairs(r, t, windowMillis, has_duplicate_raters=True):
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


def _compute_filtered_pair_counts_packed(
  ratings: pd.DataFrame,
  windowMillis: int,
  raterTotalsDict: Dict,
  N: int,
  pmiPseudocounts: int,
  minSimPseudocounts: int,
  smoothedNpmiThreshold: float,
  minimumRatingProportionThreshold: float,
) -> Dict[int, Tuple[float, float]]:
  """Count packed int64 pairs and filter by PMI / minSim without building a giant Python dict."""
  if len(ratings) <= 1 or not raterTotalsDict:
    return {}

  num_shards = 64 if len(ratings) >= 500_000 else 1
  max_workers = min(8, os.cpu_count() or 1)
  counter = _ShardedPairCounter(num_shards=num_shards, max_workers=max_workers)

  with c.time_block("Compute pair counts dict"):
    _emit_packed_pairs_to_counter(ratings, windowMillis, counter)

  min_rater_total = min(raterTotalsDict.values())
  min_co_ratings = _min_co_ratings_for_thresholds(
    N=N,
    minRaterTotal=min_rater_total,
    pmiPseudocounts=pmiPseudocounts,
    minSimPseudocounts=minSimPseudocounts,
    smoothedNpmiThreshold=smoothedNpmiThreshold,
    minimumRatingProportionThreshold=minimumRatingProportionThreshold,
  )

  # Build fast vectorized lookup for raterTotalsDict.
  max_rater_id = max(raterTotalsDict.keys())
  use_dense_lookup = max_rater_id <= 20_000_000
  if use_dense_lookup:
    dense_totals = np.zeros(max_rater_id + 1, dtype=np.int64)
    for rid, tot in raterTotalsDict.items():
      dense_totals[rid] = tot
    sorted_rids = np.empty(0, dtype=np.int64)
    sorted_tots = np.empty(0, dtype=np.int64)
  else:
    dense_totals = np.empty(0, dtype=np.int64)
    sorted_rids = np.array(sorted(raterTotalsDict.keys()), dtype=np.int64)
    sorted_tots = np.array([raterTotalsDict[rid] for rid in sorted_rids], dtype=np.int64)

  id_mask = np.uint64(_ID_MASK)
  n_float = float(N)

  def _filter_shard(keys: np.ndarray, counts: np.ndarray) -> Dict[int, Tuple[float, float]]:
    if len(keys) == 0:
      return {}
    if min_co_ratings > 1:
      keep_c = counts >= min_co_ratings
      keys = keys[keep_c]
      counts = counts[keep_c]
      if len(keys) == 0:
        return {}

    left = (keys >> np.uint64(32)).astype(np.int64)
    right = (keys & id_mask).astype(np.int64)
    if use_dense_lookup:
      in_bounds = (left <= max_rater_id) & (right <= max_rater_id)
      if not np.all(in_bounds):
        keys = keys[in_bounds]
        counts = counts[in_bounds]
        left = left[in_bounds]
        right = right[in_bounds]
      left_totals = dense_totals[left]
      right_totals = dense_totals[right]
      valid = (left_totals > 0) & (right_totals > 0)
    else:
      l_pos = np.searchsorted(sorted_rids, left)
      r_pos = np.searchsorted(sorted_rids, right)
      valid = (
        (l_pos < len(sorted_rids))
        & (r_pos < len(sorted_rids))
        & (sorted_rids[np.minimum(l_pos, len(sorted_rids) - 1)] == left)
        & (sorted_rids[np.minimum(r_pos, len(sorted_rids) - 1)] == right)
      )
      left_totals = np.where(valid, sorted_tots[np.minimum(l_pos, len(sorted_rids) - 1)], 0)
      right_totals = np.where(valid, sorted_tots[np.minimum(r_pos, len(sorted_rids) - 1)], 0)

    if not np.all(valid):
      keys = keys[valid]
      counts = counts[valid]
      left_totals = left_totals[valid]
      right_totals = right_totals[valid]
      if len(keys) == 0:
        return {}

    co_f = counts.astype(np.float64)
    left_f = left_totals.astype(np.float64)
    right_f = right_totals.astype(np.float64)

    pmi_num = co_f * n_float
    pmi_den = (left_f + pmiPseudocounts) * (right_f + pmiPseudocounts)
    smoothed_pmi = np.log(pmi_num / pmi_den)
    smoothed_npmi = smoothed_pmi / -np.log(co_f / n_float)

    min_total = np.minimum(left_f, right_f)
    min_sim_prop = co_f / (min_total + minSimPseudocounts)

    keep = (smoothed_npmi >= smoothedNpmiThreshold) | (
      min_sim_prop >= minimumRatingProportionThreshold
    )
    if not np.any(keep):
      return {}

    kept_keys = keys[keep].tolist()
    kept_npmi = smoothed_npmi[keep].tolist()
    kept_ms = min_sim_prop[keep].tolist()
    return {k: (npmi, ms) for k, npmi, ms in zip(kept_keys, kept_npmi, kept_ms)}

  with c.time_block("Compute PMI and minSim"):
    shard_results = counter.map_shards(_filter_shard)
    filtered: Dict[int, Tuple[float, float]] = {}
    for shard_dict in shard_results:
      filtered.update(shard_dict)
    return filtered


class PostSelectionSimilarity:
  def __init__(
    self,
    notes: pd.DataFrame,
    ratings: pd.DataFrame,
    pmiRegularization: int = 500,
    smoothedNpmiThreshold: float = 0.55,
    minimumRatingProportionThreshold: float = 0.4,
    minUniquePosts: int = 10,
    minSimPseudocounts: int = 10,
    windowMillis: int = 1000 * 60 * 20,
  ):
    # Compute rater affinity and writer coverage.  Apply thresholds to identify linked pairs.
    helpfulRatings = ratings[ratings[c.helpfulnessLevelKey] == c.helpfulValueTsv]
    self.affinityAndCoverage = self.compute_affinity_and_coverage(helpfulRatings, notes, [1, 5, 20])
    self.suspectPairs = self.get_suspect_pairs(self.affinityAndCoverage)

    # Compute MinSim and NPMI
    self.ratings = _preprocess_ratings(notes, ratings)

    # Compute N and eligible raters before pair counting so raters with fewer
    # than minUniquePosts (whose edges would be unconditionally dropped) never
    # enter the sliding-window pair counter. N stays identical to the unfiltered
    # uniqueRatingsOnTweets length.
    self.uniqueRatingsOnTweets = self.ratings[
      [c.tweetIdKey, c.raterParticipantIdKey]
    ].drop_duplicates()
    raterTotals = self.uniqueRatingsOnTweets[c.raterParticipantIdKey].value_counts()
    raterTotalsDict = {
      index: value for index, value in raterTotals.items() if value >= minUniquePosts
    }
    N = len(self.uniqueRatingsOnTweets)

    eligibleRatings = self.ratings[self.ratings[c.raterParticipantIdKey].isin(raterTotalsDict)]

    if len(eligibleRatings) == 0 or not raterTotalsDict:
      self.pairCountsDict: Dict = {}
    elif _can_pack_rater_ids(eligibleRatings):
      self.pairCountsDict = _compute_filtered_pair_counts_packed(
        ratings=eligibleRatings,
        windowMillis=windowMillis,
        raterTotalsDict=raterTotalsDict,
        N=N,
        pmiPseudocounts=pmiRegularization,
        minSimPseudocounts=minSimPseudocounts,
        smoothedNpmiThreshold=smoothedNpmiThreshold,
        minimumRatingProportionThreshold=minimumRatingProportionThreshold,
      )
    else:
      with c.time_block("Compute pair counts dict"):
        self.pairCountsDict = _get_pair_counts_dict(eligibleRatings, windowMillis=windowMillis)
      self.pairCountsDict = _join_rater_totals_compute_pmi_and_filter_edges_below_threshold(
        pairCountsDict=self.pairCountsDict,
        raterTotalsDict=raterTotalsDict,
        N=N,
        pmiPseudocounts=pmiRegularization,
        minSimPseudocounts=minSimPseudocounts,
        smoothedNpmiThreshold=smoothedNpmiThreshold,
        minimumRatingProportionThreshold=minimumRatingProportionThreshold,
      )

    # Packed pair keys are stored as a single int64 (see _can_pack_rater_ids);
    # downstream consumers (aggregate_into_cliques) expect (left, right) tuples.
    # At this point the dict has been filtered down to pairs that passed
    # PMI/minSim thresholds, so unpacking is cheap.
    if self.pairCountsDict and not isinstance(next(iter(self.pairCountsDict)), tuple):
      pssPairs = [(k >> 32, k & _ID_MASK) for k in self.pairCountsDict.keys()]
    else:
      pssPairs = list(self.pairCountsDict.keys())
    self.suspectPairs = set(self.suspectPairs + pssPairs)

  def _compute_window_affinity_and_coverage(
    self,
    windowRatings: pd.DataFrame,
    writerTotals: pd.DataFrame,
    latencyMins: int,
    minDenom: int,
  ) -> pd.DataFrame:
    raterTotals = (
      windowRatings[c.raterParticipantIdKey]
      .value_counts()
      .to_frame()
      .reset_index(drop=False)
      .rename(columns={"count": f"raterTotal{latencyMins}m"})
    )
    ratingTotals = (
      windowRatings[[c.noteAuthorParticipantIdKey, c.raterParticipantIdKey]]
      .value_counts()
      .reset_index(drop=False)
      .rename(columns={"count": f"pairTotal{latencyMins}m"})
    )
    ratingTotals = ratingTotals.merge(writerTotals, how="left")
    ratingTotals = ratingTotals.merge(raterTotals, how="left")
    # Compute ratios
    ratingTotals[f"raterAffinity{latencyMins}m"] = (
      ratingTotals[f"pairTotal{latencyMins}m"] / ratingTotals[f"raterTotal{latencyMins}m"]
    )
    ratingTotals[f"writerCoverage{latencyMins}m"] = (
      ratingTotals[f"pairTotal{latencyMins}m"] / ratingTotals["writerTotal"]
    )
    ratingTotals.loc[
      ratingTotals[f"raterTotal{latencyMins}m"] < minDenom, f"raterAffinity{latencyMins}m"
    ] = pd.NA
    ratingTotals.loc[
      ratingTotals["writerTotal"] < minDenom, f"writerCoverage{latencyMins}m"
    ] = pd.NA
    return ratingTotals[
      [
        c.noteAuthorParticipantIdKey,
        c.raterParticipantIdKey,
        "writerTotal",
        f"raterTotal{latencyMins}m",
        f"pairTotal{latencyMins}m",
        f"raterAffinity{latencyMins}m",
        f"writerCoverage{latencyMins}m",
      ]
    ].astype(
      {
        f"raterTotal{latencyMins}m": pd.Int64Dtype(),
        f"pairTotal{latencyMins}m": pd.Int64Dtype(),
      }
    )

  # Define helper to get affinity and coverage for a pair over a time window
  def _compute_affinity_and_coverage(self, ratings, notes, latencyMins, minDenom):
    # Identify ratings subset
    ratings = ratings[[c.raterParticipantIdKey, c.noteIdKey, c.createdAtMillisKey]].rename(
      columns={c.createdAtMillisKey: "ratingMillis"}
    )
    notes = notes[[c.noteAuthorParticipantIdKey, c.noteIdKey, c.createdAtMillisKey]].rename(
      columns={c.createdAtMillisKey: "noteMillis"}
    )
    ratings = ratings.merge(notes)
    ratings["latency"] = ratings["ratingMillis"] - ratings["noteMillis"]
    ratings = ratings[ratings["latency"] <= (1000 * 60 * latencyMins)]
    writerTotals = (
      notes[c.noteAuthorParticipantIdKey]
      .value_counts()
      .to_frame()
      .reset_index(drop=False)
      .rename(columns={"count": "writerTotal"})
    )
    return self._compute_window_affinity_and_coverage(ratings, writerTotals, latencyMins, minDenom)

  def compute_affinity_and_coverage(self, ratings, notes, latencyMins, minDenom=10):
    latencyMins = sorted(latencyMins, reverse=True)
    # Merge ratings with notes and compute writerTotals once across all latency windows.
    mergedRatings = ratings[[c.raterParticipantIdKey, c.noteIdKey, c.createdAtMillisKey]].rename(
      columns={c.createdAtMillisKey: "ratingMillis"}
    )
    noteSubset = notes[[c.noteAuthorParticipantIdKey, c.noteIdKey, c.createdAtMillisKey]].rename(
      columns={c.createdAtMillisKey: "noteMillis"}
    )
    mergedRatings = mergedRatings.merge(noteSubset)
    mergedRatings["latency"] = mergedRatings["ratingMillis"] - mergedRatings["noteMillis"]
    mergedRatings = mergedRatings[mergedRatings["latency"] <= (1000 * 60 * latencyMins[0])]
    writerTotals = (
      noteSubset[c.noteAuthorParticipantIdKey]
      .value_counts()
      .to_frame()
      .reset_index(drop=False)
      .rename(columns={"count": "writerTotal"})
    )

    df = self._compute_window_affinity_and_coverage(
      mergedRatings, writerTotals, latencyMins[0], minDenom
    )
    origLen = len(df)
    windowSubset = mergedRatings
    for latency in latencyMins[1:]:
      windowSubset = windowSubset[windowSubset["latency"] <= (1000 * 60 * latency)]
      df = df.merge(
        self._compute_window_affinity_and_coverage(windowSubset, writerTotals, latency, minDenom),
        on=[c.noteAuthorParticipantIdKey, c.raterParticipantIdKey, "writerTotal"],
        how="left",
      )
      assert len(df) == origLen
    cols = [c.noteAuthorParticipantIdKey, c.raterParticipantIdKey, "writerTotal"]
    for latency in sorted(latencyMins):
      cols.extend(
        [
          f"raterTotal{latency}m",
          f"pairTotal{latency}m",
          f"raterAffinity{latency}m",
          f"writerCoverage{latency}m",
        ]
      )
    return df[cols]

  def get_suspect_pairs(self, affinityAndCoverage):
    thresholds = [
      ("writerCoverage1m", 0.2),
      ("writerCoverage5m", 0.3),
      ("writerCoverage20m", 0.4),
      ("raterAffinity1m", 0.2),
      ("raterAffinity5m", 0.45),
      ("raterAffinity20m", 0.7),
    ]
    suspectPairsDF = []
    for col, value in thresholds:
      tmp = affinityAndCoverage[affinityAndCoverage[col] >= value][
        [c.noteAuthorParticipantIdKey, c.raterParticipantIdKey]
      ].copy()
      suspectPairsDF.append(tmp)
    suspectPairsDF = pd.concat(suspectPairsDF)
    suspectPairsDF = suspectPairsDF[
      ~is_excluded_note_author(suspectPairsDF[c.noteAuthorParticipantIdKey])
    ]
    suspectPairs = []
    for author, rater in suspectPairsDF[
      [c.noteAuthorParticipantIdKey, c.raterParticipantIdKey]
    ].values:
      suspectPairs.append(tuple(sorted((author, rater))))
    return suspectPairs

  def get_post_selection_similarity_values(self):
    """
    Returns dataframe with [raterParticipantId, postSelectionSimilarityValue] columns.
    postSelectionSimilarityValue is None by default.
    """
    cliqueToUserMap, userToCliqueMap = aggregate_into_cliques(self.suspectPairs)

    # Convert dict to pandas dataframe
    cliquesDfList = []
    for cliqueId in cliqueToUserMap.keys():
      for userId in cliqueToUserMap[cliqueId]:
        cliquesDfList.append({c.raterParticipantIdKey: userId, c.postSelectionValueKey: cliqueId})
    cliquesDf = pd.DataFrame(
      cliquesDfList, columns=[c.raterParticipantIdKey, c.postSelectionValueKey]
    )
    return cliquesDf


def is_excluded_note_author(authorIds: pd.Series) -> pd.Series:
  """Whether each author id (int or str) is excluded from co-rating algorithms."""
  return authorIds.astype(str).isin(c.noteAuthorIdsExcludedFromCoRatingAlgorithms)


def apply_post_selection_similarity(notes, ratings, postSelectionSimilarityValues):
  """
  Filters out ratings after the first on each note from raters who have high post selection similarity,
  or filters all if the note is authored by a user with the same post selection similarity value.
  """
  inputColumns = ratings.columns.tolist()
  # Summarize input
  logger.info(f"Total ratings prior to applying post selection similarity: {len(ratings)}")
  logger.info(
    f"Total unique ratings before: {len(ratings[[c.noteIdKey, c.raterParticipantIdKey]].drop_duplicates())}"
  )
  pssSummary = (
    postSelectionSimilarityValues[[c.postSelectionValueKey, c.quasiCliqueValueKey]] > 0
  ).sum()
  logger.info(f"Summary of postSelectionSimilarityValues: \n{pssSummary}")
  # Add additional column with bit flagging correlated raters
  correlatedRaters = set(
    postSelectionSimilarityValues[postSelectionSimilarityValues[c.quasiCliqueValueKey] >= 1][
      c.raterParticipantIdKey
    ]
  )
  ratings[c.correlatedRaterKey] = ratings[c.raterParticipantIdKey].isin(correlatedRaters)
  logger.info(
    f"correlatedRater set on {ratings[c.correlatedRaterKey].sum()} ratings from {len(correlatedRaters)} unique raters"
  )
  # Trim correlated raters out of PSS dataframe and remove drop ratings flagged by NPMI/MinSim
  raterGroups = (
    postSelectionSimilarityValues[[c.raterParticipantIdKey, c.postSelectionValueKey]]
    .dropna()
    .drop_duplicates()
    .rename(columns={c.postSelectionValueKey: c.pssRaterGroupKey})
  )
  authorGroups = raterGroups.rename(
    columns={c.raterParticipantIdKey: c.pssNoteAuthorKey, c.pssRaterGroupKey: c.pssAuthorGroupKey}
  )
  noteAuthors = notes[[c.noteIdKey, c.noteAuthorParticipantIdKey]].rename(
    columns={c.noteAuthorParticipantIdKey: c.pssNoteAuthorKey}
  )
  ratingsWithPostSelectionSimilarity = (
    ratings.merge(raterGroups, on=c.raterParticipantIdKey, how="left")
    .merge(noteAuthors, on=c.noteIdKey, how="left")
    .merge(authorGroups, on=c.pssNoteAuthorKey, how="left")
  )
  ratingsWithNoPostSelectionSimilarityValue = ratingsWithPostSelectionSimilarity[
    pd.isna(ratingsWithPostSelectionSimilarity[c.pssRaterGroupKey])
  ]
  ratingsWithPostSelectionSimilarityValue = ratingsWithPostSelectionSimilarity[
    (~pd.isna(ratingsWithPostSelectionSimilarity[c.pssRaterGroupKey]))
    & (
      ratingsWithPostSelectionSimilarity[c.pssRaterGroupKey]
      != ratingsWithPostSelectionSimilarity[c.pssAuthorGroupKey]
    )
  ]
  ratingsWithPostSelectionSimilarityValue.sort_values(
    by=[c.noteIdKey, c.createdAtMillisKey], ascending=True, inplace=True
  )
  ratingsWithPostSelectionSimilarityValue.drop_duplicates(
    subset=[c.noteIdKey, c.pssRaterGroupKey], keep="first", inplace=True
  )

  if len(notes) < c.minNumNotesForProdData:
    return ratings

  ratings = pd.concat(
    [ratingsWithPostSelectionSimilarityValue, ratingsWithNoPostSelectionSimilarityValue], axis=0
  )
  outputColumns = list(dict.fromkeys(inputColumns + [c.correlatedRaterKey]))
  ratings.drop(
    columns=[col for col in ratings.columns if col not in set(outputColumns)],
    inplace=True,
  )
  logger.info(f"Total ratings after to applying post selection similarity: {len(ratings)}")
  logger.info(
    f"Total unique ratings after: {len(ratings[[c.noteIdKey, c.raterParticipantIdKey]].drop_duplicates())}"
  )
  return ratings


def _preprocess_ratings(notes: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
  """
  Preprocess ratings dataframe.
  """
  ratings = notes[[c.noteIdKey, c.tweetIdKey]].merge(
    ratings[[c.raterParticipantIdKey, c.noteIdKey, c.createdAtMillisKey]],
    on=c.noteIdKey,
    how="inner",
  )
  ratings = ratings[(ratings[c.tweetIdKey] != -1) & (ratings[c.tweetIdKey] != "-1")]
  return ratings


def _join_rater_totals_compute_pmi_and_filter_edges_below_threshold(
  pairCountsDict: Dict,
  raterTotalsDict: Dict,
  N: int,
  pmiPseudocounts: int,
  minSimPseudocounts: int,
  smoothedNpmiThreshold: float,
  minimumRatingProportionThreshold: float,
):
  if not pairCountsDict or not raterTotalsDict:
    return {}

  # _get_pair_counts_dict either packs (left, right) into a single int64 key
  # (production path) or uses (left, right) tuples (tests / unpackable IDs).
  # Detect once here so the inner loop stays unconditional.
  use_packed_keys = not isinstance(next(iter(pairCountsDict)), tuple)
  min_co_ratings = _min_co_ratings_for_thresholds(
    N=N,
    minRaterTotal=min(raterTotalsDict.values()),
    pmiPseudocounts=pmiPseudocounts,
    minSimPseudocounts=minSimPseudocounts,
    smoothedNpmiThreshold=smoothedNpmiThreshold,
    minimumRatingProportionThreshold=minimumRatingProportionThreshold,
  )
  filtered_dict: Dict = {}
  log_fn = math.log
  n_float = float(N)

  with c.time_block("Compute PMI and minSim"):
    print(f"Pairs dict used {sys.getsizeof(pairCountsDict) * 1e-9}GB RAM at max")
    for pairKey, coRatings in pairCountsDict.items():
      if type(coRatings) != int:
        # already processed (should only occur when re-running...)
        if use_packed_keys:
          leftRaterId = pairKey >> 32
          rightRaterId = pairKey & _ID_MASK
        else:
          leftRaterId, rightRaterId = pairKey
        if leftRaterId in raterTotalsDict and rightRaterId in raterTotalsDict:
          filtered_dict[pairKey] = coRatings
        continue

      if coRatings < min_co_ratings:
        continue

      if use_packed_keys:
        leftRaterId = pairKey >> 32
        rightRaterId = pairKey & _ID_MASK
      else:
        leftRaterId, rightRaterId = pairKey
      leftTotal = raterTotalsDict.get(leftRaterId)
      if leftTotal is None:
        continue
      rightTotal = raterTotalsDict.get(rightRaterId)
      if rightTotal is None:
        continue

      # PMI
      pmiNumerator = coRatings * n_float
      pmiDenominator = (leftTotal + pmiPseudocounts) * (rightTotal + pmiPseudocounts)
      smoothedPmi = log_fn(pmiNumerator / pmiDenominator)
      co_prob = coRatings / n_float
      if co_prob == 1.0:
        smoothedNpmi = float(np.float64(smoothedPmi) / -np.log(co_prob))
      else:
        smoothedNpmi = smoothedPmi / -log_fn(co_prob)

      # minSim
      minTotal = leftTotal if leftTotal < rightTotal else rightTotal
      minSimRatingProp = coRatings / (minTotal + minSimPseudocounts)

      if (smoothedNpmi >= smoothedNpmiThreshold) or (
        minSimRatingProp >= minimumRatingProportionThreshold
      ):
        filtered_dict[pairKey] = (smoothedNpmi, minSimRatingProp)

  print(
    f"Pairs dict used {sys.getsizeof(filtered_dict) * 1e-9}GB RAM after filtering unneeded pairs"
  )

  return filtered_dict


def aggregate_into_cliques(suspectPairs):
  with c.time_block("Aggregate into cliques by post selection similarity"):
    userToCliqueMap = dict()
    cliqueToUserMap = dict()

    nextNewCliqueId = 1  # start cliqueIdxs from 1

    for sid, tid in suspectPairs:
      if sid in userToCliqueMap:
        if tid in userToCliqueMap:
          # both in map. merge if not same clique
          if userToCliqueMap[sid] != userToCliqueMap[tid]:
            # merge. assign all member's of target clique to source clique.
            # slow way: iterate over all values here.
            # fast way: maintain a reverse map of cliqueToUserMap.
            sourceDestClique = userToCliqueMap[sid]
            oldTargetCliqueToDel = userToCliqueMap[tid]

            oldMembers = cliqueToUserMap.pop(oldTargetCliqueToDel)
            cliqueToUserMap[sourceDestClique].extend(oldMembers)
            for userId in oldMembers:
              userToCliqueMap[userId] = sourceDestClique

        else:
          # source in map; target not. add target to source's clique
          sourceClique = userToCliqueMap[sid]
          userToCliqueMap[tid] = sourceClique
          cliqueToUserMap[sourceClique].append(tid)
      elif tid in userToCliqueMap:
        # target in map; source not. add source to target's clique
        targetClique = userToCliqueMap[tid]
        userToCliqueMap[sid] = targetClique
        cliqueToUserMap[targetClique].append(sid)
      else:
        # new clique
        userToCliqueMap[sid] = nextNewCliqueId
        userToCliqueMap[tid] = nextNewCliqueId
        cliqueToUserMap[nextNewCliqueId] = [sid, tid]
        nextNewCliqueId += 1
  return cliqueToUserMap, userToCliqueMap


def _can_pack_rater_ids(ratings) -> bool:
  """Whether rater IDs can be packed as a single int64 dict key.

  Packing requires non-negative integer IDs strictly less than 2**32 so we can
  encode ``(smaller_id << 32) | larger_id`` without collisions. The upstream
  participant-ID normalization step produces a dense ``int64`` range starting
  at 0 that satisfies this; callers using raw string IDs (e.g. unit tests with
  toy data) fall through to the slower tuple-keyed path.
  """
  rater_col = ratings[c.raterParticipantIdKey]
  if len(rater_col) == 0:
    return False
  if not pd.api.types.is_integer_dtype(rater_col):
    return False
  return int(rater_col.min()) >= 0 and int(rater_col.max()) < (1 << 32)


def _get_pair_counts_dict(ratings, windowMillis):
  """Count co-rating events within a sliding time window, per tweet.

  Pair keys are stored as a single packed Python int rather than a
  ``(left, right)`` tuple when rater IDs are non-negative ints < 2**32:
  ``(smaller_id << 32) | larger_id``. This roughly halves the per-entry memory
  of the dict (which can reach ~10^9 entries at scoring scale) by removing the
  tuple object and the two boxed scalars per pair. When IDs can't be packed
  (string IDs, negative IDs, or IDs >= 2**32), the function falls back to
  tuple-keyed counts. ``_join_rater_totals_...`` and the ``__init__`` caller
  detect which key format was used and unpack on demand.
  """
  if len(ratings) <= 1:
    return {}

  if _can_pack_rater_ids(ratings):
    num_shards = 64 if len(ratings) >= 500_000 else 1
    max_workers = min(8, os.cpu_count() or 1)
    counter = _ShardedPairCounter(num_shards=num_shards, max_workers=max_workers)
    _emit_packed_pairs_to_counter(ratings, windowMillis, counter)
    pair_counts: Dict = {}
    for keys, counts in counter.map_shards(lambda k, cnt: (k, cnt)):
      for k, cnt in zip(keys.tolist(), counts.tolist()):
        pair_counts[k] = cnt
    return pair_counts

  # Fallback path: IDs are strings or don't fit in 32 bits, so dict keys
  # are ``(left, right)`` tuples. Used by tests with toy string IDs and by
  # any caller that skips upstream participant-ID normalization.
  tweet_codes, note_ids, times_arr, raters_arr = _sort_ratings_by_tweet_note_time(
    ratings, pack_raters=False
  )
  n_rows = len(raters_arr)

  tweet_change = np.empty(n_rows + 1, dtype=bool)
  tweet_change[0] = True
  tweet_change[1:n_rows] = tweet_codes[1:] != tweet_codes[:-1]
  tweet_change[n_rows] = True
  tweet_bounds = np.flatnonzero(tweet_change)

  note_change = tweet_change.copy()
  note_change[1:n_rows] |= note_ids[1:] != note_ids[:-1]
  note_bounds = np.flatnonzero(note_change)

  pair_counts = {}
  note_ptr = 0
  n_notes = len(note_bounds) - 1
  n_tweets = len(tweet_bounds) - 1

  for t_idx in range(n_tweets):
    t_start = int(tweet_bounds[t_idx])
    t_end = int(tweet_bounds[t_idx + 1])
    t_note_start = note_ptr
    while note_ptr < n_notes and int(note_bounds[note_ptr]) < t_end:
      note_ptr += 1
    t_note_end = note_ptr

    if t_end - t_start <= 1:
      continue

    if t_note_end - t_note_start == 1:
      times = times_arr[t_start:t_end].tolist()
      raters = raters_arr[t_start:t_end].tolist()
      n = len(raters)
      unique_raters = len(set(raters)) == n
      if unique_raters:
        window_start = 0
        for i in range(n):
          t_i = times[i]
          while t_i - times[window_start] > windowMillis:
            window_start += 1
          a = raters[i]
          for j in range(window_start, i):
            b = raters[j]
            pair = (a, b) if a < b else (b, a)
            pair_counts[pair] = pair_counts.get(pair, 0) + 1
        continue

    pairs_counted_in_tweet: set = set()
    for ni in range(t_note_start, t_note_end):
      ns = int(note_bounds[ni])
      ne = int(note_bounds[ni + 1])
      if ne - ns <= 1:
        continue
      times = times_arr[ns:ne].tolist()
      raters = raters_arr[ns:ne].tolist()
      n = len(raters)
      window_start = 0
      for i in range(n):
        t_i = times[i]
        while t_i - times[window_start] > windowMillis:
          window_start += 1
        a = raters[i]
        for j in range(window_start, i):
          b = raters[j]
          if a != b:
            pair = (a, b) if a < b else (b, a)
            if pair not in pairs_counted_in_tweet:
              pairs_counted_in_tweet.add(pair)
              pair_counts[pair] = pair_counts.get(pair, 0) + 1

  return pair_counts
