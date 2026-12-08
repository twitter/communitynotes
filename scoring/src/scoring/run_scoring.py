"""This file drives the scoring and user reputation logic for Community Notes.

This file defines "run_scoring" which invokes all Community Notes scoring algorithms,
merges results and computes contribution statistics for users.  run_scoring should be
intergrated into main files for execution in internal and external environments.
"""
import concurrent.futures
import contextlib
import copy
import gc
import io
from itertools import chain
import logging
import multiprocessing
from multiprocessing import shared_memory  # type: ignore
import os
import resource
import sys
import tempfile
import time
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

from . import constants as c, contributor_state, note_ratings, note_status_history, scoring_rules
from .constants import FinalScoringArgs, ModelResult, PrescoringArgs, ScoringArgs
from .enums import Scorers, Topics
from .gaussian_core_with_topics_scorer import GaussianCoreWithTopicsScorer
from .gaussian_expansion_scorer import GaussianExpansionScorer
from .gaussian_group_scorer import (
  GaussianCoreGroupScorer,
  GaussianGroupScorer,
  coreGroupScoringGroup,
)
from .gaussian_scorer import (
  GaussianScorer,
  attach_empirical_prior_rater_factors,
  compute_empirical_prior_curves,
  compute_empirical_prior_df,
  select_crnh_notes_for_empirical_prior,
)
from .gaussian_topic_scorer import GaussianTopicScorer
from .matrix_factorization.normalized_loss import NormalizedLossHyperparameters
from .mf_core_scorer import MFCoreScorer
from .mf_core_with_topics_scorer import MFCoreWithTopicsScorer
from .mf_expansion_plus_scorer import MFExpansionPlusScorer
from .mf_expansion_scorer import MFExpansionScorer
from .mf_group_scorer import (
  MFGroupScorer,
  coalesce_group_model_helpfulness_scores,
  coalesce_group_model_scored_notes,
  groupScorerCount,
  groupScorerParalleism,
  nmrGaussGroupScoringGroup,
  nmrScoringGroup,
  nmrTrialScoringGroup,
  trialScoringGroup,
)
from .mf_multi_group_scorer import (
  MFMultiGroupScorer,
  coalesce_multi_group_model_helpfulness_scores,
  coalesce_multi_group_model_scored_notes,
)
from .mf_topic_scorer import MFTopicScorer, coalesce_topic_models
from .pandas_utils import get_df_fingerprint, get_df_info, keep_columns
from .pcrh_model import (
  PCRHModel,
  collect_previous_pcrh_state,
  compute_pcrh_predictions,
  merge_pcrh_results,
  suppress_pcrh_ineligible,
)
from .pflip_plus_model import LABEL as PFLIP_LABEL, PFLIP_PROBA, PFlipPlusModel
from .post_selection_similarity import PostSelectionSimilarity, apply_post_selection_similarity
from .process_data import (
  CommunityNotesDataLoader,
  ensure_int64_participant_ids,
  filter_input_data_for_testing,
  preprocess_data,
)
from .quasi_clique_detection import QuasiCliqueDetection
from .reputation_scorer import ReputationScorer
from .scorer import Scorer
from .scoring_rules import RuleID
from .topic_model import TopicModel

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn


logger = logging.getLogger("birdwatch.run_scoring")
logger.setLevel(logging.INFO)


def _align_participant_id_dtypes_with_notes(
  notes: pd.DataFrame,
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
  prescoringRaterModelOutput: Optional[pd.DataFrame] = None,
) -> None:
  participantIdDtype = (
    np.int64 if pd.api.types.is_integer_dtype(notes[c.noteAuthorParticipantIdKey].dtype) else str
  )
  ratings[c.raterParticipantIdKey] = ratings[c.raterParticipantIdKey].astype(participantIdDtype)
  noteStatusHistory[c.noteAuthorParticipantIdKey] = noteStatusHistory[
    c.noteAuthorParticipantIdKey
  ].astype(participantIdDtype)
  userEnrollment[c.participantIdKey] = userEnrollment[c.participantIdKey].astype(participantIdDtype)
  if prescoringRaterModelOutput is not None:
    prescoringRaterModelOutput[c.raterParticipantIdKey] = prescoringRaterModelOutput[
      c.raterParticipantIdKey
    ].astype(participantIdDtype)


def _get_scorers(
  seed: Optional[int],
  pseudoraters: Optional[bool],
  useStableInitialization: bool = True,
  final: bool = False,
) -> Dict[Scorers, List[Scorer]]:
  """Instantiate all Scorer objects which should be used for note ranking.

  Args:
    seed (int, optional): if not None, base distinct seeds for the first and second MF rounds on this value
    pseudoraters (bool, optional): if True, compute optional pseudorater confidence intervals

  Returns:
    Dict[Scorers, List[Scorer]] containing instantiated Scorer objects for note ranking.
  """
  scorers: Dict[Scorers, List[Scorer]] = dict()
  if final:
    scorers[Scorers.GaussianScorer] = [GaussianScorer(seed=seed, threads=12)]
    scorers[Scorers.GaussianCoreWithTopicsScorer] = [
      GaussianCoreWithTopicsScorer(seed=seed, threads=12)
    ]
    scorers[Scorers.GaussianExpansionScorer] = [GaussianExpansionScorer(seed=seed, threads=12)]
    scorers[Scorers.GaussianGroupScorer] = [
      GaussianGroupScorer(
        includedGroups={nmrGaussGroupScoringGroup},
        groupId=nmrGaussGroupScoringGroup,
        threads=4,
        seed=seed,
        saveIntermediateState=True,
        crhThreshold=0.25,
      ),
      # Core-group Gaussian NMR veto: group 21 ratings only; MFCoreScorer prescoring.
      GaussianCoreGroupScorer(seed=seed, threads=4),
    ]
  scorers[Scorers.MFCoreWithTopicsScorer] = [
    MFCoreWithTopicsScorer(
      seed, pseudoraters, useStableInitialization=useStableInitialization, threads=12
    )
  ]
  scorers[Scorers.MFCoreScorer] = [
    MFCoreScorer(seed, pseudoraters, useStableInitialization=useStableInitialization, threads=12)
  ]
  scorers[Scorers.MFExpansionScorer] = [
    MFExpansionScorer(seed, useStableInitialization=useStableInitialization, threads=12)
  ]
  scorers[Scorers.MFExpansionPlusScorer] = [
    MFExpansionPlusScorer(seed, useStableInitialization=useStableInitialization, threads=12)
  ]
  scorers[Scorers.ReputationScorer] = [
    ReputationScorer(seed, useStableInitialization=useStableInitialization, threads=12)
  ]
  # Note that index 0 is reserved, corresponding to no group assigned, so scoring group
  # numbers begin with index 1.
  scorers[Scorers.MFGroupScorer] = [
    # Scoring Group 13 is currently the largest by far, so total runtime benefits from
    # adding the group scorers in descending order so we start work on Group 13 first.
    MFGroupScorer(includedGroups={i}, groupId=i, threads=groupScorerParalleism.get(i, 4), seed=seed)
    for i in range(groupScorerCount, 0, -1)
    if i != trialScoringGroup
  ]
  scorers[Scorers.MFGroupScorer].append(
    MFGroupScorer(
      includedGroups={trialScoringGroup},
      groupId=trialScoringGroup,
      threads=groupScorerParalleism.get(trialScoringGroup, 4),
      seed=seed,
      noteInterceptLambda=0.03 * 30,
      userInterceptLambda=0.03 * 5,
      globalInterceptLambda=0.03 * 5,
      noteFactorLambda=0.03 / 3,
      userFactorLambda=0.03 / 4,
      diamondLambda=0.03 * 25,
      normalizedLossHyperparameters=NormalizedLossHyperparameters(
        globalSignNorm=True, noteSignAlpha=None, noteNormExp=0, raterNormExp=-0.25
      ),
      maxFinalMFTrainError=0.16,
      groupThreshold=0.51,
      minMeanNoteScore=-0.01,
      crhThreshold=0.15,
      crnhThresholdIntercept=-0.01,
      crnhThresholdNoteFactorMultiplier=0,
      crnhThresholdNMIntercept=-0.02,
      crhThresholdNoHighVol=0.12,
      crhThresholdNoCorrelated=0.12,
      lowDiligenceThreshold=1000,
      factorThreshold=0.4,
      multiplyPenaltyByHarassmentScore=False,
      minimumHarassmentScoreToPenalize=2.5,
      tagConsensusHarassmentHelpfulRatingPenalty=10,
      tagFilterPercentile=90,
      incorrectFilterThreshold=1.5,
    )
  )
  scorers[Scorers.MFGroupScorer].append(
    MFGroupScorer(
      includedGroups={nmrScoringGroup},
      strictInclusion=True,
      groupThreshold=0.8,
      groupId=nmrScoringGroup,
      threads=groupScorerParalleism.get(nmrScoringGroup, 4),
      seed=seed,
    )
  )
  scorers[Scorers.MFGroupScorer].append(
    MFGroupScorer(
      includedGroups={nmrTrialScoringGroup},
      groupId=nmrTrialScoringGroup,
      threads=groupScorerParalleism.get(nmrTrialScoringGroup, 4),
      seed=seed,
      noteInterceptLambda=0.03 * 5,
      userInterceptLambda=0.03,
      globalInterceptLambda=0,
      noteFactorLambda=0.03,
      userFactorLambda=0.03,
      crhThreshold=0.2,
      crhThresholdNoHighVol=0.18,
      crhThresholdNoCorrelated=0.18,
      groupThreshold=0.51,
    )
  )
  if not final:
    scorers[Scorers.MFGroupScorer].append(
      MFGroupScorer(
        includedGroups={nmrGaussGroupScoringGroup},
        groupId=nmrGaussGroupScoringGroup,
        threads=groupScorerParalleism.get(nmrGaussGroupScoringGroup, 4),
        seed=seed,
        saveIntermediateState=True,
        noteInterceptLambda=0.03 * 3,
        userInterceptLambda=0.03,
        globalInterceptLambda=0,
        noteFactorLambda=0.03,
        userFactorLambda=0.03,
        crhThreshold=0.25,
      )
    )
  topicScorers: List[Scorer] = []
  for topic in Topics:
    if topic == Topics.InDimensionTwo:
      if final:
        topicScorers.append(
          GaussianTopicScorer(
            topicName=topic.name,
            seed=seed,
            useGlobalIntercept=False,
            userInterceptLambda=5,
            crhParams=c.GaussianParams(bandwidth=0.05),
            numConfidenceRatings=0,
          )
        )
      else:
        topicScorers.append(
          MFTopicScorer(
            topicName=topic.name,
            seed=seed,
            useGlobalIntercept=False,
            userInterceptLambda=5,
          )
        )
    else:
      topicScorers.append(MFTopicScorer(topicName=topic.name, seed=seed))
  scorers[Scorers.MFTopicScorer] = topicScorers

  scorers[Scorers.MFMultiGroupScorer] = [
    MFMultiGroupScorer(includedGroups={4, 5, 7, 12, 26}, groupId=1, threads=4, seed=seed),
  ]

  return scorers


def _merge_results(
  scoredNotes: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
  modelScoredNotes: pd.DataFrame,
  modelauxiliaryNoteInfo: Optional[pd.DataFrame],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
  """Merges results from a specific model with results from prior models.

  The DFs returned by each model will be (outer) merged and passed through directly to the
  return value of run_scoring.  Column names must be unique in each DF with the exception of
  noteId or raterParticipantId, which are used to conduct the merge.

  Args:
    scoredNotes: pd.DataFrame containing key scoring results
    auxiliaryNoteInfo: pd.DataFrame containing intermediate scoring state
    modelScoredNotes: pd.DataFrame containing scoredNotes result for a particular model
    modelauxiliaryNoteInfo: None or pd.DataFrame containing auxiliaryNoteInfo result for a particular model

  Returns:
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
  """
  # Merge scoredNotes
  assert (set(modelScoredNotes.columns) & set(scoredNotes.columns)) == {
    c.noteIdKey
  }, "column names must be globally unique"
  scoredNotesSize = len(scoredNotes)
  scoredNotes = scoredNotes.merge(modelScoredNotes, on=c.noteIdKey, how="outer")

  assert len(scoredNotes) == scoredNotesSize, "scoredNotes should not expand"

  # Merge auxiliaryNoteInfo
  if modelauxiliaryNoteInfo is not None and len(modelauxiliaryNoteInfo.columns) > 0:
    assert (set(modelauxiliaryNoteInfo.columns) & set(auxiliaryNoteInfo.columns)) == {
      c.noteIdKey
    }, "column names must be globally unique"
    auxiliaryNoteInfoSize = len(auxiliaryNoteInfo)
    auxiliaryNoteInfo = auxiliaryNoteInfo.merge(modelauxiliaryNoteInfo, on=c.noteIdKey, how="outer")
    assert len(auxiliaryNoteInfo) == auxiliaryNoteInfoSize, "auxiliaryNoteInfo should not expand"

  return scoredNotes, auxiliaryNoteInfo


def _load_data_with_data_loader_parallelizable(
  dataLoader: CommunityNotesDataLoader, scoringArgs: ScoringArgs
) -> ScoringArgs:
  """
  Load data from the dataLoader into the scoringArgs object. This function is designed to be run
  in a multiprocessing pool,

  Deprecated: prefer _load_data_from_shared_memory_parallelizable.
  """
  _, ratings, noteStatusHistory, userEnrollment = dataLoader.get_data()

  scoringArgs.ratings = ratings.sort_values(
    [c.highVolumeRaterKey, c.correlatedRaterKey], ascending=True
  )
  scoringArgs.noteStatusHistory = noteStatusHistory
  scoringArgs.userEnrollment = userEnrollment
  if type(scoringArgs) == FinalScoringArgs:
    (
      prescoringNoteModelOutput,
      prescoringRaterParams,
    ) = dataLoader.get_prescoring_model_output()
    scoringArgs.prescoringNoteModelOutput = prescoringNoteModelOutput
    scoringArgs.prescoringRaterModelOutput = prescoringRaterParams
  return scoringArgs


def _load_data_from_shared_memory_parallelizable(
  scoringArgsSharedMemory: c.ScoringArgsSharedMemory, scoringArgs: ScoringArgs
) -> ScoringArgs:
  """
  Load data from shared memory into the scoringArgs object. This function is designed to be run
  in a multiprocessing pool.
  """
  scoringArgs.noteTopics = _get_worker_df(scoringArgsSharedMemory.noteTopics)
  scoringArgs.ratings = _get_worker_df(scoringArgsSharedMemory.ratings)
  scoringArgs.noteStatusHistory = _get_worker_df(scoringArgsSharedMemory.noteStatusHistory)
  scoringArgs.userEnrollment = _get_worker_df(scoringArgsSharedMemory.userEnrollment)

  if type(scoringArgs) == FinalScoringArgs:
    assert type(scoringArgsSharedMemory) == c.FinalScoringArgsSharedMemory
    scoringArgs.prescoringNoteModelOutput = _get_worker_df(
      scoringArgsSharedMemory.prescoringNoteModelOutput
    )
    scoringArgs.prescoringRaterModelOutput = _get_worker_df(
      scoringArgsSharedMemory.prescoringRaterModelOutput
    )
  return scoringArgs


# patch_pandas is needed since we're using 'forkserver' to create new process.
def _run_scorer_in_parallel(
  args,
  scorer: Scorer,
  scoringArgs: ScoringArgs,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  scoringArgsSharedMemory=None,
  special_handler_process_name: Optional[str] = None,
) -> Tuple[ModelResult, float]:
  return _run_scorer_parallelizable(
    scorer, True, scoringArgs, dataLoader, scoringArgsSharedMemory, special_handler_process_name
  )


def _run_scorer_in_series(
  scorer: Scorer,
  scoringArgs: ScoringArgs,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  scoringArgsSharedMemory=None,
) -> Tuple[ModelResult, float]:
  return _run_scorer_parallelizable(scorer, False, scoringArgs, dataLoader, scoringArgsSharedMemory)


def _run_scorer_parallelizable(
  scorer: Scorer,
  runParallel: bool,
  scoringArgs: ScoringArgs,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  scoringArgsSharedMemory=None,
  special_handler_process_name: Optional[str] = None,
) -> Tuple[ModelResult, float]:
  """
  Run scoring (either prescoring or final scoring) for a single scorer.
  This function is designed to be run in a multiprocessing pool, so you can run this function
  for each scorer in parallel.

  We determine whether to run prescoring or final scoring based on the type of scoringArgs
    (PrescoringArgs or FinalScoringArgs).

  If runParallel is False, then we read input dataframes from scoringArgs.

  If runParallel is True, then we ignore the dataframe attributes of scoringArgs, and read
  the input dataframes from shared memory if scoringArgsSharedMemory is not None (preferred),
  or from the dataLoader if scoringArgsSharedMemory is None. However, using the dataLoader to
  re-read the dataframes from disk is much slower than using shared memory and is deprecated.
  """
  # Ensure child processes have consistent log formatting.
  if runParallel:
    try:
      from twitter.logging_config import configure_logging_for_child_process

      configure_logging_for_child_process(special_handler_process_name)
    except ImportError:
      # forkserver children don't inherit the parent's logging config, so without this the
      # public entrypoint silently drops every INFO log emitted by the scorers.
      logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s:[pid %(process)d] %(message)s"
      )
  scorerStartTime = time.perf_counter()

  # Load data if multiprocessing
  if runParallel:
    with c.time_block(f"{scorer.get_name()} run_scorer_parallelizable: Loading data"):
      scoringArgs.remove_large_args_for_multiprocessing()  # Should be redundant
      scoringArgs = copy.deepcopy(scoringArgs)

      if scoringArgsSharedMemory is not None:
        logger.info(
          f"{scorer.get_name()} run_scorer_parallelizable just started in parallel: loading data from shared memory."
        )
        scoringArgs = _load_data_from_shared_memory_parallelizable(
          scoringArgsSharedMemory, scoringArgs
        )
        logger.info(
          f"{scorer.get_name()} run_scorer_parallelizable just finished loading data from shared memory."
        )
      elif dataLoader is not None:
        logger.info(
          f"{scorer.get_name()} run_scorer_parallelizable just started in parallel: loading data with dataLoader."
        )
        scoringArgs = _load_data_with_data_loader_parallelizable(dataLoader, scoringArgs)
      else:
        raise ValueError(
          "Must provide either scoringArgsSharedMemory or dataLoader to run parallel"
        )

  # Run scoring
  scorerStartTime = time.perf_counter()
  if type(scoringArgs) == PrescoringArgs:
    scoringResults = scorer.prescore(scoringArgs, preserveRatings=not runParallel)
  elif type(scoringArgs) == FinalScoringArgs:
    scoringResults = scorer.score_final(scoringArgs)
  else:
    raise ValueError(f"Unknown scoringArgs type: {type(scoringArgs)}")
  scorerEndTime = time.perf_counter()
  if runParallel:
    # Workers are reused across scorers, so peak RSS is the max over every scorer this
    # worker has run so far; current RSS shows what is retained between scorers.
    logger.info(
      f"{scorer.get_name()} finished in {(scorerEndTime - scorerStartTime) / 60:.1f} mins. "
      f"Worker pid {os.getpid()} RSS: {_current_rss_gb():.1f} GB current, {_peak_rss_gb():.1f} GB peak."
    )

  return scoringResults, (scorerEndTime - scorerStartTime)


def _current_rss_gb() -> float:
  """Current resident set size of this process in GB (Linux only; NaN elsewhere)."""
  try:
    with open("/proc/self/statm") as f:
      return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
  except (OSError, ValueError, IndexError):
    return float("nan")


def _peak_rss_gb() -> float:
  """Lifetime peak resident set size of this process in GB."""
  maxRss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  # ru_maxrss is reported in KB on Linux and bytes on macOS.
  return maxRss / (2**30 if sys.platform == "darwin" else 2**20)


def save_df_to_shared_memory(df: pd.DataFrame, shms: List) -> c.SharedMemoryDataframeInfo:
  """
  Intended to be called before beginning multiprocessing: saves the df to shared memory
  and returns the info needed to access it, as well as appends it to the list of shared memory objects
  so it's not garbage collected and can be closed later.
  """
  with io.BytesIO() as buf:
    df.to_parquet(buf, compression="gzip", engine="pyarrow")
    # getbuffer() is a zero-copy view; getvalue() would copy the whole serialized frame.
    with buf.getbuffer() as view:
      size = view.nbytes
      shm = shared_memory.SharedMemory(create=True, size=size)
      shm.buf[:size] = view
  shms.append(shm)  # save the shared memory object so we can close it later
  return c.SharedMemoryDataframeInfo(
    sharedMemoryName=shm.name,
    dataSize=size,
  )


def get_df_from_shared_memory(
  sharedMemoryDfInfo: c.SharedMemoryDataframeInfo,
) -> pd.DataFrame:
  """
  Intended to be called from a process within a multiprocessing pool in parallel.
  Read a dataframe from shared memory and return it.
  """
  existing_shm = shared_memory.SharedMemory(name=sharedMemoryDfInfo.sharedMemoryName)
  size = sharedMemoryDfInfo.dataSize
  with io.BytesIO(existing_shm.buf[:size]) as buf:
    return pd.read_parquet(buf, dtype_backend="pyarrow")


# Rows per record batch in memory-mapped worker inputs: the chunk length pyarrow produces when
# reading the shared memory parquet copy, so Arrow kernels that work chunk by chunk (e.g. float
# sums) see the same chunk boundaries on both paths.
_MEMORY_MAPPED_ROWS_PER_BATCH = 131072


def _arrow_schema_after_parquet_round_trip(table: pa.Table) -> pa.Schema:
  """Schema `table` would come back with from parquet (e.g. dictionary indices widen to int32)."""
  with io.BytesIO() as buf:
    pq.write_table(table.slice(0, 0), buf)
    buf.seek(0)
    return pq.read_schema(buf)


def save_df_to_memory_mapped_file(df: pd.DataFrame, path: str) -> c.MemoryMappedDataframeInfo:
  """
  Alternative to save_df_to_shared_memory: writes the df to `path` as an uncompressed Arrow file
  for get_df_from_memory_mapped_file. Workers map the file instead of each decoding a private
  copy, so they share one copy of the data through the page cache.
  """
  table = pa.Table.from_pandas(df)
  table = table.cast(_arrow_schema_after_parquet_round_trip(table))
  batches = table.to_batches(max_chunksize=_MEMORY_MAPPED_ROWS_PER_BATCH)
  if not batches:
    # A frame without rows comes back from parquet with one empty chunk per column.
    batches = [pa.RecordBatch.from_pylist([], schema=table.schema)]
  with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
    for batch in batches:
      writer.write_batch(batch)
  logger.info(f"Wrote memory-mapped worker input {path}: {os.path.getsize(path) / 2**30:.2f} GB")
  return c.MemoryMappedDataframeInfo(path=path)


def get_df_from_memory_mapped_file(
  memoryMappedDfInfo: c.MemoryMappedDataframeInfo,
) -> pd.DataFrame:
  """
  Intended to be called from a process within a multiprocessing pool in parallel.
  Returns the same frame get_df_from_shared_memory would, backed by the mapped file rather than
  by memory private to this process.
  """
  table = pa.ipc.open_file(pa.memory_map(memoryMappedDfInfo.path, "r")).read_all()
  return table.to_pandas(types_mapper=pd.ArrowDtype)


def _get_worker_df(workerDfInfo: c.WorkerDataframeInfo) -> pd.DataFrame:
  if isinstance(workerDfInfo, c.MemoryMappedDataframeInfo):
    return get_df_from_memory_mapped_file(workerDfInfo)
  return get_df_from_shared_memory(workerDfInfo)


@contextlib.contextmanager
def _worker_input_mmap_dir(args) -> Iterator[Optional[str]]:
  """
  Yields a scratch directory for memory-mapped worker inputs, removed on exit, when
  --workerInputMmapDir is set. Yields None otherwise, in which case inputs go through shared memory.
  """
  parentDir = getattr(args, "workerInputMmapDir", None)
  if not parentDir:
    yield None
    return
  # Absolute, so worker processes resolve the files regardless of their working directory.
  with tempfile.TemporaryDirectory(
    prefix="scoring_worker_inputs_", dir=os.path.abspath(parentDir)
  ) as mmapDir:
    yield mmapDir


def _save_dfs_to_shared_memory(
  scoringArgs: ScoringArgs,
  mmapDir: Optional[str] = None,
) -> Tuple[List[shared_memory.SharedMemory], c.ScoringArgsSharedMemory]:
  """
  Save large dfs for worker processes. Called before beginning multiprocessing.

  Dfs go to shared memory as parquet, or to memory-mapped files under mmapDir when it is set.
  """
  shms: List[shared_memory.SharedMemory] = []

  def save(name: str, df: pd.DataFrame) -> c.WorkerDataframeInfo:
    if mmapDir is not None:
      return save_df_to_memory_mapped_file(df, os.path.join(mmapDir, f"{name}.arrow"))
    return save_df_to_shared_memory(df, shms)

  noteTopics = save("noteTopics", scoringArgs.noteTopics)
  # Order ratings by highVolumeRaterKey so that later we can split ratings
  # to remove ratings from high volume users without having to make a copy.
  # Prune columns before sorting so the sort copies only the kept columns; the multi-key sort is
  # stable, so row order is identical either way.
  sortedRatings = keep_columns(
    scoringArgs.ratings,
    [
      c.noteIdKey,
      c.raterParticipantIdKey,
      c.helpfulNumKey,
      c.helpfulnessLevelKey,
      c.createdAtMillisKey,
      c.highVolumeRaterKey,
      c.correlatedRaterKey,
      c.ratingSourceBucketedKey,
    ]
    + c.notHelpfulTagsTSVOrder
    + c.helpfulTagsTSVOrder,
  ).sort_values([c.highVolumeRaterKey, c.correlatedRaterKey], ascending=True)
  ratings = save("ratings", sortedRatings)
  del sortedRatings
  noteStatusHistory = save("noteStatusHistory", scoringArgs.noteStatusHistory)
  userEnrollment = save("userEnrollment", scoringArgs.userEnrollment)

  if type(scoringArgs) == FinalScoringArgs:
    prescoringNoteModelOutput = save(
      "prescoringNoteModelOutput", scoringArgs.prescoringNoteModelOutput
    )
    prescoringRaterModelOutput = save(
      "prescoringRaterModelOutput", scoringArgs.prescoringRaterModelOutput
    )
    return shms, c.FinalScoringArgsSharedMemory(
      noteTopics,
      ratings,
      noteStatusHistory,
      userEnrollment,
      prescoringNoteModelOutput,
      prescoringRaterModelOutput,
    )
  else:
    return shms, c.PrescoringArgsSharedMemory(
      noteTopics, ratings, noteStatusHistory, userEnrollment
    )


def _run_scorers(
  args,
  scorers: List[Scorer],
  scoringArgs: ScoringArgs,
  runParallel: bool = True,
  maxWorkers: Optional[int] = None,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
) -> List[ModelResult]:
  """Applies all Community Notes models to user ratings and returns merged result.

  Each model must return a scoredNotes DF and may return helpfulnessScores and auxiliaryNoteInfo.
  scoredNotes and auxiliaryNoteInfo will be forced to contain one row per note to guarantee
  that all notes can be assigned a status during meta scoring regardless of whether any
  individual scoring algorithm scored the note.

  Args:
    scorers (List[Scorer]): Instantiated Scorer objects for note ranking.
    noteTopics: DF pairing notes with topics
    ratings (pd.DataFrame): Complete DF containing all ratings after preprocessing.
    noteStatusHistory (pd.DataFrame): one row per note; history of when note had each status
    userEnrollment (pd.DataFrame): The enrollment state for each contributor

  Returns:
    List[ModelResult]
  """
  # Apply scoring algorithms
  overallStartTime = time.perf_counter()

  if runParallel:
    # Discover the SpecialHandler process name so child processes can create local
    # FileHandlers whose output will be aggregated by SpecialHandler.close().
    special_handler_process_name = None
    try:
      from twitter.data_util import SpecialHandler as _SH

      for h in logging.getLogger("birdwatch").handlers:
        if isinstance(h, _SH):
          special_handler_process_name = h.processName
          break
    except ImportError:
      pass

    with _worker_input_mmap_dir(args) as mmapDir, concurrent.futures.ProcessPoolExecutor(
      mp_context=multiprocessing.get_context("forkserver"),
      max_workers=maxWorkers,
    ) as executor:
      shms, scoringArgsSharedMemory = _save_dfs_to_shared_memory(scoringArgs, mmapDir)
      logger.info(f"Starting parallel scorer execution with {len(scorers)} scorers.")
      # Pass mostly-empty scoringArgs: the data is too large to be copied in-memory to
      # each process, so must be re-loaded from disk by every scorer's dataLoader.
      scoringArgs.remove_large_args_for_multiprocessing()
      futures = [
        executor.submit(
          _run_scorer_in_parallel,
          args=args,
          scorer=scorer,
          scoringArgs=copy.deepcopy(scoringArgs),
          dataLoader=dataLoader,
          scoringArgsSharedMemory=copy.deepcopy(scoringArgsSharedMemory),
          special_handler_process_name=special_handler_process_name,
        )
        for scorer in scorers
      ]
      modelResultsAndTimes = [f.result() for f in futures]
      logger.info("Got model results from all scorers.")

      for i, shm in enumerate(shms):
        logger.info(f"Closing shared memory segment {i}/{len(shms)}")
        shm.close()
        logger.info(f"Unlinking shared memory segment {i}/{len(shms)}")
        shm.unlink()
      logger.info("All shared memory segments cleaned up")
  else:
    # The serial path needs explicit sorting to satisfy an assertion in mf_base_scorer.
    # In parallel mode, this is handled implicitly during shared memory setup.
    scoringArgs.ratings = scoringArgs.ratings.sort_values(
      [c.highVolumeRaterKey, c.correlatedRaterKey], ascending=True
    )
    modelResultsAndTimes = [
      _run_scorer_in_series(
        scorer=scorer,
        scoringArgs=scoringArgs,
      )
      for scorer in scorers
    ]

  modelResultsTuple, scorerTimesTuple = zip(*modelResultsAndTimes)

  overallTime = time.perf_counter() - overallStartTime
  logger.info(
    f"""----
    Completed individual scorers. Ran in parallel: {runParallel}.  Succeeded in {overallTime:.2f} seconds. 
    Individual scorers: (name, runtime): {list(zip(
      [scorer.get_name() for scorer in scorers],
      ['{:.2f}'.format(t/60.0) + " mins" for t in scorerTimesTuple]
    ))}
    ----"""
  )
  return list(modelResultsTuple)


def combine_prescorer_scorer_results(
  modelResults: List[ModelResult],
) -> Tuple[pd.DataFrame, pd.DataFrame, c.PrescoringMetaOutput]:
  """
  Returns dfs with original columns plus an extra scorer name column.
  """
  assert isinstance(modelResults[0], ModelResult)

  prescoringNoteModelOutputList = []
  raterParamsUnfilteredMultiScorersList = []
  prescoringMetaOutput = c.PrescoringMetaOutput(metaScorerOutput={})

  for modelResult in modelResults:
    if modelResult.scoredNotes is not None:
      modelResult.scoredNotes[c.scorerNameKey] = modelResult.scorerName
      prescoringNoteModelOutputList.append(modelResult.scoredNotes)

    if modelResult.helpfulnessScores is not None:
      modelResult.helpfulnessScores[c.scorerNameKey] = modelResult.scorerName
      raterParamsUnfilteredMultiScorersList.append(modelResult.helpfulnessScores)

    if modelResult.metaScores is not None and modelResult.scorerName is not None:
      prescoringMetaOutput.metaScorerOutput[modelResult.scorerName] = modelResult.metaScores

  prescoringNoteModelOutput = pd.concat(prescoringNoteModelOutputList)
  # BUG: The type error for this concat operation shows a mix of Int64 and float64 values in
  # some columns, suggesting that an input may be emtpy.  The type error is preceeded by this
  # warning from Pandas, which also points to an empty input:
  #   FutureWarning: The behavior of DataFrame concatenation with empty or all-NA entries is
  #   deprecated. In a future version, this will no longer exclude empty or all-NA columns
  #   when determining the result dtypes. To retain the old behavior, exclude the relevant
  #   entries before the concat operation.
  # All columns below except incorrectTagRatingsMadeByRater and raterParticipantId show a mix
  # of float64/float32 and object.  incorrectTagRatingsMadeByRater mixes Int64/Int8 and object,
  # and raterParticipantId mixes Int64 and object.
  raterParamsUnfilteredMultiScorers = pd.concat(
    raterParamsUnfilteredMultiScorersList,
  )
  return (
    prescoringNoteModelOutput[c.prescoringNoteModelOutputTSVColumns],
    raterParamsUnfilteredMultiScorers[c.prescoringRaterModelOutputTSVColumns],
    prescoringMetaOutput,
  )


def combine_final_scorer_results(
  modelResultsFromEachScorer: List[ModelResult],
  noteStatusHistory: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
  """
  Returns:
    Tuple[pd.DataFrame, pd.DataFrame]:
      scoredNotes pd.DataFrame: one row per note contained note scores and parameters.
      auxiliaryNoteInfo pd.DataFrame: one row per note containing supplemental values used in scoring.
  """
  # Initialize return data frames.
  scoredNotes = noteStatusHistory[[c.noteIdKey]].drop_duplicates()
  auxiliaryNoteInfo = noteStatusHistory[[c.noteIdKey]].drop_duplicates()

  # Merge the results
  for modelResult in modelResultsFromEachScorer:
    scoredNotes, auxiliaryNoteInfo = _merge_results(
      scoredNotes,
      auxiliaryNoteInfo,
      modelResult.scoredNotes,
      modelResult.auxiliaryNoteInfo,
    )

  scoredNotes = coalesce_group_model_scored_notes(scoredNotes)
  scoredNotes = coalesce_multi_group_model_scored_notes(scoredNotes)
  scoredNotes = coalesce_topic_models(scoredNotes)
  return scoredNotes, auxiliaryNoteInfo


def convert_prescoring_rater_model_output_to_coalesced_helpfulness_scores(
  prescoringRaterModelOutput: pd.DataFrame,
  userEnrollment: pd.DataFrame,
):
  # Join modeling groups from enrollment
  prescoringRaterModelOutput = prescoringRaterModelOutput.merge(
    userEnrollment[[c.participantIdKey, c.modelingGroupKey]],
    left_on=c.raterParticipantIdKey,
    right_on=c.participantIdKey,
    how="left",
  )

  helpfulnessScores = prescoringRaterModelOutput[
    [
      c.raterParticipantIdKey,
    ]
  ].drop_duplicates()

  scorersEnumDict = _get_scorers(seed=None, pseudoraters=None)
  scorers = chain(*scorersEnumDict.values())
  # Index rows by scorer once instead of scanning the full (rater x scorer) frame per scorer.
  outputByScorerName = prescoringRaterModelOutput.groupby(
    c.scorerNameKey, sort=False, observed=True
  )
  rowsByScorerName = outputByScorerName.indices
  for scorer in scorers:
    scorerName = scorer.get_name()
    if scorerName not in rowsByScorerName:
      continue

    scorerOutputInternalNames = outputByScorerName.get_group(scorerName)
    scorerOutputExternalNames = scorerOutputInternalNames.rename(
      columns=scorer._get_user_col_mapping()
    )
    if isinstance(scorer, MFGroupScorer):
      scorerOutputExternalNames[scorer._modelingGroupKey] = scorer._groupId
      # Raters may appear in multiple groups due to authorship -- filter out rows not from this group
      scorerOutputExternalNames = scorerOutputExternalNames[
        scorerOutputExternalNames[c.modelingGroupKey].isin(scorer._includedGroups)
      ]

    finalCols = scorer.get_helpfulness_scores_cols()
    if c.raterParticipantIdKey not in finalCols:
      finalCols.append(c.raterParticipantIdKey)
    scorerOutputExternalNames = scorerOutputExternalNames[finalCols]

    if isinstance(scorer, MFGroupScorer):
      helpfulnessScores = helpfulnessScores.merge(
        scorerOutputExternalNames,
        on=c.raterParticipantIdKey,
        how="outer",
      )
    else:
      helpfulnessScores = helpfulnessScores.merge(
        scorerOutputExternalNames, on=c.raterParticipantIdKey, how="outer"
      )

  return helpfulnessScores


def meta_score(
  scorers: Dict[Scorers, List[Scorer]],
  scoredNotes: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  enabledScorers: Optional[Set[Scorers]],
  enableNmrDueToMinStableCrhTime: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
  """Determine final note status based on individual scoring results.

  This function applies logic merging the results of individual scorers to determine
  the final rating status of each note.  As part of determining the final rating status,
  we also apply scoring logic which exists independent of individual scorers (specifically
  note tag assignment and status locking).

  Args:
    scoredNotes: pd.DataFrame containing all scored note results.
    auxiliaryNoteInfo: pd.DataFrame containing tag aggregates
    noteStatusHistory: pd.DataFrame containing {noteId, lockedStatus, timestampMillisOfNmrDueToMinStableCrhTime} for all notes
    enabledScorers: if not None, set of which scorers should be instantiated and enabled

  Returns:
    Tuple[pd.DataFrame, pd.DataFrame]:
      scoredNotesCols pd.DataFrame: one row per note contained note scores and parameters.
      auxiliaryNoteInfoCols pd.DataFrame: one row per note containing adjusted and ratio tag values
  """
  # Temporarily merge helpfulness tag aggregates into scoredNotes so we can run InsufficientExplanation
  with c.time_block("Post-scorers: Meta Score: Setup"):
    assert len(scoredNotes) == len(auxiliaryNoteInfo)
    scoredNotes = scoredNotes.merge(
      auxiliaryNoteInfo[
        [
          c.noteIdKey,
          c.currentLabelKey,
          c.coreNegFactorPopulationSampledRatingCountKey,
          c.corePosFactorPopulationSampledRatingCountKey,
        ]
        + c.helpfulTagsTSVOrder
        + c.notHelpfulTagsTSVOrder
      ],
      on=c.noteIdKey,
    )
    scoredNotes = scoredNotes.merge(
      noteStatusHistory[
        [
          c.noteIdKey,
          c.timestampMillisOfNmrDueToMinStableCrhTimeKey,
          c.firstNonNMRLabelKey,
        ]
      ],
      on=c.noteIdKey,
    )
    assert len(scoredNotes) == len(auxiliaryNoteInfo)
    rules: List[scoring_rules.ScoringRule] = [
      scoring_rules.DefaultRule(RuleID.META_INITIAL_NMR, set(), c.needsMoreRatings)
    ]
    # Only attach meta-scoring rules for models which actually run.
    if enabledScorers is None or Scorers.MFExpansionPlusScorer in enabledScorers:
      # The MFExpansionPlusScorer should score a disjoint set of notes from MFExpansionScorer
      # and MFCoreScorer because it should score notes by EXPANSION_PLUS writers and should be
      # the only model to score notes by EXPANSION_PLUS writers.  This ordering is safe, where if
      # there is any bug and a note is scored by MFExpansionPlusScorer and another scorer, then
      # MFExpansionPlusScorer will have the lowest priority.
      rules.append(
        scoring_rules.ApplyModelResult(
          RuleID.EXPANSION_PLUS_MODEL,
          {RuleID.META_INITIAL_NMR},
          c.expansionPlusRatingStatusKey,
        )
      )
    if enabledScorers is None or Scorers.MFExpansionScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyModelResult(
          RuleID.EXPANSION_MODEL,
          {RuleID.META_INITIAL_NMR},
          c.expansionRatingStatusKey,
        )
      )
    # Gaussian Expansion runs after MF Expansion and *before* Core so that Core's
    # ApplyModelResult overwrites it whenever Core scores a note — the same
    # ordering that prevents MF Expansion from leaving decidedBy on Core-scored notes.
    if enabledScorers is None or Scorers.GaussianExpansionScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyCoverageModelResult(
          RuleID.GAUSSIAN_EXPANSION_MODEL,
          {RuleID.META_INITIAL_NMR},
          c.gaussianExpansionRatingStatusKey,
          checkFirmReject=True,
          crnhCoverage=True,
        )
      )
    if enabledScorers is None or Scorers.MFCoreWithTopicsScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyModelResult(
          RuleID.CORE_WITH_TOPICS_MODEL,
          {RuleID.META_INITIAL_NMR},
          c.coreWithTopicsRatingStatusKey,
        )
      )
    if enabledScorers is None or Scorers.MFCoreScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyModelResult(
          RuleID.CORE_MODEL,
          {RuleID.META_INITIAL_NMR},
          c.coreRatingStatusKey,
        )
      )

    if enabledScorers is None or Scorers.MFMultiGroupScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyModelResult(
          RuleID["MULTI_GROUP_MODEL_1"],
          {RuleID.CORE_MODEL},
          c.multiGroupRatingStatusKey,
          checkFirmReject=True,
          filterColumnPairs=[(c.modelingMultiGroupKey, 1)],
        )
      )
    if enabledScorers is None or Scorers.MFGroupScorer in enabledScorers:
      # TODO: modify this code to work when MFExpansionScorer is disabled by the system test
      assert len(scorers[Scorers.MFCoreScorer]) == 1
      assert len(scorers[Scorers.MFExpansionScorer]) == 1
      coreScorer = scorers[Scorers.MFCoreScorer][0]
      assert isinstance(coreScorer, MFCoreScorer)
      expansionScorer = scorers[Scorers.MFExpansionScorer][0]
      assert isinstance(expansionScorer, MFExpansionScorer)
      coreCrhThreshold = coreScorer.get_crh_threshold()
      expansionCrhThreshold = expansionScorer.get_crh_threshold()
      # consecutive group scorers
      for i in range(1, groupScorerCount + 1):
        if i != trialScoringGroup:
          rules.append(
            scoring_rules.ApplyGroupModelResult(
              RuleID[f"GROUP_MODEL_{i}"],
              {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
              i,
              coreCrhThreshold,
              expansionCrhThreshold,
            )
          )
        else:
          rules.append(
            scoring_rules.ApplyGroupModelResult(
              RuleID[f"GROUP_MODEL_{i}"],
              {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
              i,
              None,
              None,
              minSafeguardThreshold=0.25,
            )
          )
      rules.append(
        scoring_rules.ApplyGroupModelResult(
          RuleID[f"GROUP_MODEL_{nmrScoringGroup}"],
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          nmrScoringGroup,
          None,
          None,
          minSafeguardThreshold=0.25,
        )
      )
      # nmr group scorer
      rules.append(
        scoring_rules.ApplyNMRGroupModelResult(
          RuleID[f"GROUP_MODEL_{nmrScoringGroup}_NMR"],
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          nmrScoringGroup,
        )
      )
      # group 18 scorers
      # rules.append(
      #   scoring_rules.ApplyGroupModelResult(
      #     RuleID[f"GROUP_MODEL_{nmrTrialScoringGroup}"],
      #     {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
      #     nmrTrialScoringGroup,
      #     None,
      #     None,
      #     minSafeguardThreshold=0.25,
      #   )
      # )
      rules.append(
        scoring_rules.ApplyNMRGroupModelResult(
          RuleID[f"GROUP_MODEL_{nmrTrialScoringGroup}_NMR"],
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          nmrTrialScoringGroup,
        )
      )
    if enabledScorers is None or Scorers.GaussianGroupScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyNMRGroupModelResult(
          RuleID[f"GROUP_MODEL_{nmrGaussGroupScoringGroup}_NMR"],
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          nmrGaussGroupScoringGroup,
        )
      )
    if enabledScorers is None or Scorers.GaussianScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyCoverageModelResult(
          RuleID.GAUSSIAN_MODEL,
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          c.gaussianRatingStatusKey,
          checkFirmReject=True,
          crnhCoverage=True,
        )
      )
    if enabledScorers is None or Scorers.GaussianCoreWithTopicsScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyCoverageModelResult(
          RuleID.GAUSSIAN_CORE_WITH_TOPICS_MODEL,
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          c.gaussianCoreWithTopicsRatingStatusKey,
          checkFirmReject=True,
          crnhCoverage=True,
        )
      )
    # Core-group (21) Gaussian NMR veto: listed after GAUSSIAN_MODEL and
    # GAUSSIAN_CORE_WITH_TOPICS_MODEL so it can demote CRH promoted by either Gaussian
    # scorer when the group-21 model disagrees.
    if enabledScorers is None or Scorers.GaussianGroupScorer in enabledScorers:
      rules.append(
        scoring_rules.ApplyNMRGroupModelResult(
          RuleID[f"GROUP_MODEL_{coreGroupScoringGroup}_NMR"],
          {RuleID.EXPANSION_MODEL, RuleID.CORE_MODEL},
          coreGroupScoringGroup,
        )
      )
    if enabledScorers is None or Scorers.MFTopicScorer in enabledScorers:
      for topic in Topics:
        if topic == Topics.Unassigned:
          continue
        elif topic == Topics.InDimensionTwo:
          rules.append(
            scoring_rules.ApplyTopicModelResult(
              RuleID[f"TOPIC_MODEL_{topic.value}"],
              {
                RuleID.EXPANSION_PLUS_MODEL,
                RuleID.EXPANSION_MODEL,
                RuleID.CORE_MODEL,
                RuleID.GAUSSIAN_MODEL,
              },
              topic,
              topicNMRInterceptThreshold=0.51,
              topicNMRFactorThreshold=1.0,
            )
          )
        else:
          rules.append(
            scoring_rules.ApplyTopicModelResult(
              RuleID[f"TOPIC_MODEL_{topic.value}"],
              {
                RuleID.EXPANSION_PLUS_MODEL,
                RuleID.EXPANSION_MODEL,
                RuleID.CORE_MODEL,
                RuleID.GAUSSIAN_MODEL,
              },
              topic,
            )
          )

    rules.append(
      scoring_rules.PopulationSampledIntercept(
        RuleID.POPULATION_SAMPLED_INTERCEPT,
        {RuleID.CORE_MODEL},
        c.needsMoreRatings,
        minPopulationSampledRatings=8,
        maxNoteInterceptThreshold=0.30,
        divergenceThreshold=0.15,
        minPerSignPopulationSampledRatings=2,
      )
    )

    if enableNmrDueToMinStableCrhTime:
      rules.append(
        scoring_rules.NmrDueToMinStableCrhTime(
          RuleID.NMR_DUE_TO_MIN_STABLE_CRH_TIME,
          {RuleID.CORE_MODEL, RuleID.GAUSSIAN_MODEL},
        )
      )

    rules.extend(
      [
        scoring_rules.ScoringDriftGuard(
          RuleID.SCORING_DRIFT_GUARD, {RuleID.CORE_MODEL}, noteStatusHistory
        ),
        # TODO: The rule below both sets tags for notes which are CRH / CRNH and unsets status for
        # any notes which are CRH / CRNH but don't have enough ratings to assign two tags.  The later
        # behavior can lead to unsetting locked status.  We should refactor this code to (1) remove
        # the behavior which unsets status (instead tags will be assigned on a best effort basis) and
        # (2) set tags in logic which is not run as a ScoringRule (since ScoringRules function to
        # update note status).
        scoring_rules.InsufficientExplanation(
          RuleID.INSUFFICIENT_EXPLANATION,
          {RuleID.CORE_MODEL},
          c.needsMoreRatings,
          c.minRatingsToGetTag,
          c.minTagsNeededForStatus,
        ),
      ]
    )
    scoredNotes[c.firstTagKey] = np.nan
    scoredNotes[c.secondTagKey] = np.nan

  with c.time_block("Post-scorers: Meta Score: Apply Scoring Rules"):
    scoringResult = scoring_rules.apply_scoring_rules(
      scoredNotes,
      rules,
      c.finalRatingStatusKey,
      c.metaScorerActiveRulesKey,
      decidedByColumn=c.decidedByKey,
    )
    if not enableNmrDueToMinStableCrhTime:
      scoringResult[c.updatedTimestampMillisOfNmrDueToMinStableCrhTimeKey] = np.nan
      scoringResult[c.preStabilizationRatingStatusKey] = np.nan
    # Validate that nothing that was a FIRM_REJECT or CRNH from Core or Expansion is rated CRH
    coreRejects = scoringResult[c.coreRatingStatusKey].isin(
      {c.firmReject, c.currentlyRatedNotHelpful}
    )
    expansionRejects = scoringResult[c.expansionRatingStatusKey].isin(
      {c.firmReject, c.currentlyRatedNotHelpful}
    )
    blockedRows = coreRejects | (scoringResult[c.coreRatingStatusKey].isna() & expansionRejects)
    crhRows = scoringResult[c.finalRatingStatusKey] == c.currentlyRatedHelpful
    logger.info("Summary of blocked and CRH rows:")
    # TODO: validate that these are all due to ScoringDriftGuard and change to an assert
    logger.info(
      scoringResult[blockedRows & crhRows][c.metaScorerActiveRulesKey].value_counts(dropna=False)
    )
    logger.info(scoringResult[blockedRows & crhRows][c.decidedByKey].value_counts(dropna=False))
  with c.time_block("Post-scorers: Meta Score: Preparing Return Values"):
    scoredNotesCols = scoringResult[
      [
        c.noteIdKey,
        c.finalRatingStatusKey,
        c.metaScorerActiveRulesKey,
        c.firstTagKey,
        c.secondTagKey,
        c.decidedByKey,
        c.updatedTimestampMillisOfNmrDueToMinStableCrhTimeKey,
      ]
    ]
    auxiliaryNoteInfoCols = scoringResult[
      [
        c.noteIdKey,
        c.currentlyRatedHelpfulBoolKey,
        c.currentlyRatedNotHelpfulBoolKey,
        c.awaitingMoreRatingsBoolKey,
        c.unlockedRatingStatusKey,
        c.preStabilizationRatingStatusKey,
      ]
    ]
  return scoredNotesCols, auxiliaryNoteInfoCols


def _compute_note_stats(
  ratings: pd.DataFrame, noteStatusHistory: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
  """Generates DFs containing aggregate / global properties for each note.

  This function computes note aggregates over ratings and merges in selected fields
  from noteStatusHistory.  This function runs independent of individual scorers and
  augments the results of individual scorers because individual scorer may elect to
  consider only a subset of notes or ratings.  Computing on all available data after
  scorers have run guarantees completeness over all Community Notes data.

  Args:
    ratings: pd.DataFrame continaing *all* ratings on *all* notes from *all* users.
    noteStatusHistory: pd.DataFrame containing complete noteStatusHistory for all notes.

  Returns:
    Tuple[pd.DataFrame, pd.DataFrame]:
      scoredNotesCols pd.DataFrame: one row per note contained note scores and parameters.
      auxiliaryNoteInfoCols pd.DataFrame: one row per note containing adjusted and ratio tag values
  """
  noteStats = note_ratings.compute_note_stats(ratings, noteStatusHistory)
  scoredNotesCols = noteStats[
    [c.noteIdKey, c.classificationKey, c.createdAtMillisKey, c.numRatingsKey]
  ]
  auxiliaryNoteInfoCols = noteStats[
    [
      c.noteIdKey,
      c.noteAuthorParticipantIdKey,
      c.createdAtMillisKey,
      c.numRatingsLast28DaysKey,
      c.currentLabelKey,
      c.numPopulationSampledRatingsKey,
    ]
    + (c.helpfulTagsTSVOrder + c.notHelpfulTagsTSVOrder)
  ]
  return scoredNotesCols, auxiliaryNoteInfoCols


def _compute_past_n_days_stats(
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  nDays: int,
  onlyIncludeNotesWithStatusOrEnoughRatings: bool,
  crhCountColumn: str,
  crnhCountColumn: str,
  nmrCountColumn: str,
) -> pd.DataFrame:
  """Helper function to compute past n days' CRH, CRNH and NMR totals.

  Only notes written in the last n days count, and if
  onlyIncludeNotesWithStatusOrEnoughRatings is True, a note must either
  have status or at least 10 ratings to count towards the totals.
  """
  cutoff = noteStatusHistory[c.createdAtMillisKey].max() - (1000 * 60 * 60 * 24 * nDays)
  # Purge notes that are too old
  recentStats = (
    noteStatusHistory[noteStatusHistory[c.createdAtMillisKey] > cutoff][
      [c.noteIdKey, c.noteAuthorParticipantIdKey, c.currentLabelKey]
    ]
    .rename(columns={c.noteAuthorParticipantIdKey: c.raterParticipantIdKey})
    .copy()
  )
  if onlyIncludeNotesWithStatusOrEnoughRatings:
    # Purge notes that either lack status or too few ratings
    ratingTotals = ratings[c.noteIdKey].value_counts().to_frame().reset_index(drop=False)
    recentStats = recentStats.merge(
      ratingTotals, how="inner", on=c.noteIdKey
    )  # Implicitly drop notes with 0 ratings
    recentStats = recentStats[
      (recentStats["count"] >= 10)
      | (recentStats[c.currentLabelKey].isin({c.currentlyRatedHelpful, c.currentlyRatedNotHelpful}))
    ].drop(columns=[c.noteIdKey, "count"])
  else:
    recentStats = recentStats.drop(columns=[c.noteIdKey])
  # Compute totals
  recentStats[crhCountColumn] = recentStats[c.currentLabelKey] == c.currentlyRatedHelpful
  recentStats[crnhCountColumn] = recentStats[c.currentLabelKey] == c.currentlyRatedNotHelpful
  recentStats[nmrCountColumn] = recentStats[c.currentLabelKey] == c.needsMoreRatings
  recentStats = (
    recentStats.drop(columns=[c.currentLabelKey])
    .groupby(c.raterParticipantIdKey)
    .sum()
    .reset_index(drop=False)
  )
  return recentStats


def _compute_past_n_days_rating_counts(
  ratings: pd.DataFrame,
  nDays: int,
  countColumn: str,
) -> pd.DataFrame:
  """Helper function to compute the number of ratings made in the past n days."""
  cutoff = ratings[c.createdAtMillisKey].max() - (1000 * 60 * 60 * 24 * nDays)
  return (
    ratings[ratings[c.createdAtMillisKey] > cutoff]
    .groupby(c.raterParticipantIdKey)
    .size()
    .to_frame(countColumn)
    .reset_index(drop=False)
  )


def _compute_helpfulness_scores(
  ratings: pd.DataFrame,
  scoredNotes: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
  helpfulnessScores: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
) -> pd.DataFrame:
  """Computes usage statistics for Community Notes contributors.

  This function takes as input scoredNotes and auxiliaryNoteInfo (which represent the scoring
  results and associated statistics), helpfulnessScores (which contains any contributor metrics
  exported as a side effect of note scoring), ratings (which contains raw data about direct user
  contributions) along with noteStatusHistory (used to determine when notes were first assigned
  status) and userEnrollment (used to determine writing ability for users).

  See documentation below for additional information about contributor scores:
  https://twitter.github.io/communitynotes/contributor-scores/.

  Args:
      ratings (pd.DataFrame): preprocessed ratings
      scoredNotes (pd.DataFrame): notes with scores returned by MF scoring algorithm
      auxiliaryNoteInfo (pd.DataFrame): additional fields generated during note scoring
      helpfulnessScores (pd.DataFrame): BasicReputation scores for all raters
      noteStatusHistory (pd.DataFrame): one row per note; history of when note had each status
      userEnrollment (pd.DataFrame): The enrollment state for each contributor

  Returns:
      helpfulnessScores pd.DataFrame: one row per user containing a column for each helpfulness score.
  """
  with c.time_block("Meta Helpfulness Scorers: Setup"):
    # Generate a unified view of note scoring information for computing contributor stats
    assert len(scoredNotes) == len(auxiliaryNoteInfo), "notes in both note inputs must match"

    scoredNotesWithStats = scoredNotes.merge(
      # noteId and timestamp are the only common fields, and should always be equal.
      auxiliaryNoteInfo,
      on=[c.noteIdKey, c.createdAtMillisKey],
      how="inner",
    )[
      [
        c.noteIdKey,
        c.finalRatingStatusKey,
        c.coreNoteInterceptKey,
        c.currentlyRatedHelpfulBoolKey,
        c.currentlyRatedNotHelpfulBoolKey,
        c.awaitingMoreRatingsBoolKey,
        c.createdAtMillisKey,
        c.noteAuthorParticipantIdKey,
        c.numRatingsKey,
        c.numRatingsLast28DaysKey,
      ]
    ]
    assert len(scoredNotesWithStats) == len(scoredNotes)
    # Ensure boolean columns are bool dtype for downstream boolean operations.
    # After TSV round-trip these may be int8[pyarrow] which doesn't support | operator.
    for col in [
      c.currentlyRatedHelpfulBoolKey,
      c.currentlyRatedNotHelpfulBoolKey,
      c.awaitingMoreRatingsBoolKey,
    ]:
      scoredNotesWithStats[col] = scoredNotesWithStats[col].astype(bool)

  with c.time_block("Meta Helpfulness Scores: Visible Rating Counts"):
    # Rating-level counts are shared by the contributor scores and contributor state below, and
    # require several passes over all ratings, so compute them once.
    visibleRatingCounts = contributor_state.get_visible_rating_counts(
      scoredNotesWithStats,
      ratings,
      noteStatusHistory,
    )
  with c.time_block("Meta Helpfulness Scores: Contributor Scores"):
    # Return one row per rater with stats including trackrecord identifying note labels.
    contributorScores = contributor_state.get_contributor_scores(
      scoredNotesWithStats,
      ratings,
      noteStatusHistory,
      visibleRatingCounts=visibleRatingCounts,
    )
  with c.time_block("Meta Helpfulness Scorers: Contributor State"):
    contributorState, prevState = contributor_state.get_contributor_state(
      scoredNotesWithStats,
      ratings,
      noteStatusHistory,
      userEnrollment,
      visibleRatingCounts=visibleRatingCounts,
    )
    del visibleRatingCounts

  with c.time_block("Meta Helpfulness Scorers: Combining"):
    # We need to do an outer merge because the contributor can have a state (be a new user)
    # without any notes or ratings.
    contributorScores = contributorScores.merge(
      contributorState[
        [
          c.raterParticipantIdKey,
          c.timestampOfLastStateChange,
          c.enrollmentState,
          c.successfulRatingNeededToEarnIn,
          c.authorTopNotHelpfulTagValues,
          c.isEmergingWriterKey,
          c.numberOfTimesEarnedOutKey,
          c.ratingImpact,
          c.hasCrnhSinceEarnOut,
        ]
      ],
      on=c.raterParticipantIdKey,
      how="outer",
    )
    contributorScores = contributor_state.single_trigger_earn_out(contributorScores)
    contributorScores = contributor_state.calculate_ri_to_earn_in(contributorScores)

    # Consolidates all information on raters / authors.
    helpfulnessScores = helpfulnessScores.merge(
      contributorScores,
      on=c.raterParticipantIdKey,
      how="outer",
    )
    # Pass timestampOfLastEarnOut through to raterModelOutput.
    helpfulnessScores = helpfulnessScores.merge(
      prevState,
      left_on=c.raterParticipantIdKey,
      right_on=c.participantIdKey,
      how="left",
    ).drop(c.participantIdKey, axis=1)

    # For users who did not earn a new enrollmentState, carry over the previous one
    helpfulnessScores[c.enrollmentState] = helpfulnessScores[c.enrollmentState].fillna(
      helpfulnessScores[c.enrollmentState + "_prev"]
    )
    helpfulnessScores.drop(columns=[c.enrollmentState + "_prev"], inplace=True)

    # If field is not set by userEvent or by update script, ok to default to 1
    helpfulnessScores[c.timestampOfLastEarnOut].fillna(1, inplace=True)

  with c.time_block("Computing 14d contributor stats"):
    recentStats = _compute_past_n_days_stats(
      ratings, noteStatusHistory, 14, True, c.crhTotal14dKey, c.crnhTotal14dKey, c.nmrTotal14dKey
    )
    helpfulnessScores = helpfulnessScores.merge(
      recentStats,
      how="left",
      on=c.raterParticipantIdKey,
    )
    helpfulnessScores = helpfulnessScores.fillna(
      {c.crhTotal14dKey: 0.0, c.crnhTotal14dKey: 0.0, c.nmrTotal14dKey: 0.0}
    ).astype(
      {
        c.crhTotal14dKey: pd.Int64Dtype(),
        c.crnhTotal14dKey: pd.Int64Dtype(),
        c.nmrTotal14dKey: pd.Int64Dtype(),
      }
    )
  with c.time_block("Computing 90d contributor stats"):
    recentStats = _compute_past_n_days_stats(
      ratings,
      noteStatusHistory,
      90,
      False,
      c.crhTotal90dKey,
      c.crnhTotal90dKey,
      c.nmrTotal90dKey,
    )
    helpfulnessScores = helpfulnessScores.merge(
      recentStats,
      how="left",
      on=c.raterParticipantIdKey,
    )
    helpfulnessScores = helpfulnessScores.fillna(
      {c.crhTotal90dKey: 0.0, c.crnhTotal90dKey: 0.0, c.nmrTotal90dKey: 0.0}
    ).astype(
      {
        c.crhTotal90dKey: pd.Int64Dtype(),
        c.crnhTotal90dKey: pd.Int64Dtype(),
        c.nmrTotal90dKey: pd.Int64Dtype(),
      }
    )
  with c.time_block("Computing 14d and 90d rating counts"):
    for nDays, countColumn in [(14, c.ratingsMade14dKey), (90, c.ratingsMade90dKey)]:
      helpfulnessScores = helpfulnessScores.merge(
        _compute_past_n_days_rating_counts(ratings, nDays, countColumn),
        how="left",
        on=c.raterParticipantIdKey,
      )
      helpfulnessScores = helpfulnessScores.fillna({countColumn: 0.0}).astype(
        {countColumn: pd.Int64Dtype()}
      )

  return helpfulnessScores


def _add_deprecated_columns(scoredNotes: pd.DataFrame) -> pd.DataFrame:
  """Impute columns which are no longer used but must be maintained in output.

  Args:
    scoredNotes: DataFrame containing note scoring output

  Returns:
    scoredNotes augmented to include deprecated columns filled with dummy values
  """
  for column, columnType in c.deprecatedNoteModelOutputTSVColumnsAndTypes:
    assert column not in scoredNotes.columns
    if columnType == "double[pyarrow]":
      scoredNotes[column] = np.nan
    elif columnType == "string[pyarrow]":
      scoredNotes[column] = ""
    elif columnType == "category":
      scoredNotes[column] = np.nan
    else:
      assert False, f"column type {columnType} unsupported"
  return scoredNotes


def _validate_note_scoring_output(
  scoredNotes: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
  """Guarantee that each dataframe has the expected columns in the correct order.

  Args:
    scoredNotes (pd.DataFrame): notes with scores returned by MF scoring algorithm
    noteStatusHistory (pd.DataFrame): one row per note; history of when note had each status
    auxiliaryNoteInfo (pd.DataFrame): additional fields generated during note scoring

  Returns:
    Input arguments with columns potentially re-ordered.
  """
  assert set(scoredNotes.columns) == set(
    c.noteModelOutputTSVColumns
  ), f"Got {sorted(scoredNotes.columns)}, expected {sorted(c.noteModelOutputTSVColumns)}"
  scoredNotes = scoredNotes[c.noteModelOutputTSVColumns]
  assert set(noteStatusHistory.columns) == set(
    c.noteStatusHistoryTSVColumns
  ), f"Got {sorted(noteStatusHistory.columns)}, expected {sorted(c.noteStatusHistoryTSVColumns)}"
  noteStatusHistory = noteStatusHistory[c.noteStatusHistoryTSVColumns]
  assert set(auxiliaryNoteInfo.columns) == set(
    c.auxiliaryScoredNotesTSVColumns
  ), f"Got {sorted(auxiliaryNoteInfo.columns)}, expected {sorted(c.auxiliaryScoredNotesTSVColumns)}"
  auxiliaryNoteInfo = auxiliaryNoteInfo[c.auxiliaryScoredNotesTSVColumns]
  return (scoredNotes, noteStatusHistory, auxiliaryNoteInfo)


def _validate_contributor_scoring_output(
  helpfulnessScores: pd.DataFrame,
) -> pd.DataFrame:
  assert set(helpfulnessScores.columns) == set(
    c.raterModelOutputTSVColumns
  ), f"Got {sorted(helpfulnessScores.columns)}, expected {sorted(c.raterModelOutputTSVColumns)}"
  helpfulnessScores = helpfulnessScores[c.raterModelOutputTSVColumns]
  return helpfulnessScores


def run_rater_clustering(notes: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
  with c.time_block("Compute Post Selection Similarity"):
    pss = PostSelectionSimilarity(notes, ratings)
    postSelectionSimilarityValues = pss.get_post_selection_similarity_values()
    del pss
    gc.collect()
  with c.time_block("Compute Quasi-Cliques"):
    qcd = QuasiCliqueDetection()
    quasiCliques = qcd.get_quasi_cliques(notes, ratings)
    del qcd
    gc.collect()
  # Return combined dataframe
  return postSelectionSimilarityValues.merge(quasiCliques, how="outer")


def get_rater_clustering_values(prescoringRaterModelOutput: pd.DataFrame) -> pd.DataFrame:
  """Extract the PSS / quasi-clique assignments concatenated onto prescoring rater output.

  The two columns come from an outer merge, so a rater in a PSS group but not in a
  quasi-clique (or vice versa) has NaN in the other column and must be kept.
  """
  return prescoringRaterModelOutput[
    [c.raterParticipantIdKey, c.postSelectionValueKey, c.quasiCliqueValueKey]
  ].dropna(subset=[c.postSelectionValueKey, c.quasiCliqueValueKey], how="all")


def run_prescoring(
  args,
  notes: pd.DataFrame,
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
  postSelectionSimilarityValues: pd.DataFrame,
  seed: Optional[int] = None,
  enabledScorers: Optional[Set[Scorers]] = None,
  runParallel: bool = True,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  useStableInitialization: bool = True,
  pseudoraters: bool = True,
  checkFlips: bool = True,
  enableNmrDueToMinStableCrhTime: bool = True,
  previousRatingCutoffTimestampMillis: Optional[int] = None,
  maxWorkers: Optional[int] = None,
  ratingsHandoff: Optional[List[pd.DataFrame]] = None,
) -> Tuple[
  pd.DataFrame,
  pd.DataFrame,
  sklearn.pipeline.Pipeline,
  PFlipPlusModel,
  PCRHModel,
  c.PrescoringMetaOutput,
  pd.DataFrame,
  pd.DataFrame,
  pd.DataFrame,
]:
  """
  Args:
    ratingsHandoff: alternative to `ratings` (pass ratings=None): a one-element list whose frame
      is popped, so the caller keeps no reference and the unfiltered frame is freed once post
      selection similarity filtering derives its copy. A frame passed directly as an argument
      stays referenced by the caller's frame until this function returns.
  """
  if ratingsHandoff is not None:
    assert ratings is None, "Pass ratings either directly or via ratingsHandoff, not both."
    ratings = ratingsHandoff.pop()
  logger.info("logging environment variables")
  for k, v in os.environ.items():
    print(f"{k}: {v}")
  with c.time_block("Logging Prescoring Inputs Initial RAM usage"):
    logger.info(get_df_info(notes, "notes"))
    logger.info(get_df_info(ratings, "ratings"))
    logger.info(get_df_info(noteStatusHistory, "noteStatusHistory"))
    logger.info(get_df_info(userEnrollment, "userEnrollment"))
  with c.time_block("Note Topic Assignment"):
    topicModel = TopicModel()
    (
      noteTopicClassifierPipe,
      seedLabels,
      conflictedTexts,
    ) = topicModel.train_note_topic_classifier(notes)
    noteTopics = topicModel.get_note_topics(
      notes,
      [noteTopicClassifierPipe],
      [seedLabels],
      conflictedTextSetsForAccuracyEval=[conflictedTexts],
    )

  logger.info(
    f"ratings summary before PSS: {get_df_fingerprint(ratings, [c.noteIdKey, c.raterParticipantIdKey])}"
  )
  with c.time_block("Filter ratings by Post Selection Similarity"):
    logger.info(f"Post Selection Similarity Prescoring: begin with {len(ratings)} ratings.")
    ratings = apply_post_selection_similarity(notes, ratings, postSelectionSimilarityValues)
    logger.info(f"Post Selection Similarity Prescoring: {len(ratings)} ratings remaining.")
  logger.info(
    f"ratings summary after PSS: {get_df_fingerprint(ratings, [c.noteIdKey, c.raterParticipantIdKey])}"
  )

  scorers = _get_scorers(
    seed=seed,
    pseudoraters=False,
    useStableInitialization=useStableInitialization,
  )

  if runParallel:
    ensure_int64_participant_ids(
      [
        (ratings, c.raterParticipantIdKey),
        (noteStatusHistory, c.noteAuthorParticipantIdKey),
        (userEnrollment, c.participantIdKey),
      ]
    )
  with c.time_block("Logging Prescoring Inputs RAM usage before _run_scorers"):
    logger.info(get_df_info(notes, "notes"))
    logger.info(get_df_info(ratings, "ratings"))
    logger.info(get_df_info(noteStatusHistory, "noteStatusHistory"))
    logger.info(get_df_info(userEnrollment, "userEnrollment"))
  prescoringModelResultsFromAllScorers = _run_scorers(
    args,
    scorers=list(chain(*scorers.values())),
    scoringArgs=PrescoringArgs(
      noteTopics=noteTopics,
      ratings=ratings,
      noteStatusHistory=noteStatusHistory,
      userEnrollment=userEnrollment,
    ),
    runParallel=runParallel,
    dataLoader=dataLoader,
    # Restrict parallelism to 6 processes.  Memory usage scales linearly with the number of
    # processes and 6 is enough that the limiting factor continues to be the longest running
    # scorer (i.e. we would not finish faster with >6 worker processes.)
    maxWorkers=maxWorkers or 6,
  )
  (
    prescoringNoteModelOutput,
    prescoringRaterModelOutput,
    prescoringMetaOutput,
  ) = combine_prescorer_scorer_results(prescoringModelResultsFromAllScorers)
  del prescoringModelResultsFromAllScorers
  del scorers
  gc.collect()

  if runParallel:
    logger.info("Aligning participant ID dtypes after parallel prescoring.")
    _align_participant_id_dtypes_with_notes(
      notes, ratings, noteStatusHistory, userEnrollment, prescoringRaterModelOutput
    )
    logger.info("Aligned participant ID dtypes after parallel prescoring.")

  with c.time_block("Logging Prescoring Results RAM usage before fitting post-prescoring models"):
    logger.info(get_df_info(notes, "notes"))
    logger.info(get_df_info(ratings, "ratings"))
    logger.info(get_df_info(noteStatusHistory, "noteStatusHistory"))
    logger.info(get_df_info(userEnrollment, "userEnrollment"))
    logger.info(get_df_info(prescoringNoteModelOutput, "prescoringNoteModelOutput"))
    logger.info(get_df_info(prescoringRaterModelOutput, "prescoringRaterModelOutput"))
  with c.time_block("Logging Prescoring Results RAM usage after parallel scoring"):
    logger.info(get_df_info(notes, "notes"))
    logger.info(get_df_info(ratings, "ratings"))
    logger.info(get_df_info(noteStatusHistory, "noteStatusHistory"))
    logger.info(get_df_info(userEnrollment, "userEnrollment"))
    logger.info(get_df_info(prescoringNoteModelOutput, "prescoringNoteModelOutput"))
    logger.info(get_df_info(prescoringRaterModelOutput, "prescoringRaterModelOutput"))

  prescoringRaterModelOutput = pd.concat(
    [prescoringRaterModelOutput, postSelectionSimilarityValues],
  )
  with c.time_block("Logging Prescoring Results RAM usage (after concatenation)"):
    logger.info(get_df_info(prescoringRaterModelOutput, "prescoringRaterModelOutput"))

  with c.time_block("Fitting pflip model"):
    pflipPlusModel = PFlipPlusModel(seed=seed)
    pflipPlusModel.fit(notes, ratings, noteStatusHistory, prescoringRaterModelOutput)

  with c.time_block("Fitting PCRH model"):
    pcrhModel = PCRHModel(seed=seed)
    pcrhModel.fit(
      notes,
      ratings,
      noteStatusHistory,
      prescoringRaterModelOutput,
      userEnrollment=userEnrollment,
      noteTopics=noteTopics,
    )

  with c.time_block("Computing empirical prior."):
    currentTime = time.time()
    priorNotes = notes[
      notes[c.createdAtMillisKey]
      >= (pd.to_datetime(currentTime, unit="s") - pd.DateOffset(years=1)).value / 1e6
    ]
    logger.info(f"notes in lookback window {len(priorNotes)}")
    # Empirical priors are used only on the CRNH path, so restrict candidates to
    # notes currently scored as CRNH by the model — not notes whose CRNH status
    # comes from ScoringDriftGuard (a locked historical outcome).
    crnhNoteIds = select_crnh_notes_for_empirical_prior(noteStatusHistory)
    priorNotes = priorNotes[priorNotes[c.noteIdKey].isin(crnhNoteIds)]
    logger.info(f"CRNH notes (excluding ScoringDriftGuard) in lookback window {len(priorNotes)}")
    priorRatings = ratings[ratings[c.noteIdKey].isin(priorNotes[c.noteIdKey])]
    ratingCounts = (
      priorRatings[[c.noteIdKey, c.raterParticipantIdKey]].groupby(c.noteIdKey).agg("count")
    )
    logger.info(f"total num notes {ratingCounts.shape[0]}")
    ratingCounts = ratingCounts.loc[
      (ratingCounts[c.raterParticipantIdKey] > 20) & (ratingCounts[c.raterParticipantIdKey] < 100)
    ]
    logger.info(f"notes w correct num ratings {ratingCounts.shape[0]}")
    logger.info(f"num ratings before merge {priorRatings.shape[0]}")
    priorRatings = priorRatings.loc[priorRatings[c.noteIdKey].isin(ratingCounts.index.values)]
    logger.info(f"preprocessing {priorRatings.shape[0]} ratings")
    priorNotes, priorRatings, _ = preprocess_data(priorNotes, priorRatings, noteStatusHistory)
    corePrescoringRaterModelOutput = prescoringRaterModelOutput[
      prescoringRaterModelOutput[c.scorerNameKey] == "MFCoreScorer"
    ]
    priorRatings = priorRatings.merge(corePrescoringRaterModelOutput[[c.raterParticipantIdKey]])
    # Also remove ratings from users with PSS
    priorRatings = apply_post_selection_similarity(
      priorNotes,
      priorRatings,
      get_rater_clustering_values(prescoringRaterModelOutput),
    )
    logger.info(f"recent core ratings for empirical prior {len(priorRatings)}")
    priorRatings[c.raterParticipantIdKey] = priorRatings[c.raterParticipantIdKey].astype(
      prescoringRaterModelOutput[c.raterParticipantIdKey].dtype
    )
    priorRatings = attach_empirical_prior_rater_factors(priorRatings, prescoringRaterModelOutput)
    logger.info(f"empirical prior ratings with MFCoreScorer rater factors {len(priorRatings)}")

    if len(priorRatings) == 0:
      logger.info("No ratings remaining for empirical prior; writing empty empiricalTotals.")
      empiricalTotals = pd.DataFrame()
      empiricalCurves = pd.DataFrame()
    else:
      empiricalTotals = compute_empirical_prior_df(priorRatings)
      candidateRatings = priorRatings[priorRatings[c.noteIdKey].isin(empiricalTotals.index)]
      empiricalCurves = compute_empirical_prior_curves(candidateRatings)
    logger.info(
      f"empirical prior candidate notes: {len(empiricalTotals)}, curves: {len(empiricalCurves)}"
    )

  # Prescoring itself is now done. We will not run final_note_scoring to check note status flips.
  if checkFlips:
    # Rescore a smaller set of notes, since we are only using these note statuses to check for flips.
    # Rescore only unlocked notes. (In the future, we could randomly sample a subset of these)
    noteStatusHistoryToRescore = noteStatusHistory[
      noteStatusHistory[c.timestampMillisOfStatusLockKey].isna()
    ]

    notesToRescoreSet = set(noteStatusHistoryToRescore[c.noteIdKey])
    ratingsToRescore = ratings[ratings["noteId"].isin(notesToRescoreSet)].copy()
    notesToRescore = notes[notes["noteId"].isin(notesToRescoreSet)].copy()
    # Flip checking only scores the unlocked subset, so release the full frame before the final
    # scoring workers start.
    del ratings
    gc.collect()

    scoredNotes, _, _, _ = run_final_note_scoring(
      args,
      notes=notesToRescore,
      ratings=ratingsToRescore,
      noteStatusHistory=noteStatusHistoryToRescore,
      userEnrollment=userEnrollment,
      seed=seed,
      pseudoraters=pseudoraters,
      enabledScorers=enabledScorers,
      runParallel=runParallel,
      useStableInitialization=useStableInitialization,
      prescoringNoteModelOutput=prescoringNoteModelOutput,
      prescoringRaterModelOutput=prescoringRaterModelOutput,
      noteTopicClassifier=noteTopicClassifierPipe,
      pflipClassifier=pflipPlusModel,
      pcrhClassifier=pcrhModel,
      prescoringMetaOutput=prescoringMetaOutput,
      checkFlips=checkFlips,
      enableNmrDueToMinStableCrhTime=enableNmrDueToMinStableCrhTime,
      previousRatingCutoffTimestampMillis=previousRatingCutoffTimestampMillis,
      empiricalTotals=empiricalTotals,
      empiricalCurves=empiricalCurves,
    )
  else:
    scoredNotes = None

  return (
    prescoringNoteModelOutput,
    prescoringRaterModelOutput,
    noteTopicClassifierPipe,
    pflipPlusModel,
    pcrhModel,
    prescoringMetaOutput,
    scoredNotes,
    empiricalTotals,
    empiricalCurves,
  )


def run_contributor_scoring(
  ratings: pd.DataFrame,
  scoredNotes: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
  prescoringRaterModelOutput: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
  strictColumns: bool = True,
) -> pd.DataFrame:
  ratings[c.raterParticipantIdKey] = ratings[c.raterParticipantIdKey].astype(str)
  prescoringRaterModelOutput[c.raterParticipantIdKey] = prescoringRaterModelOutput[
    c.raterParticipantIdKey
  ].astype(str)
  noteStatusHistory[c.noteAuthorParticipantIdKey] = noteStatusHistory[
    c.noteAuthorParticipantIdKey
  ].astype(str)
  userEnrollment[c.participantIdKey] = userEnrollment[c.participantIdKey].astype(str)
  if c.noteAuthorParticipantIdKey in scoredNotes.columns:
    scoredNotes[c.noteAuthorParticipantIdKey] = scoredNotes[c.noteAuthorParticipantIdKey].astype(
      str
    )
  if c.noteAuthorParticipantIdKey in auxiliaryNoteInfo.columns:
    auxiliaryNoteInfo[c.noteAuthorParticipantIdKey] = auxiliaryNoteInfo[
      c.noteAuthorParticipantIdKey
    ].astype(str)

  helpfulnessScores = convert_prescoring_rater_model_output_to_coalesced_helpfulness_scores(
    prescoringRaterModelOutput, userEnrollment
  )
  helpfulnessScores = coalesce_group_model_helpfulness_scores(helpfulnessScores)
  helpfulnessScores = coalesce_multi_group_model_helpfulness_scores(helpfulnessScores)

  # Compute contribution statistics and enrollment state for users.
  with c.time_block("Post-scorers: Compute helpfulness scores"):
    helpfulnessScores = _compute_helpfulness_scores(
      ratings,
      scoredNotes,
      auxiliaryNoteInfo,
      helpfulnessScores,
      noteStatusHistory,
      userEnrollment,
    )
    if strictColumns:
      helpfulnessScores = _validate_contributor_scoring_output(helpfulnessScores)
  return helpfulnessScores


def determine_which_notes_to_rescore(
  noteStatusHistory: pd.DataFrame,
  previousRatingCutoffTimestampMillis: Optional[int] = None,
  scoreRecentNotesMinimumFrequencyMillis: Optional[int] = 1000 * 60 * 60 * 24,  # 1 day
  recentNotesAgeCutoffMillis: Optional[int] = 1000 * 60 * 60 * 24 * 14,  # 14 days,
  scoreRecentlyFlippedNotesMinimumFrequencyMillis: Optional[int] = 1000 * 60 * 60 * 1,  # 1 hour
  recentlyFlippedNoteAgeCutoffMillis: Optional[int] = 1000 * 60 * 60 * 24,  # 1 day
  lockingRescoreWindowMillis: int = 1000 * 60 * 60 * 24 * 7,  # 7 days
  precomputedNotesWithNewRatings: Optional[set] = None,
  ratings: Optional[
    pd.DataFrame
  ] = None,  # Required when precomputedNotesWithNewRatings is not provided.
) -> c.NotesToRescore:
  notesToRescoreSet = set()
  noteSubsets = []

  # 1. Rescore all notes with a new rating since last scoring run.
  if precomputedNotesWithNewRatings is not None:
    notesWithNewRatings = precomputedNotesWithNewRatings
    logger.info(f"1. Num notes with new ratings (precomputed): {len(notesWithNewRatings)}")
    notesToRescoreSet.update(notesWithNewRatings)
  elif previousRatingCutoffTimestampMillis is not None:
    assert (
      ratings is not None
    ), "ratings required when precomputedNotesWithNewRatings is not provided"
    notesWithNewRatings = set(
      ratings.loc[ratings[c.createdAtMillisKey] > previousRatingCutoffTimestampMillis, c.noteIdKey]
    )
    logger.info(
      f"1. Num notes with new ratings since last scoring run (ts: {previousRatingCutoffTimestampMillis}): {len(notesWithNewRatings)}"
    )
    notesToRescoreSet.update(notesWithNewRatings)
  else:
    notesWithNewRatings = set()
  noteSubsets.append(
    c.NoteSubset(
      noteSet=notesWithNewRatings,
      maxNewCrhChurnRate=c.finalNotesWithNewRatingsMaxNewCrhChurn,
      maxOldCrhChurnRate=c.finalNotesWithNewRatingsMaxOldCrhChurn,
      description=c.RescoringRuleID.NOTES_WITH_NEW_RATINGS,
    )
  )

  currentMillis = int(time.time() * 1000)

  # 2. Rescore all recently created notes if not rescored at the minimum frequency.
  if recentNotesAgeCutoffMillis is not None and scoreRecentNotesMinimumFrequencyMillis is not None:
    noteCreatedRecently = (
      noteStatusHistory[c.createdAtMillisKey] > currentMillis - recentNotesAgeCutoffMillis
    )
    noteNotRescoredRecently = (
      noteStatusHistory[c.timestampMillisOfNoteCurrentLabelKey]
      < currentMillis - scoreRecentNotesMinimumFrequencyMillis
    )
    newNotesNotRescoredRecentlyEnough = set(
      noteStatusHistory.loc[noteCreatedRecently & noteNotRescoredRecently, c.noteIdKey]
    )
    logger.info("2. Rescore all recently created notes if not rescored at the minimum frequency.")
    logger.info(f"Num notes created recently: {noteCreatedRecently.sum()}")
    # Remove notes with new ratings from this set.
    newNotesNotRescoredRecentlyEnough = newNotesNotRescoredRecentlyEnough.difference(
      notesWithNewRatings
    )
    notesToRescoreSet.update(newNotesNotRescoredRecentlyEnough)
  else:
    newNotesNotRescoredRecentlyEnough = set()
  noteSubsets.append(
    c.NoteSubset(
      noteSet=newNotesNotRescoredRecentlyEnough,
      maxNewCrhChurnRate=c.finalUnlockedNotesWithNoNewRatingsMaxCrhChurn,
      maxOldCrhChurnRate=c.finalUnlockedNotesWithNoNewRatingsMaxCrhChurn,
      description=c.RescoringRuleID.NEW_NOTES_NOT_RESCORED_RECENTLY_ENOUGH,
    )
  )

  # 3. Rescore all notes that flipped status in the previous scoring run.
  justFlippedNotes = set(
    noteStatusHistory.loc[
      (
        noteStatusHistory[c.timestampMillisOfMostRecentStatusChangeKey]
        == noteStatusHistory[c.timestampMillisOfNoteCurrentLabelKey]
      ),
      c.noteIdKey,
    ]
  ).difference(notesWithNewRatings)
  logger.info(
    f"3. Rescore all notes that flipped status in the previous scoring run. {len(justFlippedNotes)}"
  )
  notesToRescoreSet.update(justFlippedNotes)
  noteSubsets.append(
    c.NoteSubset(
      noteSet=justFlippedNotes,
      maxNewCrhChurnRate=c.finalNotesThatJustFlippedStatusMaxCrhChurn,
      maxOldCrhChurnRate=c.finalNotesThatJustFlippedStatusMaxCrhChurn,
      description=c.RescoringRuleID.NOTES_FLIPPED_PREVIOUS_RUN,
    )
  )

  # 4. Rescore all recently-flipped notes if not rescored at the minimum frequency.
  if (
    recentlyFlippedNoteAgeCutoffMillis is not None
    and scoreRecentlyFlippedNotesMinimumFrequencyMillis is not None
  ):
    noteFlippedRecently = (
      noteStatusHistory[c.timestampMillisOfMostRecentStatusChangeKey]
      > currentMillis - recentlyFlippedNoteAgeCutoffMillis
    )
    noteNotRescoredRecently = (
      noteStatusHistory[c.timestampMillisOfNoteCurrentLabelKey]
      < currentMillis - scoreRecentlyFlippedNotesMinimumFrequencyMillis
    )
    logger.info("4. Rescore all recently-flipped notes if not rescored at the minimum frequency.")
    logger.info(f"Num notes flipped recently: {noteFlippedRecently.sum()}")
    logger.info(f"Num notes not rescored recently enough: {noteNotRescoredRecently.sum()}")
    recentlyFlippedNotesNotRescoredRecentlyEnough = set(
      noteStatusHistory.loc[noteFlippedRecently & noteNotRescoredRecently, c.noteIdKey]
    )
    notesToRescoreSet.update(recentlyFlippedNotesNotRescoredRecentlyEnough)
  else:
    recentlyFlippedNotesNotRescoredRecentlyEnough = set()
  noteSubsets.append(
    c.NoteSubset(
      noteSet=recentlyFlippedNotesNotRescoredRecentlyEnough,
      maxNewCrhChurnRate=c.finalNotesThatFlippedRecentlyMaxCrhChurn,
      maxOldCrhChurnRate=c.finalNotesThatFlippedRecentlyMaxCrhChurn,
      description=c.RescoringRuleID.RECENTLY_FLIPPED_NOTES_NOT_RESCORED_RECENTLY_ENOUGH,
    )
  )

  # 5. Rescore all notes that were NMRed due to MinStableCrhTime was not met.
  nmrDueToMinStableCrhTimeNotes = set(
    noteStatusHistory.loc[
      (
        ~noteStatusHistory[c.timestampMillisOfNmrDueToMinStableCrhTimeKey].isna()
        & (noteStatusHistory[c.timestampMillisOfNmrDueToMinStableCrhTimeKey] > 0)
      ),
      c.noteIdKey,
    ]
  )
  logger.info(
    f"5. Rescore all notes that were NMRed due to MinStableCrhTime was not met. {len(nmrDueToMinStableCrhTimeNotes)}"
  )
  notesToRescoreSet.update(nmrDueToMinStableCrhTimeNotes)
  noteSubsets.append(
    c.NoteSubset(
      noteSet=nmrDueToMinStableCrhTimeNotes,
      maxNewCrhChurnRate=c.finalNotesNmrDueToMinStableCrhTimeMaxNewCrhChurn,
      maxOldCrhChurnRate=c.finalNotesNmrDueToMinStableCrhTimeMaxOldCrhChurn,
      description=c.RescoringRuleID.NMR_DUE_TO_MIN_STABLE_CRH_TIME,
    )
  )

  # 6. Rescore recent unlocked notes that are now eligible to lock.
  lockingEligibleUnlockedNotes = set(
    noteStatusHistory.loc[
      (
        # Note must be currently unlocked.
        noteStatusHistory[c.lockedStatusKey].isna()
        # Note must have last been decided by a model that is eligible to lock notes.
        & (
          noteStatusHistory[c.currentDecidedByKey].isin(
            {rule.get_name() for rule in RuleID if rule.value.lockingEnabled}
          )
        )
        # Note must be old enough to lock.
        & (noteStatusHistory[c.createdAtMillisKey] < (c.epochMillis - c.noteLockMillis))
        # Note must have been created within a defined limit of the locking window.  This
        # criteria is present to make sure that when a model is changed to locking status
        # there is a limit to how far back in time notes can be rescored.  The window should
        # be large enough that any final scoring outage would not cause notes to fall out
        # of the window and remain unlocked.
        & (
          noteStatusHistory[c.createdAtMillisKey]
          > (c.epochMillis - c.noteLockMillis - lockingRescoreWindowMillis)
        )
      ),
      c.noteIdKey,
    ]
  )
  logger.info(
    f"6. Rescore recent unlocked notes that are eligible for locking {len(lockingEligibleUnlockedNotes)}"
  )
  notesToRescoreSet.update(lockingEligibleUnlockedNotes)
  noteSubsets.append(
    c.NoteSubset(
      noteSet=lockingEligibleUnlockedNotes,
      maxNewCrhChurnRate=c.finalUnlockedNotesWithNoNewRatingsMaxCrhChurn,
      maxOldCrhChurnRate=c.finalUnlockedNotesWithNoNewRatingsMaxCrhChurn,
      description=c.RescoringRuleID.LOCKING_ELIGIBLE_RECENT_UNLOCKED_NOTES,
    )
  )

  logger.info(
    f"""----\nNotes to rescore:
        * {len(notesWithNewRatings)} notes with new ratings since last scoring run.
        * {len(newNotesNotRescoredRecentlyEnough)} notes created recently and not rescored recently enough.
        * {len(justFlippedNotes)} notes that flipped status in the previous scoring run.
        * {len(recentlyFlippedNotesNotRescoredRecentlyEnough)} notes that flipped status recently and not rescored recently enough.
        * {len(nmrDueToMinStableCrhTimeNotes)} notes that were NMRed due to MinStableCrhTime was not met.
        * {len(lockingEligibleUnlockedNotes)} recent notes that are eligible to lock but haven't locked yet.
      Overall: {len(notesToRescoreSet)} notes to rescore, out of {len(noteStatusHistory)} in noteStatusHistory.\n----"""
  )

  return c.NotesToRescore(noteSubsets=noteSubsets, noteIds=notesToRescoreSet)


def run_final_note_scoring(
  args,
  notes: pd.DataFrame,
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
  prescoringNoteModelOutput: pd.DataFrame,
  prescoringRaterModelOutput: pd.DataFrame,
  noteTopicClassifier: sklearn.pipeline.Pipeline,
  pflipClassifier: PFlipPlusModel,
  prescoringMetaOutput: c.PrescoringMetaOutput,
  seed: Optional[int] = None,
  pseudoraters: Optional[bool] = True,
  enabledScorers: Optional[Set[Scorers]] = None,
  strictColumns: bool = True,
  runParallel: bool = True,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  useStableInitialization: bool = True,
  checkFlips: bool = True,
  previousScoredNotes: Optional[pd.DataFrame] = None,
  previousAuxiliaryNoteInfo: Optional[pd.DataFrame] = None,
  previousRatingCutoffTimestampMillis: Optional[int] = 0,
  enableNmrDueToMinStableCrhTime: bool = True,
  maxWorkers: Optional[int] = None,
  empiricalTotals: Optional[pd.DataFrame] = None,
  empiricalCurves: Optional[pd.DataFrame] = None,
  pcrhClassifier: Optional[PCRHModel] = None,
  pcrhRespectFirmReject: bool = True,
  notesToRescore: Optional[c.NotesToRescore] = None,
  inputsPreprocessed: bool = False,
  ratingsHandoff: Optional[List[pd.DataFrame]] = None,
):
  """
  Args:
    inputsPreprocessed: set when notes, ratings and noteStatusHistory already went through
      preprocess_data (e.g. the public LocalDataLoader). The second pass is then skipped when all
      notes are scored, since it would re-run on identical rows; when previousScoredNotes selects
      a subset it still runs so high-volume raters are recomputed on the rescored notes.
    ratingsHandoff: alternative to `ratings` (pass ratings=None): a one-element list whose frame
      is popped, so the caller keeps no reference and the unfiltered frame is freed once scoring
      derives its filtered copy. A frame passed directly as an argument stays referenced by the
      caller's frame until this function returns.
  """
  if ratingsHandoff is not None:
    assert ratings is None, "Pass ratings either directly or via ratingsHandoff, not both."
    ratings = ratingsHandoff.pop()
  metrics = {}
  with c.time_block("Logging Final Scoring RAM usage"):
    logger.info(get_df_info(notes, "notes"))
    logger.info(get_df_info(ratings, "ratings"))
    logger.info(get_df_info(noteStatusHistory, "noteStatusHistory"))
    logger.info(get_df_info(userEnrollment, "userEnrollment"))
    logger.info(get_df_info(prescoringNoteModelOutput, "prescoringNoteModelOutput"))
    logger.info(get_df_info(prescoringRaterModelOutput, "prescoringRaterModelOutput"))

  # Save a reference to the full set of available notes data so that we can later guarantee
  # the text from all notes are available during topic assignment.
  notesFull = notes[[c.noteIdKey, c.tweetIdKey, c.summaryKey]]

  # Since pflip requires access to all notes and ratings colocated on the same post as
  # any note scored by pflip, we  compute pflip predictions before pruning the notes and
  # ratings datasets.
  with c.time_block("Computing pflip scores."):
    # Identify the TARGET set of notes that should receive a pflipProba score:
    #   (1) notes currently in stabilization (held by NmrDueToMinStableCrhTime), and
    #   (2) notes that are currently CRH and (re)gained CRH within the past 24 hours.
    # These are the notes whose flip risk matters for correction-notification timing. pflip
    # additionally requires every note colocated on the same tweet for peer features, so we
    # expand to adjacent notes below -- but we track the target set itself for coverage logging.
    pflipCrhRecencyMillis = 24 * 60 * 60 * 1000
    firstNonNmrMillis = pd.to_numeric(
      noteStatusHistory[c.timestampMillisOfNoteFirstNonNMRLabelKey], errors="coerce"
    )
    mostRecentNonNmrMillis = pd.to_numeric(
      noteStatusHistory[c.timestampMillisOfNoteMostRecentNonNMRLabelKey], errors="coerce"
    )
    inStabilizationMask = noteStatusHistory[c.timestampMillisOfNmrDueToMinStableCrhTimeKey] > 0
    isCurrentlyCrhMask = noteStatusHistory[c.currentLabelKey] == c.currentlyRatedHelpful
    crhRecencyCutoff = c.epochMillis - pflipCrhRecencyMillis
    recentlyCrhMask = isCurrentlyCrhMask & (
      firstNonNmrMillis.ge(crhRecencyCutoff) | mostRecentNonNmrMillis.ge(crhRecencyCutoff)
    )
    pflipTargetMask = inStabilizationMask | recentlyCrhMask
    pflipNoteIds = noteStatusHistory[pflipTargetMask][[c.noteIdKey]]
    assert len(pflipNoteIds) == pflipNoteIds[c.noteIdKey].nunique()
    # Keep an immutable copy of the target set (pflipNoteIds is expanded to peers below).
    pflipTargetNoteIds = pflipNoteIds.copy()
    logger.info(
      "pflip target selection: total=%d (in_stabilization=%d, currently_crh=%d, "
      "recently_crh_within_24h=%d, stabilization_and_recent_crh_overlap=%d). "
      "epochMillis=%d, crhRecencyCutoffMillis=%d (window=24h)"
      % (
        int(pflipTargetMask.sum()),
        int(inStabilizationMask.sum()),
        int(isCurrentlyCrhMask.sum()),
        int(recentlyCrhMask.sum()),
        int((inStabilizationMask & recentlyCrhMask).sum()),
        c.epochMillis,
        crhRecencyCutoff,
      )
    )
    logger.info(
      f"computing pflip for {len(pflipNoteIds)} target notes "
      "(stabilization + recently-CRH); peers on the same tweets added next"
    )
    pflipTweetIds = (
      notes[[c.noteIdKey, c.tweetIdKey]].merge(pflipNoteIds)[[c.tweetIdKey]].drop_duplicates()
    )
    pflipAdjacentNoteIds = notes[[c.noteIdKey, c.tweetIdKey]].merge(pflipTweetIds)[[c.noteIdKey]]
    assert len(pflipAdjacentNoteIds) == pflipAdjacentNoteIds[c.noteIdKey].nunique()
    # Prune notes and ratings to adjacent notes
    pflipNotes = notes.merge(pflipAdjacentNoteIds)
    pflipRatings = ratings.merge(pflipAdjacentNoteIds)
    pflipNoteStatusHistory = noteStatusHistory.merge(pflipAdjacentNoteIds)
    # Apply preprocessing updates
    pflipNotes, pflipRatings, pflipNoteStatusHistory = preprocess_data(
      pflipNotes, pflipRatings, pflipNoteStatusHistory
    )
    # Apply PSS filtering
    pflipRatings = apply_post_selection_similarity(
      pflipNotes,
      pflipRatings,
      get_rater_clustering_values(prescoringRaterModelOutput),
    )
    # Compute pflip scores
    pflipPredictions = pflipClassifier.predict(
      pflipNotes, pflipRatings, pflipNoteStatusHistory, prescoringRaterModelOutput
    )
    logger.info(f"pflip prediction summary:\n{pflipPredictions[PFLIP_LABEL].value_counts()}")
    # Persist the flip PROBABILITY (used by correction-notification timing) as the canonical
    # scored-notes `pflipProba` column; PFLIP_LABEL is consumed by scoring rules then dropped below.
    pflipPredictions = pflipPredictions.rename(columns={PFLIP_PROBA: c.pflipProbaKey})

    # --- pflip target coverage diagnostics ---
    # Reconcile which of the TARGET notes (stabilization + recently-CRH) actually received a
    # non-null pflipProba, and bucket the misses by likely cause so the gap is explainable from
    # stdout alone. Note IDs are canonicalized to Int64 to avoid join-key dtype mismatches.
    def _canonical_note_ids(series):
      return set(pd.to_numeric(series, errors="coerce").astype("Int64").dropna())

    targetIds = _canonical_note_ids(pflipTargetNoteIds[c.noteIdKey])
    if c.pflipProbaKey in pflipPredictions.columns:
      scoredSeries = pflipPredictions.loc[pflipPredictions[c.pflipProbaKey].notna(), c.noteIdKey]
    else:
      # predict() produced no pflipProba column (e.g. no candidate tweets were scored at all).
      scoredSeries = pd.Series([], dtype="object")
    scoredIds = _canonical_note_ids(scoredSeries)
    coveredIds = targetIds & scoredIds
    missingIds = targetIds - scoredIds
    logger.info(
      f"pflip coverage: {len(coveredIds)}/{len(targetIds)} target notes received a non-null "
      f"pflipProba; {len(missingIds)} target notes did NOT."
    )
    if missingIds:
      ratingNoteIds = _canonical_note_ids(pflipRatings[c.noteIdKey])
      tweetById = notes[[c.noteIdKey, c.tweetIdKey, c.classificationKey]].copy()
      tweetById["_cid"] = pd.to_numeric(tweetById[c.noteIdKey], errors="coerce").astype("Int64")
      missingMeta = tweetById[tweetById["_cid"].isin(missingIds)]
      # tweetId may be a string in some pipelines (e.g. prescoring's internal scoring call), so
      # coerce to numeric before the > 0 sentinel check.
      missingTweetNumeric = pd.to_numeric(missingMeta[c.tweetIdKey], errors="coerce")
      sentinelTweetIds = set(
        missingMeta.loc[~missingTweetNumeric.gt(0).fillna(False), "_cid"].dropna()
      )
      missingClassIds = set(
        missingMeta.loc[missingMeta[c.classificationKey].isna(), "_cid"].dropna()
      )
      noRatingIds = missingIds - ratingNoteIds
      notInNotesIds = missingIds - set(tweetById["_cid"].dropna())
      explainedIds = sentinelTweetIds | missingClassIds | noRatingIds | notInNotesIds
      otherIds = missingIds - explainedIds
      logger.info(
        "pflip missing-target breakdown (reasons may overlap): sentinel_tweetId<=0_or_null=%d, "
        "classification_null=%d, no_ratings_after_pruning=%d, note_absent_from_notes_df=%d, "
        "other_dropped_in_feature_extraction=%d"
        % (
          len(sentinelTweetIds),
          len(missingClassIds),
          len(noRatingIds),
          len(notInNotesIds),
          len(otherIds),
        )
      )
      logger.info(f"pflip missing-target sample noteIds (up to 30): {sorted(missingIds)[:30]}")
      if otherIds:
        logger.info(
          "pflip missing-target notes dropped in feature extraction (see 'pflip feature funnel' "
          f"lines above for the exact step); sample (up to 30): {sorted(otherIds)[:30]}"
        )

  with c.time_block("Determine which notes to score."):
    if previousScoredNotes is None:
      logger.info("No previous scored notes passed; scoring all notes.")
      notesToRescoreSet: Set[int] = set()
      scoredNotesPassthrough = None
      currentMillis = int(time.time() * 1000)
      recentNotesAgeTooOldCutoffMillis = (
        1000 * 60 * 60 * 24 * 13
      )  # 13 days: one less than final scoring to avoid boundary issues
      recentNotesAgeTooRecentCutoffMillis = (
        1000 * 60 * 60 * 24 * 3
      )  # 2 days, to avoid notes with too many new ratings

      noteSubsets: List[c.NoteSubset] = [
        c.NoteSubset(
          noteSet=None,
          maxNewCrhChurnRate=c.prescoringAllUnlockedNotesMaxCrhChurn,
          maxOldCrhChurnRate=c.prescoringAllUnlockedNotesMaxCrhChurn,
          description=c.RescoringRuleID.ALL_NOTES,
        ),
        c.NoteSubset(
          noteSet=set(
            noteStatusHistory.loc[
              (
                (
                  noteStatusHistory[c.createdAtMillisKey]
                  >= currentMillis - recentNotesAgeTooOldCutoffMillis
                )
                & (
                  noteStatusHistory[c.createdAtMillisKey]
                  < currentMillis - recentNotesAgeTooRecentCutoffMillis
                )
              ),
              c.noteIdKey,
            ]
          ),
          maxNewCrhChurnRate=c.prescoringAllNotesCreatedThreeToThirteenDaysAgoMaxChurn,
          maxOldCrhChurnRate=c.prescoringAllNotesCreatedThreeToThirteenDaysAgoMaxChurn,
          description=c.RescoringRuleID.NOTES_CREATED_SOMEWHAT_RECENTLY,
        ),
      ]

      if notesToRescore is None:
        notesToRescore = determine_which_notes_to_rescore(
          noteStatusHistory=noteStatusHistory,
          previousRatingCutoffTimestampMillis=previousRatingCutoffTimestampMillis,
          ratings=ratings,
        )
      for noteSubset in notesToRescore.noteSubsets:
        if noteSubset.description == c.RescoringRuleID.NEW_NOTES_NOT_RESCORED_RECENTLY_ENOUGH:
          noteSubsets.append(noteSubset)
    else:
      assert previousAuxiliaryNoteInfo is not None
      assert previousRatingCutoffTimestampMillis is not None
      logger.info("Previous scored notes passed; determining which notes to rescore.")
      # Filter all datasets to smaller versions which only contain notes which need to be scored.
      if notesToRescore is None:
        notesToRescore = determine_which_notes_to_rescore(
          noteStatusHistory=noteStatusHistory,
          previousRatingCutoffTimestampMillis=previousRatingCutoffTimestampMillis,
          ratings=ratings,
        )
      else:
        logger.info("Using precomputed NotesToRescore from merge.")
      noteSubsets, notesToRescoreSet = notesToRescore.noteSubsets, notesToRescore.noteIds

      scoredNotesPassthrough = previousScoredNotes[
        ~previousScoredNotes[c.noteIdKey].isin(notesToRescoreSet)
      ]
      auxiliaryNoteInfoPassthrough = previousAuxiliaryNoteInfo[
        ~previousAuxiliaryNoteInfo[c.noteIdKey].isin(notesToRescoreSet)
      ]
      noteStatusHistoryPassthrough = noteStatusHistory[
        ~noteStatusHistory[c.noteIdKey].isin(notesToRescoreSet)
      ]

      logger.info(
        f"Rescoring {len(notesToRescoreSet)} notes, out of {len(notes)} total. Original number of ratings: {len(ratings)}"
      )
      metrics["num_notes_to_rescore"] = len(notesToRescoreSet)

      # Filter all datasets to only contain notes which need to be scored.
      notes = notes[notes[c.noteIdKey].isin(notesToRescoreSet)]
      ratings = ratings[ratings[c.noteIdKey].isin(notesToRescoreSet)]
      noteStatusHistory = noteStatusHistory[noteStatusHistory[c.noteIdKey].isin(notesToRescoreSet)]
      prescoringNoteModelOutput = prescoringNoteModelOutput[
        prescoringNoteModelOutput[c.noteIdKey].isin(notesToRescoreSet)
      ]

      logger.info(f"Ratings on notes to rescore: {len(ratings)}")
      metrics["num_ratings_on_notes_to_rescore"] = len(ratings)
      metrics["latest_rating_created_ms"] = ratings["createdAtMillis"].max()

  if inputsPreprocessed and previousScoredNotes is None:
    logger.info("Skipping preprocess_data: inputs were preprocessed at read time.")
  else:
    with c.time_block("Preprocess smaller dataset since we skipped preprocessing at read time"):
      notes, ratings, noteStatusHistory = preprocess_data(notes, ratings, noteStatusHistory)

  with c.time_block("Note Topic Assignment"):
    # Prune notesFull to include all notes on any post that is having a note scored.  Recall that
    # since a post may have multiple notes, and some notes may be scored while others are not,
    # topic assignment may include text from notes that are not otherwise scored.  Casting to
    # np.int64 is necessary since datatypes can be inconsistent in unit tests.
    scoredTweets = set(notes[c.tweetIdKey].astype(np.int64))
    notesFull = notesFull[notesFull[c.tweetIdKey].astype(np.int64).isin(scoredTweets)]
    topicModel = TopicModel()
    noteTopics = topicModel.get_note_topics(notesFull, noteTopicClassifiers=[noteTopicClassifier])

  with c.time_block("Computing PCRH predictions."):
    pcrhPredictions = compute_pcrh_predictions(
      pcrhClassifier,
      notes,
      ratings,
      noteStatusHistory,
      prescoringRaterModelOutput,
      previousScoredNotes,
      c.epochMillis,
      userEnrollment=userEnrollment,
      noteTopics=noteTopics,
    )

  with c.time_block("Post Selection Similarity: Final Scoring"):
    logger.info(f"Post Selection Similarity Final Scoring: begin with {len(ratings)} ratings.")
    ratings = apply_post_selection_similarity(
      notes,
      ratings,
      get_rater_clustering_values(prescoringRaterModelOutput),
    )
    logger.info(f"Post Selection Similarity Final Scoring: {len(ratings)} ratings remaining.")

  # run with final = True to get Gaussian Scorer
  scorers = _get_scorers(
    seed, pseudoraters, useStableInitialization=useStableInitialization, final=True
  )

  # Restrict parallelism to 6 processes.  Memory usage scales linearly with the number of
  # processes and 6 is enough that the limiting factor continues to be the longest running
  # scorer (i.e. we would not finish faster with >6 worker processes.).  Note that only
  # system tests run with full scale data and previousScoredNotes=None.
  maxWorkers = maxWorkers or (4 if previousScoredNotes is None else 6)
  logger.info(f"Number of concurrent scoring workers: {maxWorkers}")

  if runParallel:
    ensure_int64_participant_ids(
      [
        (ratings, c.raterParticipantIdKey),
        (noteStatusHistory, c.noteAuthorParticipantIdKey),
        (userEnrollment, c.participantIdKey),
        (prescoringRaterModelOutput, c.raterParticipantIdKey),
      ]
    )

  modelResults = _run_scorers(
    args,
    scorers=list(chain(*scorers.values())),
    scoringArgs=FinalScoringArgs(
      noteTopics.merge(notes[[c.noteIdKey]]),
      ratings,
      noteStatusHistory,
      userEnrollment,
      prescoringNoteModelOutput=prescoringNoteModelOutput,
      prescoringRaterModelOutput=prescoringRaterModelOutput,
      prescoringMetaOutput=prescoringMetaOutput,
      empiricalTotals=empiricalTotals,
      empiricalCurves=empiricalCurves,
    ),
    runParallel=runParallel,
    dataLoader=dataLoader,
    maxWorkers=maxWorkers,
  )

  if runParallel:
    logger.info("Aligning participant ID dtypes after parallel final scoring.")
    _align_participant_id_dtypes_with_notes(
      notes, ratings, noteStatusHistory, userEnrollment, prescoringRaterModelOutput
    )
    logger.info("Aligned participant ID dtypes after parallel final scoring.")

  scoredNotes, auxiliaryNoteInfo = combine_final_scorer_results(modelResults, noteStatusHistory)

  # Fill NaN values in core population sampled columns after merging all scorer results
  population_sampled_rating_count_cols = [
    c.coreNegFactorPopulationSampledRatingCountKey,
    c.corePosFactorPopulationSampledRatingCountKey,
  ]

  for col in population_sampled_rating_count_cols:
    if col in auxiliaryNoteInfo.columns:
      auxiliaryNoteInfo[col] = auxiliaryNoteInfo[col].fillna(0).astype(np.int64)

  scoredNotes = scoredNotes.merge(pflipPredictions, how="left")
  # Guarantee the pflip column exists even when no notes were in stabilization: in that case
  # predict() returns an empty frame whose pflip column is dropped by pd.concat, so the merge
  # above adds nothing. Mirrors how merge_pcrh_results guarantees pcrhAboveThresholdTime.
  if c.pflipProbaKey not in scoredNotes.columns:
    scoredNotes[c.pflipProbaKey] = np.nan
  scoredNotes, auxiliaryNoteInfo = merge_pcrh_results(
    pcrhPredictions, scoredNotes, auxiliaryNoteInfo
  )
  scoredNotes, newNoteStatusHistory, auxiliaryNoteInfo = post_note_scoring(
    scorers,
    scoredNotes,
    auxiliaryNoteInfo,
    ratings,
    noteStatusHistory,
    noteSubsets,
    enabledScorers,
    strictColumns,
    checkFlips,
    enableNmrDueToMinStableCrhTime,
  )

  # Concat final scoring results for newly-scored notes with the results for old notes not scores.
  if scoredNotesPassthrough is not None:
    # Convert scoredNotes dtypes to match scoredNotesPassthrough
    for column, targetDtype in c.noteModelOutputTSVTypeMapping.items():
      if column in scoredNotes.columns:
        if targetDtype == pd.BooleanDtype():
          # Due to current Python version in prod, we cannot interpret pd.BooleanDtype() as a datatype yet.
          continue
        if scoredNotes[column].dtype != targetDtype:
          scoredNotes[column] = scoredNotes[column].astype(targetDtype)
    scoredNotesPassthrough[c.rescoringActiveRulesKey] = ""
    scoredNotes = pd.concat(
      [scoredNotes, scoredNotesPassthrough],
    )

    # Convert auxiliaryNoteInfo dtypes to match auxiliaryNoteInfoPassthrough
    for column, targetDtype in c.auxiliaryScoredNotesTSVTypeMapping.items():
      if column in auxiliaryNoteInfo.columns:
        if auxiliaryNoteInfo[column].dtype != targetDtype:
          auxiliaryNoteInfo[column] = auxiliaryNoteInfo[column].astype(targetDtype)
    auxiliaryNoteInfo = pd.concat(
      [auxiliaryNoteInfo, auxiliaryNoteInfoPassthrough],
    )

    newNoteStatusHistory = pd.concat([newNoteStatusHistory, noteStatusHistoryPassthrough])

  previousPcrhNoteIds, previousPcrhTimes = collect_previous_pcrh_state(
    previousScoredNotes, noteStatusHistory
  )
  scoredNotes = suppress_pcrh_ineligible(
    scoredNotes,
    previousPcrhNoteIds=previousPcrhNoteIds or None,
    previousPcrhTimes=previousPcrhTimes or None,
    currentTimeMillis=c.epochMillis,
  )
  newNoteStatusHistory[c.pcrhAboveThresholdTimeKey] = newNoteStatusHistory[c.noteIdKey].map(
    scoredNotes.set_index(c.noteIdKey)[c.pcrhAboveThresholdTimeKey]
  )

  return scoredNotes, newNoteStatusHistory, auxiliaryNoteInfo, metrics


def post_note_scoring(
  scorers: Dict[Scorers, List[Scorer]],
  scoredNotes: pd.DataFrame,
  auxiliaryNoteInfo: pd.DataFrame,
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  noteSubsetsAndMaxFlipRates: List[c.NoteSubset],
  enabledScorers: Optional[Set[Scorers]] = None,
  strictColumns: bool = True,
  checkFlips: bool = True,
  enableNmrDueToMinStableCrhTime: bool = True,
):
  """
  Apply individual scoring models and obtained merged result.
  """
  postScoringStartTime = time.time()
  # Augment scoredNotes and auxiliaryNoteInfo with additional attributes for each note
  # which are computed over the corpus of notes / ratings as a whole and are independent
  # of any particular model.

  with c.time_block("Post-scorers: Compute note stats"):
    scoredNotesCols, auxiliaryNoteInfoCols = _compute_note_stats(ratings, noteStatusHistory)
    scoredNotes = scoredNotes.merge(scoredNotesCols, on=c.noteIdKey)
    auxiliaryNoteInfo = auxiliaryNoteInfo.merge(auxiliaryNoteInfoCols, on=c.noteIdKey)

  # Assign final status to notes based on individual model scores and note attributes.
  with c.time_block("Post-scorers: Meta score"):
    scoredNotesCols, auxiliaryNoteInfoCols = meta_score(
      scorers,
      scoredNotes,
      auxiliaryNoteInfo,
      noteStatusHistory[
        [
          c.noteIdKey,
          c.lockedStatusKey,
          c.timestampMillisOfNmrDueToMinStableCrhTimeKey,
          c.firstNonNMRLabelKey,
        ]
      ],
      enabledScorers,
      enableNmrDueToMinStableCrhTime,
    )

  with c.time_block("Post-scorers: Join scored notes"):
    scoredNotes = scoredNotes.merge(scoredNotesCols, on=c.noteIdKey)
    scoredNotes[c.timestampMillisOfNoteCurrentLabelKey] = c.epochMillis
    auxiliaryNoteInfo = auxiliaryNoteInfo.merge(auxiliaryNoteInfoCols, on=c.noteIdKey)

    # Validate that no notes were dropped or duplicated.
    assert len(scoredNotes) == len(
      noteStatusHistory
    ), "noteStatusHistory should be complete, and all notes should be scored."
    assert len(auxiliaryNoteInfo) == len(
      noteStatusHistory
    ), "noteStatusHistory should be complete, and all notes should be scored."

  scoredNotes = suppress_pcrh_ineligible(scoredNotes)

  # Merge scoring results into noteStatusHistory, check flip rates, and set rescoringActiveRules.
  with c.time_block("Post-scorers: Update note status history"):
    mergedNoteStatuses = note_status_history.merge_old_and_new_note_statuses(
      noteStatusHistory, scoredNotes
    )
    # Not needed anymore, has been merged into note_status_history.
    scoredNotes = scoredNotes.drop(columns=[c.updatedTimestampMillisOfNmrDueToMinStableCrhTimeKey])

    scoredNotes[c.rescoringActiveRulesKey] = ""
    failedCheckFlips = False
    failureDescription = ""
    for noteSubset in noteSubsetsAndMaxFlipRates:
      if checkFlips:
        failed, description = note_status_history.check_flips(
          mergedNoteStatuses, noteSubset=noteSubset
        )
        failedCheckFlips = failedCheckFlips or failed
        failureDescription = failureDescription + "\n" + description
      if noteSubset.noteSet is not None:
        noteInSetMask = scoredNotes[c.noteIdKey].isin(noteSubset.noteSet)
      else:
        noteInSetMask = scoredNotes[c.noteIdKey].notnull()  # All notes by default.
      scoredNotes.loc[noteInSetMask, c.rescoringActiveRulesKey] = scoredNotes.loc[
        noteInSetMask, c.rescoringActiveRulesKey
      ].apply(
        lambda rescoringActiveRules: rescoringActiveRules + noteSubset.description.name
        if len(rescoringActiveRules) == 0
        else f"{rescoringActiveRules},{noteSubset.description.name}"
      )
    assert failedCheckFlips == False, f"Failed at least one flip check: {failureDescription}"
    newNoteStatusHistory = note_status_history.update_note_status_history(mergedNoteStatuses)
    assert len(newNoteStatusHistory) == len(
      noteStatusHistory
    ), "noteStatusHistory should contain all notes after preprocessing"

  # Skip validation and selection out output columns if the set of scorers is overridden.
  with c.time_block("Post-scorers: finalize output columns"):
    scoredNotes[c.timestampMillisOfNmrDueToMinStableCrhTimeKey] = newNoteStatusHistory[
      c.timestampMillisOfNmrDueToMinStableCrhTimeKey
    ]
    # Set by run_combine_scoring_outputs from the minute partition path.
    scoredNotes[c.timestampMinuteOfFinalScoringOutput] = np.nan

    scoredNotes = _add_deprecated_columns(scoredNotes)
    scoredNotes = scoredNotes.drop(columns=PFLIP_LABEL)
    if strictColumns:
      (
        scoredNotes,
        newNoteStatusHistory,
        auxiliaryNoteInfo,
      ) = _validate_note_scoring_output(scoredNotes, newNoteStatusHistory, auxiliaryNoteInfo)

  logger.info(
    f"Meta scoring elapsed time: {((time.time() - postScoringStartTime)/60.0):.2f} minutes."
  )
  return scoredNotes, newNoteStatusHistory, auxiliaryNoteInfo


def run_scoring(
  args,
  notes: pd.DataFrame,
  ratings: pd.DataFrame,
  noteStatusHistory: pd.DataFrame,
  userEnrollment: pd.DataFrame,
  seed: Optional[int] = None,
  pseudoraters: Optional[bool] = True,
  enabledScorers: Optional[Set[Scorers]] = None,
  strictColumns: bool = True,
  runParallel: bool = True,
  dataLoader: Optional[CommunityNotesDataLoader] = None,
  useStableInitialization: bool = True,
  writePrescoringScoringOutputCallback: Optional[
    Callable[
      [
        pd.DataFrame,
        pd.DataFrame,
        sklearn.pipeline.Pipeline,
        sklearn.pipeline.Pipeline,
        c.PrescoringMetaOutput,
        Optional[pd.DataFrame],
        Optional[pd.DataFrame],
        Optional[pd.DataFrame],
      ],
      None,
    ]
  ] = None,
  cutoffTimestampMillis: Optional[int] = None,
  excludeRatingsAfterANoteGotFirstStatusPlusNHours: Optional[int] = None,
  daysInPastToApplyPostFirstStatusFiltering: Optional[int] = 14,
  filterPrescoringInputToSimulateDelayInHours: Optional[int] = None,
  checkFlips: bool = True,
  previousScoredNotes: Optional[pd.DataFrame] = None,
  previousAuxiliaryNoteInfo: Optional[pd.DataFrame] = None,
  previousRatingCutoffTimestampMillis: Optional[int] = 0,
  maxWorkers: Optional[int] = None,
  skipPss: bool = False,
):
  """Runs both phases of scoring consecutively. Only for adhoc/testing use.
  In prod, we run each phase as a separate binary.

  Wrapper around run_prescoring, run_final_note_scoring, and run_contributor_scoring.

  Invokes note scoring algorithms, merges results and computes user stats.

  Args:
    ratings (pd.DataFrame): preprocessed ratings
    noteStatusHistory (pd.DataFrame): one row per note; history of when note had each status
    userEnrollment (pd.DataFrame): The enrollment state for each contributor
    seed (int, optional): if not None, base distinct seeds for the first and second MF rounds on this value
    pseudoraters (bool, optional): if True, compute optional pseudorater confidence intervals
    enabledScorers (Set[Scorers], optional): Scorers which should be instantiated
    strictColumns (bool, optional): if True, validate which columns are present
    runParallel (bool, optional): if True, run algorithms in parallel
    dataLoader (CommunityNotesDataLoader, optional): dataLoader provided to parallel execution
    useStableInitialization
    writePrescoringScoringOutputCallback
    filterPrescoringInputToSimulateDelayInHours

  Returns:
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
      scoredNotes pd.DataFrame: one row per note contained note scores and parameters.
      helpfulnessScores pd.DataFrame: one row per user containing a column for each helpfulness score.
      noteStatusHistory pd.DataFrame: one row per note containing when they got their most recent statuses.
      auxiliaryNoteInfo: one row per note containing adjusted and ratio tag values
  """
  # Filter input data for testing if optional args present. Else, do nothing.
  (
    notes,
    ratings,
    prescoringNotesInput,
    prescoringRatingsInput,
  ) = filter_input_data_for_testing(
    notes,
    ratings,
    noteStatusHistory,
    cutoffTimestampMillis,
    excludeRatingsAfterANoteGotFirstStatusPlusNHours,
    daysInPastToApplyPostFirstStatusFiltering,
    filterPrescoringInputToSimulateDelayInHours,
  )

  if skipPss:
    # Validation / debug path: skip the multi-hour PSS pair-counts step and feed
    # an empty PSS DataFrame downstream. `apply_post_selection_similarity`
    # tolerates this (no correlated raters identified, no filtering applied) and
    # `prescoringRaterModelOutput`'s concat with PSS values becomes a no-op.
    # Output scores will differ slightly from a full run because PSS-based
    # correlated-rater suppression is disabled.
    logger.info("skipPss=True: skipping run_rater_clustering; using empty PSS DataFrame.")
    postSelectionSimilarityValues = pd.DataFrame(
      columns=[c.raterParticipantIdKey, c.postSelectionValueKey, c.quasiCliqueValueKey]
    )
  else:
    postSelectionSimilarityValues = run_rater_clustering(notes=notes, ratings=ratings)

  (
    prescoringNoteModelOutput,
    prescoringRaterModelOutput,
    prescoringNoteTopicClassifier,
    prescoringPflipClassifier,
    prescoringPcrhClassifier,
    prescoringMetaOutput,
    prescoringScoredNotes,
    empiricalTotals,
    empiricalCurves,
  ) = run_prescoring(
    args,
    notes=prescoringNotesInput,
    ratings=prescoringRatingsInput,
    noteStatusHistory=noteStatusHistory,
    userEnrollment=userEnrollment,
    postSelectionSimilarityValues=postSelectionSimilarityValues,
    seed=seed,
    enabledScorers=enabledScorers,
    runParallel=runParallel,
    dataLoader=dataLoader,
    useStableInitialization=useStableInitialization,
    checkFlips=False,
    previousRatingCutoffTimestampMillis=previousRatingCutoffTimestampMillis,
    maxWorkers=maxWorkers,
  )

  logger.info("We invoked run_scoring and are now in between prescoring and scoring.")
  if writePrescoringScoringOutputCallback is not None:
    with c.time_block("Writing prescoring output."):
      writePrescoringScoringOutputCallback(
        prescoringNoteModelOutput,
        prescoringRaterModelOutput,
        prescoringNoteTopicClassifier,
        prescoringPflipClassifier,
        prescoringMetaOutput,
        prescoringScoredNotes,
        empiricalTotals,
        empiricalCurves,
      )
  logger.info("Starting final scoring")

  scoredNotes, newNoteStatusHistory, auxiliaryNoteInfo, _ = run_final_note_scoring(
    args,
    notes=notes,
    ratings=ratings,
    noteStatusHistory=noteStatusHistory,
    userEnrollment=userEnrollment,
    seed=seed,
    pseudoraters=pseudoraters,
    enabledScorers=enabledScorers,
    strictColumns=strictColumns,
    runParallel=runParallel,
    dataLoader=dataLoader,
    useStableInitialization=useStableInitialization,
    prescoringNoteModelOutput=prescoringNoteModelOutput,
    prescoringRaterModelOutput=prescoringRaterModelOutput,
    noteTopicClassifier=prescoringNoteTopicClassifier,
    pflipClassifier=prescoringPflipClassifier,
    pcrhClassifier=prescoringPcrhClassifier,
    prescoringMetaOutput=prescoringMetaOutput,
    checkFlips=checkFlips,
    previousScoredNotes=previousScoredNotes,
    previousAuxiliaryNoteInfo=previousAuxiliaryNoteInfo,
    previousRatingCutoffTimestampMillis=previousRatingCutoffTimestampMillis,
    empiricalTotals=empiricalTotals,
    empiricalCurves=empiricalCurves,
    maxWorkers=maxWorkers,
  )

  logger.info("Starting contributor scoring")

  helpfulnessScores = run_contributor_scoring(
    ratings=ratings,
    scoredNotes=scoredNotes,
    auxiliaryNoteInfo=auxiliaryNoteInfo,
    prescoringRaterModelOutput=prescoringRaterModelOutput,
    noteStatusHistory=newNoteStatusHistory,
    userEnrollment=userEnrollment,
    strictColumns=strictColumns,
  )

  return scoredNotes, helpfulnessScores, newNoteStatusHistory, auxiliaryNoteInfo
