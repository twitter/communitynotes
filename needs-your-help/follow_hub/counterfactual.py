from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


GAUSSIAN_QUANTILES = np.array(
  [
    -0.92, -0.65, -0.61, -0.58, -0.55, -0.52, -0.49, -0.46, -0.43, -0.41,
    -0.38, -0.35, -0.33, -0.3, -0.28, -0.25, -0.22, -0.2, -0.17, -0.14,
    -0.12, -0.09, -0.07, -0.04, -0.01, 0.01, 0.04, 0.07, 0.09, 0.12,
    0.14, 0.17, 0.2, 0.22, 0.25, 0.28, 0.3, 0.33, 0.35, 0.38,
    0.41, 0.43, 0.46, 0.49, 0.52, 0.55, 0.58, 0.61, 0.65, 0.92,
  ]
)
VARIANTS = ["all", "likeNonFollowers", "likeFollowers", "nonFollowersOnly"]


@dataclass
class CounterfactualParams:
  coreCrhThreshold: float = 0.40
  coreMaxFactor: float = 0.5
  gaussianCrhThreshold: float = 0.51
  inertiaDelta: float = 0.01
  noteInterceptLambda: float = 0.15
  noteFactorLambda: float = 0.03
  ratingsPerNote: float = 40.0
  gaussianBandwidth: float = 0.1
  gaussianSmoothingWeight: float = 0.4
  gaussianSmoothingValue: float = 0.35
  gaussianAdaptiveWeightBase: int = 9
  gaussianPriorSlope: float = 0.5
  gaussianMinPrior: float = 0.2
  gaussianNegWeight: float = 1.75
  gaussianClip: Tuple[float, float] = (0.05, 0.8)


def mf_refit(
  helpful: np.ndarray,
  raterIntercept: np.ndarray,
  raterFactor: np.ndarray,
  weight: np.ndarray,
  globalIntercept: float,
  params: CounterfactualParams = CounterfactualParams(),
) -> Tuple[float, float]:
  y = helpful - globalIntercept - raterIntercept
  sw, swf, swff = weight.sum(), (weight * raterFactor).sum(), (weight * raterFactor**2).sum()
  a = np.array(
    [
      [sw + params.noteInterceptLambda * params.ratingsPerNote, swf],
      [swf, swff + params.noteFactorLambda * params.ratingsPerNote],
    ]
  )
  b = np.array([(weight * y).sum(), (weight * raterFactor * y).sum()])
  intercept, factor = np.linalg.solve(a, b)
  return float(intercept), float(factor)


def gaussian_crh_intercept(
  helpful: np.ndarray,
  raterFactor: np.ndarray,
  weight: np.ndarray,
  params: CounterfactualParams = CounterfactualParams(),
) -> float:
  keep = weight > 0
  helpful, raterFactor, weight = helpful[keep], raterFactor[keep], weight[keep]
  total = weight.sum()
  negative = helpful == 0
  variance = 1.0
  if negative.any():
    center = np.average(raterFactor[negative], weights=weight[negative])
    distance = np.abs(raterFactor[negative] - center)
    unexpected = (weight[negative] / (1 + np.exp(-200 * (distance - 0.14)))).sum()
    variance = min(unexpected / total * 3 + 1, 2.0)
  q = GAUSSIAN_QUANTILES
  kernel = np.exp(-0.5 * ((raterFactor[:, None] - q[None, :]) / params.gaussianBandwidth) ** 2)
  kernel = kernel / kernel.sum(axis=1, keepdims=True) * weight[:, None]
  kernel[negative] *= variance * params.gaussianNegWeight
  noteFactor = np.average((helpful - 0.5) * 2 * raterFactor, weights=weight)
  prior = np.minimum(
    params.gaussianPriorSlope * noteFactor * q + params.gaussianSmoothingValue,
    params.gaussianSmoothingValue,
  )
  prior = np.maximum(prior, params.gaussianMinPrior)
  if weight[raterFactor < 0].sum() < 3 or weight[raterFactor > 0].sum() < 3:
    prior = np.full_like(q, 0.1)
  base = params.gaussianAdaptiveWeightBase
  smoothing = np.log(max(total, base)) / np.log(base) * params.gaussianSmoothingWeight
  values = ((kernel * helpful[:, None]).sum(axis=0) + prior * smoothing) / (
    kernel.sum(axis=0) + smoothing
  )
  values = np.clip(values, *params.gaussianClip)
  return float(np.exp(np.log(values).mean()))


def variant_weights(follower: np.ndarray) -> Dict[str, np.ndarray]:
  n, nFollowers = len(follower), int(follower.sum())
  nOthers = n - nFollowers
  ones = np.ones(n)
  return {
    "all": ones,
    "likeNonFollowers": np.where(follower, 0.0, n / max(nOthers, 1)),
    "likeFollowers": np.where(follower, n / max(nFollowers, 1), 0.0),
    "nonFollowersOnly": np.where(follower, 0.0, 1.0),
  }


def fit_global_intercept(
  notes: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
  published: Dict[int, float],
  params: CounterfactualParams = CounterfactualParams(),
) -> float:
  keys = [k for k in notes if k in published and np.isfinite(published[k])]
  if not keys:
    return 0.0
  grid = np.round(np.arange(0.0, 0.41, 0.01), 2)
  errors = []
  for mu in grid:
    refit = [mf_refit(*notes[k], np.ones(len(notes[k][0])), mu, params)[0] for k in keys]
    errors.append(np.median(np.abs(np.array(refit) - np.array([published[k] for k in keys]))))
  return float(grid[int(np.argmin(errors))])


def note_counterfactuals(
  helpful: np.ndarray,
  follower: np.ndarray,
  raterIntercept: np.ndarray,
  raterFactor: np.ndarray,
  globalIntercept: float,
  publishedCore: Optional[Tuple[float, float]],
  publishedGaussian: Optional[float],
  params: CounterfactualParams = CounterfactualParams(),
) -> dict:
  weights = variant_weights(follower)
  core = {
    v: mf_refit(helpful, raterIntercept, raterFactor, w, globalIntercept, params)
    for v, w in weights.items()
  }
  gaussian = {
    v: gaussian_crh_intercept(helpful, raterFactor, w, params) for v, w in weights.items()
  }
  out = {
    "nFollowers": int(follower.sum()),
    "nNonFollowers": int((~follower).sum()),
    "globalIntercept": globalIntercept,
    "core": {"refit": {v: [round(a, 4), round(b, 4)] for v, (a, b) in core.items()}},
    "gaussian": {"refit": {v: round(x, 4) for v, x in gaussian.items()}},
  }
  if publishedCore is not None and all(np.isfinite(publishedCore)):
    i0, f0 = core["all"]
    out["core"]["published"] = [round(publishedCore[0], 4), round(publishedCore[1], 4)]
    out["core"]["shifted"] = {
      v: [round(publishedCore[0] + a - i0, 4), round(publishedCore[1] + b - f0, 4)]
      for v, (a, b) in core.items()
    }
  if publishedGaussian is not None and np.isfinite(publishedGaussian):
    out["gaussian"]["published"] = round(publishedGaussian, 4)
    out["gaussian"]["shifted"] = {
      v: round(publishedGaussian + x - gaussian["all"], 4) for v, x in gaussian.items()
    }
  return out
