from multiprocessing import Pool
import re
from typing import Optional, Tuple

from .. import constants as c

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


CLASSES = ["None", "AiGenerated", "EngagementBait", "StolenContent", "Impersonation"]
UNASSIGNED_THRESHOLD = 0.99
MIN_DF = 25
MAX_DF = 0.25

_AI_MODELS = (
  r"(?:ai|a\.i\.|artificial intelligence|grok|midjourney|sora|veo ?\d?|chatgpt|dall-?e"
  r"|stable diffusion|gemini|kling|runway)"
)
_IA = (
  r"(?:ia|i\.a\.|inteligencia artificial|inteligência artificial|intelligence artificielle"
  r"|intelligenza artificiale)"
)

seedTerms = {
  "AiGenerated": [
    r"\bai[- ]?(?:generated|created|made|edited|altered|enhanced|image|images|video|videos|photo"
    r"|picture|art|slop|fake)\b",
    r"\b(?:generated|created|made|edited|altered|produced|manipulated|fabricated|rendered)"
    rf" (?:with|by|using|via) (?:an? |the )?{_AI_MODELS}\b",
    r"\b(?:gerad[ao]s?|generad[ao]s?|cread[ao]s?|criad[ao]s?|hech[ao]s?|feit[ao]s?|fabricad[ao]s?"
    r"|editad[ao]s?|manipulad[ao]s?)"
    rf" (?:por|con|com|mediante|usando|via) (?:una? |uma? |la |a )?{_IA}\b",
    rf"\b(?:imagen|imagem|vídeo|video|foto) (?:de |con |com )?{_IA}\b",
    r"\b(?:généré|générée|créé|créée)e?s? (?:par|avec) (?:l'|une? )?(?:ia|intelligence artificielle)\b",
    r"\bki[- ](?:generiert|erstellt|bild|video|fake)",
    r"\b(?:mit|von|durch) (?:einer )?ki (?:generiert|erstellt|erzeugt)",
    r"\byapay zek[aâ]",
    r"\bdeep ?fakes?\b",
    r"\bsynthid\b",
    r"\bhive ?moderation\b",
    r"\bsightengine\b",
    r"\bai[- ]detect(?:or|ion)",
    r"\bwasitai\b",
    r"\bgenerative ai\b",
    r"\bia generativa\b",
    r"ai生成",
    r"生成ai",
    r"aiで(?:作|生成)",
    r"ai画像",
    r"ai動画",
    r"ai作成",
  ],
  "EngagementBait": [
    r"\bengagement[- ]?(?:bait|baiting|farm|farming|farmer|farmers)\b",
    r"\brage[- ]?bait",
    r"\b(?:farm|farms|farming|farmed) (?:for )?"
    r"(?:engagement|impressions|interactions|likes|followers|views|clicks)\b",
    r"\bimpressions? farm",
    r"\bbait(?:ing)? (?:for )?(?:engagement|interactions|replies|impressions)\b",
    r"\bgranja de (?:interacciones|seguidores)",
    r"\bcebo de (?:interacci[oó]n|interacciones|engagement)",
    r"\bisca de (?:engajamento|cliques)",
    r"\bca[çc]a[- ]?(?:cliques|engajamento|likes)",
    r"\bfarm(?:ar|ando) (?:engajamento|intera[çc][õo]es)",
    r"\betkile[şs]im (?:kasma|tuza[ğg][ıi]|çiftli[ğg]i)",
    r"インプレ(?:稼ぎ|ゾンビ|目的)",
    r"\bumpan (?:interaksi|engagement)",
  ],
  "StolenContent": [
    r"\bstolen (?:content|video|videos|post|posts|art|artwork|image|images|photo|photos|clip|clips"
    r"|tweet|joke|from)\b",
    r"\bstea(?:l|ls|ling) (?:content|videos|posts|art|artwork|images|photos|clips|tweets|jokes)\b",
    r"\bstole (?:this|the|their|his|her)\b",
    r"\b(?:content|video|art|image|photo) theft\b",
    r"\bplagiar",
    r"\bfreeboot",
    r"\bwithout (?:giving |any |proper )?"
    r"(?:credit|crediting|attribution|permission from the (?:creator|artist|owner))",
    r"\buncredited\b",
    r"\bnot the original (?:creator|owner|artist|poster|uploader|photographer)\b",
    r"\boriginal (?:creator|artist|owner|uploader|photographer)\b",
    r"\bverbatim cop(?:y|ied)\b",
    r"\bcopied (?:word for word|verbatim)\b",
    r"\b(?:repost(?:ed|ing|s)?|re-?upload(?:ed|ing|s)?)"
    r" (?:without|from (?:the )?(?:original|creator|account))",
    r"\bcontenido robado",
    r"\bsin (?:dar |darle |los )?cr[ée]ditos?\b",
    r"\bcreador(?:a)? original\b",
    r"\bconte[úu]do roubado",
    r"\bsem (?:dar |os )?cr[ée]ditos?\b",
    r"\bcriador(?:a)? original\b",
    r"\bsans (?:cr[ée]diter|citer l'auteur)",
    r"\bcr[ée]ateur original",
    r"\bvol de contenu",
    r"\b[çc]al[ıi]nt[ıi]\b",
    r"無断転載",
    r"無断使用",
    r"パクリ",
    r"パクツイ",
    r"コピペ",
    r"転載(?:したもの|されたもの|です|元)",
    r"コピーしたもの",
  ],
  "Impersonation": [
    r"\bimpersonat",
    r"\bparody (?:account|profile|page)",
    r"\bfan (?:account|page)\b",
    r"\bfake (?:account|profile|page)\b",
    r"\bnot (?:the |an |a )?(?:official|real|verified|authentic|genuine)"
    r" (?:account|profile|page|handle)\b",
    r"\bunofficial (?:account|profile|page)\b",
    r"\b(?:is not|isn't|not) (?:run|operated|owned|managed) by\b",
    r"\bcuenta (?:de )?parodia",
    r"\bcuenta (?:falsa|no oficial)",
    r"\bno es (?:la |una )?cuenta oficial",
    r"\bsuplant",
    r"\bse hace pasar por",
    r"\bconta (?:de )?par[óo]dia",
    r"\bconta (?:falsa|n[ãa]o oficial)",
    r"\bn[ãa]o [ée] (?:a |uma )?conta oficial",
    r"\bse passando por",
    r"\bcompte (?:parodique|parodie|fan)",
    r"\busurpation d'identit",
    r"\bn'est pas (?:le|un) compte officiel",
    r"\bparodie-?(?:account|konto)",
    r"\bkein offizieller (?:account|kanal)",
    r"\bresmi hesab[ıi] de[ğg]il",
    r"\bparodi hesap",
    r"\bsahte hesap",
    r"\bakun (?:palsu|parodi)",
    r"\bbukan akun resmi",
    r"なりすまし",
    r"偽アカウント",
    r"公式アカウントではありません",
    r"非公式アカウント",
  ],
}
EXCLUDED_SUBSTRINGS = [
  "generat", "generad", "gerad", "généré", "generiert", "deepfake", "synthid", "hivemoderation",
  "sightengine", "wasitai", "yapay", "zeka", "bait", "farm", "engag", "clickbait", "stolen", "stole",
  "steal", "theft", "plagiar", "freeboot", "credit", "crédit", "verbatim", "robad", "roubad",
  "impersonat", "parod", "suplant", "unofficial", "oficial", "officiel", "offiziell",
  "なりすまし", "偽アカウント", "無断転載", "転載", "無断使用", "パクリ", "パクツイ", "コピペ", "コピー",
  "ai生成", "生成ai", "ai画像", "ai動画", "インプレ",
]
EXCLUDED_TOKENS = {"ai", "ia", "ki", "fake", "fan", "original", "uncredited", "poster"}

SEED_REGEX = re.compile("|".join(f"(?P<{k}>{'|'.join(v)})" for k, v in seedTerms.items()))
SEED_PREFILTERS = [re.compile(p.replace(r"\b", "")) for v in seedTerms.values() for p in v]


def lowercase_text(summaries: pd.Series) -> np.ndarray:
  return summaries.fillna("").astype(str).str.replace("&amp;", "&", regex=False).str.lower().to_numpy()


def _seed_labels_chunk(texts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
  labels = np.zeros(len(texts), np.int64)
  conflicted = np.zeros(len(texts), bool)
  for i, text in enumerate(texts):
    if not any(p.search(text) for p in SEED_PREFILTERS):
      continue
    found = {k for m in SEED_REGEX.finditer(text) for k, v in m.groupdict().items() if v}
    if len(found) == 1:
      labels[i] = CLASSES.index(found.pop())
    elif len(found) > 1:
      conflicted[i] = True
  return labels, conflicted


def seed_labels(texts: np.ndarray, workers: int = 1) -> Tuple[np.ndarray, np.ndarray]:
  if workers <= 1 or len(texts) < 10000:
    return _seed_labels_chunk(texts)
  with Pool(workers) as pool:
    parts = pool.map(_seed_labels_chunk, np.array_split(texts, workers * 4))
  return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def regression_text(texts: np.ndarray) -> np.ndarray:
  noUrls = [re.sub(r"https?://\S+", " ", s) for s in texts]
  return np.array([s.replace("_", " ").replace("/", " ") for s in noUrls], dtype=object)


def fit_claim_classifier(texts: np.ndarray, labels: np.ndarray, conflicted: np.ndarray) -> Pipeline:
  regressionTexts = regression_text(texts[~conflicted])
  vocabulary = CountVectorizer(strip_accents="unicode", min_df=MIN_DF, max_df=MAX_DF)
  vocabulary.fit(regressionTexts)
  stopWords = [
    v
    for v in vocabulary.vocabulary_
    if v in EXCLUDED_TOKENS or any(b in v for b in EXCLUDED_SUBSTRINGS)
  ]
  pipe = Pipeline(
    [
      (
        "UnigramEncoder",
        CountVectorizer(
          strip_accents="unicode", min_df=MIN_DF, max_df=MAX_DF, stop_words=stopWords
        ),
      ),
      ("tfidf", TfidfTransformer()),
      ("Classifier", LogisticRegression(max_iter=1000)),
    ]
  )
  pipe.fit(regressionTexts, labels[~conflicted])
  return pipe


def assign_claim_types(
  pipe: Pipeline, texts: np.ndarray, labels: np.ndarray, conflicted: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
  if len(texts) == 0:
    return np.zeros(0, np.int64), np.zeros(0)
  probs = softmax(pipe.decision_function(regression_text(texts)), axis=1)
  final = probs.argmax(axis=1)
  for k in range(1, len(CLASSES)):
    final[(labels == k) & (1 - probs[:, k] <= UNASSIGNED_THRESHOLD)] = k
  for i in np.flatnonzero(conflicted):
    matched = [
      CLASSES.index(g) for m in SEED_REGEX.finditer(texts[i]) for g, v in m.groupdict().items() if v
    ]
    final[i] = max(matched, key=lambda k: probs[i, k])
  return final, probs[np.arange(len(final)), final]


def classify_claim_types(
  notes: pd.DataFrame, pipe: Optional[Pipeline] = None, workers: int = 1
) -> Tuple[pd.DataFrame, Pipeline]:
  notes = notes[notes[c.classificationKey] == c.misleading]
  texts = lowercase_text(notes[c.summaryKey])
  labels, conflicted = seed_labels(texts, workers)
  if pipe is None:
    pipe = fit_claim_classifier(texts, labels, conflicted)
  final, prob = assign_claim_types(pipe, texts, labels, conflicted)
  claimTypes = pd.DataFrame(
    {
      c.noteIdKey: notes[c.noteIdKey].to_numpy(np.int64),
      "seedLabel": np.array(CLASSES)[labels],
      "seedConflicted": conflicted,
      "claimType": np.array(CLASSES)[final],
      "claimProb": prob,
    }
  )
  return claimTypes, pipe
