noteIdKey = "noteId"
tweetIdKey = "tweetId"
summaryKey = "summary"
classificationKey = "classification"
createdAtMillisKey = "createdAtMillis"
raterParticipantIdKey = "raterParticipantId"
helpfulnessLevelKey = "helpfulnessLevel"
helpfulGoodSourcesKey = "helpfulGoodSources"
ratingSourceBucketedKey = "ratingSourceBucketed"
finalRatingStatusKey = "finalRatingStatus"
decidedByKey = "decidedBy"
noteTopicKey = "noteTopic"
noteFactorKeys = ["coreNoteFactor1", "expansionNoteFactor1", "expansionPlusNoteFactor1"]

notHelpfulSourceFlagKeys = [
  "notHelpfulSourcesMissingOrUnreliable",
  "notHelpfulIrrelevantSources",
  "notHelpfulSpamHarassmentOrAbuse",
]

misleading = "MISINFORMED_OR_POTENTIALLY_MISLEADING"
currentlyRatedHelpful = "CURRENTLY_RATED_HELPFUL"
helpful = "HELPFUL"
notHelpful = "NOT_HELPFUL"
populationSampled = "POPULATION_SAMPLED"
nmrDueToMinStableCrhTimePrefix = "NmrDueToMinStableCrhTime"

suspectStructures = frozenset({"bare", "root", "search", "selfpost", "wikiconcept", "none"})
