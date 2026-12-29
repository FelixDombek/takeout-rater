"""Tag cloud sources: curated/expanded vocabularies, library harvesting, WD-EVA02 tagger, and caption keywords."""

from takeout_rater.tagging.harvest import extract_photo_keywords, harvest_library_terms
from takeout_rater.tagging.vocabularies import (
    VOCAB_LABELS,
    get_vocab_matrix,
    get_vocab_status,
    load_vocab_terms,
)
from takeout_rater.tagging.wd_tagger import (
    WD_TAGGER_MODEL_ID,
    run_wd_tagger_job,
    tag_single_asset,
)
from takeout_rater.tagging.wd_tagger import (
    is_available as is_wd_tagger_available,
)

__all__ = [
    "VOCAB_LABELS",
    "WD_TAGGER_MODEL_ID",
    "extract_photo_keywords",
    "get_vocab_matrix",
    "get_vocab_status",
    "harvest_library_terms",
    "is_wd_tagger_available",
    "load_vocab_terms",
    "run_wd_tagger_job",
    "tag_single_asset",
]
