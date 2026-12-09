import random

from lm_eval.tasks.mmlu_pro.utils import doc_to_text, fewshot_to_target, fewshot_to_text  # noqa: F401

SAMPLE_SIZE = 500
SAMPLE_SEED = 1234


def sample_500(dataset):
    """A fixed 500-question sample of the test split; the 70-row validation split (the few-shot pool) passes whole."""
    if len(dataset) <= SAMPLE_SIZE:
        return dataset
    return dataset.select(sorted(random.Random(SAMPLE_SEED).sample(range(len(dataset)), SAMPLE_SIZE)))
