"""
Experiment configs: ONE file that fully describes ONE evaluation run.

WHY A CONFIG FILE?
------------------
A score like "faithfulness 0.91" is useless unless you know EXACTLY what produced
it: which chunk size? which prompt? which model? If those live only in your head
(or in command-line flags you forgot), you can't compare runs or repeat them.

So every run starts from a small YAML file, for example configs/baseline.yaml:

    name: baseline
    chunk_size: 200
    chunk_overlap: 20
    llm_model: gpt-4o-mini
    prompt_version: v1
    ...

The whole config is saved WITH the run in the database. Months later, you can
still see exactly how every number was made.

To try something new, copy the file, change ONE setting, and run it.
("One change at a time" from Phase 6: otherwise you can't tell what helped.)
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class RunConfig(BaseModel):
    """
    All the settings of one evaluation run. A setting with a value after `=` is optional.

    extra="forbid": an unknown setting is an ERROR. A typo like "chunk_sise: 500"
    would otherwise be silently ignored, and you'd evaluate the wrong thing.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)  # short label, e.g. "baseline"
    description: str = ""  # what this run tests, in your own words

    # ---- Data --------------------------------------------------------------
    dataset: str = "squad-dev-200q-seed42"  # folder name under data/datasets/
    # How many questions to use (the first N). None = all of them.
    sample: int | None = Field(default=None, ge=1)

    # ---- Retrieval -----------------------------------------------------------
    chunk_size: int = Field(default=200, ge=1)
    chunk_overlap: int = Field(default=20, ge=0)
    embedding_model: str = "text-embedding-3-small"
    top_k_documents: int = Field(default=10, ge=1)  # documents ranked for Recall/MRR/nDCG
    context_chunks: int = Field(default=5, ge=1)  # chunks given to the LLM

    # ---- Generation ----------------------------------------------------------
    llm_model: str = "gpt-4o-mini"
    prompt_version: str = "v1"

    # ---- Judging -------------------------------------------------------------
    judge_model: str = "gpt-4o-mini"
    # How many answers the judge works on AT THE SAME TIME. Higher = faster,
    # but too high and OpenAI answers "slow down" (rate limit errors).
    judge_concurrency: int = Field(default=8, ge=1, le=32)


def load_run_config(path: Path) -> RunConfig:
    """Read a YAML config file and check every setting."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain settings like 'name: baseline'")
    return RunConfig(**data)
