"""Wire format shared by the standalone MCP client and Dataset Manager."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Short = Annotated[str, Field(min_length=1, max_length=1500)]
OriginalStatus = Literal[
    "covered",
    "omitted",
    "description_error",
    "preparation_loss",
    "generator_miss",
    "uncertain",
    "unchecked",
]


class OriginalFinding(BaseModel):
    """Evidence from pixels, not prompt indices. Omitted on both sides is never a gain."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    subject: Short
    region: Short
    evidence: Short
    severity: Literal["critical", "important", "detail"]
    confidence: Literal["high", "medium", "low"]
    before: OriginalStatus
    after: OriginalStatus
    effect: Literal["improvement", "regression", "stable", "unrated"]


class OriginalCoverage(BaseModel):
    """Brief visual grounds per pass; omitted sections mean incomplete review."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    whole: Short | None = None
    subjects: Short | None = None
    pose: Short | None = None
    quantity: Short | None = None
    ownership: Short | None = None
    relations: Short | None = None
    details: Short | None = None
    background: Short | None = None
    revisit: Short | None = None


class FeaturePair(BaseModel):
    """Explicit semantic alignment; an empty side means addition or removal."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    feature: Short
    before: list[int]
    after: list[int]


class PromptCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    index: int = Field(ge=0)
    verdict: Literal["met", "partial", "missed", "uncertain", "not_visual"]
    evidence: Short


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    subject: Short
    regions: list[Short] = []
    comment: Short
    issue: Literal[
        "missing",
        "contradiction",
        "specificity",
        "owner",
        "quantity",
        "flattening",
        "representation_limit",
        "uncertain",
    ]
    severity: Literal["critical", "important", "detail"]
    confidence: Literal["high", "medium", "low"]
