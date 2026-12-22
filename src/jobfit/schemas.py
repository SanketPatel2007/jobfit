"""Data shapes shared by the pipeline, the API and the UI."""

from pydantic import BaseModel, Field


class MissingSkill(BaseModel):
    name: str
    learn_url: str | None = None


class JobMatch(BaseModel):
    job_id: str
    title: str
    company: str | None = None
    location: str | None = None
    url: str | None = None
    score: float = Field(ge=0.0, le=1.0, description="Match score between 0 and 1")
    reasons: list[str] = []
    matched_skills: list[str] = []
    missing_skills: list[MissingSkill] = []


class MatchResponse(BaseModel):
    resume_skills: list[str] = []
    matches: list[JobMatch] = []
