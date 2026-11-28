from datetime import datetime, timezone
from typing import Optional

from sqlmodel import JSON, Column, Field, SQLModel


def now() -> datetime:
    return datetime.now(timezone.utc)


class Project(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    classes: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    created_at: datetime = Field(default_factory=now)


class Image(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    project_id: int = Field(foreign_key="project.id", index=True)
    filename: str
    path: str
    width: int
    height: int
    status: str = "new"  # new | done
    created_at: datetime = Field(default_factory=now)


class Annotation(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="image.id", index=True)
    class_name: str
    bbox: list[float] = Field(sa_column=Column(JSON))  # [x, y, w, h] in pixels
    # Mask outline as a flat list [x1, y1, x2, y2, ...] in pixels; None = box only
    polygon: Optional[list[float]] = Field(default=None, sa_column=Column(JSON))
    source: str = "manual"  # manual | yolo | sam
    score: Optional[float] = None


class Prediction(SQLModel, table=True):
    """Raw AI output for an image, kept separately from the human-approved annotations.
    It lets the editor open with pre-labels instantly, drives the review queue
    (uncertainty) and lets us measure how good the pre-labels were against the final labels."""
    id: Optional[int] = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="image.id", index=True)
    class_name: str
    bbox: list[float] = Field(sa_column=Column(JSON))
    polygon: Optional[list[float]] = Field(default=None, sa_column=Column(JSON))
    score: float
    kind: str = "text"  # text = prompted by label names | visual = "find similar" from an example
    created_at: datetime = Field(default_factory=now)


class EffortLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    image_id: int = Field(foreign_key="image.id", index=True)
    mode: str  # manual | assisted
    seconds: float
    clicks: int = 0
    keys: int = 0
    edits: int = 0
    accepted: int = 0
    rejected: int = 0
    created_at: datetime = Field(default_factory=now)


# ---- request bodies ----
class ProjectCreate(SQLModel):
    name: str
    classes: list[str] = []


class AnnotationIn(SQLModel):
    class_name: str
    bbox: list[float]
    polygon: Optional[list[float]] = None
    source: str = "manual"
    score: Optional[float] = None
