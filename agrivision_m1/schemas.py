from typing import Literal

from pydantic import BaseModel, Field


class ImagePredictionContext(BaseModel):
    crop: str = Field(min_length=1, max_length=80)
    condition: str = Field(min_length=1, max_length=160)
    score: float = Field(ge=0, le=1)


class AssistantChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=4000)
    crop: str | None = Field(default=None, max_length=80)
    region: str | None = Field(default=None, max_length=120)
    conversation_id: int | None = Field(default=None, ge=1)
    language: Literal["auto", "en", "hi", "hinglish"] = "auto"
    image_prediction: ImagePredictionContext | None = None


class AssistantChatResponse(BaseModel):
    answer: str
    intent: str
    evidence: list[dict] = Field(default_factory=list)
    conversation_id: int | None = None
    model: str
    persistence: str = "not_attempted"
    language: str = "en"
    grounded: bool = False
    validation: str = "not_checked"
    image_prediction: dict | None = None


class CropRecommendationRequest(BaseModel):
    N: float = Field(ge=0)
    P: float = Field(ge=0)
    K: float = Field(ge=0)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0)
