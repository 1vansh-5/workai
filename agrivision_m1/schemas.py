
from pydantic import BaseModel, Field


class AssistantChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=4000)
    crop: str | None = Field(default=None, max_length=80)
    region: str | None = Field(default=None, max_length=120)
    conversation_id: int | None = Field(default=None, ge=1)


class AssistantChatResponse(BaseModel):
    answer: str
    intent: str
    evidence: list[dict] = Field(default_factory=list)
    conversation_id: int | None = None
    model: str
    persistence: str = "not_attempted"


class CropRecommendationRequest(BaseModel):
    N: float = Field(ge=0)
    P: float = Field(ge=0)
    K: float = Field(ge=0)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0)
