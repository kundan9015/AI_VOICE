from pydantic import BaseModel, Field


class PredictIntentRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class GenerateResponseRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    intent: str | None = None


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)
    speaking_rate: float = Field(default=1.0, ge=0.75, le=1.4)
