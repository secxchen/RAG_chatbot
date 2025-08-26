from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime
from typing import List

class ModelName(str, Enum):
    GPT4_O = "gpt-4o"
    GPT4_O_MINI = "gpt-4o-mini"
    DeepSeek_Chat = "deepseek-chat"

class QueryInput(BaseModel):
    question: str
    session_id: str = Field(default=None)
    model: ModelName = Field(default=ModelName.DeepSeek_Chat)

class QueryResponse(BaseModel):
    answer: str
    rewrite_query: str
    session_id: str
    model: ModelName
    segment: str = Field(default=None)
    Hallucination_detection: str
    finalcontext: List[str]

class LLMQueryResponse(BaseModel):
    answer: str
    session_id: str
    model: ModelName

class DocumentInfo(BaseModel):
    id: int
    filename: str
    upload_timestamp: datetime

class DeleteFileRequest(BaseModel):
    file_id: int


