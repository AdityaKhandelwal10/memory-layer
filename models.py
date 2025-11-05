from pydantic import BaseModel
from typing import Optional, List


# Pydantic models for API requests/responses
class MessagePair(BaseModel):
    user_message: str
    bot_response: str
    user_id: str
    timestamp: Optional[str] = None

class RetrieveRequest(BaseModel):
    user_id: str
    current_message: str
    top_k: int = 5  # How many memories to retrieve

class Memory(BaseModel):
    content: str
    timestamp: str
    relevance_score: float

class RetrieveResponse(BaseModel):
    memories: List[Memory]
    memory_context: str  # Formatted string to add to bot context