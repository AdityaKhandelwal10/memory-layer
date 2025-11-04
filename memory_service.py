from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import chromadb
import ollama
from datetime import datetime
import json
import os

# Initialize FastAPI app
app = FastAPI(title="Chatbot Memory Service")

# Initialize ChromaDB - it will persist to ./chroma_db directory
chroma_client = chromadb.PersistentClient(path="./chroma_db")

# Create or get the memories collection
# This is where all extracted memories will be stored as vectors
memories_collection = chroma_client.get_or_create_collection(
    name="user_memories",
    metadata={"hnsw:space": "cosine"}  # Use cosine similarity for retrieval
)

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


def extract_memories_from_exchange(user_msg: str, bot_msg: str, user_id: str) -> List[str]:
    """
    Use the LLM to extract important, memorable facts from a conversation exchange.
    
    This is the core of our memory extraction. We ask the LLM to identify facts
    worth remembering for future conversations.
    """
    
    extraction_prompt = f"""You are a memory extraction system. Given a conversation exchange, extract important facts worth remembering for future conversations with this user.

Focus on:
- User preferences, likes, and dislikes
- Problems or challenges the user is facing
- Solutions or advice that was helpful or unhelpful
- Personal information the user shared (goals, context, situation)
- Questions the user asked that might come up again

Do NOT extract:
- Generic pleasantries or greetings
- Information that's only relevant to this specific moment
- Bot's generic responses

Format your output as a JSON array of memory strings, each being a concise, factual statement.
Example: ["User prefers email communication over phone calls", "User is working on a Python project with API integration issues"]

Conversation:
User: {user_msg}
Bot: {bot_msg}

Extracted memories (JSON array only, no other text):"""

    try:
        # Call Ollama with your local model
        response = ollama.generate(
            model='gemma3:latest',  # Change to 'gemma2:2b' if you prefer
            prompt=extraction_prompt
        )
        
        # Parse the response - the LLM should return a JSON array
        memories_text = response['response'].strip()
        
        # Extract JSON array from the response
        # Sometimes LLMs wrap it in markdown code blocks
        if '```json' in memories_text:
            memories_text = memories_text.split('```json')[1].split('```')[0].strip()
        elif '```' in memories_text:
            memories_text = memories_text.split('```')[1].split('```')[0].strip()
        
        # Parse the JSON array
        memories = json.loads(memories_text)
        
        # Filter out empty strings and validate
        memories = [m.strip() for m in memories if m.strip()]
        
        return memories
    
    except Exception as e:
        print(f"Error extracting memories: {e}")
        # Fallback: return empty list rather than crashing
        return []


def get_embedding(text: str) -> List[float]:
    """
    Convert text into a vector embedding using Ollama's embedding model.
    This allows us to do semantic similarity search.
    """
    try:
        response = ollama.embed(
            model='nomic-embed-text:latest',
            input=text
        )
        # embeddings is now a sequence, get the first one
        return response['embeddings'][0]
    except Exception as e:
        print(f"Error getting embedding: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate embedding")


@app.post("/store_memory")
async def store_memory(message_pair: MessagePair):
    """
    API endpoint that Botpress calls after each conversation turn.
    Extracts and stores important memories from the exchange.
    """
    
    # Use current timestamp if not provided
    timestamp = message_pair.timestamp or datetime.now().isoformat()
    
    # Extract memories using LLM
    memories = extract_memories_from_exchange(
        message_pair.user_message,
        message_pair.bot_response,
        message_pair.user_id
    )
    
    if not memories:
        return {"status": "success", "memories_stored": 0, "message": "No significant memories extracted"}
    
    # Store each memory in ChromaDB
    for idx, memory in enumerate(memories):
        # Create a unique ID for this memory
        memory_id = f"{message_pair.user_id}_{timestamp}_{idx}"
        
        # Get embedding for the memory
        embedding = get_embedding(memory)
        
        # Store in ChromaDB
        memories_collection.add(
            embeddings=[embedding],
            documents=[memory],
            metadatas=[{
                "user_id": message_pair.user_id,
                "timestamp": timestamp,
                "user_message": message_pair.user_message[:200],  # Store snippet for reference
            }],
            ids=[memory_id]
        )
    
    return {
        "status": "success",
        "memories_stored": len(memories),
        "memories": memories
    }


@app.post("/retrieve_memories", response_model=RetrieveResponse)
async def retrieve_memories(request: RetrieveRequest):
    """
    API endpoint that Botpress calls before generating a response.
    Retrieves relevant memories for the user based on their current message.
    """
    
    # Get embedding for the current message
    query_embedding = get_embedding(request.current_message)
    
    # Search ChromaDB for relevant memories for this user
    results = memories_collection.query(
        query_embeddings=[query_embedding],
        n_results=request.top_k,
        where={"user_id": request.user_id}  # Only get memories for this specific user
    )
    
    # Format results
    memories = []
    if results['documents'] and results['documents'][0]:
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            # Convert distance to relevance score (lower distance = higher relevance)
            relevance_score = 1.0 - distance
            
            memories.append(Memory(
                content=doc,
                timestamp=metadata['timestamp'],
                relevance_score=round(relevance_score, 3)
            ))
    
    # Create formatted context string for the bot
    if memories:
        memory_context = "Here's what I remember about you:\n\n"
        for mem in memories:
            memory_context += f"- {mem.content}\n"
    else:
        memory_context = ""
    
    return RetrieveResponse(
        memories=memories,
        memory_context=memory_context
    )


@app.get("/user_memories/{user_id}")
async def get_all_user_memories(user_id: str, limit: int = 50):
    """
    Debugging endpoint to see all memories for a user.
    Useful for testing and understanding what's being stored.
    """
    
    # Get all memories for this user
    results = memories_collection.get(
        where={"user_id": user_id},
        limit=limit
    )
    
    memories = []
    if results['documents']:
        for doc, metadata in zip(results['documents'], results['metadatas']):
            memories.append({
                "content": doc,
                "timestamp": metadata['timestamp']
            })
    
    # Sort by timestamp descending (newest first)
    memories.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return {
        "user_id": user_id,
        "total_memories": len(memories),
        "memories": memories
    }


@app.get("/health")
async def health_check():
    """Simple health check endpoint"""
    return {"status": "healthy", "service": "memory"}


if __name__ == "__main__":
    import uvicorn
    # Run the service on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)