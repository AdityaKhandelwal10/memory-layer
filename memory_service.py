from fastapi import FastAPI, HTTPException, BackgroundTasks
from typing import List, Optional
import chromadb
import ollama
from datetime import datetime, timedelta
import json
import os

# Direct imports from local modules
from models import MessagePair

# Optional Redis client - working memory layer
try:
    from clients import redis_client
    REDIS_AVAILABLE = True
except Exception as e:
    print(f"Redis not available: {e}")
    redis_client = None
    REDIS_AVAILABLE = False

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
            model=os.getenv('OLLAMA_MODEL', "gemma3"),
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


def extract_and_store_memories(user_id: str, user_msg: str, bot_msg: str, timestamp: str):
    """
    Background task: Extract memories from conversation and store to ChromaDB.
    Runs asynchronously without blocking the conversation response.
    """
    try:
        # Extract memories using LLM
        memories = extract_memories_from_exchange(user_msg, bot_msg, user_id)
        
        if not memories:
            print(f"No memories extracted for user {user_id}")
            return
        
        # Store each memory in ChromaDB
        for idx, memory in enumerate(memories):
            memory_id = f"{user_id}_{timestamp}_{idx}"
            embedding = get_embedding(memory)
            
            memories_collection.add(
                embeddings=[embedding],
                documents=[memory],
                metadatas=[{
                    "user_id": user_id,
                    "timestamp": timestamp,
                    "user_message": user_msg[:200],
                }],
                ids=[memory_id]
            )
        
        print(f"Stored {len(memories)} memories for user {user_id}")
    
    except Exception as e:
        print(f"Background memory extraction failed: {e}")
        # Non-critical - don't crash the app


@app.post("/conversation")
async def store_conversation(message_pair: MessagePair, background_tasks: BackgroundTasks):
    """
    Core semantic memory endpoint.
    Extracts and stores long-term semantic facts to ChromaDB in background.
    """
    timestamp = message_pair.timestamp or datetime.now().isoformat()
    
    background_tasks.add_task(
        extract_and_store_memories,
        message_pair.user_id,
        message_pair.user_message,
        message_pair.bot_response,
        timestamp
    )
    
    return {"status": "success", "extraction": "queued"}


@app.get("/semantic_memories/{user_id}")
async def get_semantic_memories(user_id: str, query: str, top_k: int = 5):
    """
    Retrieve relevant semantic memories for user based on query.
    Uses vector similarity search in ChromaDB.
    """
    query_embedding = get_embedding(query)
    
    results = memories_collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"user_id": user_id}
    )
    
    memories = []
    if results['documents'] and results['documents'][0]:
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            relevance_score = 1.0 - distance
            memories.append({
                "content": doc,
                "timestamp": metadata['timestamp'],
                "relevance_score": round(relevance_score, 3)
            })
    
    return {"user_id": user_id, "memories": memories}


# === OPTIONAL WORKING MEMORY LAYER ===

@app.post("/working_memory/store")
async def store_working_memory(message_pair: MessagePair):
    """
    Optional: Store conversation to Redis working memory.
    Maintains last 10 messages with 1-hour TTL.
    """
    if not REDIS_AVAILABLE:
        raise HTTPException(status_code=503, detail="Working memory layer not configured")
    
    timestamp = message_pair.timestamp or datetime.now().isoformat()
    session_key = f"session:{message_pair.user_id}"
    
    message_data = {
        "user": message_pair.user_message,
        "bot": message_pair.bot_response,
        "timestamp": timestamp
    }
    
    try:
        redis_client.rpush(session_key, json.dumps(message_data))
        redis_client.ltrim(session_key, -10, -1)
        redis_client.expire(session_key, timedelta(hours=1))
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Redis error: {e}")


@app.get("/working_memory/{user_id}")
async def get_working_memory(user_id: str):
    """
    Optional: Retrieve conversation history from Redis.
    Returns last 10 messages for the session.
    """
    if not REDIS_AVAILABLE:
        raise HTTPException(status_code=503, detail="Working memory layer not configured")
    
    session_key = f"session:{user_id}"
    
    try:
        raw_messages = redis_client.lrange(session_key, 0, -1)
        messages = [json.loads(m) for m in raw_messages]
        return {"user_id": user_id, "messages": messages}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Redis error: {e}")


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
    """Health check showing available memory layers"""
    return {
        "status": "healthy",
        "service": "memory",
        "layers": {
            "semantic_memory": "available",
            "working_memory": "available" if REDIS_AVAILABLE else "unavailable"
        }
    }


if __name__ == "__main__":
    import uvicorn
    # Run the service on port 8000
    uvicorn.run(app, host="0.0.0.0", port=8000)