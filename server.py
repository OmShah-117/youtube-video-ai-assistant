import os
from collections import OrderedDict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()  # Reads GROQ_API_KEY from your local .env file

limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="YouTube Groq Assistant API")
app.state.limiter = limiter

@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Free usage limit reached (10 questions/hour). Please try again later!"}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Uses ONLY your Groq API key
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2, max_tokens=600)

prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful YouTube video assistant.
Answer ONLY from the provided video transcript below.
If the user greets you (e.g. hi, hello), greet them warmly and ask what they'd like to know about the video.
Use clean Markdown formatting (bullet points, bold text) when helpful.
If the context is insufficient to answer, just say you don't know based on the video.

Video Transcript:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

chain = prompt | llm | StrOutputParser()

# Cache transcripts & chat histories in RAM (max 30 videos)
MAX_CACHED_VIDEOS = 30
video_transcripts = OrderedDict()
video_histories = OrderedDict()

class ChatRequest(BaseModel):
    video_id: str
    question: str
    clear_history: bool = False

def get_transcript(video_id: str) -> str:
    if video_id in video_transcripts:
        video_transcripts.move_to_end(video_id)
        return video_transcripts[video_id]

    ytt_api = YouTubeTranscriptApi()
    try:
        transcript_list = ytt_api.list(video_id)
        try:
            transcript_obj = transcript_list.find_transcript(["en", "en-US", "en-GB"])
        except NoTranscriptFound:
            transcript_obj = next(iter(transcript_list))
            if transcript_obj.is_translatable:
                transcript_obj = transcript_obj.translate("en")

        fetched = transcript_obj.fetch()
        # Cap at ~32,000 chars (~25-30 min video) to stay well within Groq free tier TPM limits
        full_text = " ".join(chunk.text for chunk in fetched)[:32000]

        if len(video_transcripts) >= MAX_CACHED_VIDEOS:
            oldest_id, _ = video_transcripts.popitem(last=False)
            video_histories.pop(oldest_id, None)

        video_transcripts[video_id] = full_text
        video_histories[video_id] = []
        return full_text

    except TranscriptsDisabled:
        raise HTTPException(status_code=400, detail="Captions are disabled for this video.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not load captions: {str(e)}")

@app.get("/")
def health_check():
    return {"status": "online", "service": "YouTube Groq Assistant API"}

@app.post("/chat")
@limiter.limit("10/hour;30/day")
def chat(request: Request, req: ChatRequest):
    if len(req.question) > 500:
        raise HTTPException(status_code=400, detail="Question is too long (max 500 characters).")

    if req.clear_history:
        video_histories[req.video_id] = []
        return {"answer": "Chat memory cleared."}

    transcript = get_transcript(req.video_id)
    history = video_histories.setdefault(req.video_id, [])

    answer = chain.invoke({
        "context": transcript,
        "chat_history": history[-6:],
        "question": req.question
    })

    history.append(HumanMessage(content=req.question))
    history.append(AIMessage(content=answer))

    return {"answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
