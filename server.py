import os
from collections import OrderedDict
from typing import Optional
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

load_dotenv()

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

MAX_CACHED_VIDEOS = 30
video_transcripts = OrderedDict()
video_histories = OrderedDict()

class ChatRequest(BaseModel):
    video_id: str
    question: str
    transcript: Optional[str] = None
    clear_history: bool = False

def resolve_transcript(video_id: str, client_transcript: Optional[str]) -> str:
    if video_id in video_transcripts:
        video_transcripts.move_to_end(video_id)
        return video_transcripts[video_id]

    if client_transcript and client_transcript.strip():
        clean_text = client_transcript.strip()[:32000]
    else:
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
            clean_text = " ".join(chunk.text for chunk in fetched)[:32000]
        except TranscriptsDisabled:
            raise HTTPException(status_code=400, detail="Captions are disabled for this video.")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not load captions: {str(e)}")

    if len(video_transcripts) >= MAX_CACHED_VIDEOS:
        oldest_id, _ = video_transcripts.popitem(last=False)
        video_histories.pop(oldest_id, None)

    video_transcripts[video_id] = clean_text
    video_histories[video_id] = []
    return clean_text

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

    transcript = resolve_transcript(req.video_id, req.transcript)
    history = video_histories.setdefault(req.video_id, [])

    answer = chain.invoke({
        "context": transcript,
        "chat_history": history[-6:],
        "question": req.question
    })

    history.append(HumanMessage(content=req.question))
    history.append(AIMessage(content=answer))

    return {"answer": answer}
