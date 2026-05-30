from fastapi import FastAPI, HTTPException
from typing import Literal

from app.summariser import (
    extract_video_id,
    get_video_metadata,
    get_transcript,
    summarise_with_ollama,
    OLLAMA_MODEL,
)

app = FastAPI()


@app.get("/")
def home():
    return {"message": "API is running"}


@app.get("/summarise/{video_id}")
def summarise(
    video_id: str,
    style: Literal["concise", "detailed", "bullets", "eli5"] = "concise",
    lang: str = "en",
    model: str | None = None,
):
    metadata = get_video_metadata(video_id)

    try:
        transcript = get_transcript(video_id, languages=[lang])
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))

    resolved_model = model or OLLAMA_MODEL
    summary = summarise_with_ollama(metadata["title"], transcript, style, resolved_model)

    return {
        "video_id": video_id,
        "title": metadata["title"],
        "style": style,
        "model": resolved_model,
        "summary": summary,
    }


@app.get("/transcript/{video_id}")
def transcript(video_id: str, lang: str = "en"):
    try:
        text = get_transcript(video_id, languages=[lang])
    except RuntimeError as e:
        raise HTTPException(status_code=422, detail=str(e))

    return {
        "video_id": video_id,
        "lang": lang,
        "word_count": len(text.split()),
        "transcript": text,
    }
