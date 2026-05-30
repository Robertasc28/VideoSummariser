#!/usr/bin/env python3
"""YouTube Video Summariser — fetches captions via YouTube Data API v3 and summarises with Ollama."""

import argparse
import os
import re
import sys
from urllib.parse import parse_qs, urlparse

import ollama
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)

load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def extract_video_id(url: str) -> str:
    """Extract the YouTube video ID from a variety of URL formats."""
    patterns = [
        r"(?:v=|vi=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:embed/)([A-Za-z0-9_-]{11})",
        r"(?:shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError(f"Could not extract video ID from URL: {url}")


def get_video_metadata(video_id: str) -> dict:
    """Fetch video title and description from the YouTube Data API v3."""
    if not YOUTUBE_API_KEY:
        return {"title": video_id, "description": ""}

    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        response = (
            youtube.videos()
            .list(part="snippet", id=video_id)
            .execute()
        )
        items = response.get("items", [])
        if not items:
            return {"title": video_id, "description": ""}
        snippet = items[0]["snippet"]
        return {
            "title": snippet.get("title", video_id),
            "description": snippet.get("description", ""),
        }
    except HttpError as e:
        print(f"Warning: YouTube API error fetching metadata: {e}", file=sys.stderr)
        return {"title": video_id, "description": ""}


def get_transcript(video_id: str, languages: list[str] | None = None) -> str:
    """Fetch and concatenate transcript text for a video."""
    langs = languages or ["en"]
    api = YouTubeTranscriptApi()
    try:
        snippets = api.fetch(video_id, languages=langs)
    except NoTranscriptFound:
        try:
            available = api.list(video_id)
            transcript_obj = next(iter(available))
            snippets = transcript_obj.fetch()
        except Exception as e:
            raise RuntimeError(f"No transcript available for video {video_id}: {e}") from e
    except TranscriptsDisabled as e:
        raise RuntimeError(f"Transcripts are disabled for video {video_id}") from e

    return " ".join(s.text for s in snippets)


def summarise_with_ollama(title: str, transcript: str, style: str, model: str = OLLAMA_MODEL) -> str:
    """Send the transcript to a local Ollama model and return the summary."""
    style_instructions = {
        "concise": "Provide a concise 3-5 sentence summary covering the main points without spoiling the video.",
        "detailed": "Provide a detailed summary with key points, main arguments, and conclusions without spoiling the video.",
        "bullets": "Provide a bullet-point summary of the key takeaways without spoiling the video.",
        "eli5": "Explain the video in simple terms as if to a complete beginner without spoiling the video.",
    }
    instruction = style_instructions.get(style, style_instructions["concise"])

    prompt = f"""You are summarising a YouTube video titled: "{title}"

Transcript:
{transcript}

Task: {instruction}

Summary:"""

    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
    )
    return response["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarise a YouTube video using local Ollama."
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument(
        "--style",
        choices=["concise", "detailed", "bullets", "eli5"],
        default="concise",
        help="Summary style (default: concise)",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="Preferred transcript language code (default: en)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Ollama model to use (default: {OLLAMA_MODEL})",
    )
    parser.add_argument(
        "--transcript-only",
        action="store_true",
        help="Print the raw transcript and exit without summarising",
    )
    args = parser.parse_args()

    model = args.model or OLLAMA_MODEL

    print(f"Extracting video ID from: {args.url}")
    video_id = extract_video_id(args.url)
    print(f"Video ID: {video_id}")

    print("Fetching video metadata...")
    metadata = get_video_metadata(video_id)
    print(f"Title: {metadata['title']}")

    print("Fetching transcript...")
    transcript = get_transcript(video_id, languages=[args.lang])
    word_count = len(transcript.split())
    print(f"Transcript fetched ({word_count} words)")

    if args.transcript_only:
        print("\n--- TRANSCRIPT ---\n")
        print(transcript)
        return

    print(f"Summarising with Ollama ({model}, style={args.style})...\n")
    summary = summarise_with_ollama(metadata["title"], transcript, args.style, model)

    print("=" * 60)
    print(f"TITLE: {metadata['title']}")
    print("=" * 60)
    print(summary)
    print("=" * 60)


if __name__ == "__main__":
    main()
