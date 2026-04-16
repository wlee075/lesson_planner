import csv
import io
import os
from dotenv import load_dotenv
import getpass
import re
import time
from unittest import result
import requests
from logger import FileLogger
import yt_dlp
from moviepy import VideoFileClip
from pathlib import Path
import gc
import pandas as pd

from langchain.chains import create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains.combine_documents import create_stuff_documents_chain

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
# Prompt for API key if not found in environment
if "GOOGLE_API_KEY" not in os.environ:
    os.environ["GOOGLE_API_KEY"] = getpass.getpass("Enter your Google AI API key: ")
youtube_api_key = os.getenv("YOUTUBE_API_KEY")
if not youtube_api_key:
    raise ValueError("YOUTUBE_API_KEY not found in .env")

_llm = None
_embedding_model = None

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    return _llm

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    return _embedding_model

VECTOR_DIR = Path("vectorstores")
VECTOR_DIR.mkdir(exist_ok=True)

LOG_PATH = '/Users/wyman/Desktop/lesson_planner/yt_dlp_debug.log'
DOWNLOAD_DIR = Path("/Users/wyman/Desktop/lesson_planner/downloads")
RAW_AUDIO = Path("/Users/wyman/Desktop/lesson_planner/raw_audio")

try:
    import resource
except ImportError:
    resource = None
import sys

def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _mem_mb():
    if resource is None:
        return "n/a"
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux usually KB
    if sys.platform == "darwin":
        return f"{usage / 1024 / 1024:.1f} MB"
    return f"{usage / 1024:.1f} MB"

def log_debug(message: str):
    line = f"[{_now()}] [PID {os.getpid()}] [MEM {_mem_mb()}] {message}"
    print(line, flush=True)


def download_video(url):
    # Create a fresh logger per call — a closed singleton breaks subsequent calls
    log = FileLogger(LOG_PATH)
    ydl_opts = {
        'logger': log,
        'verbose': True,
        'format': 'bestaudio/best',
        'outtmpl': str(DOWNLOAD_DIR / "%(title)s.%(ext)s"),
        'extractor_args': {
            'youtube': {
                'player_client': ['android'],
            }
        },
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # 1. Extract metadata WITHOUT downloading
            info = ydl.extract_info(url, download=False)

            # 2. Build final file path
            file_path = Path(ydl.prepare_filename(info))
            audio_path = RAW_AUDIO / f"{file_path.stem}.mp3"

            # 3. Check if file already exists
            if file_path.exists():
                print(f"File already exists: {file_path}")
                return str(file_path), str(audio_path)

            # 4. Download only if not exists
            ydl.download([url])

            return str(file_path), str(audio_path)

    finally:
        log.close()
        print(f"Log written to: {LOG_PATH}")

def get_summary_from_video(url):
    video_path, audio_path = download_video(url)
    convert_video_to_audio(video_path, audio_path, default_bitrate="192k")
    transcript, transcript_path = get_transcript(audio_path)
    db = create_or_load_vectorstore(transcript_path)
    summary = get_response_from_query(db, "Summarize this video")
    return video_path, audio_path, transcript, transcript_path, summary


def convert_video_to_audio(video_path, audio_path, default_bitrate="192k"):
    # 1. Skip if audio already exists
    if os.path.exists(audio_path):
        print(f"Audio already exists, skipping: {audio_path}")
        return audio_path

    # 2. Convert only if needed
    clip = VideoFileClip(video_path)
    try:
        clip.audio.write_audiofile(audio_path, bitrate=default_bitrate)
    finally:
        # 3. Proper resource cleanup (this part you did right)
        if clip.audio:
            clip.audio.close()
        clip.close()

    return audio_path

def get_transcript(audio_path, transcript_folder="transcripts"):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    
    os.makedirs(transcript_folder, exist_ok=True)
    
    file_name = os.path.splitext(os.path.basename(audio_path))[0]
    text_file_path = os.path.join(transcript_folder, f"{file_name}.txt")

    # Case 1: already exists: read
    if os.path.exists(text_file_path):
        with open(text_file_path, "r", encoding="utf-8") as txt:
            transcript = txt.read()
    
    # Case 2: generate transcript
    else:
        import whisper  # lazy import — only loads PyTorch when actually needed
        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
        transcript = result["text"]

        with open(text_file_path, "w", encoding="utf-8") as txt:
            txt.write(transcript)

    return transcript, text_file_path

def get_youtube_playlist_links(playlist_url, api_key):
    match = re.search(r"[?&]list=([^&]+)", playlist_url)
    if not match:
        raise ValueError("Could not find playlist ID in the URL.")

    playlist_id = match.group(1)
    page_token = None
    output = []

    while True:
        params = {
            "part": "snippet",
            "maxResults": 50,
            "playlistId": playlist_id,
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token

        response = requests.get(
            "https://www.googleapis.com/youtube/v3/playlistItems",
            params=params,
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()

        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            title = snippet.get("title")
            resource = snippet.get("resourceId", {})
            video_id = resource.get("videoId")

            if video_id:
                output.append({
                    "title": title,
                    "url": f"https://www.youtube.com/watch?v={video_id}"
                })

        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return output

def get_response_from_query(db, query, k=4):
    log_debug(f"SUMMARY start | query={query!r}")
    retriever = db.as_retriever(search_kwargs={"k": k})
    log_debug("SUMMARY retriever ready")

    SUMMARIZER_PROMPT = ChatPromptTemplate.from_template("""You are a summarizer. You write a summary of the video using following steps:

1.0: Analyze the content and generate 5 essential questions that, when answered, capture the main points and core meaning of the text.

2.0: When formulating your questions:
    2.1: Address the central theme or argument.
    2.2: Identify key supporting ideas.
    2.3: Highlight important facts or evidence.
    2.4: Reveal the author's purpose or perspective.
    2.5: Explore any significant implications or conclusions.

3.0: Answer each question in 4-5 sentences. Use header [Core Concepts]. Include a specific example to illustrate your point.

4.0: Give a one sentence summary of the video with the header "[Summary]". This will be the start of your output.

5.0: Based on the materials in the [Core Concepts] section come up with 3 MCQ questions and answers with the header [MCQ Questions].

Context:
{context}
""")
    llm = get_llm()
    stuff_chain = create_stuff_documents_chain(llm, SUMMARIZER_PROMPT)
    log_debug("SUMMARY stuff_chain ready")

    retrieval_chain = create_retrieval_chain(retriever, stuff_chain)
    log_debug("SUMMARY retrieval_chain ready")

    response = retrieval_chain.invoke({"input": query})
    log_debug("SUMMARY invoke done")

    answer = response["answer"]
    log_debug(f"SUMMARY chars={len(answer)}")
    return answer


def create_or_load_vectorstore(transcript_path: str) -> FAISS:
    transcript_path = Path(transcript_path)

    if not transcript_path.exists():
        raise FileNotFoundError(f"{transcript_path} not found")

    embedding_model = get_embedding_model()
    doc_id = transcript_path.stem
    save_path = VECTOR_DIR / doc_id
    log_debug(f"VECTORSTORE start | doc_id={doc_id} | save_path={save_path}")

    if save_path.exists():
        log_debug("VECTORSTORE cache hit")
        db = FAISS.load_local(
            str(save_path),
            embedding_model,
            allow_dangerous_deserialization=True
        )
        log_debug("VECTORSTORE load_local done")
        return db

    log_debug("VECTORSTORE cache miss")

    with open(transcript_path, "r", encoding="utf-8") as f:
        transcript = f.read()

    log_debug(f"VECTORSTORE transcript chars={len(transcript)}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    docs = text_splitter.create_documents([transcript])
    log_debug(f"VECTORSTORE chunks={len(docs)}")

    db = FAISS.from_documents(docs, embedding_model)
    log_debug("VECTORSTORE from_documents done")

    db.save_local(str(save_path))
    log_debug("VECTORSTORE save_local done")

    return db


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    """Extract text between two section markers from LLM output."""
    start = text.find(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    if end_marker:
        end = text.find(end_marker, start)
        if end == -1:
            return text[start:].strip()
        return text[start:end].strip()
    return text[start:].strip()


def prepare_videos(total_videos, videos):
    prepared = []
    for index, video in enumerate(videos, start=1):
        url = video["url"]
        title = video.get("title", "")
        print(f"Processing {index}/{total_videos}: {title or url}")
        video_path, audio_path = download_video(url)
        convert_video_to_audio(video_path, audio_path, default_bitrate="192k")
        _, transcript_path = get_transcript(audio_path)

        prepared.append({
            "index": index,
            "url": url,
            "title": title,
            "video_path": video_path,
            "transcript_path": transcript_path,
        })
    return prepared

def summarize_prepared_videos(prepared, output_path, playlist_url):
    rows_by_url = {}

    for item in prepared:
        with open(item["transcript_path"], "r", encoding="utf-8") as f:
            transcript = f.read()

        db = create_or_load_vectorstore(item["transcript_path"])
        summary = get_response_from_query(db, "Summarize this video")

        rows_by_url = save_summary_to_csv(
            rows_by_url=rows_by_url,
            url=item["url"],
            video_path=item["video_path"],
            transcript=transcript,
            summary=summary,
            row_number=item["index"],
            playlist_url=playlist_url,
        )

    return write_rows_to_csv(rows_by_url, output_path)


def build_playlist(
    playlist_url: str,
    video_urls: list[str],
    limit: int,
    start: int,
    end: int,
    output_path: str = "KYC Weekly Lesson Plan 2.csv",
) -> str:
    """
    Build a lesson-plan CSV from either a YouTube playlist or a list of video URLs.

    Supported modes
    ---------------
    1. Full playlist (default)
       - Provide `playlist_url` only
       - Processes all videos in the playlist

    2. First n videos
       - Provide `playlist_url` and `limit`
       - Processes the first `limit` videos

    3. Range of videos (1-based inclusive)
       - Provide `playlist_url`, `start`, and `end`
       - Example: start=3, end=5 processes videos 3, 4, and 5

    4. Explicit list of video URLs
       - Provide `video_urls`
       - Processes only those videos

    Raises
    ------
    ValueError
        If the input is ambiguous or incomplete:
        - both `playlist_url` and `video_urls` are provided
        - neither `playlist_url` nor `video_urls` is provided
        - both `limit` and `start`/`end` are provided
        - only one of `start` or `end` is provided
        - playlist-specific controls are used with `video_urls`
        - invalid values for `limit`, `start`, or `end`

    Returns
    -------
    str
        Path to the saved CSV file.
    """
    # Validate source input
    if playlist_url and video_urls:
        raise ValueError(
            "Ambiguous input: provide either playlist_url or video_urls, not both. "
            "Please clarify which source to use."
        )

    if not playlist_url and not video_urls:
        raise ValueError(
            "Missing input: provide either playlist_url or video_urls. "
            "Please clarify what should be processed."
        )

    # Validate mode combinations
    has_range = (start is not None) or (end is not None)

    if limit is not None and has_range:
        raise ValueError(
            "Ambiguous input: provide either limit or start/end range, not both. "
            "Please clarify which mode you want."
        )

    if (start is None) ^ (end is None):
        raise ValueError(
            "Incomplete range: both start and end must be provided together. "
            "Please clarify the range."
        )

    if video_urls is not None and (limit is not None or start is not None or end is not None):
        raise ValueError(
            "Invalid input: limit, start, and end can only be used with playlist_url, "
            "not with video_urls. Please clarify the intended mode."
        )

    # Validate numeric values
    if limit is not None and limit < 1:
        raise ValueError("Invalid limit: limit must be >= 1.")

    if start is not None and start < 1:
        raise ValueError("Invalid range: start must be >= 1.")

    if end is not None and end < start:
        raise ValueError("Invalid range: end must be >= start.")

    # Resolve videos to process
    if video_urls is not None:
        videos = [{"title": "", "url": url} for url in video_urls]
        source_label = "explicit_video_list"
    else:
        videos = get_youtube_playlist_links(playlist_url, youtube_api_key)
        source_label = playlist_url

        if start is not None and end is not None:
            # 1-based inclusive -> Python slice
            videos = videos[start - 1:end]
        elif limit is not None:
            videos = videos[:limit]
        # else: full playlist by default

    columns = [
        "Playlist", "S/No.", "Video Title", "Video URL", "Related To Projects",
        "Raw Text", "Summary", "Core concepts", "Questions to ask",
    ]

    # Write column headers fresh at the start
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(columns)

    total_videos = len(videos)
    prepared = prepare_videos(total_videos, videos)
    summarize_prepared_videos(prepared, output_path, playlist_url)
    print(f"Saved {output_path}")
    return output_path

def write_rows_to_csv(rows_by_url: dict, output_path: str = "KYC Weekly Lesson Plan.csv") -> str:
    columns = [
        "Playlist", "S/No.", "Video Title", "Video URL", "Related To Projects",
        "Raw Text", "Summary", "Core concepts", "Questions to ask",
    ]

    df = pd.DataFrame(rows_by_url.values())

    if df.empty:
        df = pd.DataFrame(columns=columns)
    else:
        df = df[columns]
        df["S/No."] = range(1, len(df) + 1)

    df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)
    print(f"Saved {len(df)} rows to {output_path}")
    return output_path


def save_summary_to_csv(
    rows_by_url: dict,
    url: str,
    video_path: str,
    transcript: str,
    summary: str,
    row_number: int = 1,
    playlist_url: str = "",
) -> dict:
    """
    Update in-memory rows keyed by video URL.
    Caller writes the CSV once at the end.
    """

    title = Path(video_path).stem

    parsed_summary = _extract_section(summary, "[Summary]", "[Core Concepts]")
    core_concepts = _extract_section(summary, "[Core Concepts]", "[MCQ Questions]")
    mcq = _extract_section(summary, "[MCQ Questions]", None)

    rows_by_url[url] = {
        "Playlist": playlist_url,
        "S/No.": row_number,
        "Video Title": title,
        "Video URL": url,
        "Related To Projects": "",
        "Raw Text": transcript,
        "Summary": parsed_summary,
        "Core concepts": core_concepts,
        "Questions to ask": mcq,
    }

    return rows_by_url

# def save_summary_to_csv(
#     url: str,
#     video_path: str,
#     transcript: str,
#     summary: str,
#     output_path: str = "KYC Weekly Lesson Plan.csv",
#     row_number: int = 1,
#     playlist_url: str = "",
# ) -> str:
#     """
#     Parse the LLM summary output and append a single video row to a CSV.

#     Parameters
#     ----------
#     url          : YouTube video URL
#     video_path   : local path of the downloaded file (used to derive title)
#     transcript   : raw transcript text
#     summary      : full LLM output containing [Summary], [Core Concepts], [MCQ Questions]
#     output_path  : CSV file to write/append to (default matches KYC lesson plan name)
#     row_number   : S/No. value for this row

#     Returns
#     -------
#     str : path to the saved CSV file
#     """
#     title = Path(video_path).stem

#     parsed_summary = _extract_section(summary, "[Summary]", "[Core Concepts]")
#     core_concepts = _extract_section(summary, "[Core Concepts]", "[MCQ Questions]")
#     mcq = _extract_section(summary, "[MCQ Questions]", None)

#     columns = [
#         "Playlist", "S/No.", "Video Title", "Video URL", "Related To Projects",
#         "Raw Text", "Summary", "Core concepts", "Questions to ask",
#     ]

#     row = {
#         "Playlist": playlist_url,
#         "S/No.": row_number,
#         "Video Title": title,
#         "Video URL": url,
#         "Related To Projects": "",
#         "Raw Text": transcript,
#         "Summary": parsed_summary,
#         "Core concepts": core_concepts,
#         "Questions to ask": mcq,
#     }

#     file_exists = Path(output_path).exists()

#     with open(output_path, "a", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f, quoting=csv.QUOTE_ALL)
#         if not file_exists:
#             writer.writerow(columns)
#         writer.writerow([row.get(col, "") for col in columns])
#     print(f"Saved row {row_number} to {output_path}")
#     return output_path

