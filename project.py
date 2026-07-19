"""
YouTube Video Summarizer
------------------------
Given a YouTube URL, fetches the transcript and applies map-reduce
summarization to handle videos that exceed the LLM context window.

Build steps:
1. Fetch transcript via youtube-transcript-api
2. Split transcript into manageable chunks
3. Summarize each chunk independently (map)
4. Merge chunk summaries into a final summary (reduce)
5. Deploy as Streamlit app with chapter timestamps
"""

import re
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.chains.summarize import load_summarize_chain

# ----------------------------
# Helper functions
# ----------------------------

def extract_video_id(url: str) -> str:
    """Extract the YouTube video ID from a variety of URL formats."""
    patterns = [
        r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
        r"youtu\.be\/([0-9A-Za-z_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Could not extract a valid video ID from the URL provided.")


def format_timestamp(seconds: float) -> str:
    """Convert seconds into HH:MM:SS or MM:SS format."""
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def fetch_transcript(video_id: str):
    """Step 1: Fetch transcript via youtube-transcript-api."""
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        return transcript_list
    except TranscriptsDisabled:
        raise RuntimeError("Transcripts are disabled for this video.")
    except NoTranscriptFound:
        raise RuntimeError("No transcript found for this video.")


def build_full_text_with_chapters(transcript_list):
    """Combine transcript entries into full text and keep chapter markers
    (one marker roughly every 2 minutes) for reference in the summary."""
    full_text = " ".join(entry["text"] for entry in transcript_list)

    chapters = []
    last_marked = -120
    for entry in transcript_list:
        if entry["start"] - last_marked >= 120:
            chapters.append((entry["start"], entry["text"]))
            last_marked = entry["start"]

    return full_text, chapters


def split_into_chunks(full_text: str, chunk_size: int = 4000, chunk_overlap: int = 200):
    """Step 2: Split transcript into manageable chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(full_text)
    return [Document(page_content=chunk) for chunk in chunks]


def summarize_documents(documents, api_key: str, model_name: str = "gpt-4o-mini"):
    """Steps 3 & 4: Map-reduce summarization."""
    llm = ChatOpenAI(model=model_name, temperature=0, openai_api_key=api_key)
    chain = load_summarize_chain(llm, chain_type="map_reduce")
    result = chain.invoke({"input_documents": documents})
    return result["output_text"]


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(page_title="YouTube Video Summarizer", page_icon="📺", layout="centered")

st.title("📺 YouTube Video Summarizer")
st.write(
    "Paste a YouTube URL below. This app fetches the transcript and "
    "uses map-reduce summarization so it can handle long videos that "
    "exceed a single LLM context window."
)

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("OpenAI API Key", type="password")
    model_name = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=0)
    chunk_size = st.slider("Chunk size (characters)", 1000, 8000, 4000, step=500)
    st.markdown("---")
    st.caption("Stack: youtube-transcript-api, LangChain, OpenAI, Streamlit")

video_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...")

if st.button("Summarize", type="primary"):
    if not video_url:
        st.warning("Please paste a YouTube URL first.")
    elif not api_key:
        st.warning("Please enter your OpenAI API key in the sidebar.")
    else:
        try:
            with st.spinner("Fetching transcript..."):
                video_id = extract_video_id(video_url)
                transcript_list = fetch_transcript(video_id)
                full_text, chapters = build_full_text_with_chapters(transcript_list)

            st.success(f"Transcript fetched ({len(full_text)} characters).")

            with st.spinner("Splitting transcript into chunks..."):
                documents = split_into_chunks(full_text, chunk_size=chunk_size)
            st.info(f"Split into {len(documents)} chunk(s).")

            with st.spinner("Summarizing (map-reduce)... this may take a moment."):
                summary = summarize_documents(documents, api_key=api_key, model_name=model_name)

            st.subheader("📝 Summary")
            st.write(summary)

            if chapters:
                st.subheader("⏱️ Chapter Timestamps")
                for start, text in chapters:
                    snippet = text[:60] + ("..." if len(text) > 60 else "")
                    st.write(f"**{format_timestamp(start)}** — {snippet}")

            st.video(f"https://www.youtube.com/watch?v={video_id}")

        except ValueError as e:
            st.error(f"Invalid URL: {e}")
        except RuntimeError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.markdown("---")
st.caption("Built with youtube-transcript-api, LangChain, OpenAI, and Streamlit.")