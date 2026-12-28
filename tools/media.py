import sys
from pathlib import Path
try:
  from utils.logger import logger
  from utils.errors import tool_error
  from utils.retry import get_with_retry
except ModuleNotFoundError:
  sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
  from utils.logger import logger
  from utils.errors import tool_error
  from utils.retry import get_with_retry
import base64
import mimetypes
from pathlib import Path
from langchain_core.tools import tool
from tools.documents import validate_path
from langchain_core.messages import HumanMessage
from config import get_vision_llm, get_llm
from faster_whisper import WhisperModel
from functools import lru_cache
from youtube_transcript_api import YouTubeTranscriptApi
import cv2
import base64
import requests


youtube_client = YouTubeTranscriptApi()

@tool
def analyze_image(file_path:str,question:str)->dict:
   """Analyze an attached image and answer a visual question."""

   try:
      ext=Path(file_path).suffix.lower()

      if ext  not in {".jpg",".jpeg",".png",".webp"}:
         raise ValueError("Unsupported image format")
      path =validate_path(file_path,ext)

      encoded_image = base64.b64encode(
         path.read_bytes()
      ).decode("utf-8")

      mime_type = mimetypes.guess_type(path.name)[0]
      message = HumanMessage(
         content = [
            {
               "type":"text",
               "text":question
            },
            {
               "type":"image_url",
               "image_url":{
                  "url":f"data:{mime_type};base64,{encoded_image}"
               }
            }
         ]
      )

      response = get_vision_llm().invoke([message])

      return {
         "filename":path.name,
         "answer":response.content
      }
   except Exception as exc:
      return tool_error("analyze_image", type(exc).__name__, str(exc))


   
AUDIO_EXTENSIONS={
   ".mp3",".wav",".m4a",".ogg",".flac"
}

@lru_cache(maxsize=1)
def get_whisper():
    model=WhisperModel(
        "base",
        device="cpu",
        compute_type="int8"
    )
    return  model


@tool
def transcribe_audio(file_path:str)->dict:
   """Transcribe speech from an attached audio file."""

   try:
      ext = Path(file_path).suffix.lower()
      if ext not in AUDIO_EXTENSIONS:
         raise ValueError("Unsupported audio format.")

      path = validate_path(file_path,ext)

      import os
      google_key = os.getenv("GOOGLE_API_KEY")
      if google_key:
         try:
            from google import genai
            from google.genai import types
            mime = mimetypes.guess_type(path.name)[0] or "audio/mpeg"
            gclient = genai.Client(api_key=google_key)
            resp = gclient.models.generate_content(
               model=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"),
               contents=[
                  types.Part.from_bytes(data=path.read_bytes(), mime_type=mime),
                  "Transcribe this audio recording accurately word for word. Return only the transcript.",
               ],
            )
            text = (getattr(resp, "text", None) or "").strip()
            if text:
               return {"filename": path.name, "transcript": text}
         except Exception as g_exc:
            logger.warning("Gemini audio failed (%s): %s", type(g_exc).__name__, g_exc)

      model = get_whisper()

      segments,info=model.transcribe(
         str(path),
         beam_size=5, #consider top 5 prediction of the segment
         vad_filter=True #removes silences segments
      )

      return {
         "filename":path.name,
         "language":info.language,
         "duration":info.duration,
         "transcript":" ".join(
            segment.text.strip() for segment in segments
         )
      }
   except Exception as exc:
      return tool_error("transcribe_audio", type(exc).__name__, str(exc))
      
      
      
@tool
def youtube_transcript(video_id:str)->dict:
  """Retrieve English subtitles using an 11-character YouTube video ID."""

  try:
     transcript = youtube_client.fetch(
        video_id,
        languages=["en"]
     )
     return {
        "video_id":video_id,
        "transcript":" ".join(
           segment.text for segment in transcript),
        "segments":transcript.to_raw_data()

     }
  except Exception as exc:

    return tool_error("youtube_transcript", type(exc).__name__, str(exc))


VIDEO_EXTENSIONS = {".mp4",".avi",".mov",".mkv"}
@tool
def analyze_video(file_path:str,question:str)->dict:
   """Analyze an attached video file and answer a question about it."""
   cap=None

   try:
      ext=Path(file_path).suffix.lower()

      if ext not in VIDEO_EXTENSIONS:
         raise ValueError("Unsupported video format")

      path = validate_path(file_path,ext)

      cap = cv2.VideoCapture(str(path))

      if not cap.isOpened():
         raise ValueError("Unable to open video")
      total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

      if total_frames <= 0:
         raise ValueError("Invalid video frame count")

      fps = cap.get(cv2.CAP_PROP_FPS)

      if fps <= 0:
          raise ValueError("Invalid video FPS")

      interval = max(1, round(fps * 5))
      
      frames = []

      for position in range(0,total_frames,interval):
         
         cap.set(cv2.CAP_PROP_POS_FRAMES,position)

         success,frame = cap.read()

         if not success:
            continue

         success , buffer = cv2.imencode(".jpg",frame)

         if not success:
            continue
         
         encoded = base64.b64encode(buffer).decode("utf-8")

         frames.extend([
        {
            "type": "text",
            "text": f"Timestamp: {position / fps:.2f} seconds"
        },
        {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{encoded}"
            }
        }
    ])
         
      if not frames:
         raise ValueError("No readable frames found")
      
      observations = []
      batch_size = 3

      for i in range(0, len(frames), batch_size * 2):

          batch = frames[i:i + batch_size * 2]

          message = HumanMessage(content=[
              {
                  "type": "text",
                  "text": (
                      f"Question: {question}\n"
                      "Extract relevant visual observations "
                      "with timestamps. Do not invent missing details."
                  )
              },
              *batch
          ])
          response = get_vision_llm().invoke([message])

          observations.append(response.content)


      response = get_llm().invoke(
          f"""
          Question: {question}

          Video observations:
          {observations}

          Answer the question using the observations.
          If the evidence is insufficient, state that clearly.
          """
      )

      return {
          "filename": path.name,
          "frames_analyzed": len(frames) // 2,
          "batches_processed": len(observations),
          "answer": response.content
      }
   except Exception as exc:
        return tool_error("analyze_video", type(exc).__name__, str(exc))

   finally:
        if cap is not None:
            cap.release()
   

@tool
def chess_best_move(fen:str)->dict:
   """Calculate the best chess move from a FEN position."""

   try:

      response = get_with_retry(
         "https://stockfish.online/api/s/v2.php",
         params={
            "fen":fen,
            "depth":15
            },
            timeout =20
      )

      response.raise_for_status()

      return response.json()
   except Exception as exc:
      return tool_error("chess_best_move", type(exc).__name__, str(exc))
   
   

MEDIA_TOOLS = [
    analyze_image,
    transcribe_audio,
    youtube_transcript,
    analyze_video,
    chess_best_move
]    
      


      
