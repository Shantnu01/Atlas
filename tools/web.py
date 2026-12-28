from langchain_core.tools import tool
from  dotenv import load_dotenv
import os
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
import html as html_lib
import re
from datetime import date
from urllib.parse import urlparse
import requests
import trafilatura

from ddgs import DDGS
from tavily import TavilyClient

load_dotenv()

TIMEOUT = 20
MAX_RESULTS = 5
MAX_CONTENT_LENGTH = 4000

WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WAYBACK_API = "https://archive.org/wayback/available"

HEADERS = {
    "User-Agent": "GAIAResearchAgent/1.0"
}


# helper tools

def get_json(url:str,params:dict)->dict:
  response =get_with_retry(
    url,
    params=params,
    headers=HEADERS,
    timeout=TIMEOUT
  )


  response.raise_for_status()

  data = response.json()

  if "error" in data:
    raise ValueError(str(data["error"]))

  return data


def _strip_html(raw: str) -> str:
  cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
  cleaned = re.sub(r"<[^>]+>", " ", cleaned)
  return re.sub(r"\s+", " ", html_lib.unescape(cleaned)).strip()


def extract_content(html:str)->str:
  content = trafilatura.extract(
    html,
    include_tables=True,
    include_comments=False,
    favor_recall=True
  )

  if not content:
    content = _strip_html(html)
  

  return content[:MAX_CONTENT_LENGTH]



@tool
def fallback_search(query:str)->dict:
  """Search the web using alternate search provider."""
  try:
    results = DDGS(timeout=TIMEOUT).text(
      query,
      max_results= MAX_RESULTS
    )
    return {
      "provider":"ddgs",
      "results":[
        {
          "title":item["title"],
          "url":item["href"],
          "content":item["body"]
        } for item in results
      ]
    }
  except Exception as exc:
    logger.warning("DDGS failed :%s",type(exc).__name__)
    return {
      "error":"Fallback search failed"
    }

@tool
def web_search(query:str)->dict:
  """Search the web for relevant information and source URLs."""

  try:
    client = TavilyClient()

    response =client.search(
      query=query,
      max_results=MAX_RESULTS,
      search_depth="basic",
      timeout=TIMEOUT
    )
    results=response.get("results",[])
    if results:
      return{
      "provider":"tavily",
      "results":results
      }
  except Exception as exc:
    logger.warning("Tavily  failed : %s",type(exc).__name__)
  return fallback_search.invoke({"query":query})

@tool
def read_webpage(url:str)->dict:
  """Read webpage and return its main textual content."""
  try:
    parsed = urlparse(url)
    if parsed.scheme not in ("http","https") or not parsed.hostname:
      return tool_error("read_webpage", "ToolError", "Invalid URL")
    response = get_with_retry(
      url,
      headers=HEADERS,
      timeout=TIMEOUT
    )

    response.raise_for_status()

    content =extract_content(response.text)

    if content:
      return{
        "url":response.url,
        "content":content
      }
    return tool_error("read_webpage", "EmptyContent", "No readable content extracted.")
  except requests.RequestException:
    return tool_error("read_webpage", "ToolError", "Unable to retrive webpage.")


@tool
def wikipedia_search(query:str)->dict:
  """Find relevant Wikipedia articles using a search query."""
  try:
    data = get_json(
      WIKIPEDIA_API,
      {
        "action":"query",
        "list":"search",
        "srsearch":query,
        "srlimit":MAX_RESULTS,
        "format":"json"
      }
    )
    return {
            "results": [
                {
                    "title": item["title"],
                    "page_id": item["pageid"],
                    "snippet": _strip_html(item["snippet"]),
                    "url": (
                        "https://en.wikipedia.org/?curid="
                        f"{item['pageid']}"
                    )
                }
                for item in data["query"]["search"]
            ]
        }

  except (requests.RequestException, ValueError, KeyError):
     return tool_error("wikipedia_search", "ToolError", "Wikipedia search failed")
  

@tool
def wikipedia_page(
  title:str,
  as_of_date:str|None=None
)->dict:
  """Read a Wikipedia artcile.Optionally retrieve its latest revision on or before a date in YYYY-MM-DD format."""
  try:
    params={
      "action": "query",
            "prop": "revisions",
            "titles": title,
            "rvprop": "ids|timestamp",
            "rvlimit": 1,
            "rvdir": "older",
            "redirects": 1,
            "format": "json",
            "formatversion": 2
    }

    if as_of_date:
      req_date=date.fromisoformat(as_of_date)

      params["rvstart"] = (
        f"{req_date.isoformat()}T23:59:59Z"
      )
    data = get_json(WIKIPEDIA_API,params)

    page = data["query"]["pages"][0]
    revisions = page.get("revisions", [])

    if not revisions:
      return tool_error("wikipedia_page", "ToolError", "No matching revision found")

    revision =revisions[0]
    revision_id  = revision["revid"]
    article = get_json(
            WIKIPEDIA_API,
            {
                "action": "parse",
                "oldid": revision_id,
                "prop": "text",
                "format": "json",
                "formatversion": 2
            }
        )

    content = extract_content(article["parse"]["text"])

    return {
        "title": page["title"],
        "revision_id": revision_id,
        "revision_date": revision["timestamp"],
        "url": (
            "https://en.wikipedia.org/w/index.php"
            f"?oldid={revision_id}"
        ),
        "content": content
    }

  except (
    requests.RequestException,
    ValueError,
    KeyError,
    IndexError
):
    return tool_error("wikipedia_page", "ToolError", "Unable to retrieve Wikipedia article")


@tool
def archived_webpage(url: str, date: str) -> dict:
    """Retrieve the closest archived version of a webpage
    to a date in YYYY-MM-DD format."""

    try:
        import html as html_lib
import re
from datetime import date as Date

        timestamp = Date.fromisoformat(date).strftime("%Y%m%d")

        data = get_json(
            WAYBACK_API,
            {
                "url": url,
                "timestamp": timestamp
            }
        )

        snapshot = data.get(
            "archived_snapshots", {}
        ).get("closest")

        if not snapshot or not snapshot.get("available"):
            return tool_error("archived_webpage", "ToolError", "No archived snapshot found")

        archived_url = snapshot["url"]

        result = read_webpage.invoke({
            "url": archived_url
        })

        return {
            "original_url": url,
            "requested_date": date,
            "snapshot_timestamp": snapshot["timestamp"],
            "archived_url": archived_url,
            **result
        }

    except (
        requests.RequestException,
        ValueError,
        KeyError
    ):
        return tool_error("archived_webpage", "ToolError", "Archive retrieval failed")



WEB_TOOLS = [
web_search,
fallback_search,
read_webpage,
wikipedia_search,
wikipedia_page,
archived_webpage
]

