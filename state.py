from typing import TypedDict ,Literal,Annotated,NotRequired
from pydantic import BaseModel,Field
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
  question:str
  file_path:str
  messages:Annotated[list,add_messages]

  answer:NotRequired[str]
  final_answer:NotRequired[str]
  attempts:NotRequired[int]
  max_attempts:int
  draft_answer: str
  verified: bool
  verification_feedback: str
  verification_attempts: int



class reason_schema(BaseModel):
  problem:str
  messages:str