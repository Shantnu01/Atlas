from pydantic import BaseModel ,Field

class VerificationResult(BaseModel):
  verified : bool = Field(
    description="Whether the draft answer is supported by evidence"
  )

  feedback:str = Field(
    description="Reason for rejection and required corrections. Empty if verified."
  )