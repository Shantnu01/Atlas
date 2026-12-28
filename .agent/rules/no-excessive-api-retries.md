---
trigger: always_on
---

# Avoid Excessive API Retries

- Do not configure high `max_retries` (keep `max_retries=0` or at most `1`) on rate-limited LLM clients (`ChatGroq`, `ChatOpenAI`) when fallbacks are configured.
- If a script or benchmark repeatedly hits `429 Too Many Requests`, stop the run and report/fix the root cause instead of letting it burn API calls in retry loops.
