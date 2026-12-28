import requests

from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception
)


def is_retryable(exc:Exception)->bool:
  
  if isinstance(exc,(
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError
  )):
    return True

  if  isinstance(exc,requests.exceptions.HTTPError):
    return (
      exc.response is not None
      and exc.response.status_code in {408,429,500,502,503,504}
    )
  return False


  
api_retry = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(
        multiplier=1,
        min=1,
        max=10
    ),
    retry=retry_if_exception(is_retryable),
    reraise=True
)

@api_retry
def get_with_retry(url: str, **kwargs):

    kwargs.setdefault("timeout", 20)

    response = requests.get(url, **kwargs)

    response.raise_for_status()

    return response