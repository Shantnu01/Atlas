import pytest
import requests

from unittest.mock import patch, Mock
from langchain_core.runnables import RunnableLambda
from utils.retry import get_with_retry
from utils.errors import tool_error


def test_timeout_retry():

    response = Mock()
    response.status_code = 200

    with patch("utils.retry.requests.get") as mock:

        mock.side_effect = [
            requests.exceptions.Timeout(),
            requests.exceptions.Timeout(),
            response
        ]

        result = get_with_retry("https://example.com")

        assert result.status_code == 200
        assert mock.call_count == 3


def test_retry_exhausted():

    with patch("utils.retry.requests.get") as mock:

        mock.side_effect = requests.exceptions.Timeout()

        with pytest.raises(requests.exceptions.Timeout):
            get_with_retry("https://example.com")

        assert mock.call_count == 3


def test_authentication_error():

    response = requests.Response()
    response.status_code = 401

    with patch("utils.retry.requests.get") as mock:

        mock.side_effect = requests.exceptions.HTTPError(
            response=response
        )

        with pytest.raises(requests.exceptions.HTTPError):
            get_with_retry("https://example.com")

        assert mock.call_count == 1


def test_rate_limit():

    response = requests.Response()
    response.status_code = 429

    success = Mock()
    success.status_code = 200

    with patch("utils.retry.requests.get") as mock:

        mock.side_effect = [
            requests.exceptions.HTTPError(response=response),
            success
        ]

        result = get_with_retry("https://example.com")

        assert result.status_code == 200
        assert mock.call_count == 2


def test_model_fallback():

    def primary_failure(value):
        raise TimeoutError("Primary unavailable")

    primary = RunnableLambda(primary_failure)

    fallback = RunnableLambda(
        lambda value: "Fallback response"
    )

    model = primary.with_fallbacks([fallback])

    assert model.invoke("Test") == "Fallback response"


def test_tool_error():

    result = tool_error(
        "web_search",
        "TIMEOUT",
        "Request timed out",
        retryable=True
    )

    assert result["success"] is False
    assert result["error_type"] == "TIMEOUT"
    assert result["retryable"] is True
