import re

import pytest
from fastapi.testclient import TestClient

from api import MAX_MESSAGE_CHARS, PAGE_PATH, app

PAGE = PAGE_PATH.read_text(encoding="utf-8")


def test_root_serves_the_page():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/html; charset=utf-8"
    assert response.headers["cache-control"] == "no-cache"
    assert response.content == PAGE_PATH.read_bytes()


def test_page_loads_nothing_from_other_servers():
    assert not re.search(r"(?:https?:)?//[a-z0-9.-]+\.[a-z]{2,}", PAGE, re.IGNORECASE)
    assert "@import" not in PAGE


def test_page_never_inserts_answers_as_html():
    for name in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert name not in PAGE


@pytest.mark.parametrize(
    "path", ["/agent", "/documents", "/documents/", "/conversation", "/health"]
)
def test_page_uses_the_endpoints_of_the_api(path):
    assert f"'{path}'" in PAGE


def test_message_box_has_the_limit_of_the_api():
    assert f'maxlength="{MAX_MESSAGE_CHARS}"' in PAGE
