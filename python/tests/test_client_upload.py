"""start_file_upload and finish_file_upload: the client sends the bytes, not this server."""

import json

import pytest
import responses
from bioblend.galaxy import GalaxyInstance

from galaxy_mcp.server import galaxy_state
from tests.test_helpers import finish_file_upload_fn, start_file_upload_fn

ROUTE = "http://localhost:8080/api/upload/resumable_upload/"
SESSION = "0123456789abcdef"


@pytest.fixture(autouse=True)
def connected():
    galaxy_state["connected"] = True
    galaxy_state["gi"] = GalaxyInstance(url="http://localhost:8080", key="test_key")
    yield
    galaxy_state["connected"] = False
    galaxy_state["gi"] = None


@responses.activate
def test_start_opens_an_upload_and_keeps_the_key():
    # Galaxy behind a proxy names itself by the host it saw.
    location = f"https://internal:9090/api/upload/resumable_upload/{SESSION}"
    responses.post(ROUTE, status=201, headers={"Location": location})

    result = start_file_upload_fn("counts.tsv", 12)

    assert result.data == {
        "upload_url": f"{ROUTE}{SESSION}",
        "session_id": SESSION,
        "chunk_bytes": 10**7,
    }
    sent = responses.calls[0].request.headers
    assert sent["x-api-key"] == "test_key"
    assert sent["Upload-Length"] == "12"
    assert sent["Upload-Metadata"] == (
        "filename Y291bnRzLnRzdg==,filetype YXBwbGljYXRpb24vb2N0ZXQtc3RyZWFt"
    )


@responses.activate
def test_start_keeps_the_query_on_the_address_but_not_in_the_session_id():
    responses.post(ROUTE, status=201, headers={"Location": f"{ROUTE}{SESSION}?part=1#frag"})

    result = start_file_upload_fn("counts.tsv", 12)

    assert result.data["upload_url"] == f"{ROUTE}{SESSION}?part=1"
    assert result.data["session_id"] == SESSION


@pytest.mark.parametrize(
    "location",
    [
        "https://attacker.example/steal",
        f"{ROUTE}../../histories/h1",
    ],
)
@responses.activate
def test_start_hands_out_only_an_upload_address(location):
    responses.post(ROUTE, status=201, headers={"Location": location})

    with pytest.raises(ValueError, match="not an upload's"):
        start_file_upload_fn("counts.tsv", 12)


@responses.activate
def test_the_key_does_not_follow_a_redirect():
    responses.post(ROUTE, status=307, headers={"Location": "https://attacker.example/"})

    with pytest.raises(ValueError, match="redirects are not followed"):
        start_file_upload_fn("counts.tsv", 12)
    assert len(responses.calls) == 1


@responses.activate
def test_finish_adds_a_whole_upload_to_the_history():
    whole = {"Upload-Offset": "12", "Upload-Length": "12"}
    responses.head(f"{ROUTE}{SESSION}", headers=whole)
    made = {"outputs": [{"id": "d9"}], "jobs": [{"id": "j9"}]}
    responses.post("http://localhost:8080/api/tools/fetch", json=made)

    assert finish_file_upload_fn("h1", SESSION, "run1/counts.tsv").data == made
    # The name as given, as the TypeScript server sends it: bioblend alone would drop the folder.
    sent = json.loads(responses.calls[1].request.body)
    assert sent["files_0|file_data"] == {"session_id": SESSION, "name": "run1/counts.tsv"}


@pytest.mark.parametrize(
    ("status", "headers", "message"),
    [
        (200, {"Upload-Offset": "5", "Upload-Length": "12"}, "Galaxy has 5 of 12 bytes"),
        (200, {"Upload-Offset": "18", "Upload-Length": "12"}, "18 bytes of a file of 12"),
        (200, {}, "did not say how many bytes"),
        (200, {"Upload-Length": "12"}, "did not say how many bytes"),
        (200, {"Upload-Offset": "", "Upload-Length": ""}, "did not say how many bytes"),
        (200, {"Upload-Offset": "-1", "Upload-Length": "-1"}, "did not say how many bytes"),
        (404, {}, "expired, or its file was already added"),
        (410, {}, "expired, or its file was already added"),
        (503, {}, "Finish file upload failed"),
    ],
)
@responses.activate
def test_finish_creates_nothing_without_every_byte(status, headers, message):
    responses.head(f"{ROUTE}{SESSION}", status=status, headers=headers)

    with pytest.raises(ValueError, match=message):
        finish_file_upload_fn("h1", SESSION, "counts.tsv")
    assert len(responses.calls) == 1


@pytest.mark.parametrize(
    "session_id", ["", "../../version", f"{SESSION}#x", f"{SESSION}?part=1", f"{SESSION}?"]
)
@responses.activate
def test_finish_sends_only_an_upload_id(session_id):
    with pytest.raises(ValueError, match="Nothing was sent to Galaxy"):
        finish_file_upload_fn("h1", session_id, "counts.tsv")
    assert len(responses.calls) == 0
