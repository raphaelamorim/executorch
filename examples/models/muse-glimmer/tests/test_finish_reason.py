# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json

import pytest

from executorch.examples.models.muse_glimmer.tests.test_atem_tool_parser import _atem
from executorch.examples.models.muse_glimmer.tests.test_migration_contracts import (
    client_for,
    request,
    response_message,
)


def usage(response, stream):
    if not stream:
        return response.json()["usage"]
    chunks = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    return next(chunk["usage"] for chunk in chunks if chunk.get("usage"))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "worker_finish,tokens,cap,ignore_eos,tail,expected",
    [
        pytest.param("length", 50, 50, False, "", "length", id="request-budget"),
        pytest.param("length", 50, 50, True, "", "length", id="ignore-eos-budget"),
        pytest.param("length", 50, 100, False, "", "length", id="context-budget"),
        pytest.param(
            "length",
            50,
            50,
            True,
            "<|eot|>ignored continuation",
            "length",
            id="ignored-end-marker",
        ),
        pytest.param("stop", 30, 50, False, "", "tool_calls", id="natural-below-cap"),
        pytest.param("stop", 50, 50, False, "", "tool_calls", id="natural-at-cap"),
        pytest.param(None, 30, 50, False, "", "tool_calls", id="legacy-below-cap"),
        pytest.param(None, 50, 50, False, "", "tool_calls", id="legacy-at-cap"),
        pytest.param(
            "length",
            50,
            50,
            False,
            "<|eot|>",
            "tool_calls",
            id="server-stop-after-tool",
        ),
    ],
)
def test_complete_tool_preserves_termination_cause(
    stream, worker_finish, tokens, cap, ignore_eos, tail, expected
):
    raw = " to=edit.edit<|message|>" + _atem("edit.edit", [("q", "hello")]) + tail
    client, serving = client_for(raw, split=7)
    serving._runtime.supports_ignore_eos = True
    serving._stops = ["<|eot|>"]
    serving._native_stops = ["<|eot|>", "<|end_of_text|>"]
    serving._runtime._outputs[0].update(
        finish_reason=worker_finish, completion_tokens=tokens
    )
    body = request({"properties": {"q": {"type": "string"}}}, stream)
    body.update(max_tokens=cap, ignore_eos=ignore_eos, session_id="finish-reason")
    if stream:
        body["stream_options"] = {"include_usage": True}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == expected
    calls = message["tool_calls"]
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "edit"
    assert json.loads(calls[0]["function"]["arguments"]) == {"q": "hello"}
    assert calls[0]["id"]
    assert not message.get("content")
    assert not message.get("reasoning_content")
    assert usage(response, stream)["completion_tokens"] == tokens


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "worker_finish,tokens,stop,expected,content",
    [
        pytest.param(None, 30, None, "stop", "hello STOP hidden", id="legacy-short"),
        pytest.param(None, 50, None, "length", "hello STOP hidden", id="legacy-cap"),
        pytest.param("stop", 50, None, "stop", "hello STOP hidden", id="natural-cap"),
        pytest.param("length", 50, "STOP", "stop", "hello", id="request-stop"),
        pytest.param(None, 50, "STOP", "stop", "hello", id="legacy-request-stop"),
    ],
)
def test_text_termination_preserves_stop_and_legacy_fallback(
    stream, worker_finish, tokens, stop, expected, content
):
    client, serving = client_for(" to=user<|message|>hello STOP hidden", split=7)
    serving._runtime._outputs[0].update(
        finish_reason=worker_finish, completion_tokens=tokens
    )
    body = request({}, stream)
    body.update(max_tokens=50, stop=stop)
    if stream:
        body["stream_options"] = {"include_usage": True}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200
    message, finish = response_message(response, stream)
    assert finish == expected
    assert message["content"] == content
    assert not message.get("tool_calls")
    assert usage(response, stream)["completion_tokens"] == tokens
