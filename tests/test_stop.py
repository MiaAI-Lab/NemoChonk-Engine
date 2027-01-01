"""OpenAI `stop` strings end the engine request at the match, without a model, GPU or listening socket."""

import io
import json
import os
import sys
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from http_server import make_handler
from tekken_tokenizer import TekkenTokenizer


BOS, EOS, THINK, END_THINK, CALLS, ARGS = 1, 2, 34, 35, 36, 37
SPECIAL = {"[THINK]": THINK, "[/THINK]": END_THINK, "[TOOL_CALLS]": CALLS, "[ARGS]": ARGS, "[CALL_ID]": 38}


class Engine:
    """Replays a reply one token event at a time, and records how many it sent and whether the server closed it:
    the server ends an engine request by closing its socket, which closes this generator."""

    def __init__(self, toks):
        self.toks = [*toks, EOS]
        self.sent = self.closed = 0

    def health(self):
        return {"max_seq_len": 4096}

    def stream_tokens(self, req, keepalive_s=0.0):
        try:
            for i, tok in enumerate(self.toks):
                self.sent = i + 1
                yield {"token": tok}
            yield {"done": True, "prompt_tokens": len(req["prompt_ids"]), "generated_tokens": len(self.toks),
                   "cached_tokens": 2}
        finally:
            self.closed += 1


class StopTest(unittest.TestCase):
    def post(self, pieces, path="/v1/chat/completions", **options):
        """Integers are control ids. Strings are ordinary tokens with that text."""
        names = {v: k for k, v in SPECIAL.items()}
        names[EOS] = "</s>"
        ids = []
        for i, piece in enumerate(pieces, start=200):
            if isinstance(piece, str):
                names[i] = piece
            ids.append(i if isinstance(piece, str) else piece)
        self.engine = Engine(ids)
        tokenizer = TekkenTokenizer.__new__(TekkenTokenizer)
        tokenizer.eos_id, tokenizer.bos_id = EOS, BOS
        tokenizer._mc_tok = None
        tokenizer.special_by_str = SPECIAL
        tokenizer.encode_chat = Mock(return_value=([10, 11, 12], []))
        tokenizer.encode_text = Mock(return_value=[11, 12])
        specials = {*SPECIAL.values(), EOS}
        tokenizer.decode_ids = lambda ids, skip_special=False: "".join(
            names[i] for i in ids if not (skip_special and i in specials))
        if path == "/v1/chat/completions":
            body = {"model": "test", "messages": [{"role": "user", "content": "Hi"}], **options}
        else:
            body = {"model": "test", "prompt": "Hi", **options}
        raw = json.dumps(body).encode()
        request = (
            b"POST %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
            b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % (path.encode(), len(raw))
        )
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(request + raw)
        reply = io.BytesIO()
        sock.sendall.side_effect = reply.write
        handler = make_handler(self.engine, tokenizer, "test")
        env = {"API_KEY": "", "NC_API_KEY": "", "NC_MAX_BODY_BYTES": "65536", "NC_THINKING_BUDGET": ""}
        with patch.dict(os.environ, env), patch.object(handler, "log_message"):
            handler(sock, ("127.0.0.1", 1), None)
        sock.makefile.return_value = io.BytesIO(reply.getvalue())
        with HTTPResponse(sock) as response:
            response.begin()
            self.assertEqual(response.status, 200)
            return json.loads(response.read())

    def assert_ended_after(self, pieces, last):
        """The engine request ended right after the token that completed the match."""
        self.assertEqual((self.engine.sent, self.engine.closed), (pieces.index(last) + 1, 1))

    def test_chat_match_across_tokens_ends_the_request(self):
        pieces = (THINK, "plan", END_THINK, "Hel", "lo E", "ND", " after", " more")
        result = self.post(pieces, stop=["END"])
        choice = result["choices"][0]
        self.assertEqual(choice["message"]["content"], "Hello ")
        self.assertEqual(choice["message"]["reasoning"], "plan")
        self.assertEqual(choice["finish_reason"], "stop")
        self.assert_ended_after(pieces, "ND")
        usage = result["usage"]
        self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]), (3, 6, 9))
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 1)

    def test_chat_reasoning_and_calls_never_end_the_request(self):
        for pieces, finish in (((THINK, "think END", END_THINK, "answer"), "stop"),
                               (("ok", CALLS, "lookup", ARGS, '{"q": "END"}'), "tool_calls")):
            with self.subTest(pieces=pieces):
                choice = self.post(pieces, stop=["END"])["choices"][0]
                self.assertEqual(choice["finish_reason"], finish)
                self.assertEqual((self.engine.sent, self.engine.closed), (len(pieces) + 1, 1))

    def test_chat_leading_whitespace_is_not_the_answer(self):
        # split_reply strips the content, so a stop string in its leading whitespace never matched
        pieces = (THINK, "plan", END_THINK, "\n\n", "Hi", "\n\n", "more")
        choice = self.post(pieces, stop="\n\n")["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("Hi", "stop"))
        self.assertEqual((self.engine.sent, self.engine.closed), (6, 1))  # the second "\n\n"

    def test_chat_a_match_in_trailing_whitespace_reports_stop(self):
        pieces = ("Hi", "\n")
        choice = self.post(pieces, stop="\n")["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("Hi", "stop"))
        self.assert_ended_after(pieces, "\n")

    def test_completion_match_ends_the_request(self):
        pieces = ("Once", " upon", " a", " time", " there")
        choice = self.post(pieces, path="/v1/completions", stop=[" a "], max_tokens=50)["choices"][0]
        self.assertEqual((choice["text"], choice["finish_reason"]), ("Once upon", "stop"))
        self.assert_ended_after(pieces, " time")


if __name__ == "__main__":
    unittest.main()
