"""Clients that vanish without closing: socket options, and the rule that tells them from clients that only stopped reading."""
import os
import socket
import struct
import sys
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
import http_server


def tcp_info(retransmits=0, probes=0, last_ack_recv=0):
    return struct.pack("=8B13I", 1, 0, retransmits, probes, 0, 0, 0, 0, *([0] * 12), last_ack_recv)


class PeerSilentTest(unittest.TestCase):
    def silent(self, info):
        sock = mock.Mock()
        sock.getsockopt.side_effect = [info] if isinstance(info, bytes) else info
        with mock.patch.object(socket, "TCP_INFO", 11, create=True):
            return http_server._peer_silent(sock)

    def test_unanswered_resends_or_probes(self):
        self.assertTrue(self.silent(tcp_info(retransmits=7, last_ack_recv=46000)))
        self.assertTrue(self.silent(tcp_info(probes=7, last_ack_recv=46000)))

    def test_too_early(self):
        self.assertFalse(self.silent(tcp_info(retransmits=7, last_ack_recv=44000)))

    def test_live_client_that_does_not_read(self):
        # every window probe is answered, which resets the count; the gap between probes grows past the limit
        self.assertFalse(self.silent(tcp_info(probes=0, last_ack_recv=100000)))
        self.assertFalse(self.silent(tcp_info(probes=1, last_ack_recv=100000)))

    def test_quiet_connection(self):
        self.assertFalse(self.silent(tcp_info(last_ack_recv=600000)))

    def test_state_not_available(self):
        self.assertFalse(self.silent(b"\0" * 20))
        self.assertFalse(self.silent(OSError("no")))

    def test_real_connection_is_not_silent(self):
        a, b = socket.create_server(("127.0.0.1", 0)), None
        try:
            b = socket.create_connection(a.getsockname())
            self.assertFalse(http_server._peer_silent(b))
        finally:
            a.close()
            if b:
                b.close()


class ClientWriterTest(unittest.TestCase):
    def setUp(self):
        self.server, self.client = socket.socketpair()
        self.addCleanup(self.server.close)
        self.addCleanup(self.client.close)

    def test_slow_reader_gets_every_byte(self):
        data, got = os.urandom(3_000_000), bytearray()

        def read():
            time.sleep(1.5)  # longer than one poll
            while len(got) < len(data):
                got.extend(self.client.recv(65536))

        reader = threading.Thread(target=read)
        reader.start()
        self.assertEqual(http_server._ClientWriter(self.server).write(data), len(data))
        reader.join(10)
        self.assertEqual(bytes(got), data)

    def test_full_buffer_and_vanished_client(self):
        with mock.patch.object(http_server, "_peer_silent", return_value=True):
            with self.assertRaises(BrokenPipeError):
                http_server._ClientWriter(self.server).write(b"x" * 3_000_000)


class KeepaliveTest(unittest.TestCase):
    def test_accepted_connection_has_keepalive(self):
        seen, done = {}, threading.Event()

        class Probe(http_server.make_handler(mock.MagicMock(), mock.MagicMock(), "m")):
            def handle(self):
                seen["on"] = self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)
                for name in ("TCP_KEEPIDLE", "TCP_KEEPINTVL", "TCP_KEEPCNT"):
                    if hasattr(socket, name):
                        seen[name] = self.connection.getsockopt(socket.IPPROTO_TCP, getattr(socket, name))
                done.set()

        srv = http_server.ReusePortThreadingHTTPServer(("127.0.0.1", 0), Probe)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with socket.create_connection(srv.server_address[:2], timeout=5):
                self.assertTrue(done.wait(5))
        finally:
            srv.shutdown()
            srv.server_close()
        self.assertTrue(seen["on"])
        for name, val in {"TCP_KEEPIDLE": 15, "TCP_KEEPINTVL": 10, "TCP_KEEPCNT": 3}.items():
            if hasattr(socket, name):
                self.assertEqual(seen[name], val, name)


if __name__ == "__main__":
    unittest.main()
