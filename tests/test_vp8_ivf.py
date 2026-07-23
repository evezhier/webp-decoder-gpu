import struct
import unittest

import webp_decoder_gpu


def make_vp8(width: int = 320, height: int = 240, suffix: bytes = b"") -> bytes:
    # Minimal key-frame header sufficient for parser/IVF tests. The first
    # three bytes are the VP8 frame tag; bytes 3-9 are the key-frame header.
    return (
        b"\x00\x00\x00"
        + b"\x9d\x01\x2a"
        + struct.pack("<HH", width, height)
        + suffix
    )


def chunk(tag: bytes, payload: bytes) -> bytes:
    assert len(tag) == 4
    return (
        tag
        + struct.pack("<I", len(payload))
        + payload
        + (b"\x00" if len(payload) & 1 else b"")
    )


def make_webp(*chunks: bytes, trailing: bytes = b"") -> bytes:
    body = b"WEBP" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body + trailing


class ExtractVp8Tests(unittest.TestCase):
    def test_extracts_vp8_and_dimensions(self):
        payload = make_vp8(640, 360, b"payload")
        extracted, width, height = webp_decoder_gpu.extract_vp8(
            make_webp(chunk(b"VP8 ", payload))
        )
        self.assertEqual(extracted, payload)
        self.assertEqual((width, height), (640, 360))

    def test_accepts_contiguous_buffer_protocol_inputs(self):
        payload = make_vp8()
        webp = make_webp(chunk(b"VP8 ", payload))
        self.assertEqual(
            webp_decoder_gpu.extract_vp8(bytearray(webp))[0],
            payload,
        )
        self.assertEqual(
            webp_decoder_gpu.extract_vp8(memoryview(webp))[0],
            payload,
        )

    def test_rejects_non_bytes_and_non_contiguous_buffers(self):
        with self.assertRaisesRegex(TypeError, "contiguous bytes-like"):
            webp_decoder_gpu.extract_vp8("not bytes")
        with self.assertRaisesRegex(TypeError, "contiguous bytes-like"):
            webp_decoder_gpu.extract_vp8(memoryview(bytearray(32))[::2])

    def test_walks_unknown_odd_sized_chunks_with_padding(self):
        payload = make_vp8()
        webp = make_webp(
            chunk(b"EXIF", b"odd"),
            chunk(b"VP8 ", payload),
            chunk(b"XMP ", b"metadata"),
        )
        self.assertEqual(webp_decoder_gpu.extract_vp8(webp)[0], payload)

    def test_ignores_bytes_after_declared_riff_payload(self):
        payload = make_vp8()
        webp = make_webp(chunk(b"VP8 ", payload), trailing=b"trailing")
        self.assertEqual(webp_decoder_gpu.extract_vp8(webp)[0], payload)

    def test_rejects_bad_or_truncated_riff(self):
        cases = [
            b"",
            b"NOPE" + b"\x04\x00\x00\x00WEBP",
            b"RIFF" + b"\x04\x00\x00\x00NOPE",
            b"RIFF" + b"\xff\x00\x00\x00WEBP",
            b"RIFF" + b"\x05\x00\x00\x00WEBPx",
        ]
        for value in cases:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    webp_decoder_gpu.extract_vp8(value)

    def test_rejects_truncated_chunk_header_and_payload(self):
        with self.assertRaisesRegex(ValueError, "chunk header"):
            webp_decoder_gpu.extract_vp8(
                b"RIFF" + struct.pack("<I", 5) + b"WEBPx"
            )

        malformed_body = b"WEBP" + b"VP8 " + struct.pack("<I", 100) + b"x"
        malformed = (
            b"RIFF" + struct.pack("<I", len(malformed_body)) + malformed_body
        )
        with self.assertRaisesRegex(ValueError, "chunk payload"):
            webp_decoder_gpu.extract_vp8(malformed)

    def test_rejects_lossless_alpha_and_animation(self):
        cases = [
            (chunk(b"VP8L", b"lossless"), "VP8L"),
            (chunk(b"ALPH", b"alpha") + chunk(b"VP8 ", make_vp8()), "ALPH"),
            (chunk(b"ANIM", b"animation"), "animated"),
            (chunk(b"ANMF", b"frame"), "animated"),
        ]
        for chunks, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    webp_decoder_gpu.extract_vp8(make_webp(chunks))

    def test_rejects_missing_duplicate_or_invalid_vp8(self):
        with self.assertRaisesRegex(ValueError, "no lossy VP8"):
            webp_decoder_gpu.extract_vp8(
                make_webp(chunk(b"EXIF", b"metadata"))
            )

        duplicate = make_webp(
            chunk(b"VP8 ", make_vp8()),
            chunk(b"VP8 ", make_vp8()),
        )
        with self.assertRaisesRegex(ValueError, "multiple VP8"):
            webp_decoder_gpu.extract_vp8(duplicate)

        with self.assertRaisesRegex(ValueError, "start code"):
            webp_decoder_gpu.extract_vp8(
                make_webp(chunk(b"VP8 ", b"\x00" * 10))
            )

        interframe = bytearray(make_vp8())
        interframe[0] |= 1
        with self.assertRaisesRegex(ValueError, "key frame"):
            webp_decoder_gpu.extract_vp8(
                make_webp(chunk(b"VP8 ", bytes(interframe)))
            )


class BuildIvfTests(unittest.TestCase):
    def test_builds_ivf_header_frames_and_timestamps(self):
        payloads = [make_vp8(suffix=b"a"), make_vp8(suffix=b"bc")]
        ivf = webp_decoder_gpu.build_ivf(
            payloads,
            320,
            240,
            rate=30,
            scale=1,
        )

        self.assertEqual(ivf[:4], b"DKIF")
        self.assertEqual(struct.unpack_from("<HH", ivf, 4), (0, 32))
        self.assertEqual(ivf[8:12], b"VP80")
        self.assertEqual(struct.unpack_from("<HH", ivf, 12), (320, 240))
        self.assertEqual(struct.unpack_from("<II", ivf, 16), (30, 1))
        self.assertEqual(struct.unpack_from("<I", ivf, 24)[0], 2)
        self.assertEqual(struct.unpack_from("<I", ivf, 28)[0], 0)

        position = 32
        for timestamp, payload in enumerate(payloads):
            size, actual_timestamp = struct.unpack_from("<IQ", ivf, position)
            position += 12
            self.assertEqual(size, len(payload))
            self.assertEqual(actual_timestamp, timestamp)
            self.assertEqual(ivf[position : position + size], payload)
            position += size
        self.assertEqual(position, len(ivf))

    def test_combines_webp_parse_and_ivf_build(self):
        payloads = [make_vp8(suffix=b"a"), make_vp8(suffix=b"b")]
        webps = [make_webp(chunk(b"VP8 ", payload)) for payload in payloads]
        direct = webp_decoder_gpu.build_ivf(payloads, 320, 240)
        combined = webp_decoder_gpu.webp_batch_to_ivf(webps)
        self.assertEqual(combined, direct)

    def test_rejects_empty_batches(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            webp_decoder_gpu.build_ivf([], 320, 240)
        with self.assertRaisesRegex(ValueError, "at least one"):
            webp_decoder_gpu.webp_batch_to_ivf([])

    def test_rejects_mixed_or_declared_wrong_dimensions(self):
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            webp_decoder_gpu.build_ivf(
                [make_vp8(320, 240), make_vp8(640, 360)],
                320,
                240,
            )

        webps = [
            make_webp(chunk(b"VP8 ", make_vp8(320, 240))),
            make_webp(chunk(b"VP8 ", make_vp8(640, 360))),
        ]
        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            webp_decoder_gpu.webp_batch_to_ivf(webps)

        with self.assertRaisesRegex(ValueError, "identical dimensions"):
            webp_decoder_gpu.build_ivf(
                [make_vp8(320, 240)],
                640,
                360,
            )

    def test_rejects_invalid_rate_scale_and_payload(self):
        with self.assertRaisesRegex(ValueError, "rate and scale"):
            webp_decoder_gpu.build_ivf(
                [make_vp8()],
                320,
                240,
                rate=0,
            )
        with self.assertRaisesRegex(ValueError, "rate and scale"):
            webp_decoder_gpu.build_ivf(
                [make_vp8()],
                320,
                240,
                scale=0,
            )
        with self.assertRaisesRegex(ValueError, "VP8 payload"):
            webp_decoder_gpu.build_ivf([b"bad"], 320, 240)


if __name__ == "__main__":
    unittest.main()
