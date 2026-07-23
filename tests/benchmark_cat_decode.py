import argparse
import math
import statistics
import time
from pathlib import Path

import torch
from torchcodec.decoders import VideoDecoder

import webp_decoder_gpu

try:
    from .libwebp_reference import load_libwebp_reference
except ImportError:
    from libwebp_reference import load_libwebp_reference


TEST_DIR = Path(__file__).resolve().parent
CAT_WEBP = TEST_DIR / "assets" / "cat_wallpaper.webp"
LIBWEBP_REFERENCE = load_libwebp_reference()


def decode_libwebp(
    webps: list[bytes],
    height: int,
    width: int,
    num_threads: int,
) -> torch.Tensor:
    return LIBWEBP_REFERENCE.decode_rgb_batch_parallel(
        webps,
        height,
        width,
        num_threads,
    )


def synchronize():
    torch.cuda.synchronize()


def summarize(name: str, samples_ms: list[float], batch_size: int):
    median_ms = statistics.median(samples_ms)
    best_ms = min(samples_ms)
    ms_per_frame = median_ms / batch_size
    fps = 1000.0 / ms_per_frame
    print(
        f"{name:<30} "
        f"median={median_ms:9.3f} ms/batch  "
        f"best={best_ms:9.3f} ms/batch  "
        f"{ms_per_frame:7.3f} ms/frame  "
        f"{fps:8.1f} fps"
    )


def decode_torchcodec(webps: list[bytes]):
    start = time.perf_counter()
    ivf = webp_decoder_gpu.webp_batch_to_ivf(
        webps,
        rate=25,
        scale=1,
    )
    after_ivf = time.perf_counter()

    decoder = VideoDecoder(
        ivf,
        device="cuda",
        dimension_order="NHWC",
    )
    after_init = time.perf_counter()
    if decoder.cpu_fallback:
        raise RuntimeError(f"TorchCodec fell back to CPU: {decoder.cpu_fallback}")

    frames = decoder.get_frames_in_range(start=0, stop=len(webps)).data
    synchronize()
    after_decode = time.perf_counter()
    return frames, (
        (after_ivf - start) * 1000,
        (after_init - after_ivf) * 1000,
        (after_decode - after_init) * 1000,
        (after_decode - start) * 1000,
    )


def accuracy_check(webp: bytes):
    payload, width, height = webp_decoder_gpu.extract_vp8(webp)
    reference_rgb = decode_libwebp(
        [webp],
        height,
        width,
        num_threads=1,
    )[0]

    decoded_rgb, _ = decode_torchcodec([webp])
    decoded_rgb = decoded_rgb[0].cpu()

    difference = (
        decoded_rgb.to(torch.int16) - reference_rgb.to(torch.int16)
    ).abs().float()
    mse = float(difference.square().mean())
    psnr = math.inf if mse == 0 else 20 * math.log10(255 / math.sqrt(mse))

    print("Accuracy against libwebp RGB")
    print(f"  VP8 payload:          {len(payload)} bytes")
    print(f"  dimensions:           {width}x{height}")
    print(f"  max absolute error:   {int(difference.max())}")
    print(f"  mean absolute error:  {float(difference.mean()):.6f}")
    print(f"  p99 absolute error:   {float(torch.quantile(difference, 0.99)):.3f}")
    print(f"  differing values:     {float((difference > 0).float().mean()) * 100:.3f}%")
    print(f"  PSNR:                 {psnr:.3f} dB")
    print()


def benchmark(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the TorchCodec NVDEC benchmark")

    webp = CAT_WEBP.read_bytes()
    _, width, height = webp_decoder_gpu.extract_vp8(webp)
    webps = [webp] * args.batch_size

    accuracy_check(webp)

    for _ in range(args.warmup):
        decode_libwebp(
            webps,
            height,
            width,
            num_threads=args.threads,
        )
        decode_torchcodec(webps)

    libwebp_samples = []
    ivf_samples = []
    init_samples = []
    nvdec_samples = []
    torchcodec_total_samples = []

    for _ in range(args.iterations):
        start = time.perf_counter()
        decode_libwebp(
            webps,
            height,
            width,
            num_threads=args.threads,
        )
        libwebp_samples.append((time.perf_counter() - start) * 1000)

        _, (ivf_ms, init_ms, nvdec_ms, total_ms) = decode_torchcodec(webps)
        ivf_samples.append(ivf_ms)
        init_samples.append(init_ms)
        nvdec_samples.append(nvdec_ms)
        torchcodec_total_samples.append(total_ms)

    print(
        f"Performance: {args.batch_size} identical 1920x1080 frames, "
        f"{args.iterations} iterations"
    )
    summarize("Direct libwebp CPU decode", libwebp_samples, args.batch_size)
    summarize("WebP VP8 extraction + IVF", ivf_samples, args.batch_size)
    summarize("TorchCodec initialization", init_samples, args.batch_size)
    summarize("NVDEC + RGB conversion", nvdec_samples, args.batch_size)
    summarize(
        "TorchCodec WebP-to-RGB total",
        torchcodec_total_samples,
        args.batch_size,
    )
    speedup = statistics.median(libwebp_samples) / statistics.median(
        torchcodec_total_samples
    )
    print(
        f"\nEnd-to-end TorchCodec speedup over libwebp: {speedup:.2f}x "
        "(includes extraction and IVF construction)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    benchmark(parser.parse_args())
