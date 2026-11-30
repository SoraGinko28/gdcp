"""Deterministic, position-addressable checkpoint bytes."""

import hashlib
import time
from functools import cache, lru_cache

import numpy as np

POOL_WORDS = 1_048_577
SEED = 0x47444350
MASK = (1 << 64) - 1
BLOCK_WORDS = 512


def splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK
    return value ^ (value >> 31)


@cache
def _pool():
    words = np.random.Generator(np.random.PCG64(SEED)).integers(
        0, 2**64, POOL_WORDS, dtype=np.uint64
    )
    words.flags.writeable = False
    return words


@lru_cache(maxsize=8192)
def _salt(key: str) -> int:
    digest = hashlib.sha256(key.encode()).digest()
    return splitmix64(int.from_bytes(digest[:8], "little"))


def _word(pool, salt, index):
    return int(pool[(index + salt) % POOL_WORDS]) ^ splitmix64(salt ^ (index >> 9))


def _fill_words(target, pool, salt, index):
    while len(target):
        pool_start = (index + salt) % POOL_WORDS
        count = min(len(target), POOL_WORDS - pool_start)
        source = pool[pool_start : pool_start + count]
        head = min(count, (-index) % BLOCK_WORDS)
        if head:
            np.bitwise_xor(
                source[:head],
                np.uint64(splitmix64(salt ^ (index >> 9))),
                out=target[:head],
            )
        block_count, tail = divmod(count - head, BLOCK_WORDS)
        end = head + block_count * BLOCK_WORDS
        if block_count:
            first = (index + head) >> 9
            keys = np.arange(first, first + block_count, dtype=np.uint64)
            keys ^= np.uint64(salt)
            keys += np.uint64(0x9E3779B97F4A7C15)
            keys ^= keys >> 30
            keys *= np.uint64(0xBF58476D1CE4E5B9)
            keys ^= keys >> 27
            keys *= np.uint64(0x94D049BB133111EB)
            keys ^= keys >> 31
            np.bitwise_xor(
                source[head:end].reshape(-1, BLOCK_WORDS),
                keys[:, None],
                out=target[head:end].reshape(-1, BLOCK_WORDS),
            )
        if tail:
            key = np.uint64(splitmix64(salt ^ ((index + end) >> 9)))
            np.bitwise_xor(source[end:], key, out=target[end:count])
        target = target[count:]
        index += count


def fill_prng(
    target: bytearray | memoryview | np.ndarray, key: str, global_byte_offset: int = 0
):
    """Fill a writable contiguous byte buffer with the requested tensor interval."""
    if global_byte_offset < 0:
        raise ValueError("global_byte_offset must be nonnegative")
    with memoryview(target).cast("B") as raw:
        if not raw:
            return
        pool, salt = _pool(), _salt(key)
        index, leading = divmod(global_byte_offset, 8)
        head = min(len(raw), 8 - leading) if leading else 0
        if head:
            raw[:head] = _word(pool, salt, index).to_bytes(8, "little")[
                leading : leading + head
            ]
            index += 1
        count, tail = divmod(len(raw) - head, 8)
        if count:
            _fill_words(
                np.frombuffer(raw, dtype="<u8", count=count, offset=head),
                pool,
                salt,
                index,
            )
        if tail:
            raw[-tail:] = _word(pool, salt, index + count).to_bytes(8, "little")[:tail]


def benchmark_prng(total_bytes=64 << 20, chunk_bytes=8 << 20):
    """Return decimal GB/s for a warmed pool and a reused destination."""
    if total_bytes < 1 or chunk_bytes < 1:
        raise ValueError("benchmark sizes must be positive")
    target = memoryview(bytearray(min(total_bytes, chunk_bytes)))
    fill_prng(target, "benchmark")
    started = time.perf_counter()
    for offset in range(0, total_bytes, len(target)):
        fill_prng(target[: min(total_bytes - offset, len(target))], "benchmark", offset)
    return total_bytes / (time.perf_counter() - started) / 1e9
