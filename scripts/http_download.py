"""Resumable parallel HTTP ranges with strict size/range validation."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import threading
import time
import urllib.request
from project_paths import write_json


def download(url, destination, expected_bytes, workers=24, chunk_size=16 * 1024**2,
             endpoint=None, direct=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size == expected_bytes:
        return
    partial = destination.with_suffix(destination.suffix + '.part')
    state_path = destination.with_suffix(destination.suffix + '.parts.json')
    count = (expected_bytes + chunk_size - 1) // chunk_size
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if (state['url'], state['bytes'], state['chunk_size']) != (url, expected_bytes, chunk_size):
            raise ValueError(f'Download state does not match requested source: {destination}')
        completed = set(state['completed']) if partial.exists() else set()
    else:
        # A previous sequential attempt may have written a valid prefix.
        completed = set(range(min(partial.stat().st_size // chunk_size, count))) if partial.exists() else set()
    lock = threading.Lock()
    descriptor = os.open(partial, os.O_CREAT | os.O_RDWR, 0o644)
    os.ftruncate(descriptor, expected_bytes)
    state = {'url': url, 'bytes': expected_bytes, 'chunk_size': chunk_size, 'completed': sorted(completed)}
    write_json(state_path, state)
    started = time.monotonic()
    initial_count = len(completed)
    last_report = [started]
    transfer_url = url.replace('https://huggingface.co', endpoint.rstrip('/'), 1) if endpoint else url
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
    if url.startswith('https://huggingface.co/'):
        # Resolve once instead of sending hundreds of requests through Hub redirects.
        with opener.open(urllib.request.Request(transfer_url, method='HEAD'), timeout=90) as response:
            transfer_url = response.geturl()

    def transfer(index):
        first = index * chunk_size
        last = min(expected_bytes, first + chunk_size) - 1
        for attempt in range(8):
            try:
                request = urllib.request.Request(transfer_url, headers={'Range': f'bytes={first}-{last}',
                                                             'Accept-Encoding': 'identity'})
                with opener.open(request, timeout=90) as response:
                    expected_range = f'bytes {first}-{last}/{expected_bytes}'
                    if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                        raise RuntimeError(f'Unexpected range: {response.status}, {response.headers.get("Content-Range")}')
                    position = first
                    while data := response.read(min(1024**2, last + 1 - position)):
                        written = os.pwrite(descriptor, data, position)
                        if written != len(data):
                            raise OSError('Short file write')
                        position += written
                    if position != last + 1:
                        raise RuntimeError('Incomplete HTTP range')
                with lock:
                    completed.add(index)
                    state['completed'] = sorted(completed)
                    write_json(state_path, state)
                    now = time.monotonic()
                    if now - last_report[0] >= 20 or len(completed) == count:
                        rate = (len(completed) - initial_count) * chunk_size / (now - started) / 1024**2
                        print(f'{destination.name}: {len(completed)}/{count} chunks; {rate:.1f} MiB/s', flush=True)
                        last_report[0] = now
                return
            except Exception as error:
                if attempt == 0:
                    print(f'{destination.name}: retrying chunk {index}: {type(error).__name__}: {error}', flush=True)
                if attempt == 7:
                    raise RuntimeError(f'Failed chunk {index} of {destination.name}') from error
                time.sleep(min(2**attempt, 15))

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(transfer, index) for index in range(count) if index not in completed]
            for future in as_completed(futures):
                future.result()
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    partial.replace(destination)
    state_path.unlink()
