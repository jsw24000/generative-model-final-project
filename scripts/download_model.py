"""Download and verify the official, pinned, complete PixArt-Sigma pipeline."""
import argparse
from datetime import datetime, timezone
from project_paths import data_root, sha256, write_json

MODEL_ID = 'PixArt-alpha/PixArt-Sigma-XL-2-1024-MS'
REVISION = 'e102b3591cc82e97071b8b4cb90d834d0c487207'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root')
    parser.add_argument('--transport', choices=['http', 'hub'], default='http')
    parser.add_argument('--workers', type=int, default=64)
    parser.add_argument('--download-endpoint', choices=['https://huggingface.co', 'https://hf-mirror.com'])
    parser.add_argument('--direct', action='store_true', help='Bypass proxy only for large file transfers')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.transport == 'hub' and (args.download_endpoint or args.direct):
        parser.error('--download-endpoint and --direct require --transport http')
    root = data_root(args.data_root, min_free_gib=30)
    from huggingface_hub import HfApi, snapshot_download, hf_hub_url
    destination = root / 'models' / MODEL_ID.split('/')[-1]
    info = HfApi().model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    patterns = ['model_index.json', 'scheduler/*', 'text_encoder/*', 'tokenizer/*',
                'transformer/*', 'vae/*', 'README.md', '.gitattributes']
    if args.transport == 'hub':
        snapshot_download(MODEL_ID, revision=REVISION, local_dir=destination,
                          allow_patterns=patterns, max_workers=4)
    else:
        from http_download import download
        for remote in info.siblings:
            if remote.rfilename.startswith('asset/'):
                continue
            path = destination / remote.rfilename
            path.parent.mkdir(parents=True, exist_ok=True)
            url = hf_hub_url(MODEL_ID, remote.rfilename, revision=REVISION)
            if remote.size >= 16 * 1024**2:
                download(url, path, remote.size, workers=args.workers,
                         endpoint=args.download_endpoint, direct=args.direct)
            elif not path.is_file() or path.stat().st_size != remote.size:
                import urllib.request
                with urllib.request.urlopen(url, timeout=120) as response:
                    path.write_bytes(response.read())
    files = []
    for remote in info.siblings:
        if remote.rfilename.startswith('asset/'):
            continue
        path = destination / remote.rfilename
        if not path.is_file() or path.stat().st_size != remote.size:
            raise RuntimeError(f'Missing or incorrect file size: {path}')
        actual_hash = sha256(path)
        expected_hash = remote.lfs.sha256 if remote.lfs else None
        if expected_hash and actual_hash != expected_hash:
            raise RuntimeError(f'LFS SHA256 mismatch: {path}')
        files.append({'path': remote.rfilename, 'bytes': path.stat().st_size,
                      'sha256': actual_hash, 'upstream_lfs_sha256': expected_hash})
    manifest = {'model_id': MODEL_ID, 'revision': info.sha, 'path': str(destination),
                'metadata_source': 'https://huggingface.co',
                'download_endpoint': args.download_endpoint or 'https://huggingface.co',
                'transport': args.transport, 'direct_large_file_transfer': args.direct,
                'verified_at': datetime.now(timezone.utc).isoformat(), 'files': files,
                'bytes': sum(item['bytes'] for item in files), 'status': 'verified'}
    write_json(root / 'manifests/model.json', manifest)
    print(f'Verified {len(files)} model files ({manifest["bytes"] / 1024**3:.2f} GiB)', flush=True)


if __name__ == '__main__':
    main()
