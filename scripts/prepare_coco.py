"""Download COCO 2014 validation and build a reproducible project-defined 30K split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import zipfile
from project_paths import data_root, sha256, write_json
from http_download import download

SOURCES = {
    'val2014.zip': ('https://s3.amazonaws.com/images.cocodataset.org/zips/val2014.zip', 6645013297),
    'annotations_trainval2014.zip': (
        'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip',
        252872794),
}
EXPECTED_SHA256 = {
    'val2014.zip': 'fe9be816052049c34717e077d9e34aa60814a55679f804cd043e3cbee3b9fde0',
    'annotations_trainval2014.zip': '031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009',
}


def extract_checked(archive, destination, prefixes):
    with zipfile.ZipFile(archive) as handle:
        bad = handle.testzip()
        if bad:
            raise RuntimeError(f'ZIP CRC failure: {bad}')
        for member in handle.infolist():
            if not any(member.filename.startswith(prefix) for prefix in prefixes):
                continue
            target = (destination / member.filename).resolve()
            if destination.resolve() not in target.parents:
                raise RuntimeError(f'Unsafe ZIP member: {member.filename}')
            if not target.is_file() or target.stat().st_size != member.file_size:
                handle.extract(member, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--count', type=int, default=30000)
    args = parser.parse_args()
    if args.count < 1 or args.count > 40504:
        parser.error('--count must be in [1, 40504]')
    root = data_root(args.data_root, min_free_gib=20)
    destination = root / 'datasets/coco2014'
    archives = destination / 'archives'
    archives.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(download, url, archives / name, size)
                   for name, (url, size) in SOURCES.items()]
        for future in futures:
            future.result()
    hashes = {name: sha256(archives / name) for name in SOURCES}
    for name, actual_hash in hashes.items():
        if actual_hash != EXPECTED_SHA256[name]:
            raise RuntimeError(f'Archive SHA256 mismatch: {name}')
    print('Checking ZIP CRCs and extracting validation images and caption annotations', flush=True)
    extract_checked(archives / 'val2014.zip', destination, ['val2014/'])
    extract_checked(archives / 'annotations_trainval2014.zip', destination,
                    ['annotations/captions_val2014.json', 'annotations/captions_train2014.json'])
    annotation = destination / 'annotations/captions_val2014.json'
    original = json.loads(annotation.read_text())
    images = {image['id']: image for image in original['images']}
    captions = {}
    for item in sorted(original['annotations'], key=lambda item: item['id']):
        captions.setdefault(item['image_id'], item)
    if len(images) != 40504 or len(captions) != 40504:
        raise RuntimeError('Unexpected validation image/caption counts')
    for image in images.values():
        if not (destination / 'val2014' / image['file_name']).is_file():
            raise RuntimeError(f'Missing validation image: {image["file_name"]}')
    ids = sorted(random.Random(args.seed).sample(sorted(images), args.count))
    prompt_path = destination / f'prompts/coco2014_val_{args.count}_seed{args.seed}.jsonl'
    prompt_path.parent.mkdir(exist_ok=True)
    with prompt_path.open('w') as output:
        for index, image_id in enumerate(ids):
            image, caption = images[image_id], captions[image_id]
            row = {'index': index, 'image_id': image_id, 'caption_id': caption['id'],
                   'prompt': caption['caption'], 'reference_image': 'val2014/' + image['file_name'],
                   'width': image['width'], 'height': image['height'],
                   'seed': args.seed + index}
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = {
        'dataset': 'MS-COCO 2014', 'source_split': 'validation', 'status': 'verified',
        'verified_at': datetime.now(timezone.utc).isoformat(), 'image_count': len(images),
        'caption_count': len(original['annotations']), 'evaluation_count': len(ids),
        'sampling_seed': args.seed, 'sampling': 'random.sample(sorted image IDs), then sorted',
        'caption_rule': 'lowest annotation ID per image', 'prompt_file': str(prompt_path),
        'prompt_sha256': sha256(prompt_path), 'annotation_sha256': sha256(annotation),
        'protocol_note': 'Project-defined subset; not claimed to match any paper exact 30K IDs.',
        'archives': [{'file': name, 'url': url, 'bytes': size, 'sha256': hashes[name]}
                     for name, (url, size) in SOURCES.items()],
        'license_source': 'https://cocodataset.org/#termsofuse',
    }
    write_json(root / 'manifests/dataset.json', manifest)
    print(f'Verified {len(images)} images; wrote {len(ids)} paired prompts to {prompt_path}', flush=True)


if __name__ == '__main__':
    main()
