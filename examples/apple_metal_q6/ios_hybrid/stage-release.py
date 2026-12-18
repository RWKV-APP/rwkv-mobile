#!/usr/bin/env python3
"""Create local Apple snapshots and install them in a fresh bridge copy, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def verify(path, expected):
    if not path.is_file() or path.is_symlink() or digest(path) != expected:
        raise ValueError(f'Unexpected file: {path.name}')


def archive(folder, name, sources):
    records = {}
    tmp = folder / (name + '.zip')
    with zipfile.ZipFile(tmp, 'x') as z:
        for key, src in sorted(sources.items()):
            if src.is_symlink() or not src.is_file():
                raise ValueError(key)
            records[key] = dict(size=src.stat().st_size, sha256=digest(src))
            item = zipfile.ZipInfo(key)
            item.external_attr = 0o100644 << 16
            with src.open('rb') as fp, z.open(item, 'w') as dest:
                shutil.copyfileobj(fp, dest, 2**20)
    return dict(archive=tmp.name, sha256=digest(tmp), files=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bridge', 'ios_package', 'mac_dylib', 'mac_build', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    engine = here.parents[2]
    out = args.output.resolve()
    out.mkdir()
    bridge = out / 'bridge'
    src = args.bridge
    manifest = json.loads((src / 'native-libraries.json').read_text())
    flags = (args.ios_package / 'flags.txt').read_text()
    mac = (args.mac_build / 'CMakeCache.txt').read_text()
    for data in (flags, mac):
        if 'RWKV_IOS_HYBRID_TRACE:BOOL=OFF' not in data.splitlines():
            raise ValueError('Trace must be off')
    if 'RWKV_IOS_HYBRID:BOOL=ON' not in flags or 'CMAKE_BUILD_TYPE:STRING=Release' not in mac:
        raise ValueError('Expected Apple hybrid Release products')
    files = [engine / p for p in ('CMakeLists.txt', 'src/backend.cpp', 'src/runtime.cpp', 'src/runtime.h')]
    for root in [engine / 'src/backends/metal', here]:
        files.extend(p for p in root.rglob('*') if p.is_file() and p.suffix in {
            '.mm', '.metal', '.hpp', '.h', '.cpp', '.swift', '.sh', '.py'})
    snapshot = {p.relative_to(engine).as_posix(): digest(p) for p in sorted(files)}
    (out / 'sources.json').write_text(json.dumps(snapshot, indent=2))
    base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=engine, text=True).strip()
    source = dict(baseCommit=base, snapshotSha256=digest(out / 'sources.json'))
    local = {'platforms': {}}
    # Copy the adapter source only. Never inherit binaries, a local override or stale resources.
    bridge.mkdir()
    for name in ('lib', 'tools'):
        shutil.copytree(src / name, bridge / name, ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('native-libraries.json', 'pubspec.yaml', 'LICENSE'):
        shutil.copyfile(src / name, bridge / name)
    bundle = 'mlx-swift_Cmlx.bundle'
    mac_root = Path('macos') / bundle / 'Contents/Resources'
    verify(src / mac_root / 'default.metallib', '908a2bd64fd8184b97c481af9772d4f16594e713aa2b65d62dadf43ad773731e')
    verify(src / mac_root.parent / 'Info.plist', '0e18c70d59967dcffa512f61d55a53cf008f52faa2f36e8fc03dc65a347cccb9')
    for platform in ('ios', 'macos'):
        (bridge / platform).mkdir()
        shutil.copyfile(src / platform / 'rwkv_mobile_flutter.podspec', bridge / platform / 'rwkv_mobile_flutter.podspec')
        pinned = manifest['platforms'][platform]['files']
        payload = {}
        for key, record in pinned.items():
            path = Path(record['path'])
            if path.is_absolute() or '..' in path.parts or path.parts[0] != platform:
                raise ValueError('Invalid adapter layout')
            payload[key] = (args.ios_package if platform == 'ios' else src) / path
        if platform == 'macos':
            payload['librwkv_mobile.dylib'] = args.mac_dylib
        product = archive(out, platform + '-arm64-local', payload)
        for key, item in product['files'].items():
            item['path'] = pinned[key]['path']
        product.update(localArchive=str(out / product['archive']), source=source)
        local['platforms'][platform] = product
    # No draft model is a build input or an adapter resource.
    for path in (args.ios_package / 'ios' / bundle, src / mac_root):
        if any(path.rglob('*.safetensors')):
            raise ValueError('Unexpected embedded model in Apple resource bundle')
    (bridge / 'native-libraries.local.json').write_text(json.dumps(local, indent=2))
    command = [sys.executable, str(bridge / 'tools/fetch_native_libraries.py'),
               '--platform', 'macos', '--platform', 'ios']
    subprocess.run(command, check=True)
    subprocess.run(command + ['--verify-only'], check=True)
    print('Verified both native archives without embedded drafts')


if __name__ == '__main__':
    main()

