#!/usr/bin/env python3
"""Verify an expert store against its source GGUF. Standard library only.

    python3 verify.py MODEL.gguf MODEL.i4store
    python3 verify.py --store-only MODEL.i4store      (no source file, for the Pi)

Checks:
  1. header: magic, version, region layout, file size
  2. SHA-256 of the index region and of the manifest region
  3. each tensor and each expert part: SHA-256 of the store bytes equals the
     manifest, and (with the source) equals the SHA-256 of the GGUF bytes
  4. the binary index and the JSON manifest give the same offsets, lengths,
     types and shapes
  5. header constants equal the values derived from the GGUF metadata
  6. bytes between the data ranges are zero
"""
import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import derive
import format as fmt
import gguf
from derive import StoreError
from pack import Plan, source_identity

CHUNK = 8 << 20


class Store:
    def __init__(self, path):
        self.path = path
        self.file = open(path, 'rb')
        self.size = os.fstat(self.file.fileno()).st_size
        raw = self.read(0, fmt.HEADER_BYTES) if self.size >= fmt.HEADER_BYTES else b''
        if len(raw) != fmt.HEADER_BYTES or raw[:8] != fmt.MAGIC:
            raise StoreError(f'{path}: not an expert store')
        self.raw_header = raw
        self.head = dict(zip([n for n, _ in fmt.HEADER_FIELDS], fmt.HEADER_STRUCT.unpack_from(raw)))
        if self.head['version'] != fmt.VERSION:
            raise StoreError(f'store version {self.head["version"]} is not supported')
        self.ramp = list(struct.unpack_from(f'<{fmt.MAX_ROT_PAIRS}f', raw, fmt.RAMP_OFF))

    def read(self, offset, length):
        self.file.seek(offset)
        data = self.file.read(length)
        if len(data) != length:
            raise StoreError(f'{self.path}: cannot read {length} bytes at {offset}')
        return data

    def sha256(self, offset, length):
        digest = hashlib.sha256()
        self.file.seek(offset)
        while length:
            data = self.file.read(min(length, CHUNK))
            if not data:
                raise StoreError(f'{self.path}: unexpected end of file')
            digest.update(data)
            length -= len(data)
        return digest.hexdigest()

    def is_zero(self, offset, length):
        self.file.seek(offset)
        while length:
            data = self.file.read(min(length, CHUNK))
            if not data:
                return False
            if data.count(0) != len(data):
                return False
            length -= len(data)
        return True

    def close(self):
        self.file.close()


def gguf_sha256(reader, offset, length):
    digest = hashlib.sha256()
    for chunk in reader.read(offset, length):
        digest.update(chunk)
    return digest.hexdigest()


def same_float(a, b):
    return struct.pack('<f', a) == struct.pack('<f', b)


def check_layout(store):
    h = store.head
    errors = []
    if h['header_bytes'] != fmt.HEADER_BYTES:
        errors.append('header_bytes is wrong')
    if h['file_bytes'] != store.size:
        errors.append(f'file size {store.size} is not the header value {h["file_bytes"]}')
    order = [('index', h['index_off'], h['index_bytes']), ('manifest', h['manifest_off'], h['manifest_bytes']),
             ('shared', h['shared_off'], h['shared_bytes']), ('expert', h['expert_off'], h['expert_bytes'])]
    end = fmt.HEADER_BYTES
    for name, off, size in order:
        if off % fmt.PAGE:
            errors.append(f'{name} region offset {off} is not a multiple of {fmt.PAGE}')
        if off < end:
            errors.append(f'{name} region overlaps the region before it')
        end = off + size
    if end != h['file_bytes']:
        errors.append('the expert region does not end at the end of the file')
    if h['index_bytes'] != fmt.index_bytes(h['n_layer']):
        errors.append('index_bytes does not match n_layer')
    if h['n_roles'] != fmt.N_ROLES or h['n_globals'] != fmt.N_GLOBALS:
        errors.append('slot counts do not match this tool version')
    return errors


def verify(store_path, gguf_path=None, progress=None):
    """Return (list of error strings, statistics dict)."""
    store = Store(store_path)
    reader = gguf.Reader(gguf_path) if gguf_path else None
    errors = []
    stats = {'tensors': 0, 'expert_parts': 0, 'bytes_hashed': 0, 'source_checked': bool(reader)}
    try:
        errors += check_layout(store)
        if errors:
            return errors, stats
        h = store.head
        index = store.read(h['index_off'], h['index_bytes'])
        manifest_raw = store.read(h['manifest_off'], h['manifest_bytes'])
        if hashlib.sha256(index).digest() != h['index_sha256']:
            errors.append('index region: SHA-256 does not match the header')
        if hashlib.sha256(manifest_raw).digest() != h['manifest_sha256']:
            errors.append('manifest region: SHA-256 does not match the header')
            return errors, stats
        manifest = json.loads(manifest_raw)
        if manifest.get('format') != 'i4store' or manifest.get('version') != fmt.VERSION:
            errors.append('manifest: wrong format or version')
            return errors, stats

        # header constants against the manifest
        for name, value in manifest['constants'].items():
            have = h[name]
            ok = same_float(have, value) if isinstance(have, float) else have == value
            if not ok:
                errors.append(f'header field {name} = {have!r}, manifest has {value!r}')
        ramp = manifest['yarn_ramp']
        if any(not same_float(a, b) for a, b in zip(store.ramp, ramp)) or any(store.ramp[len(ramp):]):
            errors.append('header YaRN ramp does not match the manifest')

        # source: identity and derived constants
        if reader:
            source = source_identity(reader)
            for key in ('bytes', 'directory_bytes', 'directory_sha256'):
                if manifest['source'].get(key) != source[key]:
                    errors.append(f'source {key}: store has {manifest["source"].get(key)!r}, GGUF has {source[key]!r}')
            if h['source_dir_sha256'].hex() != source['directory_sha256'] or h['source_bytes'] != source['bytes']:
                errors.append('header source identity does not match the GGUF')
            plan = Plan(reader, engine_check=False)
            plan.place(h['manifest_bytes'])
            if plan.index() != index:
                errors.append('index region is not the index that this GGUF gives')
            const, want_ramp, ratios = plan.const, plan.ramp, plan.ratios
            for name, value in const.items():
                ok = same_float(h[name], value) if isinstance(value, float) else h[name] == value
                if not ok:
                    errors.append(f'header field {name} = {h[name]!r}, the GGUF gives {value!r}')
            if any(not same_float(a, b) for a, b in zip(store.ramp, want_ramp)):
                errors.append('header YaRN ramp is not the value that the GGUF gives')
            if ratios != manifest['compress_ratios']:
                errors.append('compress_ratios do not match the GGUF')

        # data ranges
        ranges = []     # (offset, length) of all data, for the gap check
        total = sum(t['length'] for t in manifest['tensors']) + sum(
            p['length'] for e in manifest['experts'] for p in e['parts'].values())
        done = 0
        seen_slots = set()
        for t in manifest['tensors']:
            name = t['name']
            where = t['slot']*fmt.REC_BYTES if t['layer'] is None else fmt.layer_rec_off(t['layer'], t['slot'])
            off, length, dtype, ne0, ne1, _ = fmt.REC.unpack_from(index, where)
            shape = t['shape']
            if (off, length, gguf.TYPES.get(dtype, ('?',))[0], ne0, ne1) != (
                    t['offset'], t['length'], t['dtype'], shape[0], shape[1] if len(shape) > 1 else 1):
                errors.append(f'{name}: index record and manifest entry differ')
            if t['offset'] % fmt.PAGE:
                errors.append(f'{name}: offset is not a multiple of {fmt.PAGE}')
            if not (h['shared_off'] <= t['offset'] and t['offset'] + t['length'] <= h['shared_off'] + h['shared_bytes']):
                errors.append(f'{name}: data is outside the shared region')
            if gguf.tensor_bytes(gguf.TYPE_ID[t['dtype']], shape) != t['length']:
                errors.append(f'{name}: length does not match type and shape')
            seen_slots.add(where)
            digest = store.sha256(t['offset'], t['length'])
            if digest != t['sha256']:
                errors.append(f'{name}: store bytes do not match the manifest SHA-256')
            if reader:
                src = reader.tensors.get(name)
                if src is None or src.nbytes != t['length']:
                    errors.append(f'{name}: not in the GGUF with this size')
                elif gguf_sha256(reader, src.offset, src.nbytes) != t['sha256']:
                    errors.append(f'{name}: GGUF bytes do not match the manifest SHA-256')
            ranges.append((t['offset'], t['length']))
            stats['tensors'] += 1
            done += t['length']
            if progress:
                progress(done, total)
        n_records = fmt.N_GLOBALS + h['n_layer']*fmt.N_ROLES
        for rec in range(n_records):
            if fmt.REC.unpack_from(index, rec*fmt.REC_BYTES)[0] and rec*fmt.REC_BYTES not in seen_slots:
                errors.append(f'index record {rec} has no manifest entry')

        n_expert = h['n_expert']
        if len(manifest['experts']) != h['n_layer']*n_expert:
            errors.append('manifest: wrong number of expert entries')
        for e in manifest['experts']:
            layer, expert = e['layer'], e['expert']
            rec = fmt.EXP.unpack_from(index, fmt.expert_rec_off(h['n_layer'], layer))
            base, extent = rec[0], rec[1]
            part_off, part_len = rec[2:5], rec[5:8]
            if e['offset'] != base + expert*extent or e['length'] != extent:
                errors.append(f'expert {layer}/{expert}: extent differs from the index')
            if e['offset'] % fmt.PAGE or e['length'] % fmt.PAGE:
                errors.append(f'expert {layer}/{expert}: extent is not aligned to {fmt.PAGE}')
            for i, part in enumerate(fmt.PARTS):
                p = e['parts'][part]
                tag = f'expert {layer}/{expert}/{part}'
                if p['offset'] != e['offset'] + part_off[i] or p['length'] != part_len[i]:
                    errors.append(f'{tag}: part differs from the index')
                if gguf.TYPE_ID[p['dtype']] != rec[10]:
                    errors.append(f'{tag}: dtype differs from the index')
                if gguf.tensor_bytes(gguf.TYPE_ID[p['dtype']], p['shape']) != p['length']:
                    errors.append(f'{tag}: length does not match type and shape')
                if store.sha256(p['offset'], p['length']) != p['sha256']:
                    errors.append(f'{tag}: store bytes do not match the manifest SHA-256')
                if reader:
                    src = reader.tensors.get(f'blk.{layer}.{fmt.EXPERT_TENSORS[part]}')
                    if src is None or src.nbytes != p['length']*n_expert:
                        errors.append(f'{tag}: source tensor not in the GGUF with this size')
                    elif gguf_sha256(reader, src.offset + expert*p['length'], p['length']) != p['sha256']:
                        errors.append(f'{tag}: GGUF bytes do not match the manifest SHA-256')
                ranges.append((p['offset'], p['length']))
                stats['expert_parts'] += 1
                done += p['length']
            if progress:
                progress(done, total)
            if len(errors) > 50:
                errors.append('too many errors, stopped')
                return errors, stats
        stats['bytes_hashed'] = done

        # gaps must be zero
        ranges.sort()
        pos = h['shared_off']
        for off, length in ranges:
            if off < pos:
                errors.append(f'data ranges overlap at offset {off}')
            elif off > pos and not store.is_zero(pos, off - pos):
                errors.append(f'padding at offset {pos} is not zero')
            pos = max(pos, off + length)
        if pos < store.size and not store.is_zero(pos, store.size - pos):
            errors.append(f'padding at offset {pos} is not zero')
        for name, off, size in (('index', h['index_off'], h['index_bytes']),
                                ('manifest', h['manifest_off'], h['manifest_bytes'])):
            end = off + size
            if not store.is_zero(end, fmt.pad(end) - end):
                errors.append(f'padding after the {name} region is not zero')
        return errors, stats
    finally:
        store.close()
        if reader:
            reader.close()


def main():
    ap = argparse.ArgumentParser(description='Verify an expert store against its source GGUF.')
    ap.add_argument('paths', nargs='+', help='MODEL.gguf MODEL.i4store, or only the store with --store-only')
    ap.add_argument('--store-only', action='store_true', help='check the store without the source GGUF')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()
    if args.store_only and len(args.paths) == 1:
        source, store = None, args.paths[0]
    elif not args.store_only and len(args.paths) == 2:
        source, store = args.paths
    else:
        ap.error('give MODEL.gguf and MODEL.i4store, or --store-only and the store')
    last = [-1]

    def progress(done, total):
        pct = done*100//max(total, 1)
        if pct != last[0] and not args.quiet:
            last[0] = pct
            print(f'\rverify: {pct:3d}% of {total/1e9:.2f} GB', end='', file=sys.stderr, flush=True)

    try:
        errors, stats = verify(store, source, progress)
    except (StoreError, gguf.GGUFError, OSError, KeyError, json.JSONDecodeError) as error:
        errors, stats = [f'{type(error).__name__}: {error}'], {}
    if not args.quiet:
        print(file=sys.stderr)
    for line in errors:
        print(f'verify: FAIL: {line}')
    if errors:
        sys.exit(1)
    print(f'verify: {stats["tensors"]} tensors, {stats["expert_parts"]} expert parts, '
          f'{stats["bytes_hashed"]} bytes hashed')
    if source is None:
        print('PASS verify (store only; the source GGUF was not checked)')
    else:
        print('PASS verify')


if __name__ == '__main__':
    main()
