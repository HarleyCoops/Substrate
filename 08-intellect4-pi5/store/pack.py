#!/usr/bin/env python3
"""Repack a GGUF model into an expert store. Standard library only.

The tensor bytes are copied. Nothing is decoded or quantized again. The copy
streams in 8 MiB chunks, so peak memory does not depend on the model size.

    python3 pack.py MODEL.gguf MODEL.i4store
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


def required_slots(ratio, is_hash):
    """Slot names that a layer must have."""
    names = set(fmt.ROLES[:17]) | {'ffn_gate_shexp.weight', 'ffn_down_shexp.weight', 'ffn_up_shexp.weight'}
    names.add('ffn_gate_tid2eid.weight' if is_hash else 'exp_probs_b.bias')
    if ratio:
        names |= {n for n in fmt.ROLES if n.startswith('attn_compressor_')}
    if ratio == 4:
        names |= {n for n in fmt.ROLES if n.startswith('indexer')}
    return names


def shape_of(tensor):
    dims = list(tensor.dims)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return dims


class Plan:
    """Layout of one store. Built from the GGUF directory only; no tensor data is read."""

    def __init__(self, reader, engine_check=True):
        self.reader = reader
        self.const, self.ramp, self.ratios = derive.model_constants(reader.meta)
        c = self.const
        n_layer = c['n_layer']
        self.shared = []       # (tensor, layer, slot, store offset)
        self.experts = []      # per layer: dict part -> tensor
        seen = set()
        per_layer = [dict() for _ in range(n_layer)]
        global_tensors = {}
        expert_names = {v: k for k, v in fmt.EXPERT_TENSORS.items()}
        expert_parts = [dict() for _ in range(n_layer)]
        for name, tensor in reader.tensors.items():
            layer, slot = fmt.split_name(name)
            if layer is None:
                if slot not in fmt.GLOBALS:
                    raise StoreError(f'{name}: this tensor has no slot in the store format')
                global_tensors[slot] = tensor
            elif layer >= n_layer:
                raise StoreError(f'{name}: layer {layer} is outside block_count {n_layer}')
            elif slot in expert_names:
                expert_parts[layer][expert_names[slot]] = tensor
            elif slot in fmt.ROLES:
                per_layer[layer][slot] = tensor
            else:
                raise StoreError(f'{name}: this tensor has no slot in the store format')
            seen.add(name)

        for slot in fmt.GLOBALS:
            if slot and slot not in global_tensors:
                raise StoreError(f'{slot}: missing tensor')
        for layer in range(n_layer):
            need = required_slots(self.ratios[layer], layer < c['n_hash'])
            have = set(per_layer[layer])
            if need - have:
                raise StoreError(f'layer {layer}: missing tensors {sorted(need - have)}')
            if have - need:
                raise StoreError(f'layer {layer}: unexpected tensors {sorted(have - need)}')
            if set(expert_parts[layer]) != set(fmt.PARTS):
                raise StoreError(f'layer {layer}: missing routed expert tensors')

        # expert tensors: [row, rows, n_expert] in ggml order; the last dimension is the expert
        n_expert = c['n_expert']
        dtypes = set()
        for layer in range(n_layer):
            for part, tensor in expert_parts[layer].items():
                want = ((c['n_ff'], c['n_embd'], n_expert) if part == 'down' else (c['n_embd'], c['n_ff'], n_expert))
                if tuple(shape_of(tensor)) != want:
                    raise StoreError(f'{tensor.name}: shape {shape_of(tensor)} is not {list(want)}')
                if tensor.nbytes % n_expert:
                    raise StoreError(f'{tensor.name}: size is not a multiple of the expert count')
                dtypes.add(tensor.type_id)
        if len(dtypes) != 1:
            names = sorted(gguf.TYPES[t][0] for t in dtypes)
            raise StoreError(f'routed experts have mixed types {names}; the store needs one type')
        self.expert_dtype = dtypes.pop()
        if engine_check and self.expert_dtype != fmt.IQ1_S:
            raise StoreError(f'routed experts are {gguf.TYPES[self.expert_dtype][0]}; the version 1 engine reads '
                             'IQ1_S only (use --no-engine-check to pack this file for tools)')
        if engine_check:
            for name, tensor in reader.tensors.items():
                _, slot = fmt.split_name(name)
                if slot in expert_names:
                    continue
                want = fmt.expected_dtype(slot)
                if tensor.type_id != want:
                    raise StoreError(f'{name}: type {tensor.type_name}, the version 1 engine reads '
                                     f'{fmt.DTYPE_NAME[want]} here (use --no-engine-check to pack for tools)')

        # layout
        self.index_off = fmt.HEADER_BYTES
        self.index_bytes = fmt.index_bytes(n_layer)
        self.manifest_off = fmt.pad(self.index_off + self.index_bytes)
        order = []
        for layer in range(n_layer):
            for slot_id, slot in enumerate(fmt.ROLES):
                if slot in per_layer[layer]:
                    order.append((per_layer[layer][slot], layer, slot_id))
        for slot in ('output_norm.weight', 'output_hc_fn.weight', 'output_hc_base.weight',
                     'output_hc_scale.weight', 'output.weight', 'token_embd.weight'):
            order.append((global_tensors[slot], None, fmt.GLOBALS.index(slot)))
        self.order = order
        self.expert_parts = expert_parts
        self.part_bytes = [[expert_parts[layer][p].nbytes//n_expert for p in fmt.PARTS] for layer in range(n_layer)]
        self.extent_bytes = [fmt.pad(sum(sizes)) for sizes in self.part_bytes]

    def place(self, manifest_bytes):
        """Fix all offsets for a manifest of the given size."""
        pos = fmt.pad(self.manifest_off + manifest_bytes)
        self.shared_off = pos
        self.shared = []
        for tensor, layer, slot_id in self.order:
            self.shared.append((tensor, layer, slot_id, pos))
            pos = fmt.pad(pos + tensor.nbytes)
        self.shared_bytes = pos - self.shared_off
        self.expert_off = pos
        self.extent_base = []
        for layer in range(self.const['n_layer']):
            self.extent_base.append(pos)
            pos += self.extent_bytes[layer]*self.const['n_expert']
        self.expert_bytes = pos - self.expert_off
        self.file_bytes = pos

    def expert_source(self, layer, expert, part_index):
        """(source offset, length) of one expert part in the GGUF."""
        tensor = self.expert_parts[layer][fmt.PARTS[part_index]]
        size = self.part_bytes[layer][part_index]
        return tensor.offset + expert*size, size

    def expert_part_shape(self, layer, part_index):
        return shape_of(self.expert_parts[layer][fmt.PARTS[part_index]])[:2]

    def manifest(self, hashes, source):
        """hashes: dict key -> hex digest. Keys: tensor name, or (layer, expert, part)."""
        zero = '0'*64
        tensors = []
        for tensor, layer, slot_id, offset in self.shared:
            tensors.append({'name': tensor.name, 'layer': layer, 'slot': slot_id, 'dtype': tensor.type_name,
                            'shape': shape_of(tensor), 'offset': offset, 'length': tensor.nbytes,
                            'sha256': hashes.get(tensor.name, zero)})
        experts = []
        dtype = gguf.TYPES[self.expert_dtype][0]
        for layer in range(self.const['n_layer']):
            for expert in range(self.const['n_expert']):
                base = self.extent_base[layer] + expert*self.extent_bytes[layer]
                parts, pos = {}, base
                for i, part in enumerate(fmt.PARTS):
                    size = self.part_bytes[layer][i]
                    parts[part] = {'offset': pos, 'length': size, 'dtype': dtype,
                                   'shape': self.expert_part_shape(layer, i),
                                   'sha256': hashes.get((layer, expert, part), zero)}
                    pos += size
                experts.append({'layer': layer, 'expert': expert, 'offset': base,
                                'length': self.extent_bytes[layer], 'parts': parts})
        doc = {'format': 'i4store', 'version': fmt.VERSION, 'source': source, 'constants': self.const,
               'yarn_ramp': self.ramp, 'compress_ratios': self.ratios, 'tensors': tensors, 'experts': experts}
        return (json.dumps(doc, indent=1) + '\n').encode()

    def index(self):
        c = self.const
        out = bytearray(self.index_bytes)
        for tensor, layer, slot_id, offset in self.shared:
            dims = shape_of(tensor)
            where = slot_id*fmt.REC_BYTES if layer is None else fmt.layer_rec_off(layer, slot_id)
            fmt.REC.pack_into(out, where, offset, tensor.nbytes, tensor.type_id, dims[0],
                              dims[1] if len(dims) > 1 else 1, 0)
        for layer in range(c['n_layer']):
            sizes = self.part_bytes[layer]
            offs = [0, sizes[0], sizes[0] + sizes[1]]
            flags = fmt.EXP_FLAG_HASH if layer < c['n_hash'] else 0
            fmt.EXP.pack_into(out, fmt.expert_rec_off(c['n_layer'], layer), self.extent_base[layer],
                              self.extent_bytes[layer], *offs, *sizes, self.ratios[layer], flags,
                              self.expert_dtype, c['n_expert'])
        return bytes(out)

    def header(self, manifest, index, source):
        c = dict(self.const)
        values = {
            'magic': fmt.MAGIC, 'version': fmt.VERSION, 'header_bytes': fmt.HEADER_BYTES,
            'file_bytes': self.file_bytes, 'index_off': self.index_off, 'index_bytes': self.index_bytes,
            'manifest_off': self.manifest_off, 'manifest_bytes': len(manifest),
            'shared_off': self.shared_off, 'shared_bytes': self.shared_bytes,
            'expert_off': self.expert_off, 'expert_bytes': self.expert_bytes,
            'manifest_sha256': hashlib.sha256(manifest).digest(),
            'index_sha256': hashlib.sha256(index).digest(),
            'source_dir_sha256': bytes.fromhex(source['directory_sha256']),
            'source_bytes': source['bytes'],
            'n_roles': fmt.N_ROLES, 'n_globals': fmt.N_GLOBALS, 'expert_dtype': self.expert_dtype,
            'reserved0': 0.0,
        }
        values.update(c)
        head = bytearray(fmt.HEADER_BYTES)
        fmt.HEADER_STRUCT.pack_into(head, 0, *[values[name] for name, _ in fmt.HEADER_FIELDS])
        struct.pack_into(f'<{len(self.ramp)}f', head, fmt.RAMP_OFF, *self.ramp)
        return bytes(head)


def source_identity(reader):
    return {
        'file': os.path.basename(reader.path),
        'bytes': reader.size,
        'directory_bytes': reader.directory_bytes,
        'directory_sha256': hashlib.sha256(reader.head()).hexdigest(),
        'name': reader.meta.get('general.name', ''),
        'file_type': reader.meta.get('general.file_type', -1),
        'quantization_version': reader.meta.get('general.quantization_version', -1),
    }


class Writer:
    """Sequential writer that checks the position of each region."""

    def __init__(self, path):
        self.file = open(path, 'wb')
        self.pos = 0

    def seek_forward(self, offset):
        if offset < self.pos:
            raise StoreError(f'layout error: offset {offset} is before the write position {self.pos}')
        while self.pos < offset:
            n = min(offset - self.pos, 1 << 20)
            self.file.write(bytes(n))
            self.pos += n

    def copy(self, reader, src, length):
        """Copy one byte range from the GGUF. Return the SHA-256 hex digest."""
        digest = hashlib.sha256()
        for chunk in reader.read(src, length):
            digest.update(chunk)
            self.file.write(chunk)
        self.pos += length
        return digest.hexdigest()

    def write_at(self, offset, data):
        self.file.seek(offset)
        self.file.write(data)

    def close(self):
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()


def pack(src, dst, engine_check=True, progress=None):
    reader = gguf.Reader(src)
    try:
        plan = Plan(reader, engine_check)
        source = source_identity(reader)
        plan.place(0)
        plan.place(len(plan.manifest({}, source)))   # the size does not depend on the hash values
        out = Writer(dst)
        hashes = {}
        done, total = 0, plan.file_bytes
        for tensor, _, _, offset in plan.shared:
            out.seek_forward(offset)
            hashes[tensor.name] = out.copy(reader, tensor.offset, tensor.nbytes)
            done += tensor.nbytes
            if progress:
                progress(done, total)
        c = plan.const
        for layer in range(c['n_layer']):
            for expert in range(c['n_expert']):
                out.seek_forward(plan.extent_base[layer] + expert*plan.extent_bytes[layer])
                for i, part in enumerate(fmt.PARTS):
                    src_off, size = plan.expert_source(layer, expert, i)
                    hashes[(layer, expert, part)] = out.copy(reader, src_off, size)
                    done += size
            if progress:
                progress(done, total)
        out.seek_forward(plan.file_bytes)
        manifest = plan.manifest(hashes, source)
        index = plan.index()
        out.write_at(plan.manifest_off, manifest)
        out.write_at(plan.index_off, index)
        out.write_at(0, plan.header(manifest, index, source))
        out.close()
        return plan
    finally:
        reader.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('gguf', help='source model, one GGUF file')
    ap.add_argument('store', help='output expert store')
    ap.add_argument('--no-engine-check', action='store_true',
                    help='also pack tensor types that the version 1 engine cannot read')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()
    last = [-1]

    def progress(done, total):
        pct = done*100//max(total, 1)
        if pct != last[0] and not args.quiet:
            last[0] = pct
            print(f'\rpack: {pct:3d}% of {total/1e9:.2f} GB', end='', file=sys.stderr, flush=True)

    try:
        plan = pack(args.gguf, args.store, not args.no_engine_check, progress)
    except (StoreError, gguf.GGUFError, OSError) as error:
        if os.path.exists(args.store):
            os.unlink(args.store)
        sys.exit(f'\npack: FAIL: {error}')
    if not args.quiet:
        print(file=sys.stderr)
    c = plan.const
    print(f'pack: {c["n_layer"]} layers, {c["n_expert"]} experts per layer, '
          f'expert extent {plan.extent_bytes[0]} bytes, store {plan.file_bytes} bytes')
    print('PASS pack')


if __name__ == '__main__':
    main()
