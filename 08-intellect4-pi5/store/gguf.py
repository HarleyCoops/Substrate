"""Minimal GGUF v3 reader and writer. Standard library only.

The reader parses the metadata and the tensor directory and leaves tensor data
on disk. The writer exists for the tiny test models.
"""
import struct
from dataclasses import dataclass

# ggml type id -> (name, values per block, bytes per block)
TYPES = {
    0: ('F32', 1, 4), 1: ('F16', 1, 2), 2: ('Q4_0', 32, 18), 3: ('Q4_1', 32, 20),
    6: ('Q5_0', 32, 22), 7: ('Q5_1', 32, 24), 8: ('Q8_0', 32, 34), 9: ('Q8_1', 32, 36),
    10: ('Q2_K', 256, 84), 11: ('Q3_K', 256, 110), 12: ('Q4_K', 256, 144), 13: ('Q5_K', 256, 176),
    14: ('Q6_K', 256, 210), 15: ('Q8_K', 256, 292), 16: ('IQ2_XXS', 256, 66), 17: ('IQ2_XS', 256, 74),
    18: ('IQ3_XXS', 256, 98), 19: ('IQ1_S', 256, 50), 20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
    22: ('IQ2_S', 256, 82), 23: ('IQ4_XS', 256, 136), 24: ('I8', 1, 1), 25: ('I16', 1, 2),
    26: ('I32', 1, 4), 27: ('I64', 1, 8), 28: ('F64', 1, 8), 29: ('IQ1_M', 256, 56),
    30: ('BF16', 1, 2), 34: ('TQ1_0', 256, 54), 35: ('TQ2_0', 256, 66), 39: ('MXFP4', 32, 17),
}
TYPE_ID = {name: tid for tid, (name, _, _) in TYPES.items()}

_SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
STRING, ARRAY = 8, 9
READ_CHUNK = 8 << 20


class GGUFError(ValueError):
    pass


def tensor_bytes(type_id, dims):
    """Byte size of a tensor. dims are in ggml order: dims[0] is the row length."""
    if type_id not in TYPES:
        raise GGUFError(f'unknown ggml type {type_id}')
    name, block, size = TYPES[type_id]
    if dims[0] % block:
        raise GGUFError(f'{name}: row length {dims[0]} is not a multiple of {block}')
    count = 1
    for d in dims:
        count *= d
    return count // block * size


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple      # ggml order
    type_id: int
    offset: int      # absolute offset in the file
    nbytes: int

    @property
    def type_name(self):
        return TYPES[self.type_id][0]


class Reader:
    """Read the metadata and tensor directory of one GGUF file."""

    def __init__(self, path):
        self.path = str(path)
        self.file = open(path, 'rb')
        self._pos = 0
        if self._take(4) != b'GGUF':
            raise GGUFError(f'{path}: not a GGUF file')
        version, n_tensors, n_kv = self._unpack('<IQQ')
        if version != 3:
            raise GGUFError(f'{path}: GGUF version {version} is not supported')
        self.meta = {}
        for _ in range(n_kv):
            key = self._string()
            self.meta[key] = self._value(self._unpack('<I')[0])
        infos = []
        for _ in range(n_tensors):
            name = self._string()
            n_dims = self._unpack('<I')[0]
            dims = self._unpack(f'<{n_dims}Q')
            type_id, offset = self._unpack('<IQ')
            infos.append((name, tuple(dims), type_id, offset))
        self.directory_bytes = self._pos
        align = self.meta.get('general.alignment', 32)
        self.data_offset = (self._pos + align - 1)//align*align
        self.tensors = {}
        for name, dims, type_id, offset in infos:
            if name in self.tensors:
                raise GGUFError(f'duplicate tensor {name}')
            self.tensors[name] = Tensor(name, dims, type_id, self.data_offset + offset, tensor_bytes(type_id, dims))
        self.file.seek(0, 2)
        self.size = self.file.tell()
        for t in self.tensors.values():
            if t.offset + t.nbytes > self.size:
                raise GGUFError(f'{t.name}: data is outside the file (split GGUF files must be given together)')

    def _take(self, n):
        data = self.file.read(n)
        if len(data) != n:
            raise GGUFError(f'{self.path}: truncated header')
        self._pos += n
        return data

    def _unpack(self, fmt):
        return struct.unpack(fmt, self._take(struct.calcsize(fmt)))

    def _string(self):
        return self._take(self._unpack('<Q')[0]).decode('utf-8', 'replace')

    def _value(self, kind):
        if kind == STRING:
            return self._string()
        if kind == ARRAY:
            elem, count = self._unpack('<IQ')
            if elem == STRING:
                return [self._string() for _ in range(count)]
            if elem not in _SCALAR:
                raise GGUFError(f'unsupported array element type {elem}')
            return list(self._unpack(f'<{count}{_SCALAR[elem]}'))
        if kind not in _SCALAR:
            raise GGUFError(f'unsupported metadata type {kind}')
        return self._unpack('<' + _SCALAR[kind])[0]

    def read(self, offset, length):
        """Yield the bytes of one range in chunks. Memory use does not depend on length."""
        self.file.seek(offset)
        while length:
            data = self.file.read(min(length, READ_CHUNK))
            if not data:
                raise GGUFError(f'{self.path}: unexpected end of file')
            length -= len(data)
            yield data

    def head(self):
        """Return the header bytes: metadata and tensor directory."""
        self.file.seek(0)
        return self.file.read(self.directory_bytes)

    def close(self):
        self.file.close()


def _pack_string(text):
    raw = text.encode('utf-8')
    return struct.pack('<Q', len(raw)) + raw


def _pack_value(value):
    """Encode one metadata value. A (kind, value) tuple gives an explicit scalar type."""
    if isinstance(value, tuple):
        kind, value = value
        return struct.pack('<I', kind) + struct.pack('<' + _SCALAR[kind], value)
    if isinstance(value, bool):
        return struct.pack('<I?', 7, value)
    if isinstance(value, int):
        return struct.pack('<II', 4, value)
    if isinstance(value, float):
        return struct.pack('<If', 6, value)
    if isinstance(value, str):
        return struct.pack('<I', STRING) + _pack_string(value)
    if isinstance(value, list):
        if all(isinstance(v, str) for v in value):
            return struct.pack('<IIQ', ARRAY, STRING, len(value)) + b''.join(_pack_string(v) for v in value)
        kind = 6 if any(isinstance(v, float) for v in value) else 5
        return struct.pack('<IIQ', ARRAY, kind, len(value)) + struct.pack(f'<{len(value)}{_SCALAR[kind]}', *value)
    raise GGUFError(f'cannot encode {type(value)}')


def write(path, meta, tensors, align=32):
    """Write a GGUF file. tensors is a list of (name, dims in ggml order, type name, bytes)."""
    head = [b'GGUF', struct.pack('<IQQ', 3, len(tensors), len(meta))]
    for key, value in meta.items():
        head.append(_pack_string(key) + _pack_value(value))
    offset = 0
    for name, dims, type_name, data in tensors:
        type_id = TYPE_ID[type_name]
        if len(data) != tensor_bytes(type_id, dims):
            raise GGUFError(f'{name}: {len(data)} bytes do not match {type_name} {dims}')
        head.append(_pack_string(name) + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, type_id, offset))
        offset += (len(data) + align - 1)//align*align
    with open(path, 'wb') as out:
        blob = b''.join(head)
        out.write(blob)
        out.write(b'\0'*((-len(blob)) % align))
        for _, _, _, data in tensors:
            out.write(data)
            out.write(b'\0'*((-len(data)) % align))
