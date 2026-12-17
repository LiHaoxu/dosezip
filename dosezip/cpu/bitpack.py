"""Bit-plane packing in NumPy. Values are packed in groups of 16; a group stores as many bit planes as its largest value
needs (15 or 16 bits both store 16 planes).

nibbles  planes per group, two groups per byte (even group in the low half; 15 means 16 planes)
counts   payload words per chunk of 512 groups, so that a decoder can start on every chunk at once
payload  one uint16 per plane; bit i of plane b is bit b of value i of the group
"""
import numpy as np

G, CHUNK = 16, 512


def _groups(z):
    v = np.zeros(-(-z.size // G) * G, np.uint16)
    v[:z.size] = z
    return v.reshape(-1, G)


def bitpack_encode(z):
    z = z.ravel()
    v = _groups(z)
    top = np.bitwise_or.reduce(v, axis=1)
    width = sum((top >> b > 0).astype(np.int64) for b in range(16))
    planes = np.where(width >= 15, 16, width)
    nib = np.minimum(planes, 15).astype(np.uint8)
    nib = np.append(nib, np.zeros(nib.size % 2, np.uint8))
    P = np.stack([np.packbits(((v >> b) & 1).astype(np.uint8), axis=1, bitorder='little').view('<u2')[:, 0] for b in range(16)], 1)
    return dict(n=z.size, nibbles=nib[0::2] | (nib[1::2] << 4), counts=np.add.reduceat(planes, np.arange(0, planes.size, CHUNK)).astype(np.uint32),
                payload=P[np.arange(16) < planes[:, None]])


def bitpack_decode(c):
    ng = -(-c['n'] // G)
    nib = np.stack([c['nibbles'] & 15, c['nibbles'] >> 4], 1).ravel()[:ng].astype(np.int64)
    planes = np.where(nib == 15, 16, nib)
    P = np.zeros((ng, 16), np.uint16)
    P[np.arange(16) < planes[:, None]] = c['payload']
    out = np.zeros((ng, G), np.uint16)
    for b in range(16):
        out |= ((P[:, b, None] >> np.arange(G, dtype=np.uint16)) & np.uint16(1)) << np.uint16(b)
    return out.ravel()[:c['n']]
