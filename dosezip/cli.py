"""Command line: dosezip compress | decompress | info   (.npy in, .dz out)"""
import argparse
import json
import sys
import time

import numpy as np

from . import METHODS, NoiseModel, calibrate, compress, compress_lossless, decompress, dose_loss, info


def _noise(s):
    try:
        return NoiseModel(*map(float, s.split(',')))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('expected three numbers: gain,pedestal,read-noise variance') from None


def main(argv=None):
    ap = argparse.ArgumentParser(prog='dosezip', description='Noise-aware GPU compression for X-ray detector stacks')
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('compress', help='uint16 .npy stack (frames, rows, columns) -> .dz')
    c.add_argument('input')
    c.add_argument('output')
    c.add_argument('--lossless', action='store_true', help='photon-counting data; no noise model needed')
    c.add_argument('--noise', type=_noise, metavar='G,P,R', help='gain, pedestal, read-noise variance')
    c.add_argument('--flats', help='flat frames (.npy), to fit the noise model')
    c.add_argument('--darks', help='dark frames (.npy), to fit the noise model')
    c.add_argument('-k', type=float, default=1.0, help='quantization step in noise sigmas (default 1)')
    c.add_argument('--method', choices=['auto', *METHODS], help='default: smallest (lossy), auto (lossless)')
    d = sub.add_parser('decompress', help='.dz -> .npy')
    d.add_argument('input')
    d.add_argument('output')
    for p in (c, d):
        p.add_argument('--backend', choices=['auto', 'gpu', 'cpu'], default='auto')
    i = sub.add_parser('info', help='print header fields, methods and sizes')
    i.add_argument('input')
    a = ap.parse_args(argv)

    if a.cmd == 'compress':
        if a.lossless == bool(a.noise or (a.flats and a.darks)):
            c.error('give either --lossless, or a noise model (--noise, or --flats and --darks)')
        x = np.load(a.input, mmap_mode='r')
        t = time.perf_counter()
        if a.lossless:
            blob = compress_lossless(x, a.method or 'auto', backend=a.backend)
        else:
            noise = a.noise or calibrate(np.load(a.flats), np.load(a.darks))
            blob = compress(x, noise, a.k, a.method or 'smallest', backend=a.backend)
            print('noise model: gain %.4g, pedestal %.5g, read-noise variance %.4g; dose loss %.1f %%'
                  % (noise.g, noise.p, noise.r, 100 * dose_loss(a.k)))
        with open(a.output, 'wb') as f:
            f.write(blob)
        h = info(blob)
        print('%s: %.3f bits/pixel, ratio %.2f, method %s, %.2f s' % (a.output, h['bits_per_pixel'], h['ratio'], '+'.join(sorted(set(h['methods']))),
                                                                    time.perf_counter() - t))
    elif a.cmd == 'decompress':
        with open(a.input, 'rb') as f:
            np.save(a.output, decompress(f.read(), backend=a.backend))
    else:
        with open(a.input, 'rb') as f:
            json.dump(info(f.read()), sys.stdout, indent=2, default=lambda n: vars(n))
        print()


if __name__ == '__main__':
    main()
