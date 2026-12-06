#!/usr/bin/env python3
"""Drop the page cache of specific files — targeted, unlike tools/evict.py (global anon pressure).

Usage: python3 tools/fadvise_evict.py <file> [<file> ...]
Only clean, unused pages are dropped; no root needed.
"""
import os, sys

for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    print("evicted", path)