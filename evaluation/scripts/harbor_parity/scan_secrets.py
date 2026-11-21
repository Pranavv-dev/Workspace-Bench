#!/usr/bin/env python3
"""Pre-upload leak scan for parity job folders. Never prints a secret.

Looks for each secret (read from --secret-file) as a full value, its first 24
and last 16 characters, plus any Anthropic-shaped key (sk-ant-...). Looks
inside Office zips (docx/xlsx/pptx) and compressed PDF streams too, because
Harbor's own scrubber skips binary files, job.log, and some CJK text.
Proxy URLs (--url) are reported, and with --fix replaced by <proxy-url> in
plain-text files. Exit code 1 if any secret-like match remains.
"""
import argparse, io, os, re, sys, zipfile, zlib

KEY_SHAPE = re.compile(rb"sk-ant-[A-Za-z0-9_\-]{12,}")
PDF_STREAM = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)

def blobs(path, data):
    yield path, data
    if data[:2] == b"PK":
        try:
            z = zipfile.ZipFile(io.BytesIO(data))
            for n in z.namelist():
                yield f"{path}!{n}", z.read(n)
        except Exception:
            pass
    if data[:5] == b"%PDF-":
        for i, m in enumerate(PDF_STREAM.finditer(data)):
            try:
                yield f"{path}#stream{i}", zlib.decompress(m.group(1))
            except Exception:
                pass

def is_text(data):
    return b"\0" not in data[:65536]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--secret-file", action="append", default=[], help="file holding one secret (repeatable)")
    ap.add_argument("--url", action="append", default=[], help="proxy URL to mask (repeatable)")
    ap.add_argument("--fix", action="store_true", help="replace --url occurrences in plain-text files")
    a = ap.parse_args()

    probes = []  # (label, bytes)
    for i, f in enumerate(a.secret_file):
        s = open(os.path.expanduser(f), "rb").read().strip()
        if len(s) < 20:
            sys.exit(f"secret file #{i + 1} looks empty or too short")
        probes += [(f"secret#{i + 1} full", s), (f"secret#{i + 1} first24", s[:24]), (f"secret#{i + 1} last16", s[-16:])]
    urls = [u.rstrip("/").encode() for u in a.url]

    files = []
    for r in a.roots:
        if os.path.isfile(r):
            files.append(r)
        for dp, _, fs in os.walk(r):
            files += [os.path.join(dp, f) for f in fs]

    bad, url_hits, fixed = [], [], 0
    for f in files:
        try:
            data = open(f, "rb").read()
        except OSError as e:
            bad.append((f, f"unreadable: {e}"))
            continue
        if a.fix and urls and is_text(data) and any(u in data for u in urls):
            for u in urls:
                data = data.replace(u, b"<proxy-url>")
            open(f, "wb").write(data)
            fixed += 1
        for where, b in blobs(f, data):
            for label, p in probes:
                if p in b:
                    bad.append((where, label))
            for m in KEY_SHAPE.finditer(b):
                bad.append((where, "key-shaped " + m.group(0)[:10].decode() + "..."))
            for u in urls:
                if u in b:
                    url_hits.append(where)

    print(f"scanned {len(files)} files, {len(probes) // 3} secret(s), {len(urls)} url(s)")
    if fixed:
        print(f"masked proxy URL in {fixed} text file(s)")
    for w in sorted(set(url_hits)):
        print(f"URL   {w}")
    for w, label in bad:
        print(f"LEAK  {w}: {label}")
    if bad:
        print("FAIL: do not upload")
        return 1
    print("OK: no secret-like content" + (" (URLs above still present)" if url_hits else ""))
    return 0

if __name__ == "__main__":
    sys.exit(main())
