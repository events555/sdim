#!/usr/bin/env python3
"""Compare two wheels (zip files) member by member: names, CRC of contents, timestamps, modes.
    zipdiff.py <a.whl> <b.whl>"""
import sys
import zipfile

a, b = (zipfile.ZipFile(p) for p in sys.argv[1:3])
ia = {i.filename: i for i in a.infolist()}
ib = {i.filename: i for i in b.infolist()}
print("only in a:", sorted(set(ia) - set(ib)))
print("only in b:", sorted(set(ib) - set(ia)))
same = diff_content = diff_meta = 0
for n in sorted(set(ia) & set(ib)):
    x, y = ia[n], ib[n]
    if x.CRC != y.CRC or x.file_size != y.file_size:
        diff_content += 1
        print("content differs:", n, x.file_size, y.file_size)
    elif (x.date_time, x.external_attr, x.compress_type) != (y.date_time, y.external_attr, y.compress_type):
        diff_meta += 1
        if diff_meta <= 3:
            print("metadata differs:", n, x.date_time, y.date_time, oct(x.external_attr >> 16), oct(y.external_attr >> 16))
    else:
        same += 1
print(f"members identical: {same}, content differs: {diff_content}, only metadata differs: {diff_meta}")
print("order identical:", [i.filename for i in a.infolist()] == [i.filename for i in b.infolist()])
