# Does setting a DOS attribute on a C: (tmpfs) file make wineserver log file_set_error? Wine keeps DOS
# attributes in the user.DOSATTRIB xattr; tmpfs may refuse user.* xattrs (EOPNOTSUPP).
import ctypes, os, stat, sys, tempfile, time
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
d = tempfile.mkdtemp(dir=sys.argv[1])
p = os.path.join(d, "f.txt"); open(p, "w").close()
for name, attr in (("HIDDEN", 0x2), ("READONLY via os.chmod", None), ("NORMAL", 0x80)):
    if attr is None:
        os.chmod(p, stat.S_IREAD); ok = True; err = 0; os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    else:
        ok = k32.SetFileAttributesW(p, attr); err = ctypes.get_last_error()
    print(name, "ok" if ok else "failed", err, "attrs now", hex(k32.GetFileAttributesW(p)), flush=True)
    time.sleep(1)
