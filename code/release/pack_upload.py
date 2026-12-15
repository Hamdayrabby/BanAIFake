"""Pack the deposit folder for Zenodo's web uploader, which does not keep folders.

  python -I pack_upload.py <deposit_dir> <upload_dir>

Copies the top-level documents and writes BanAIFake_data.zip (data/ and annotation/) and
BanAIFake_code_and_provenance.zip (code/ and provenance/). Parquet files are stored (already compressed);
every other file is deflated. Paths inside the zips
are relative to the deposit folder, so unzipping next to the README reproduces it. Every zipped file is
checked against the deposit by SHA-256, and the MD5 of each upload file (the checksum Zenodo shows) is
written next to the upload folder as <upload_dir>_md5.txt.
"""
import hashlib, os, shutil, sys, zipfile

DEP, OUT = sys.argv[1], sys.argv[2]
TOP = ["README.md", "DATA_DICTIONARY.md", "LICENSE.md", "CHANGELOG.md"]


def digest(fh, algo):
    h = hashlib.new(algo)
    for chunk in iter(lambda: fh.read(1 << 22), b""):
        h.update(chunk)
    return h.hexdigest()


def file_hash(path, algo="sha256"):
    with open(path, "rb") as fh:
        return digest(fh, algo)


os.makedirs(OUT, exist_ok=True)
for f in os.listdir(OUT):  # clear old contents but keep the folder (it may be open elsewhere)
    p = os.path.join(OUT, f)
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
for f in TOP:
    shutil.copy2(os.path.join(DEP, f), os.path.join(OUT, f))


def pack(name, folders):
    path = os.path.join(OUT, name)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for top in folders:
            for root, _, files in os.walk(os.path.join(DEP, top)):
                for f in sorted(files):
                    full = os.path.join(root, f)
                    mode = zipfile.ZIP_STORED if f.endswith(".parquet") else zipfile.ZIP_DEFLATED
                    z.write(full, os.path.relpath(full, DEP).replace(os.sep, "/"), compress_type=mode)
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        for info in zf.infolist():
            with zf.open(info) as fh:
                assert digest(fh, "sha256") == file_hash(os.path.join(DEP, info.filename)), info.filename
        n = len(zf.infolist())
    print(f"{name}: {n} files, {os.path.getsize(path) / 1e6:.1f} MB, all match the deposit")
    return n


total = len(TOP)
total += pack("BanAIFake_data.zip", [d for d in ("data", "annotation") if os.path.isdir(os.path.join(DEP, d))])
total += pack("BanAIFake_code_and_provenance.zip", ["code", "provenance"])

deposit_files = sum(len(fs) for _, _, fs in os.walk(DEP))
assert total == deposit_files, (total, deposit_files)
print(f"{total} files packed = {deposit_files} files in the deposit")

md5_path = os.path.normpath(OUT) + "_md5.txt"
with open(md5_path, "w", encoding="utf-8", newline="\n") as fh:
    for f in sorted(os.listdir(OUT)):
        fh.write(f"{file_hash(os.path.join(OUT, f), 'md5')}  {f}\n")
print(f"MD5 list: {md5_path}")
