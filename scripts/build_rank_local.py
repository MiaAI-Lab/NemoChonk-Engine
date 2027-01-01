#!/usr/bin/env python3
"""Build and check one rank's weight set (a "rank set") of a lossless NemoChonk checkpoint.

Usage:
    build_rank_local.py build --source <checkpoint dir> --out <new dir> --rank <r> [--ranks <2|4|8>]
    build_rank_local.py check --dir <set> [--source <checkpoint dir>]
    build_rank_local.py fanout --source <checkpoint dir> --out <new dir> [--print] <box> [<box> ...]

A rank set is a folder with the checkpoint's files under their names. Only the target model's expert
tensors (`layers.<i>.experts.<j>`, `w1` and `w2`, weight and scale) are cut to one rank's part: `w1` and
its scale along the first dimension, `w2` and its scale along the second, into as many equal parts as
there are ranks, of which rank `r` (counted from 0) holds part `r`. Every other tensor, the drafter's
`mtp_layers` experts included, is stored whole. That is the cut shape the engine's expert loader reads
(include/nc_expert_slice.h).

The set carries the manifest `rank-local.json` (format version, rank, rank count, hash of the source
index, size and hash of every file, and under `cut_tensors` one record per cut tensor: its cut dimension,
the start of this rank's part and its whole shape) and an empty file `.complete`, which is written last.
The engine refuses a set whose manifest names another rank or rank count (include/nc_rank_set.h).

`build` only reads the source, which may be a network mount, and refuses a folder that already exists.
It writes into `<out>.partial` and renames that folder when the set is finished. It never deletes a folder
it did not just create: when `<out>.partial` exists, from an interrupted build or as anything else, it
refuses and says so.
`check` verifies a set on its own: the manifest, the size and hash of every file, and the stored shape of
every cut tensor. With `--source` it also compares every tensor byte for byte with the source.

`fanout` builds and checks the sets of all boxes of a cluster from one machine. The boxes are ssh
destinations in rank order: the first is rank 0 and their number (2, 4 or 8) is the rank count. On each
box, one after another, it runs `build` for that box's rank and then `check --source`, as
`ssh -o BatchMode=yes <box> python3 - <arguments>` with this file on standard input. So a box needs
`python3` and the whole checkpoint under `--source`, for example as a network mount, and nothing of the
repository; `--source` and `--out` are the same paths on every box. It never waits for typed input: a box
that asks for a password counts as failed. It stops at the first box that fails and contacts no later
one. With `--print` it contacts no box and prints the command lines instead.

Standard library only; `fanout` also needs the `ssh` program of the machine it is started on.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger("build_rank_local")

FORMAT_VERSION = 1  # include/nc_rank_set.h reads the same number
RANK_COUNTS = (2, 4, 8)
DEFAULT_RANKS = 4
INDEX = "consolidated.safetensors.index.json"
WHOLE_FILES = (INDEX, "params.json", "tekken.json")
MANIFEST = "rank-local.json"
MANIFEST_KEYS = ("format_version", "rank", "rank_count", "source_index_sha256", "files", "cut_tensors")
COMPLETE = ".complete"
CUT_NAME = re.compile(r"layers\.\d+\.experts\.\d+\.(w1|w2)\.(?:weight|weight_scale)")
CUT_DIM = {"w1": 0, "w2": 1}
CHUNK = 16 << 20
MAX_HEADER = 100_000_000  # the safetensors format allows no larger header


class RankLocalError(Exception):
    """The source or the set is not what this tool can build or accept."""


def is_int(value: object) -> bool:
    """Return True for an integer that is no boolean (JSON `true` is no number here)."""
    return isinstance(value, int) and not isinstance(value, bool)


def require_ranks(rank: object, ranks: object) -> None:
    """Raise RankLocalError unless `ranks` is 2, 4 or 8 and `rank` is a number from 0 to one below it."""
    if not is_int(ranks) or ranks not in RANK_COUNTS:
        raise RankLocalError(f"rank count {ranks} is not supported: it must be one of {', '.join(map(str, RANK_COUNTS))}")
    if not is_int(rank) or not 0 <= rank < ranks:
        raise RankLocalError(f"rank {rank} is not a rank of {ranks}: it must be from 0 to {ranks - 1}")


def parse_json(raw: bytes, origin: object, *keys: str) -> dict:
    """Return the JSON object in `raw`; raise RankLocalError naming `origin` when it is damaged or lacks one of `keys`."""
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        raise RankLocalError(f"{origin}: not valid JSON ({error})") from error
    missing = [key for key in keys if not isinstance(parsed, dict) or key not in parsed]
    if missing or not isinstance(parsed, dict):
        raise RankLocalError(f"{origin}: not a JSON object with the expected keys, missing {missing}")
    return parsed


def read_header(handle: BinaryIO) -> tuple[dict, int]:
    """Return a safetensors file's header and the offset of its data. Raises RankLocalError when the header is truncated or damaged."""
    prefix = handle.read(8)
    size = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
    if not 0 < size <= MAX_HEADER:
        raise RankLocalError(f"{handle.name}: no safetensors header (its length field says {size} bytes)")
    raw = handle.read(size)
    if len(raw) != size:
        raise RankLocalError(f"{handle.name}: truncated safetensors header")
    header = parse_json(raw, f"{handle.name}: safetensors header")
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        offsets = entry.get("data_offsets") if isinstance(entry, dict) else None
        good = (
            isinstance(entry, dict)
            and isinstance(entry.get("dtype"), str)
            and isinstance(entry.get("shape"), list)
            and all(is_int(n) and n >= 0 for n in entry["shape"])
            and isinstance(offsets, list)
            and len(offsets) == 2
            and all(is_int(n) for n in offsets)
            and 0 <= offsets[0] <= offsets[1]
        )
        if not good:
            raise RankLocalError(f"{handle.name}: the header's record of {name} has no valid dtype, shape and data_offsets")
    return header, 8 + size


def read_exact(handle: BinaryIO, offset: int, size: int) -> bytes:
    """Return `size` bytes at `offset`; raise RankLocalError when the file ends before them."""
    handle.seek(offset)
    data = handle.read(size)
    if len(data) != size:
        raise RankLocalError(f"{handle.name}: expected {size} bytes at {offset}, got {len(data)}")
    return data


def cut_for(name: str, shape: list[int], rank: int, ranks: int) -> dict | None:
    """Return {"dim", "start", "shape"} for a tensor that is cut, None for one stored whole.

    Raises RankLocalError when the tensor to cut is not two-dimensional or its cut dimension is not divisible by the rank count.
    """
    match = CUT_NAME.fullmatch(name)
    if match is None:
        return None
    dim = CUT_DIM[match.group(1)]
    if len(shape) != 2 or shape[dim] <= 0 or shape[dim] % ranks:
        raise RankLocalError(f"{name}: shape {shape} cannot be cut into {ranks} equal parts on dimension {dim}")
    return {"dim": dim, "start": shape[dim] // ranks * rank, "shape": shape}


def stored_shape(shape: list[int], cut: dict | None, ranks: int) -> list[int]:
    """Return the shape a tensor has in the set."""
    return [n // ranks if cut and i == cut["dim"] else n for i, n in enumerate(shape)]


def require_cut_bytes(name: str, entry: dict, cut: dict) -> None:
    """Raise RankLocalError unless the tensor to cut holds bytes and their number fits its whole shape."""
    begin, end = entry["data_offsets"]
    rows, columns = cut["shape"]
    if rows <= 0 or columns <= 0 or end - begin <= 0 or (end - begin) % (rows * columns):
        raise RankLocalError(f"{name}: {end - begin} bytes do not fit the shape {cut['shape']}")


def source_cuts(headers: dict[str, dict], rank: int, ranks: int) -> dict[str, dict]:
    """Return {name: cut} for every tensor of the source's shard headers that is cut for `rank` of `ranks`.

    Raises RankLocalError when a tensor to cut has a shape or a byte size that cannot be cut.
    """
    cuts = {}
    for header in headers.values():
        for name, entry in header.items():
            if name != "__metadata__" and (cut := cut_for(name, entry["shape"], rank, ranks)):
                require_cut_bytes(name, entry, cut)
                cuts[name] = cut
    return cuts


def require_shard_name(shard: object, origin: object) -> None:
    """Raise RankLocalError unless `shard` is a plain file name that is none of the set's own files."""
    if not isinstance(shard, str) or not shard or Path(shard).name != shard or shard in (*WHOLE_FILES, MANIFEST, COMPLETE):
        raise RankLocalError(f"{origin}: weight_map names the weight file {shard!r}, which is no plain file name of a weight file")


def read_weight_map(directory: Path) -> dict:
    """Return the `weight_map` of the index in `directory`. Raises RankLocalError when it is damaged or names a file outside the folder."""
    weight_map = parse_json((directory / INDEX).read_bytes(), directory / INDEX, "weight_map")["weight_map"]
    if not isinstance(weight_map, dict):
        raise RankLocalError(f"{directory / INDEX}: weight_map does not map tensor names to file names")
    for shard in weight_map.values():
        require_shard_name(shard, directory / INDEX)
    return weight_map


def read_region(handle: BinaryIO, data_start: int, name: str, entry: dict, cut: dict | None, ranks: int) -> bytes:
    """Return the bytes of one source tensor that the set stores: all of them, or the rank's part.

    Raises RankLocalError when the byte size of a tensor to cut does not fit its shape.
    """
    begin, end = entry["data_offsets"]
    if cut is None:
        return read_exact(handle, data_start + begin, end - begin)
    require_cut_bytes(name, entry, cut)
    rows, columns = cut["shape"]
    row = (end - begin) // rows
    if cut["dim"] == 0:
        return read_exact(handle, data_start + begin + cut["start"] * row, rows // ranks * row)
    data = memoryview(read_exact(handle, data_start + begin, end - begin))
    first = cut["start"] * (row // columns)
    return b"".join(data[at + first : at + first + row // ranks] for at in range(0, len(data), row))


def read_source(source: Path) -> dict[str, dict]:
    """Return every shard's header as {file: header}, after checking that the index and the headers name the same tensors."""
    weight_map = read_weight_map(source)
    headers = {}
    for shard in sorted(set(weight_map.values())):
        with open(source / shard, "rb") as handle:
            headers[shard] = read_header(handle)[0]
    found = {name: shard for shard, header in headers.items() for name in header if name != "__metadata__"}
    if not found or found != weight_map:
        raise RankLocalError(f"{source}: the index and the shard headers do not name the same tensors")
    return headers


class HashingWriter:
    """Writes one new file and keeps its size and SHA-256."""

    def __init__(self, path: Path) -> None:
        self._handle = open(path, "xb")
        self._sha = hashlib.sha256()
        self._size = 0

    def write(self, data: bytes) -> None:
        self._handle.write(data)
        self._sha.update(data)
        self._size += len(data)

    def finish(self) -> dict:
        """Flush the file to disk and return its rank-local.json record."""
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        return {"size": self._size, "sha256": self._sha.hexdigest()}


def build(source: Path, out: Path, rank: int, ranks: int) -> None:
    """Build rank `rank`'s set, one of `ranks`, of the checkpoint `source` as the new directory `out`.

    Raises RankLocalError when it refuses: nothing is written then. When it fails while it writes, it removes
    the folder `<out>.partial` that it made, and raises.
    """
    require_ranks(rank, ranks)
    if out.exists() or out.is_symlink():
        raise RankLocalError(f"{out} already exists")
    headers = read_source(source)
    for name in WHOLE_FILES:
        if not (source / name).is_file():
            raise RankLocalError(f"{source / name} is missing from the checkpoint")
    cuts = source_cuts(headers, rank, ranks)
    if not cuts:
        raise RankLocalError(
            f"{source}: the checkpoint has no tensor this tool can cut (no layers.<i>.experts.<j>.w1/w2 weight or weight_scale)"
        )
    partial = out.with_name(out.name + ".partial")
    if partial.exists() or partial.is_symlink():
        raise RankLocalError(
            f"{partial} already exists, from an interrupted build or as something else: remove it first, this tool deletes no folder it did not just create"
        )

    partial.mkdir()
    try:
        write_set(source, partial, headers, cuts, rank, ranks)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)  # made above by this call, and not yet a set
        raise
    partial.rename(out)
    logger.info("built %s: rank %d of %d, %d cut tensors", out, rank, ranks, len(cuts))


def write_set(source: Path, partial: Path, headers: dict[str, dict], cuts: dict[str, dict], rank: int, ranks: int) -> None:
    """Write the set's files into the new, empty folder `partial`, `.complete` last. Raises RankLocalError or OSError."""
    files = {}
    for number, (shard, header) in enumerate(headers.items(), 1):
        new_header, offset = {}, 0
        for name, entry in header.items():
            if name == "__metadata__":
                new_header[name] = entry
                continue
            begin, end = entry["data_offsets"]
            size = (end - begin) // (ranks if name in cuts else 1)
            new_header[name] = {
                "dtype": entry["dtype"],
                "shape": stored_shape(entry["shape"], cuts.get(name), ranks),
                "data_offsets": [offset, offset + size],
            }
            offset += size
        raw = json.dumps(new_header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        writer = HashingWriter(partial / shard)
        writer.write(struct.pack("<Q", len(raw)) + raw)
        with open(source / shard, "rb") as handle:
            data_start = read_header(handle)[1]
            for name, entry in header.items():
                if name != "__metadata__":
                    writer.write(read_region(handle, data_start, name, entry, cuts.get(name), ranks))
        files[shard] = writer.finish()
        logger.info("%d/%d %s: %d bytes", number, len(headers), shard, files[shard]["size"])

    for name in WHOLE_FILES:
        writer = HashingWriter(partial / name)
        writer.write((source / name).read_bytes())
        files[name] = writer.finish()
    manifest = {
        "format_version": FORMAT_VERSION,
        "rank": rank,
        "rank_count": ranks,
        "source_index_sha256": files[INDEX]["sha256"],
        "files": files,
        "cut_tensors": cuts,
    }
    writer = HashingWriter(partial / MANIFEST)
    writer.write(json.dumps(manifest).encode())
    writer.finish()
    HashingWriter(partial / COMPLETE).finish()
    logger.info("wrote %d files, %d bytes", len(files) + 2, sum(f["size"] for f in files.values()))


def hash_file(path: Path) -> dict:
    """Return a file's size and SHA-256 as rank-local.json records them."""
    sha, size = hashlib.sha256(), 0
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            sha.update(chunk)
            size += len(chunk)
    return {"size": size, "sha256": sha.hexdigest()}


def check_cut_shapes(directory: Path, shards: set[str], manifest: dict) -> int:
    """Check, without the source, that every tensor of `cut_tensors` is stored with its cut shape; return their number.

    The cut shape is the whole shape of the tensor's record with the cut dimension divided by the rank count.
    Raises RankLocalError naming the first tensor whose record or stored shape is wrong.
    """
    rank, ranks = manifest["rank"], manifest["rank_count"]
    if not manifest["cut_tensors"]:
        raise RankLocalError(f"{MANIFEST}: cut_tensors is empty, a rank set records every tensor that is cut")
    stored = {}
    for shard in sorted(shards):
        with open(directory / shard, "rb") as handle:
            stored.update(read_header(handle)[0])
    for name, record in manifest["cut_tensors"].items():
        shape = record.get("shape") if isinstance(record, dict) else None
        if not isinstance(shape, list) or not all(is_int(n) for n in shape):
            raise RankLocalError(f"{MANIFEST}: the cut_tensors record of {name} has no whole shape")
        expected = cut_for(name, shape, rank, ranks)
        if expected is None:
            raise RankLocalError(f"{MANIFEST}: cut_tensors names {name}, which is no expert tensor that is cut")
        if record != expected:
            raise RankLocalError(f"{MANIFEST}: the cut_tensors record of {name} is {record}, rank {rank} of {ranks} gives {expected}")
        if name not in stored:
            raise RankLocalError(f"{name}: named in cut_tensors, but no weight file of the set holds it")
        cut_shape = stored_shape(shape, expected, ranks)
        if stored[name]["shape"] != cut_shape:
            raise RankLocalError(
                f"{name}: stored with shape {stored[name]['shape']}, its cut_tensors record and the rank count {ranks} give {cut_shape}"
            )
    for name in stored:
        if CUT_NAME.fullmatch(name) and name not in manifest["cut_tensors"]:
            raise RankLocalError(f"{name}: an expert tensor that a rank set stores cut, but {MANIFEST} has no cut_tensors record of it")
    return len(manifest["cut_tensors"])


def compare_records_with_source(source: Path, manifest: dict) -> tuple[dict[str, dict], dict[str, dict]]:
    """Compare the manifest with the source's index, its whole files and the cuts the source gives for the manifest's rank.

    Returns the source's shard headers and its cuts. Raises RankLocalError at the first difference.
    """
    rank, ranks = manifest["rank"], manifest["rank_count"]
    if hash_file(source / INDEX)["sha256"] != manifest["source_index_sha256"]:
        raise RankLocalError(f"{source / INDEX} is not the index this set was built from")
    for name in WHOLE_FILES:
        if hash_file(source / name) != manifest["files"].get(name):
            raise RankLocalError(f"{name} differs from the source")
    headers = read_source(source)
    cuts = source_cuts(headers, rank, ranks)
    if cuts != manifest["cut_tensors"]:
        raise RankLocalError(f"{MANIFEST}: cut_tensors does not describe the cuts of rank {rank} of {ranks} in the source")
    return headers, cuts


def compare_with_source(directory: Path, source: Path, manifest: dict, headers: dict[str, dict], cuts: dict[str, dict]) -> int:
    """Compare every stored tensor with its region of the source and return their number.

    `headers` and `cuts` are what compare_records_with_source() returned. Raises RankLocalError at the first difference.
    """
    ranks = manifest["rank_count"]
    equal = 0
    for shard, header in headers.items():
        with open(source / shard, "rb") as original, open(directory / shard, "rb") as stored:
            source_start = read_header(original)[1]
            stored_header, stored_start = read_header(stored)
            if list(stored_header) != list(header):
                raise RankLocalError(f"{shard}: tensor names or their order differ from the source")
            for name, entry in header.items():
                if name == "__metadata__":
                    continue
                cut = cuts.get(name)
                ours = stored_header[name]
                if (ours["dtype"], ours["shape"]) != (entry["dtype"], stored_shape(entry["shape"], cut, ranks)):
                    raise RankLocalError(f"{name}: stored as {ours['dtype']} {ours['shape']}, source is {entry['dtype']} {entry['shape']}")
                begin, end = ours["data_offsets"]
                if read_exact(stored, stored_start + begin, end - begin) != read_region(original, source_start, name, entry, cut, ranks):
                    raise RankLocalError(f"{name}: bytes differ from the source")
                equal += 1
        logger.info("%s equals the source", shard)
    return equal


def check(directory: Path, source: Path | None) -> None:
    """Re-read a finished set and compare it with its rank-local.json and, when given, with the source. Raises RankLocalError on a difference."""
    if not (directory / COMPLETE).is_file():
        raise RankLocalError(f"{directory / COMPLETE} is missing: the set is not finished")
    if not (directory / MANIFEST).is_file():
        raise RankLocalError(f"{directory / MANIFEST} is missing: the folder is no rank set")
    manifest = parse_json((directory / MANIFEST).read_bytes(), directory / MANIFEST, *MANIFEST_KEYS)
    if manifest["format_version"] != FORMAT_VERSION or not is_int(manifest["format_version"]):
        raise RankLocalError(f"{MANIFEST}: format version {manifest['format_version']}, this tool reads {FORMAT_VERSION}")
    try:
        require_ranks(manifest["rank"], manifest["rank_count"])
    except RankLocalError as error:
        raise RankLocalError(f"{MANIFEST}: {error}") from error
    if not isinstance(manifest["files"], dict) or not isinstance(manifest["cut_tensors"], dict):
        raise RankLocalError(f"{MANIFEST}: files and cut_tensors must be objects")
    if not (directory / INDEX).is_file():
        raise RankLocalError(f"{INDEX} is missing from the set")
    shards = set(read_weight_map(directory).values())
    if set(manifest["files"]) != shards | set(WHOLE_FILES):
        raise RankLocalError(f"{MANIFEST}: its files are not the index's shards plus {', '.join(WHOLE_FILES)}")
    for name, recorded in manifest["files"].items():
        if not (directory / name).is_file():
            raise RankLocalError(f"{name} is missing from the set")
        found = hash_file(directory / name)
        if found != recorded:
            raise RankLocalError(f"{name}: found {found}, {MANIFEST} records {recorded}")
        logger.info("%s matches %s", name, MANIFEST)
    logger.info("%d files match %s of rank %d of %d", len(manifest["files"]), MANIFEST, manifest["rank"], manifest["rank_count"])
    if source is not None:
        headers, cuts = compare_records_with_source(source, manifest)
        logger.info("%s describes the cuts of the source", MANIFEST)
    logger.info("%d cut tensors are stored with their cut shape", check_cut_shapes(directory, shards, manifest))
    if source is not None:
        logger.info("%d tensors equal the source", compare_with_source(directory, source, manifest, headers, cuts))


def fanout_commands(boxes: list[str], source: str, out: str) -> list[tuple[str, int, str, list[str]]]:
    """Return the fan-out's commands in the order they run, as (box, rank, "build" or "check", argument list of ssh).

    The box at place `i` is rank `i` and the number of boxes is the rank count. Every folder name is quoted for the
    box's shell, which gets the words behind the box joined by spaces as one line.
    Raises RankLocalError for a number of boxes other than 2, 4 or 8, a box named twice or like an option, and an empty folder name.
    """
    ranks = len(boxes)
    if ranks not in RANK_COUNTS:
        raise RankLocalError(
            f"{ranks} boxes given: the boxes are the ranks, and a rank count must be one of {', '.join(map(str, RANK_COUNTS))}"
        )
    for box in boxes:
        if not box or box.startswith("-") or boxes.count(box) > 1:
            raise RankLocalError(f"box {box!r} is empty, starts with '-' or is named twice: every rank needs a box of its own")
    if not source or not out:
        raise RankLocalError("--source and --out must not be empty")
    ssh = ["ssh", "-o", "BatchMode=yes"]  # BatchMode: never ask for a password, fail instead
    commands = []
    for rank, box in enumerate(boxes):
        build_words = ["build", "--source", shlex.quote(source), "--out", shlex.quote(out), "--rank", str(rank), "--ranks", str(ranks)]
        check_words = ["check", "--dir", shlex.quote(out), "--source", shlex.quote(source)]
        commands.append((box, rank, "build", [*ssh, box, "python3", "-", *build_words]))
        commands.append((box, rank, "check", [*ssh, box, "python3", "-", *check_words]))
    return commands


def fanout(boxes: list[str], source: str, out: str, print_only: bool) -> None:
    """Build and check every box's set over ssh, one box after another in rank order, or only print the command lines.

    Each command sends this file to the box's `python3` on standard input. Raises RankLocalError when the boxes are
    refused, before any of them is contacted, and at the first box whose `build` or `check` fails; OSError when `ssh`
    cannot be started.
    """
    commands = fanout_commands(boxes, source, out)
    own_file = globals().get("__file__")
    if not own_file or not Path(own_file).is_file():
        raise RankLocalError("fanout must be started from the tool's file, which it sends to every box")
    if print_only:
        for _box, _rank, _step, words in commands:
            print(f"{shlex.join(words)} < {shlex.quote(str(own_file))}")
        return
    tool = Path(own_file).read_bytes()
    ranks = len(boxes)
    for box, rank, step, words in commands:
        logger.info("box %s = rank %d of %d: %s", box, rank, ranks, step)
        done = subprocess.run(words, input=tool, check=False)  # no time limit: a set takes as long as its copy
        if done.returncode != 0:
            raise RankLocalError(
                f"box {box} (rank {rank} of {ranks}): {step} failed with exit code {done.returncode}; "
                "no later box was contacted, and the sets of the boxes before it stay"
            )
    logger.info("%d boxes hold their set at %s", ranks, out)


def main(argv: list[str] | None = None) -> int:
    """Run the chosen command; return 0 on success and 1 when it refuses or finds a difference."""
    parser = argparse.ArgumentParser(description="Build or check one rank's weight set of a lossless NemoChonk checkpoint.")
    commands = parser.add_subparsers(dest="command", required=True)
    build_args = commands.add_parser("build", help="build one rank's set from the whole checkpoint")
    build_args.add_argument("--source", type=Path, required=True, help="the whole checkpoint (only read)")
    build_args.add_argument("--out", type=Path, required=True, help="the new set; refused when it exists")
    build_args.add_argument("--rank", type=int, required=True, help="the rank this set is for, from 0 to one below --ranks")
    build_args.add_argument(
        "--ranks", type=int, default=DEFAULT_RANKS, help="the rank count: 2, 4 or 8 (default: %(default)s)"
    )
    check_args = commands.add_parser("check", help="re-read a set and compare it with its rank-local.json")
    check_args.add_argument("--dir", type=Path, required=True, help="the set")
    check_args.add_argument("--source", type=Path, help="also compare every tensor's bytes with this whole checkpoint")
    fanout_args = commands.add_parser("fanout", help="build and check the sets of all boxes over ssh, one box after another")
    fanout_args.add_argument("--source", required=True, help="the whole checkpoint, under the same path on every box (only read)")
    fanout_args.add_argument("--out", required=True, help="the new set, the same path on every box; refused on a box where it exists")
    fanout_args.add_argument("--print", action="store_true", dest="print_only", help="contact no box, print the command lines")
    fanout_args.add_argument("boxes", nargs="+", metavar="box", help="ssh destinations in rank order: 2, 4 or 8 of them, the first is rank 0")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "build":
            build(args.source, args.out, args.rank, args.ranks)
        elif args.command == "fanout":
            fanout(args.boxes, args.source, args.out, args.print_only)
        else:
            check(args.dir, args.source)
    except (RankLocalError, OSError) as error:
        logger.error("%s refused: %s", args.command, error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
