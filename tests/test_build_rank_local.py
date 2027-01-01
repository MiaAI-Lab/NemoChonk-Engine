"""Build rank sets from a made-up checkpoint with scripts/build_rank_local.py and check them.

Standard library only, so `make test-host` runs it on a host without the array library the other
Python tests need.
"""

import hashlib
import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "scripts" / "build_rank_local.py"
# The engine's own reading of a folder and of one expert tensor (tests/test_rank_set.cpp with arguments).
# `make test-host` builds it before it runs this file.
ENGINE_CHECK = Path(__file__).resolve().parents[1] / "build" / "test_rank_set"
RANK_COUNTS = (2, 4, 8)
INDEX = "consolidated.safetensors.index.json"
MANIFEST = "rank-local.json"
COMPLETE = ".complete"
SHARD_1 = "consolidated-00001-of-00002.safetensors"
SHARD_2 = "consolidated-00002-of-00002.safetensors"
ITEM_BYTES = {"U8": 1, "F16": 2, "F32": 4}
# The four tensors of one expert. Every cut dimension (w1: the first, w2: the second) can be divided by 8,
# and no shape is square, so a cut along the wrong dimension never looks right.
EXPERT_SHAPES = {
    "w1.weight": [16, 6],
    "w1.weight_scale": [16, 2],
    "w2.weight": [6, 16],
    "w2.weight_scale": [3, 16],
}
CUT_DIM = {"w1": 0, "w2": 1}


def expert(prefix, w1_rows=16):
    """Return the (name, dtype, shape) records of one expert's four tensors under `prefix`."""
    records = []
    for suffix, shape in EXPERT_SHAPES.items():
        shape = [w1_rows, shape[1]] if suffix == "w1.weight" else list(shape)
        records.append((f"{prefix}.{suffix}", "U8", shape))
    return records


def source_layout():
    """Return the made-up checkpoint as {shard: [(name, dtype, shape), ...]}: target experts, drafter experts, other tensors."""
    return {
        SHARD_1: [
            ("embed.weight", "F32", [8, 4]),
            *expert("layers.0.experts.0"),
            *expert("layers.0.experts.1"),
            ("layers.0.router.weight", "F16", [2, 8]),
            *expert("mtp_layers.0.experts.0"),
        ],
        SHARD_2: [
            *expert("layers.1.experts.0"),
            *expert("layers.1.experts.1"),
            ("layers.1.router.weight", "F16", [2, 8]),
            *expert("mtp_layers.0.experts.1"),
            ("norm.weight", "F32", [8]),
        ],
    }


def tensor_bytes(name, dtype, shape):
    """Return the tensor's made-up bytes, the same on every call. A U8 tensor of up to 256 bytes holds no byte value twice."""
    size = ITEM_BYTES[dtype]
    for n in shape:
        size *= n
    rng = random.Random(name)
    if dtype == "U8" and size <= 256:
        return bytes(rng.sample(range(256), size))
    return bytes(rng.randrange(256) for _ in range(size))


def write_safetensors(path, tensors, metadata=None):
    """Write the tensors {name: (dtype, shape, data)} as one safetensors file."""
    header, offset = {}, 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(raw)) + raw)
        for _dtype, _shape, data in tensors.values():
            handle.write(data)


def read_safetensors(path):
    """Return a safetensors file as (tensors {name: (dtype, shape, data)}, metadata or None)."""
    raw = Path(path).read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + size])
    metadata = header.pop("__metadata__", None)
    tensors = {}
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        tensors[name] = (entry["dtype"], entry["shape"], raw[8 + size + begin : 8 + size + end])
    return tensors, metadata


def write_checkpoint(directory, layout, data=None):
    """Write a checkpoint of the given layout into the new folder `directory`: shards, index, params.json, tekken.json.

    `data` may give the bytes of single tensors as {name: bytes}, also bytes that do not fit the tensor's shape.
    """
    directory = Path(directory)
    directory.mkdir(parents=True)
    weight_map = {}
    data = data or {}
    for shard, records in layout.items():
        tensors = {name: (dtype, shape, data.get(name, tensor_bytes(name, dtype, shape))) for name, dtype, shape in records}
        write_safetensors(directory / shard, tensors, metadata={"format": "pt"})
        weight_map.update({name: shard for name in tensors})
    (directory / INDEX).write_text(json.dumps({"metadata": {"made_up": True}, "weight_map": weight_map}, indent=1))
    (directory / "params.json").write_text(json.dumps({"dim": 6, "n_layers": 2, "moe": {"num_experts": 2}}))
    (directory / "tekken.json").write_text(json.dumps({"config": {"version": "made-up"}, "vocab": []}))


def make_source(directory):
    """Write the made-up checkpoint into the new folder `directory` and return the folder.

    Two safetensors shards, `consolidated.safetensors.index.json`, `params.json` and `tekken.json`. The shards hold
    target expert tensors `layers.<i>.experts.<j>` (w1 and w2, weight and scale), drafter experts under `mtp_layers.0`
    and tensors that are no experts.
    """
    write_checkpoint(directory, source_layout())
    return Path(directory)


def run_tool(*args):
    """Run the tool with `args`; return (exit code, its output lines as one text)."""
    done = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True, timeout=120)
    return done.returncode, done.stdout + done.stderr


def cut_dim_of(name):
    """Return the dimension the tool must cut `name` on, or None for a tensor that must stay whole."""
    parts = name.split(".")
    if len(parts) == 6 and parts[0] == "layers" and parts[2] == "experts" and parts[4] in CUT_DIM:
        return CUT_DIM[parts[4]]
    return None


def snapshot(directory):
    """Return {relative path: bytes} of every file under `directory`."""
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(Path(directory).rglob("*")) if p.is_file()}


class BuildRankLocalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="rank-local-test-")
        cls.tmp = Path(cls._tmp.name)
        cls.source = make_source(cls.tmp / "source")
        cls.source_tensors = {}
        for shard in (SHARD_1, SHARD_2):
            cls.source_tensors.update(read_safetensors(cls.source / shard)[0])
        cls.sets = {}
        for ranks in RANK_COUNTS:
            for rank in range(ranks):
                out = cls.tmp / f"set-{ranks}-{rank}"
                code, text = run_tool("build", "--source", cls.source, "--out", out, "--rank", rank, "--ranks", ranks)
                if code != 0:
                    raise AssertionError(f"build of rank {rank} of {ranks} failed:\n{text}")
                cls.sets[ranks, rank] = out

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def set_tensors(self, directory):
        tensors = {}
        for shard in (SHARD_1, SHARD_2):
            tensors.update(read_safetensors(Path(directory) / shard)[0])
        return tensors

    def damaged_copy(self, ranks, rank, label):
        """Return a private copy of a built set that a test may damage."""
        copy = self.tmp / f"damaged-{label}-{ranks}-{rank}"
        shutil.copytree(self.sets[ranks, rank], copy)
        return copy

    def assert_check_refuses(self, directory, *needles, source=None):
        args = ["check", "--dir", directory] + (["--source", source] if source else [])
        code, text = run_tool(*args)
        self.assertNotEqual(code, 0, text)
        refusal = [line for line in text.splitlines() if "check refused" in line]
        self.assertEqual(len(refusal), 1, text)
        for needle in needles:
            self.assertIn(needle, refusal[0])
        return refusal[0]

    def assert_build_refuses(self, source, out, rank, ranks, *needles, partial_stays=False):
        """`build` must exit non-zero with one line that holds every needle, and leave `out` and its siblings as they were."""
        before = snapshot(out.parent)
        args = ["build", "--source", source, "--out", out, "--rank", rank]
        if ranks is not None:
            args += ["--ranks", ranks]
        code, text = run_tool(*args)
        self.assertNotEqual(code, 0, text)
        refusal = [line for line in text.splitlines() if "build refused" in line]
        self.assertEqual(len(refusal), 1, text)
        for needle in needles:
            self.assertIn(needle, refusal[0])
        self.assertEqual(snapshot(out.parent), before, "the refused build wrote something")
        self.assertEqual(out.with_name(out.name + ".partial").exists(), partial_stays)

    def edit_manifest(self, directory, edit):
        """Apply `edit` to the set's manifest and write it back."""
        manifest = json.loads((directory / MANIFEST).read_text())
        edit(manifest)
        (directory / MANIFEST).write_text(json.dumps(manifest))

    def engine(self, directory, rank, ranks, name=None, whole_shape=None, stored=None):
        """Ask the engine's headers about a folder, or about one expert tensor in it; return (exit code, output)."""
        args = [str(ENGINE_CHECK), str(directory), str(rank), str(ranks)]
        if name is not None:
            _dtype, shape, data = stored
            args += [name, *map(str, whole_shape), *map(str, shape), data.hex()]
        done = subprocess.run(args, capture_output=True, text=True, timeout=60)
        return done.returncode, (done.stdout + done.stderr).strip()

    def test_engine_accepts_each_set_for_its_own_rank_and_reads_the_same_bytes(self):
        if not ENGINE_CHECK.is_file():
            self.skipTest(f"{ENGINE_CHECK} is not built; `make test-host` builds it and runs this case")
        experts = [n for n in self.source_tensors if ".experts." in n]
        self.assertEqual(len(experts), 24)  # 16 of the target model, cut in a set, and 8 of the drafter, whole
        for (ranks, rank), directory in self.sets.items():
            with self.subTest(ranks=ranks, rank=rank):
                # The manifest the tool wrote is the one the engine reads: its own rank loads, no other does.
                self.assertEqual(self.engine(directory, rank, ranks), (0, "load"))
                code, text = self.engine(directory, (rank + 1) % ranks, ranks)
                self.assertNotEqual(code, 0, text)
                self.assertIn("refused OtherRank:", text)
                code, text = self.engine(directory, rank, 4 if ranks == 2 else ranks // 2)
                self.assertNotEqual(code, 0, text)
                self.assertIn("refused OtherRankCount:", text)
                # The engine's rule reads the same bytes from the set's tensor as from the whole one.
                stored = self.set_tensors(directory)
                for name in experts:
                    whole_shape = self.source_tensors[name][1]
                    code, from_whole = self.engine(self.source, rank, ranks, name, whole_shape, self.source_tensors[name])
                    self.assertEqual((code, from_whole[:6]), (0, "whole "), f"{name}: {from_whole}")
                    code, from_set = self.engine(directory, rank, ranks, name, whole_shape, stored[name])
                    kind = "whole " if cut_dim_of(name) is None else "cut "
                    self.assertEqual((code, from_set[: len(kind)]), (0, kind), f"{name}: {from_set}")
                    self.assertEqual(from_set[len(kind) :], from_whole[6:], name)
                    if kind == "cut ":
                        self.assertEqual(from_set[4:], stored[name][2].hex(), name)
        # A cut tensor is only taken from a folder with a manifest: the whole checkpoint's folder has none.
        name = "layers.0.experts.0.w2.weight"
        cut = self.set_tensors(self.sets[4, 1])[name]
        code, text = self.engine(self.source, 1, 4, name, self.source_tensors[name][1], cut)
        self.assertNotEqual(code, 0, text)
        self.assertIn("refused CutWithoutManifest:", text)

    def test_source_has_what_the_sets_need(self):
        self.assertEqual(sorted(p.name for p in self.source.iterdir()), sorted([SHARD_1, SHARD_2, INDEX, "params.json", "tekken.json"]))
        names = list(self.source_tensors)
        cut = [n for n in names if cut_dim_of(n) is not None]
        self.assertEqual(len(cut), 16)  # 2 layers x 2 experts x (w1, w2) x (weight, scale)
        self.assertTrue(any(n.startswith("mtp_layers.0.experts.") for n in names))
        self.assertTrue(any(".experts." not in n for n in names))
        for name in cut:
            _dtype, shape, data = self.source_tensors[name]
            self.assertEqual(shape[cut_dim_of(name)] % 8, 0, name)
            self.assertEqual(len(set(data)), len(data), f"{name}: a byte value occurs twice")

    def test_every_set_passes_check(self):
        for (ranks, rank), directory in self.sets.items():
            with self.subTest(ranks=ranks, rank=rank):
                code, text = run_tool("check", "--dir", directory)
                self.assertEqual(code, 0, text)
                code, text = run_tool("check", "--dir", directory, "--source", self.source)
                self.assertEqual(code, 0, text)

    def test_manifest_and_complete(self):
        index_sha = hashlib.sha256((self.source / INDEX).read_bytes()).hexdigest()
        for (ranks, rank), directory in self.sets.items():
            with self.subTest(ranks=ranks, rank=rank):
                manifest = json.loads((directory / MANIFEST).read_text())
                self.assertEqual(
                    sorted(manifest), sorted(["format_version", "rank", "rank_count", "source_index_sha256", "files", "cut_tensors"])
                )
                self.assertEqual((manifest["format_version"], manifest["rank"], manifest["rank_count"]), (1, rank, ranks))
                self.assertEqual(manifest["source_index_sha256"], index_sha)
                self.assertEqual(sorted(manifest["files"]), sorted([SHARD_1, SHARD_2, INDEX, "params.json", "tekken.json"]))
                for name, record in manifest["files"].items():
                    data = (directory / name).read_bytes()
                    self.assertEqual(record, {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
                expected = {}
                for name, (_dtype, shape, _data) in self.source_tensors.items():
                    dim = cut_dim_of(name)
                    if dim is not None:
                        expected[name] = {"dim": dim, "start": shape[dim] // ranks * rank, "shape": shape}
                self.assertEqual(manifest["cut_tensors"], expected)
                self.assertEqual((directory / COMPLETE).read_bytes(), b"")
                for name in (INDEX, "params.json", "tekken.json"):
                    self.assertEqual((directory / name).read_bytes(), (self.source / name).read_bytes())

    def test_stored_shapes(self):
        for (ranks, rank), directory in self.sets.items():
            with self.subTest(ranks=ranks, rank=rank):
                stored = self.set_tensors(directory)
                self.assertEqual(list(stored), list(self.source_tensors))
                for name, (dtype, shape, data) in self.source_tensors.items():
                    got_dtype, got_shape, got_data = stored[name]
                    self.assertEqual(got_dtype, dtype, name)
                    dim = cut_dim_of(name)
                    if dim is None:
                        # whole: the drafter's experts and every tensor that is no expert
                        self.assertEqual(got_shape, shape, name)
                        self.assertEqual(got_data, data, name)
                    else:
                        want = list(shape)
                        want[dim] = shape[dim] // ranks
                        self.assertEqual(got_shape, want, name)
                        self.assertEqual(len(got_data), len(data) // ranks, name)

    def test_sets_hold_every_cut_byte_once(self):
        for ranks in RANK_COUNTS:
            stored = [self.set_tensors(self.sets[ranks, rank]) for rank in range(ranks)]
            for name, (_dtype, shape, data) in self.source_tensors.items():
                dim = cut_dim_of(name)
                if dim is None:
                    continue
                with self.subTest(ranks=ranks, name=name):
                    parts = [tensors[name][2] for tensors in stored]
                    rows, columns = shape
                    if dim == 0:
                        whole = b"".join(parts)
                    else:
                        width = columns // ranks
                        whole = b"".join(part[r * width : (r + 1) * width] for r in range(rows) for part in parts)
                    self.assertEqual(whole, data)
                    # The source holds no byte value twice, so each value must occur once over all ranks.
                    self.assertEqual(Counter(b"".join(parts)), Counter(data))
                    self.assertEqual(sum(len(part) for part in parts), len(data))

    def test_check_finds_a_changed_byte(self):
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "byte")
                raw = bytearray((copy / SHARD_2).read_bytes())
                raw[-1] ^= 0x01
                (copy / SHARD_2).write_bytes(raw)
                self.assert_check_refuses(copy, SHARD_2, "sha256")

    def test_check_finds_a_missing_file(self):
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "missing")
                (copy / SHARD_1).unlink()
                self.assert_check_refuses(copy, SHARD_1, "missing")
                copy = self.damaged_copy(ranks, 0, "missing")
                (copy / "tekken.json").unlink()
                self.assert_check_refuses(copy, "tekken.json", "missing")

    def test_check_finds_a_missing_complete(self):
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "complete")
                (copy / COMPLETE).unlink()
                self.assert_check_refuses(copy, COMPLETE, "not finished")

    def test_check_finds_a_manifest_of_another_rank(self):
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "rank")
                manifest = json.loads((copy / MANIFEST).read_text())
                manifest["rank"] = 0
                (copy / MANIFEST).write_text(json.dumps(manifest))
                self.assert_check_refuses(copy, MANIFEST, "rank 0", source=self.source)

    def test_check_finds_a_set_of_another_rank_under_a_matching_manifest(self):
        # The manifest says rank 0 throughout, but the weight files are rank 1's: only the bytes tell.
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 0, "foreign")
                manifest = json.loads((copy / MANIFEST).read_text())
                for shard in (SHARD_1, SHARD_2):
                    shutil.copyfile(self.sets[ranks, 1] / shard, copy / shard)
                    data = (copy / shard).read_bytes()
                    manifest["files"][shard] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                (copy / MANIFEST).write_text(json.dumps(manifest))
                code, text = run_tool("check", "--dir", copy)
                self.assertEqual(code, 0, text)  # alone, the set is consistent
                self.assert_check_refuses(copy, "layers.0.experts.0.w1.weight", "bytes differ", source=self.source)

    def test_check_finds_a_wrong_cut_shape_without_the_source(self):
        victim = "layers.1.experts.1.w1.weight"
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "shape")
                tensors, metadata = read_safetensors(copy / SHARD_2)
                dtype, shape, data = tensors[victim]
                self.assertEqual(shape, [16 // ranks, 6])
                tensors[victim] = (dtype, shape[::-1], data)  # the same bytes under another shape
                write_safetensors(copy / SHARD_2, tensors, metadata)
                # The manifest's size and hash match the changed file, so only the shape check can find it.
                manifest = json.loads((copy / MANIFEST).read_text())
                changed = (copy / SHARD_2).read_bytes()
                manifest["files"][SHARD_2] = {"size": len(changed), "sha256": hashlib.sha256(changed).hexdigest()}
                (copy / MANIFEST).write_text(json.dumps(manifest))
                line = self.assert_check_refuses(copy, victim, "shape")
                self.assertIn(str(shape[::-1]), line)
                self.assertIn(str(shape), line)

    def test_check_finds_a_manifest_of_another_rank_without_the_source(self):
        # The records under cut_tensors give the start of rank 1's parts; a manifest that says rank 0 contradicts them.
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "rank-alone")
                self.edit_manifest(copy, lambda manifest: manifest.update(rank=0))
                self.assert_check_refuses(copy, MANIFEST, "the cut_tensors record of", f"rank 0 of {ranks}")

    def test_check_finds_a_missing_cut_tensors_record(self):
        victim = "layers.0.experts.1.w2.weight_scale"
        for ranks in RANK_COUNTS:
            with self.subTest(ranks=ranks):
                copy = self.damaged_copy(ranks, 1, "record")
                self.edit_manifest(copy, lambda manifest: manifest["cut_tensors"].pop(victim))
                # alone: the weight file holds an expert tensor that has no record
                self.assert_check_refuses(copy, victim, "no cut_tensors record")
                # with the source: the records are not the cuts the source gives
                self.assert_check_refuses(copy, MANIFEST, "cut_tensors does not describe", source=self.source)

    def test_check_refuses_empty_cut_tensors(self):
        copy = self.damaged_copy(4, 1, "empty")
        self.edit_manifest(copy, lambda manifest: manifest["cut_tensors"].clear())
        self.assert_check_refuses(copy, MANIFEST, "cut_tensors is empty")

    def test_check_refuses_another_format_version(self):
        copy = self.damaged_copy(4, 1, "version")
        self.edit_manifest(copy, lambda manifest: manifest.update(format_version=2))
        self.assert_check_refuses(copy, MANIFEST, "format version 2")

    def test_check_finds_a_source_with_another_index(self):
        other = self.tmp / "other-index" / "source"
        shutil.copytree(self.source, other)
        index = json.loads((other / INDEX).read_text())
        index["metadata"]["made_up"] = "again"
        (other / INDEX).write_text(json.dumps(index, indent=1))
        self.assert_check_refuses(self.sets[4, 1], INDEX, "is not the index this set was built from", source=other)

    def test_check_refuses_a_weight_file_name_that_is_a_path(self):
        names = ("../escaped.safetensors", "/tmp/escaped.safetensors", "sub/shard.safetensors", "params.json", COMPLETE)
        for number, bad in enumerate(names):
            with self.subTest(bad=bad):
                copy = self.damaged_copy(4, 1, f"path-{number}")
                index = json.loads((copy / INDEX).read_text())
                index["weight_map"]["norm.weight"] = bad
                (copy / INDEX).write_text(json.dumps(index))
                self.assert_check_refuses(copy, INDEX, repr(bad), "no plain file name")

    def test_check_refuses_an_unknown_rank_count(self):
        copy = self.damaged_copy(4, 1, "count")
        manifest = json.loads((copy / MANIFEST).read_text())
        manifest["rank_count"] = 3
        (copy / MANIFEST).write_text(json.dumps(manifest))
        self.assert_check_refuses(copy, MANIFEST, "rank count 3")

    def test_default_rank_count_is_four(self):
        out = self.tmp / "default-count"
        code, text = run_tool("build", "--source", self.source, "--out", out, "--rank", 3)
        self.assertEqual(code, 0, text)
        self.assertEqual(json.loads((out / MANIFEST).read_text())["rank_count"], 4)
        self.assertEqual(snapshot(out), snapshot(self.sets[4, 3]))

    def test_build_refuses_a_checkpoint_without_expert_tensors(self):
        layout = {
            SHARD_1: [("embed.weight", "F32", [8, 4]), *expert("mtp_layers.0.experts.0")],
            SHARD_2: [("norm.weight", "F32", [8])],
        }
        source = self.tmp / "no-experts" / "source"
        write_checkpoint(source, layout)
        self.assert_build_refuses(source, self.tmp / "no-experts" / "out", 0, None, "no tensor this tool can cut")

    def test_build_refuses_a_cut_tensor_whose_bytes_do_not_fit_its_shape(self):
        cases = {
            "short-w2": ("layers.0.experts.0.w2.weight", 95),  # 6 x 16 needs 96
            "empty-w2": ("layers.0.experts.0.w2.weight", 0),
            "empty-w1": ("layers.1.experts.1.w1.weight", 0),
        }
        for label, (name, size) in cases.items():
            with self.subTest(label=label):
                source = self.tmp / label / "source"
                write_checkpoint(source, source_layout(), data={name: bytes(size)})
                out = self.tmp / label / "out" / "out"
                out.parent.mkdir()
                self.assert_build_refuses(source, out, 0, None, name, f"{size} bytes do not fit")
                self.assertFalse(out.exists())

    def test_build_refuses_a_weight_file_name_that_is_a_path(self):
        for label, bad in (("dotdot", "../escaped.safetensors"), ("own-file", "params.json")):
            with self.subTest(bad=bad):
                source = make_source(self.tmp / label / "src" / "source")
                index = json.loads((source / INDEX).read_text())
                if label == "dotdot":
                    (source / SHARD_2).rename(source.parent / "escaped.safetensors")
                    index["weight_map"] = {n: bad if shard == SHARD_2 else shard for n, shard in index["weight_map"].items()}
                else:
                    index["weight_map"]["norm.weight"] = bad
                (source / INDEX).write_text(json.dumps(index))
                out = self.tmp / label / "out" / "out"
                out.parent.mkdir()
                self.assert_build_refuses(source, out, 0, None, INDEX, repr(bad), "no plain file name")
                self.assertFalse(out.exists())

    def test_build_refuses_a_checkpoint_without_tekken_json(self):
        source = make_source(self.tmp / "no-tekken" / "source")
        (source / "tekken.json").unlink()
        out = self.tmp / "no-tekken" / "out" / "out"
        out.parent.mkdir()
        self.assert_build_refuses(source, out, 0, None, "tekken.json", "missing")
        self.assertFalse(out.exists())

    def test_build_refuses_an_existing_partial_folder(self):
        out = self.tmp / "partial" / "out"
        partial = out.with_name("out.partial")
        partial.mkdir(parents=True)
        (partial / "keep.txt").write_text("not this tool's")
        self.assert_build_refuses(self.source, out, 0, None, str(partial), "already exists", "remove it", partial_stays=True)
        self.assertEqual(snapshot(partial), {"keep.txt": b"not this tool's"})
        self.assertFalse(out.exists())

    def test_build_that_fails_while_writing_leaves_nothing(self):
        source = make_source(self.tmp / "truncated" / "source")
        raw = (source / SHARD_2).read_bytes()
        (source / SHARD_2).write_bytes(raw[:-10])  # the header still promises the last tensor's bytes
        out = self.tmp / "truncated" / "out" / "out"
        out.parent.mkdir()
        self.assert_build_refuses(source, out, 0, None, SHARD_2, "expected 32 bytes")
        self.assertFalse(out.exists())

    def test_build_refuses_an_existing_folder(self):
        out = self.tmp / "existing" / "out"
        out.mkdir(parents=True)
        (out / "keep.txt").write_text("as it was")
        self.assert_build_refuses(self.source, out, 0, None, str(out), "already exists")
        self.assertEqual(snapshot(out), {"keep.txt": b"as it was"})

    def test_build_refuses_the_rank_count_three(self):
        out = self.tmp / "count-3" / "out"
        out.parent.mkdir()
        self.assert_build_refuses(self.source, out, 0, 3, "rank count 3", "2, 4, 8")
        self.assertFalse(out.exists())

    def test_build_refuses_a_count_that_does_not_divide_a_cut_dimension(self):
        layout = source_layout()
        layout[SHARD_2] = [*expert("layers.1.experts.0", w1_rows=12), *layout[SHARD_2][4:]]
        source = self.tmp / "twelve" / "source"
        write_checkpoint(source, layout)
        out = self.tmp / "twelve" / "out"
        self.assert_build_refuses(source, out, 0, 8, "layers.1.experts.0.w1.weight", "[12, 6]", "8 equal parts")
        self.assertFalse(out.exists())
        # 12 rows can be divided by 4: the same checkpoint is built for four ranks.
        code, text = run_tool("build", "--source", source, "--out", out, "--rank", 3, "--ranks", 4)
        self.assertEqual(code, 0, text)

    def test_build_refuses_a_rank_that_is_not_below_the_count(self):
        for rank, ranks in ((4, 4), (2, 2), (-1, 4)):
            with self.subTest(rank=rank, ranks=ranks):
                out = self.tmp / f"rank-{rank}-of-{ranks}" / "out"
                out.parent.mkdir()
                self.assert_build_refuses(self.source, out, rank, ranks, f"rank {rank}", f"0 to {ranks - 1}")
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
