#!/usr/bin/env python3
"""Recover edge picks with CryoSPARC's native noise-fill extraction.

Supply a motion-corrected exposure result and particle picks in the original
micrograph coordinates. The External preparation job writes padded MRCs and
matching junk labels, then translates the picks on the padded grid. Native
CPU or GPU Extract from Micrographs fills the labeled margins. The final External
result links the extracted images to the original exposure geometry.

Requires CryoSPARC v5.1+ and write access to the project directory. The junk
labels combine the synthetic border and any existing junk regions. Existing
junk classes and their dilation or erosion determine the interior footprint.
Native junk fill then uses one soft width for the combined mask, 50 Å by
default, with zero additional dilation. Native extraction rejects picks
within 100 Å of the soft mask edge by default. Add --edge-only to start
from picks rejected by the unpadded boundary check.

Native junk filling estimates the spatial background on the padded grid.
For pre-subtracted inputs it estimates the residual background there, using
the measured pixels in the source MRC as supplied.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib import import_module
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
from shutil import disk_usage
import sys
import tempfile
import time
from typing import Optional, Sequence, Tuple

LABEL_NAMES = "no_label,carbon_gold,intrinsic_ice,extrinsic_ice"
COMBINED_LABEL_NAMES = "no_label,padded_border,existing_junk,unused"
DEFAULT_JUNK_SOFT_EDGE_A = 50.0
DEFAULT_JUNK_REJECTION_DISTANCE_A = 100.0
DEFAULT_LANE = "default"
MAX_FLOAT32 = 3.4028234663852886e38
EXTRACT_JOB_TYPES = {"gpu": "extract_micrographs_multi", "cpu": "extract_micrographs_cpu_parallel"}
EXTRACT_SETTINGS = {
    "junk_noise_fill": True,
    "reject_junk_picks": True,
    "min_dist": DEFAULT_JUNK_REJECTION_DISTANCE_A,
    "recenter_using_shifts": False,
    "force_reextract_CTF": False,
}
_STDOUT_AVAILABLE = True
MASK_FIELDS = [
    ("annotation_blob/is_annotated", "u4"),
    ("annotation_blob/path", "O"),
    ("annotation_blob/path_small", "O"),
    ("annotation_blob/idx", "u4"),
    ("annotation_blob/shape", "2u4"),
    ("annotation_blob/shape_small", "2u4"),
    ("annotation_blob/psize_A", "f4"),
    ("annotation_blob/psize_A_small", "f4"),
    ("annotation_blob/num_labels", "u4"),
    ("annotation_blob/label_names", "O"),
    ("junk_mask_params/num_labels", "u4"),
    ("junk_mask_params/label_is_junk", "4u1"),
    ("junk_mask_params/dilation_radius_A", "f4"),
    ("junk_mask_params/soft_pad_width_A", "f4"),
]


@dataclass(frozen=True)
class ExistingJunk:
    path: str
    index: int
    shape: Tuple[int, int]
    pixel_size: float
    active_labels: Optional[Sequence[bool]]
    dilation_A: float


class HelpOnErrorParser(argparse.ArgumentParser):
    def error(self, message):
        print(f"{self.prog}: error: {message}\n", file=sys.stderr)
        self.print_help(sys.stderr)
        self.exit(2)


def cli_status(message):
    global _STDOUT_AVAILABLE
    if _STDOUT_AVAILABLE:
        try:
            print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
        except OSError:
            _STDOUT_AVAILABLE = False


def require_packages(*dependencies):
    missing = []
    for requirement, package in dependencies:
        module, _, feature = requirement.partition(":")
        try:
            library = import_module(module)
            if feature and not callable(getattr(library, feature, None)):
                missing.append(package)
        except ImportError:
            missing.append(package)
    if missing:
        packages = list(dict.fromkeys(missing))
        raise RuntimeError(
            f"Missing or incompatible dependencies: {', '.join(packages)}. Install them in this Python environment "
            f"with `python -m pip install {' '.join(packages)}`. Match cryosparc-tools to your CryoSPARC version."
        )


def connect_cryosparc(instance_info_path=None):
    from cryosparc.tools import CryoSPARC

    path = Path(instance_info_path).expanduser() if instance_info_path else Path.home() / "instance_info.json"
    info = {}
    connection = "the saved cryosparc-tools login or environment"
    if instance_info_path is not None or path.exists():
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise RuntimeError(
                f"Could not read {path}. Provide valid CryoSPARC JSON with --instance-info."
            ) from None
        if not isinstance(info, dict):
            raise RuntimeError(f"Expected a JSON object with CryoSPARC connection fields in {path}.")
        connection = str(path)
    try:
        cs = CryoSPARC(**info)
        connected = cs.test_connection()
    except Exception:
        # Configuration and authentication errors can contain credentials.
        connected = False
    if not connected:
        raise RuntimeError(f"Could not connect using {connection}. Check the CryoSPARC URL and credentials, "
                           "run `python -m cryosparc.tools login`, or pass --instance-info.")
    return cs, connection


def infer_project_dir(project, override):
    path = Path(override if override is not None else str(project.dir)).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"Project directory {path} is unavailable. Run on a host with the project mounted "
            "or pass its local mount path with --project-dir."
        )
    return path


def choose_staging_directory(cs, args, target):
    if args.store_in_job:
        return None

    targets = [target] if target is not None else [
        worker for worker in cs.get_targets(lane=args.lane or DEFAULT_LANE) if supports_extraction(worker, args)
    ]
    paths = {Path(worker.cache_path) if worker.cache_path else None for worker in targets}
    if len(paths) != 1 or None in paths:
        raise RuntimeError("Could not identify one configured CryoSPARC scratch path. "
                           "Select a worker with --target or use --store-in-job.")
    root = paths.pop()
    if not root.is_absolute():
        raise RuntimeError(f"The configured CryoSPARC scratch path {root} is not absolute. Use --store-in-job.")
    if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
        raise RuntimeError(f"CryoSPARC scratch directory {root} is unavailable or unwritable on this host. "
                           "Run on a host that can write to it or use --store-in-job.")
    return root


def check_staging_space(root, shapes, padding, store_in_job):
    import numpy as np

    shapes = np.asarray(shapes, dtype=np.int64)
    # Every acquired sample is written even when the empty border is sparse.
    min_bytes = 2 * int(np.prod(shapes, axis=1).sum())
    free = disk_usage(root).free
    if free < min_bytes:
        alternate = "Free space or use configured scratch." if store_in_job else "Use --store-in-job."
        raise RuntimeError(f"{root} has {free / 1e9:.1f} GB free. Acquired pixels alone need at least "
                           f"{min_bytes / 1e9:.1f} GB before padding and masks. {alternate}")
    padded_samples = int(np.prod(shapes + 2 * padding, axis=1).sum())
    cli_status(f"Staging on {root} with {free / 1e9:.1f} GB free. "
               f"Padded MRC logical size is up to {4 * padded_samples / 1e9:.1f} GB, plus masks.")


def stored_path_text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value or "")


def resolve_project_path(project_dir, stored_path):
    text = stored_path_text(stored_path)
    if not text.strip():
        raise ValueError("A CryoSPARC file path is empty.")
    return project_dir / Path(text).expanduser()


def remap_particle_centers(x_fraction, y_fraction, image_shape, padding):
    import numpy as np

    height, width = image_shape

    def translate(fractions, length):
        padded_length = length + 2 * padding
        center = native_centers(fractions, length) + padding
        position = np.asarray(fractions, dtype=np.float64) * length + padding
        result = (position / padded_length).astype(np.float32)
        # A float32 fraction at a half-pixel boundary can round differently on
        # a larger grid. Nudge the fraction toward the same integer crop.
        for _ in range(3):
            rounded = native_centers(result, padded_length)
            if np.array_equal(rounded, center):
                return result
            result = np.where(rounded < center, np.nextafter(result, np.float32(np.inf)), result)
            result = np.where(rounded > center, np.nextafter(result, np.float32(-np.inf)), result)
        if not np.array_equal(native_centers(result, padded_length), center):
            raise ValueError("Padded coordinate precision cannot preserve the native crop center.")
        return result

    return translate(x_fraction, width), translate(y_fraction, height)


def native_centers(fractions, length):
    import numpy as np

    return np.rint(np.asarray(fractions, dtype=np.float32) * np.float32(length)).astype(np.int64)


def padded_micrograph(image, padding):
    import numpy as np

    return np.pad(image, padding, mode="constant")


def edge_annotations(image_shape, padding, label):
    import numpy as np

    height, width = image_shape
    labels = np.full((height + 2 * padding, width + 2 * padding), label, dtype=np.uint8)
    labels[padding:padding + height, padding:padding + width] = 0
    return labels


def merge_junk_labels(labels, active_labels, dilation_A, annotation_psize_A, image_shape, padding,
                      *, skip_empty=False):
    import numpy as np

    labels = np.asarray(labels)
    if labels.ndim != 2 or not labels.size or labels.dtype.kind not in "bui" or labels.min() < 0:
        raise ValueError("Expected a nonempty 2D image of nonnegative junk label IDs.")
    if active_labels is None:
        junk = labels != 0
    else:
        active = np.asarray(active_labels, dtype=bool)
        if active.ndim != 1 or labels.max() >= len(active):
            raise ValueError("Junk label IDs exceed the source label selection.")
        junk = active[labels.astype(np.uint8) if labels.dtype.kind == "b" else labels]
    if not junk.any():
        return None if skip_empty else edge_annotations(image_shape, padding, label=1)
    if dilation_A and not junk.all():
        from scipy.ndimage import distance_transform_edt

        radius = abs(dilation_A) / annotation_psize_A
        if dilation_A > 0:
            junk = distance_transform_edt(~junk) - 0.5 < radius
        else:
            junk = distance_transform_edt(junk) - 0.5 > radius
    if junk.shape != image_shape:
        # Nearest label center on the same field of view, aligned by pixel edges.
        rows, cols = (
            np.floor((np.arange(target) + 0.5) * original / target).astype(np.intp)
            for original, target in zip(junk.shape, image_shape, strict=True)
        )
        junk = junk[np.ix_(rows, cols)]

    if skip_empty and not junk.any():
        return None
    height, width = image_shape
    merged = edge_annotations(image_shape, padding, label=1)
    core = merged[padding:padding + height, padding:padding + width]
    core[junk] = 2
    return merged


def edge_crossing(x_fraction, y_fraction, image_shape, box_size):
    height, width = image_shape
    x = native_centers(x_fraction, width)
    y = native_centers(y_fraction, height)
    half = box_size // 2
    return (x <= half) | (y <= half) | (x + half >= width) | (y + half >= height)


def endpoint(text):
    job, sep, output = text.partition(":")
    job = job.strip().upper()
    number = job[1:] if job.startswith("J") else job
    output = output.strip()
    if not number.isdecimal() or (sep and not output):
        raise argparse.ArgumentTypeError("Use a job UID such as J42, or specify J42:particles.")
    return "J" + number, output or None


def parse_args(argv=None):
    parser = HelpOnErrorParser(
        usage="%(prog)s PROJECT WORKSPACE MICROGRAPH_JOB PARTICLE_JOB --box PX [options]",
        description="Recover near-edge picks with native CryoSPARC junk fill. The script pads\n"
                    "micrographs for extraction, then restores the original particle coordinates.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        epilog=r"""Two-exposure pilot
  python cs_edge_extraction.py P123 W1 J10 J20 \
    --box 1024 --fourier-crop 256 --max-exposures 2 --edge-only --dry-run

Use JOB:OUTPUT to select a specific output or run unattended. The script prompts
when a job has several compatible outputs. Requires Python 3.10+ and CryoSPARC 5.1+.""",
    )
    parser.add_argument("project", nargs="?", help="CryoSPARC project UID")
    parser.add_argument("workspace", nargs="?", help="CryoSPARC workspace UID for new jobs")
    parser.add_argument("micrograph_job", nargs="?", type=endpoint, metavar="MICROGRAPH_JOB",
                        help="Job with dose-weighted MRC exposures")
    parser.add_argument("particle_job", nargs="?", type=endpoint, metavar="PARTICLE_JOB",
                        help="Job with original particle locations")
    parser.add_argument("--micrographs", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Named alternative to MICROGRAPH_JOB")
    parser.add_argument("--particles", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Named alternative to PARTICLE_JOB")
    parser.add_argument("--junk-masks", type=endpoint, metavar="JOB[:OUTPUT]",
                        help="Use junk annotations from this matching exposure job")
    parser.add_argument("--box", type=int, metavar="PX", help="Even extraction width in native pixels")
    parser.add_argument("--fourier-crop", type=int, metavar="PX", help="Optional output box width in pixels")
    parser.add_argument("--junk-soft-edge-A", type=float, metavar="Å", default=DEFAULT_JUNK_SOFT_EDGE_A,
                        help="Native blend width in Å for the combined mask (default 50, 0 for a hard edge)")
    junk_rejection = parser.add_mutually_exclusive_group()
    junk_rejection.add_argument("--junk-rejection-distance-A", type=float, metavar="Å",
                                default=DEFAULT_JUNK_REJECTION_DISTANCE_A,
                                help="Minimum center distance in Å from the soft junk mask edge (default 100)")
    junk_rejection.add_argument("--no-junk-rejection", action="store_true",
                                help="Fill junk regions and keep picks close to the mask")
    parser.add_argument("--extract-with", choices=("gpu", "cpu"), help="Native extraction mode (default: GPU)")
    resources = parser.add_mutually_exclusive_group()
    resources.add_argument("--gpus", type=int, metavar="N", help="Request N GPUs and select native GPU extraction")
    resources.add_argument("--cpus", type=int, metavar="N", help="Request N CPU cores and select native CPU extraction")
    scheduler = parser.add_mutually_exclusive_group()
    scheduler.add_argument("--lane", help="CryoSPARC queue lane (default: default)")
    scheduler.add_argument("--target", help="Registered CryoSPARC worker for native extraction")
    parser.add_argument("--edge-only", action="store_true", help="Extract only picks rejected by the original boundary check")
    parser.add_argument("--max-exposures", type=int, help="Limit to this many matching exposures, in input exposure order")
    parser.add_argument("--prepare-only", action="store_true", help="Publish padded inputs without queuing extraction")
    parser.add_argument("--dry-run", action="store_true", help="Report the requested selection without creating jobs")
    parser.add_argument("--instance-info", type=Path,
                        help="CryoSPARC connection JSON (default ~/instance_info.json, then SDK login)")
    parser.add_argument("--project-dir", help="Project path as seen by the script")
    parser.add_argument("--store-in-job", action="store_true",
                        help="Store padded inputs in the External job (default: configured CryoSPARC scratch)")
    parser.add_argument("--write-workers", type=int, default=1, help="Concurrent micrograph readers and writers")
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        parser.print_help()
        parser.exit()
    args = parser.parse_intermixed_args(argv)
    if (args.micrograph_job or args.particle_job) and (args.micrographs or args.particles):
        parser.error("Pass source jobs as MICROGRAPH_JOB and PARTICLE_JOB, or use --micrographs and --particles.")
    args.micrographs = args.micrographs or args.micrograph_job
    args.particles = args.particles or args.particle_job
    required = {"project": "PROJECT", "workspace": "WORKSPACE", "micrographs": "MICROGRAPH_JOB",
                "particles": "PARTICLE_JOB", "box": "--box"}
    missing = [label for field, label in required.items() if getattr(args, field) is None]
    if missing:
        parser.error(f"Missing required arguments {', '.join(missing)}.")
    if args.box < 2 or args.box % 2:
        parser.error("--box must be a positive even width.")
    if args.fourier_crop is not None and (not 2 <= args.fourier_crop <= args.box or args.fourier_crop % 2):
        parser.error("--fourier-crop must be a positive even width no larger than --box.")
    if not 0 <= args.junk_soft_edge_A <= MAX_FLOAT32:
        parser.error("--junk-soft-edge-A must be finite and nonnegative.")
    if not 0 <= args.junk_rejection_distance_A <= MAX_FLOAT32:
        parser.error("--junk-rejection-distance-A must be finite and nonnegative.")
    if args.max_exposures is not None and args.max_exposures < 1:
        parser.error("--max-exposures must be positive.")
    if args.write_workers < 1:
        parser.error("--write-workers must be positive.")
    if args.gpus is not None and args.gpus < 1:
        parser.error("--gpus must be positive.")
    if args.cpus is not None and args.cpus < 1:
        parser.error("--cpus must be positive.")
    if args.gpus is not None and args.extract_with == "cpu":
        parser.error("--gpus requires GPU extraction.")
    if args.cpus is not None and args.extract_with == "gpu":
        parser.error("--cpus requires CPU extraction.")
    args.extract_with = args.extract_with or ("cpu" if args.cpus is not None else "gpu")
    if not (args.lane or args.target or args.dry_run or args.prepare_only):
        args.lane = DEFAULT_LANE
    args.project = "P" + args.project.upper().lstrip("P")
    args.workspace = "W" + args.workspace.upper().lstrip("W")
    return args


def choose_output(job_uid, kind, matches):
    options = ", ".join(f"{job_uid}:{name}" for name in matches)
    if not sys.stdin.isatty():
        raise ValueError(f"{job_uid} has several compatible {kind} outputs. Specify one as JOB:OUTPUT. "
                         f"Choices are {options}.")

    print(f"Choose a {kind} output from {job_uid}.")
    choices = {}
    for number, (name, spec) in enumerate(matches.items(), start=1):
        count = spec.num_items
        rows = f" ({count:,} rows)" if count is not None else ""
        print(f"  {number}. {name}{rows}")
        choices[str(number)] = name
    while True:
        try:
            response = input("Output number (Enter to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            response = ""
        if not response:
            raise ValueError(f"Output selection cancelled for {job_uid}.")
        if response in choices:
            return choices[response]
        print(f"Enter a number from 1 to {len(choices)}.")


def get_source(project, source, kind, required=()):
    job_uid, name = source
    job = project.find_job(job_uid)
    required = set(required)
    matches = {key: spec for key, spec in job.outputs.items()
               if spec.type == kind and (name is not None or spec.num_items != 0)
               and required.issubset(slot.name for slot in (*spec.slots, *spec.results))}
    if name is not None:
        if name not in matches:
            options = ", ".join(matches) or "none"
            raise ValueError(f"{job_uid}:{name} is not a compatible {kind} output. Available outputs are {options}.")
    elif not matches:
        raise ValueError(f"{job_uid} has no populated, compatible {kind} outputs.")
    elif len(matches) == 1:
        name = next(iter(matches))
    else:
        name = choose_output(job_uid, kind, matches)
    return job.load_output(name), matches[name], (job_uid, name)


def supports_extraction(target, args):
    config = target.config
    if config.type != "node":
        return True  # Cluster resource allocation is managed by its scheduler.
    if args.extract_with == "cpu":
        return len(config.resource_slots.CPU) >= (args.cpus or 1)
    return len(config.resource_slots.GPU) >= (args.gpus or 1)


def validate_native_workflow(cs, args):
    version = cs.api.config.get_version()
    match = re.match(r"v?(\d+)\.(\d+)", version)
    if match is None or tuple(map(int, match.groups())) < (5, 1):
        raise RuntimeError(f"CryoSPARC {version} is unsupported. Use CryoSPARC 5.1 or later "
                           "with a matching cryosparc-tools release.")
    if args.lane:
        lanes = {lane.name for lane in cs.get_lanes()}
        if args.lane not in lanes:
            raise ValueError(f"Unknown lane {args.lane!r}. Available lanes: {', '.join(sorted(lanes)) or 'none'}.")
        if (args.gpus or args.cpus) and not (args.dry_run or args.prepare_only):
            if not any(supports_extraction(worker, args) for worker in cs.get_targets(lane=args.lane)):
                count = args.gpus or args.cpus
                units = "GPUs" if args.extract_with == "gpu" else "CPU cores"
                raise ValueError(f"No worker in lane {args.lane!r} has the requested {count} {units} registered.")
    if args.target:
        targets = {target.name: target for target in cs.get_targets()}
        if args.target not in targets:
            raise ValueError(f"Unknown worker {args.target!r}. Available workers: {', '.join(sorted(targets)) or 'none'}.")
        target = targets[args.target]
        if not args.prepare_only and not supports_extraction(target, args):
            count = args.gpus or args.cpus or 1
            units = "GPU slots" if args.extract_with == "gpu" else "CPU cores"
            raise ValueError(f"Worker {args.target!r} needs at least {count} registered {units} for extraction.")
        return target
    return None


def connect_input(job, name, source, spec, required, allowed=None):
    slots = {slot.name: slot.dtype for slot in (*spec.slots, *spec.results)}
    missing = set(required) - slots.keys()
    if missing:
        raise ValueError(f"{source[0]}:{source[1]} lacks {', '.join(sorted(missing))}.")
    job.add_input(type=spec.type, name=name, min=1, max=1, slots=[
        {"name": key, "dtype": dtype, "required": key in required}
        for key, dtype in slots.items() if allowed is None or key in allowed
    ])
    if job.connect(target_input=name, source_job_uid=source[0], source_output=source[1]) is False:
        raise RuntimeError(f"CryoSPARC could not connect {source[0]}:{source[1]} to {name}.")


def read_columns(dataset, names):
    import numpy as np

    missing = set(names) - set(dataset.fields())
    if missing:
        raise ValueError(f"Missing required fields {', '.join(sorted(missing))}.")
    return [np.asarray(dataset[name]) for name in names]


def select_rows(exposures, particles, box_size, edge_only, limit):
    import numpy as np

    uids, shapes, pixel_sizes = read_columns(
        exposures, ("uid", "micrograph_blob/shape", "micrograph_blob/psize_A"),
    )
    particle_uids, mic_uids, x, y, pick_shapes, pick_pixel_sizes = read_columns(particles, (
        "uid", "location/micrograph_uid", "location/center_x_frac", "location/center_y_frac",
        "location/micrograph_shape", "location/micrograph_psize_A",
    ))
    if np.unique(uids).size != len(uids) or np.unique(particle_uids).size != len(particle_uids):
        raise ValueError("Exposure and particle UIDs must each be unique within their result.")
    order = np.argsort(mic_uids, kind="stable")
    sorted_uids = mic_uids[order]
    starts = np.searchsorted(sorted_uids, uids, side="left")
    ends = np.searchsorted(sorted_uids, uids, side="right")
    rows_by_exposure = {}
    edge_count = 0
    for index in np.flatnonzero(starts < ends):
        rows = order[starts[index]:ends[index]]
        shape = shapes[index]
        if np.any(shape < 1) or np.any(pick_shapes[rows] != shape):
            raise ValueError(f"Exposure {int(uids[index])} has inconsistent original micrograph dimensions.")
        pixel_size = pixel_sizes[index]
        if pixel_size <= 0 or not np.isclose(pick_pixel_sizes[rows], pixel_size, rtol=1e-4).all():
            raise ValueError(f"Exposure {int(uids[index])} has inconsistent original pixel sizes.")
        xx, yy = x[rows], y[rows]
        if not ((xx >= 0) & (xx < 1) & (yy >= 0) & (yy < 1)).all():
            raise ValueError(f"Exposure {int(uids[index])} has invalid original pick coordinates.")
        edges = edge_crossing(xx, yy, shape, box_size)
        if edge_only:
            rows = rows[edges]
        if rows.size:
            rows_by_exposure[index] = rows
            edge_count += int(edges.sum())
            if len(rows_by_exposure) == limit:
                break
    if not rows_by_exposure:
        raise ValueError("No particle locations match the selected exposures and box filter.")
    return rows_by_exposure, edge_count, len(particle_uids) - int((ends - starts).sum())


def record_blob(dataset, index, slot, path, shape, pixel_size, fmt, extrema):
    fields = set(dataset.fields())
    for name, value in {
        "path": path, "shape": shape, "psize_A": pixel_size, "format": fmt,
        "idx": 0, "vmin": extrema[0], "vmax": extrema[1],
        # Any stored Patch Motion background model belongs to the original
        # grid. Let native junk filling estimate the residual rather than ask
        # it to add back a background belonging to a different geometry.
        "is_background_subtracted": 0,
    }.items():
        field = f"{slot}/{name}"
        if field in fields:
            dataset[field][index] = value


def copy_slots(source, target, *slots):
    fields = [field for field in target.fields() if field.partition("/")[0] in slots]
    missing = set(fields) - set(source.fields())
    if missing:
        raise ValueError(f"Cannot copy missing fields {', '.join(sorted(missing))}.")
    for field in fields:
        target[field][:] = source[field]


def match_junk_exposures(exposures, exposure_rows, junk_exposures):
    import numpy as np

    if junk_exposures is None:
        return exposures, exposure_rows
    target_uids = np.asarray(exposures["uid"], dtype=np.uint64)[exposure_rows]
    source_uids = np.asarray(junk_exposures["uid"], dtype=np.uint64)
    if not len(source_uids) or np.unique(source_uids).size != len(source_uids):
        raise ValueError("The junk-mask exposure result needs nonempty, unique exposure UIDs.")
    order = np.argsort(source_uids)
    sorted_uids = source_uids[order]
    positions = np.searchsorted(sorted_uids, target_uids)
    rows = order[np.minimum(positions, len(order) - 1)]
    matched = source_uids[rows] == target_uids
    if not matched.all():
        raise ValueError(f"The junk-mask result is missing {np.count_nonzero(~matched):,} selected exposure UIDs.")
    fields = set(junk_exposures.fields())
    shape = "micrograph_blob/shape"
    sampling = "micrograph_blob/psize_A"
    if shape in fields and not np.array_equal(exposures[shape][exposure_rows], junk_exposures[shape][rows]):
        raise ValueError(f"Junk masks and original micrographs disagree on {shape}.")
    if sampling in fields and not np.allclose(
        exposures[sampling][exposure_rows], junk_exposures[sampling][rows], rtol=1e-5, atol=0,
    ):
        raise ValueError(f"Junk masks and original micrographs disagree on {sampling}.")
    return junk_exposures, rows


def existing_junk_records(exposures, rows):
    import numpy as np

    columns = {
        field: np.asarray(exposures[field])
        for field in exposures.fields() if field.startswith(("annotation_blob/", "junk_mask_params/"))
    }

    def value(field, row, default):
        return columns[field][row] if field in columns else default

    records = []
    for row in rows:
        if not value("annotation_blob/is_annotated", row, True):
            records.append(None)
            continue
        suffix = ""
        path = stored_path_text(value("annotation_blob/path", row, ""))
        if not path:
            suffix = "_small"
            path = stored_path_text(value("annotation_blob/path_small", row, ""))
        if not path:
            records.append(None)
            continue
        selected_labels = value("junk_mask_params/label_is_junk", row, None)
        configured = selected_labels is not None and value("junk_mask_params/num_labels", row, 1) > 0
        dilation = float(value("junk_mask_params/dilation_radius_A", row, 0)) if configured else 0.0
        records.append(ExistingJunk(
            path=path,
            index=int(value("annotation_blob/idx", row, 0)),
            shape=tuple(value(f"annotation_blob/shape{suffix}", row, (0, 0))),
            pixel_size=float(value(f"annotation_blob/psize_A{suffix}", row, 0)),
            active_labels=selected_labels if configured else None,
            dilation_A=dilation,
        ))
    return records


def load_combined_junk_labels(project_dir, record, image_shape, image_psize_A, padding, *, skip_empty=False):
    import numpy as np

    path = resolve_project_path(project_dir, record.path)
    labels = np.load(path, mmap_mode="r", allow_pickle=False)
    if labels.ndim == 3 and 0 <= record.index < len(labels):
        labels = labels[record.index]
    elif labels.ndim != 2 or record.index != 0:
        raise ValueError(f"Invalid annotation index {record.index} for {path} with shape {labels.shape}.")
    if all(record.shape) and labels.shape != record.shape:
        raise ValueError(f"Annotation {path} shape {labels.shape} disagrees with its metadata {record.shape}.")
    psize = record.pixel_size
    if not np.isfinite(psize) or psize <= 0:
        if not labels.size:
            raise ValueError(f"Empty junk annotation {path}.")
        psize = image_psize_A * max(np.array(image_shape) / labels.shape)
    if not np.isfinite(record.dilation_A):
        raise ValueError(f"Invalid junk dilation in {path}.")
    return merge_junk_labels(labels, record.active_labels, record.dilation_A, psize, image_shape, padding,
                             skip_empty=skip_empty)


def write_padded_mrc(source, stack_index, shape, pixel_size, padding, destination):
    import mrcfile
    import numpy as np

    with mrcfile.mmap(source, mode="r", permissive=True) as original:
        data = original.data
        if data is None:
            raise ValueError(f"No readable MRC pixels in {source}.")
        if data.ndim == 3 and 0 <= stack_index < len(data):
            data = data[stack_index]
        elif data.ndim != 2 or stack_index not in (0, -1):
            raise ValueError(f"Invalid MRC index {stack_index} for {source} with shape {data.shape}.")
        if data.shape != shape or not np.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError(f"Invalid micrograph shape or pixel size for {source}.")
        dtype = np.float16 if data.dtype.kind == "f" and data.dtype.itemsize == 2 else np.float32
        core = np.asarray(data, dtype=dtype)
        dmin, dmax = float(core.min()), float(core.max())
        if not (math.isfinite(dmin) and math.isfinite(dmax)):
            raise ValueError(f"Non-finite pixels in {source}.")
        height, width = shape
        padded_shape = height + 2 * padding, width + 2 * padding
        total_size = math.prod(padded_shape)
        # Only scan the acquired pixels. The padded area contributes zeros
        # to the mean and second moment.
        mean = float(core.sum(dtype=np.float64)) / total_size
        second_moment = float(np.einsum("ij,ij->", core, core, dtype=np.float64)) / total_size
        rms = math.sqrt(max(0.0, second_moment - mean * mean))
        # A fresh file extended on POSIX reads as zero in unwritten regions.
        # Fill explicitly on other platforms where extension semantics vary.
        fill = None if os.name == "posix" else 0
        mode = 12 if dtype is np.float16 else 2
        with mrcfile.new_mmap(destination, padded_shape, mrc_mode=mode, fill=fill) as output:
            output.data[padding:padding + height, padding:padding + width] = core
            output.voxel_size = pixel_size
            output.header.dmin = min(0.0, dmin) if padding else dmin
            output.header.dmax = max(0.0, dmax) if padding else dmax
            output.header.dmean = mean
            output.header.rms = rms
            return float(output.header.dmin), float(output.header.dmax)


def set_edge_mask_parameters(dataset, soft_edge_A, has_existing_junk=None):
    dataset["junk_mask_params/num_labels"][:] = 4
    dataset["junk_mask_params/label_is_junk"][:] = [0, 1, 0, 0]
    dataset["junk_mask_params/dilation_radius_A"][:] = 0
    dataset["junk_mask_params/soft_pad_width_A"][:] = soft_edge_A
    if has_existing_junk is not None:
        dataset["junk_mask_params/label_is_junk"][has_existing_junk, 2] = 1


def write_padded_inputs(job, project_dir, exposures, picks, rows_by_exposure, pick_rows, padding, summary,
                        *, prior_masks, staging_dir=None, write_workers=1,
                        junk_soft_edge_A=DEFAULT_JUNK_SOFT_EDGE_A):
    import numpy as np

    exposure_rows = list(rows_by_exposure)
    exposure_uids = np.asarray(exposures["uid"])[exposure_rows]
    # CryoSPARC 5.1's external-output allocator can lose dtype parameters for
    # dynamic slots. The published dataset carries the four-label array shape.
    padded_exposures = exposures.take(exposure_rows).filter_prefixes({"micrograph_blob", "mscope_params"})
    padded_exposures.add_fields(MASK_FIELDS)
    padded_picks = job.alloc_output("picks", picks["uid"])
    copy_slots(picks, padded_picks, "location")
    output_dir = project_dir / job.uid / "padded"
    if staging_dir is None:
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        physical_dir = Path(tempfile.mkdtemp(prefix=f"cs-edge-{job.uid}-", dir=staging_dir))
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        output_dir.symlink_to(physical_dir, target_is_directory=True)
        job.log(f"Staging padded inputs at {physical_dir}. The extraction worker needs access to this directory.")
        cli_status(f"Staging padded inputs at {physical_dir}.")

    source_paths = np.asarray(exposures["micrograph_blob/path"])[exposure_rows]
    stack_indexes = np.asarray(exposures["micrograph_blob/idx"])[exposure_rows]
    shapes = np.asarray(exposures["micrograph_blob/shape"])[exposure_rows]
    pixel_sizes = np.asarray(exposures["micrograph_blob/psize_A"])[exposure_rows]
    masks = {}
    for height, width in np.unique(shapes, axis=0):
        shape = (int(height), int(width))
        mask_path = output_dir / f"junk_labels_{height}x{width}.npy"
        np.save(mask_path, edge_annotations(shape, padding, label=1), allow_pickle=False)
        masks[shape] = mask_path.relative_to(project_dir).as_posix()

    job.log(summary)
    annotated = sum(mask is not None for mask in prior_masks)
    job.log(f"Found existing junk annotations on {annotated:,} exposures. The combined mask uses "
            f"{junk_soft_edge_A:g} Å softening and zero additional dilation.")
    event = job.log("Writing padded micrographs and masks", name="script_progress")
    start = last_update = time.monotonic()

    def write_one(i):
        shape = tuple(int(length) for length in shapes[i])
        path = output_dir / f"{int(exposure_uids[i])}.mrc"
        pixel_size = float(pixel_sizes[i])
        extrema = write_padded_mrc(resolve_project_path(project_dir, source_paths[i]),
                                   int(stack_indexes[i]), shape, pixel_size, padding, path)
        existing_path = None
        if prior_masks[i] is not None:
            merged = load_combined_junk_labels(project_dir, prior_masks[i], shape, pixel_size, padding,
                                               skip_empty=True)
            if merged is not None:
                annotation_path = output_dir / f"{int(exposure_uids[i])}_junk_labels.npy"
                np.save(annotation_path, merged, allow_pickle=False)
                existing_path = annotation_path.relative_to(project_dir).as_posix()
        return path.relative_to(project_dir).as_posix(), shape, pixel_size, extrema, existing_path

    total = len(exposure_rows)
    has_existing_junk = np.zeros(total, dtype=bool)
    with ThreadPoolExecutor(max_workers=write_workers) as pool:
        indices = iter(range(total))
        pending = deque(pool.submit(write_one, i) for i in islice(indices, write_workers))
        for i, rows in enumerate(rows_by_exposure.values()):
            image_rel, shape, pixel_size, extrema, existing_path = pending.popleft().result()
            next_index = next(indices, None)
            if next_index is not None:
                pending.append(pool.submit(write_one, next_index))
            padded_shape = tuple(length + 2 * padding for length in shape)
            record_blob(padded_exposures, i, "micrograph_blob", image_rel,
                        padded_shape, pixel_size, "MRC", extrema)
            has_existing_junk[i] = existing_path is not None
            for field, value in {
                "is_annotated": 1, "path": existing_path or masks[shape], "idx": 0,
                "shape": padded_shape, "psize_A": pixel_size,
                "num_labels": 4, "label_names": COMBINED_LABEL_NAMES if existing_path else LABEL_NAMES,
            }.items():
                padded_exposures[f"annotation_blob/{field}"][i] = value
            output_rows = np.searchsorted(pick_rows, rows)
            x, y = remap_particle_centers(
                picks["location/center_x_frac"][output_rows],
                picks["location/center_y_frac"][output_rows], shape, padding,
            )
            padded_picks["location/center_x_frac"][output_rows] = x
            padded_picks["location/center_y_frac"][output_rows] = y
            padded_picks["location/micrograph_shape"][output_rows] = padded_shape
            padded_picks["location/micrograph_path"][output_rows] = image_rel

            now = time.monotonic()
            done = i + 1
            if now - last_update >= 10 or done == total:
                elapsed = now - start
                remaining = elapsed * (total - done) / done
                line = (f"Wrote {done:,}/{total:,} padded micrographs in {elapsed:.1f} s "
                        f"({done / max(elapsed, 1e-6):.1f}/s, ETA {remaining / 60:.1f} min).")
                if event:
                    job.log(line, id=event)
                else:
                    job.log(line)
                cli_status(line)
                last_update = now

    set_edge_mask_parameters(padded_exposures, junk_soft_edge_A, has_existing_junk)
    job.log(f"Combined active existing junk and the padded border on {np.count_nonzero(has_existing_junk):,} exposures.")
    job.save_output("micrographs", padded_exposures)
    job.save_output("picks", padded_picks)


def corresponding_rows(expected, actual, context):
    import numpy as np

    wanted = np.asarray(expected["uid"], dtype=np.uint64)
    actual_uids = np.asarray(actual["uid"], dtype=np.uint64)
    indices = np.argsort(wanted)
    if len(wanted) != len(actual_uids) or not np.array_equal(wanted[indices], np.sort(actual_uids)):
        missing = len(np.setdiff1d(wanted, actual_uids))
        raise RuntimeError(f"{context} returned {len(actual_uids):,} rows for {len(wanted):,} picks "
                           f"({missing:,} expected UIDs missing).")
    return indices[np.searchsorted(wanted[indices], actual_uids)]


def retained_pick_rows(expected, kept, rejected, context):
    import numpy as np

    wanted = np.asarray(expected["uid"], dtype=np.uint64)
    kept_uids = np.asarray(kept["uid"], dtype=np.uint64)
    rejected_uids = np.asarray(rejected["uid"], dtype=np.uint64)
    order = np.argsort(wanted)
    wanted_sorted = wanted[order]
    if np.any(wanted_sorted[1:] == wanted_sorted[:-1]):
        raise RuntimeError(f"{context} received duplicate input particle UIDs.")
    accounted = np.sort(np.concatenate((kept_uids, rejected_uids)))
    if not np.array_equal(accounted, wanted_sorted):
        missing = np.setdiff1d(wanted_sorted, accounted).size
        unexpected = np.setdiff1d(accounted, wanted_sorted).size
        repeated = np.count_nonzero(accounted[1:] == accounted[:-1])
        raise RuntimeError(f"{context} did not partition the input picks into retained and junk-rejected UIDs "
                           f"({missing:,} missing, {unexpected:,} unexpected, {repeated:,} repeated).")
    return order[np.searchsorted(wanted_sorted, kept_uids)]


def verify_slots(expected, actual, slots, context):
    import numpy as np

    indices = corresponding_rows(expected, actual, context)
    actual_fields = set(actual.fields())
    for name in expected.fields():
        if name.partition("/")[0] not in slots:
            continue
        wanted = np.asarray(expected[name])[indices]
        if name not in actual_fields or not np.array_equal(
            wanted, np.asarray(actual[name]), equal_nan=wanted.dtype.kind in "fc",
        ):
            raise RuntimeError(f"{context} changed {name}.")


def restore_locations(project, workspace, original_endpoint, original_spec, picks, extract_job,
                      *, extraction_box=None, output_box=None, reject_near_junk=False):
    import numpy as np

    extract = project.find_job(extract_job.uid)
    retained_spec = extract.outputs.get("particles")
    empty_uids = {"uid": np.empty(0, dtype=np.uint64)}
    if reject_near_junk and retained_spec is not None and retained_spec.num_items == 0:
        # A native job can publish the rejected picks without a retained dataset.
        extracted = empty_uids
    else:
        extracted = extract.load_output("particles")
    retained_count = len(extracted["uid"])
    if reject_near_junk:
        rejected_spec = extract.outputs.get("particles_rejected")
        rejected = empty_uids
        if rejected_spec is not None and rejected_spec.num_items:
            rejected = extract.load_output("particles_rejected")
        row_order = retained_pick_rows(picks, extracted, rejected, extract.uid)
        cli_status(f"{project.uid}/{extract.uid} retained {retained_count:,} picks and rejected "
                   f"{len(rejected['uid']):,} near junk.")
    else:
        row_order = corresponding_rows(picks, extracted, extract.uid)
    if not retained_count:
        return None, extracted
    surviving_picks = picks.take(row_order)
    verify_slots(surviving_picks, extracted, {"ctf"}, extract.uid)
    if extraction_box is not None and output_box is not None:
        expected_pixel_size = np.asarray(surviving_picks["location/micrograph_psize_A"]) * (extraction_box / output_box)
        if not np.all(extracted["blob/shape"] == output_box) or not np.allclose(
            extracted["blob/psize_A"], expected_pixel_size, rtol=1e-5, atol=0,
        ):
            raise RuntimeError(f"{extract.uid} returned a particle grid inconsistent with "
                               f"{extraction_box} to {output_box} pixels.")
    restore = project.create_external_job(workspace, title="Restore original edge-pick coordinates")
    connect_input(restore, "extracted", (extract.uid, "particles"), extract.outputs["particles"], ("blob",))
    connect_input(restore, "original", original_endpoint, original_spec, ("location",), allowed={"location"})
    restore.add_output(type="particle", name="particles", passthrough="extracted", slots=["location"])
    cli_status(f"{project.uid}/{restore.uid} is restoring original location fields.")
    with restore.run():
        result = restore.alloc_output("particles", extracted["uid"])
        copy_slots(surviving_picks, result, "location")
        restore.save_output("particles", result)
        restore.log(f"Restored original coordinates and exposure links for {len(result):,} particles.")
    result = project.find_job(restore.uid).load_output("particles")
    verify_slots(surviving_picks, result, {"location", "ctf"}, restore.uid)
    verify_slots(extracted, result, {"blob"}, restore.uid)
    return restore, result


def prepare_and_extract(project, project_dir, args, exposures, exposure_spec,
                        particles, particle_spec, rows_by_exposure, pick_rows, summary,
                        *, staging_dir, junk_source=None):
    # CryoSPARC's boundary inequalities are strict and its rounding is ties-to-even.
    padding = 2 * (args.box // 4 + 2)
    # The junk-aware background estimate needs an axis longer than 512 pixels.
    exposure_rows = list(rows_by_exposure)
    shapes = exposures["micrograph_blob/shape"][exposure_rows]
    smallest_axis_max = min(map(max, shapes))
    padding = max(padding, 2 * ((515 - int(smallest_axis_max)) // 4))
    check_staging_space(staging_dir or project_dir, shapes, padding, args.store_in_job)
    mask_source, mask_rows = match_junk_exposures(exposures, exposure_rows,
                                                junk_source[0] if junk_source is not None else None)
    prior_masks = existing_junk_records(mask_source, mask_rows)
    if any(mask is not None and mask.dilation_A for mask in prior_masks):
        require_packages(("scipy.ndimage:distance_transform_edt", "scipy"))
    picks = particles.take(pick_rows)
    preparation = project.create_external_job(args.workspace, title="Pad micrographs for native edge extraction")
    # Keep only the geometry-independent microscope settings from the original
    # exposures. Native extraction skips CTF re-estimation on the padded grid.
    connect_input(preparation, "exposures", args.micrographs, exposure_spec,
                  ("micrograph_blob", "mscope_params"),
                  allowed={"micrograph_blob", "mscope_params", "annotation_blob", "junk_mask_params"})
    connect_input(preparation, "particles", args.particles, particle_spec, ("location",))
    if junk_source is not None:
        connect_input(preparation, "existing_junk", args.junk_masks, junk_source[1], ("annotation_blob",),
                      allowed={"micrograph_blob", "annotation_blob", "junk_mask_params"})
    preparation.add_output(type="exposure", name="micrographs",
                           slots=["micrograph_blob", "mscope_params", "annotation_blob", "junk_mask_params"])
    preparation.add_output(type="particle", name="picks", passthrough="particles", slots=["location"])
    cli_status(f"{project.uid}/{preparation.uid} is padding each side by {padding} pixels.")
    with preparation.run():
        write_padded_inputs(preparation, project_dir, exposures, picks, rows_by_exposure, pick_rows, padding, summary,
                            prior_masks=prior_masks, staging_dir=staging_dir, write_workers=args.write_workers,
                            junk_soft_edge_A=args.junk_soft_edge_A)
    if args.prepare_only:
        cli_status(f"Prepared {preparation.uid}:micrographs and {preparation.uid}:picks.")
        return

    reject_near_junk = not args.no_junk_rejection
    params = {**EXTRACT_SETTINGS, "box_size_pix": args.box,
              "reject_junk_picks": reject_near_junk, "min_dist": args.junk_rejection_distance_A}
    if args.fourier_crop is not None:
        params["bin_size_pix"] = args.fourier_crop
    if args.gpus is not None:
        params["compute_num_gpus"] = args.gpus
    if args.cpus is not None:
        params["compute_num_cores"] = args.cpus
    extract = project.create_job(
        args.workspace, type=EXTRACT_JOB_TYPES[args.extract_with], title="Extract padded edge picks with native junk fill",
        connections={"micrographs": (preparation.uid, "micrographs"), "particles": (preparation.uid, "picks")},
        params=params,
    )
    cli_status(f"Queuing {project.uid}/{extract.uid} native {args.extract_with.upper()} extraction "
               f"on {args.target or args.lane}.")
    extract.queue(lane=args.lane, target=args.target)
    extract.wait_for_done(error_on_incomplete=True)
    output_box = args.fourier_crop or args.box
    final, result = restore_locations(project, args.workspace, args.particles, particle_spec, picks, extract,
                                      extraction_box=args.box, output_box=output_box,
                                      reject_near_junk=reject_near_junk)
    if final is None:
        cli_status(f"{project.uid}/{extract.uid}:particles_rejected contains all {len(picks):,} selected picks.")
        return
    if "ctf" not in picks.prefixes() and "ctf" in exposures.prefixes():
        ctf_job = project.create_job(
            args.workspace, type="patch_ctf_extract", title="Evaluate CTF at original edge-pick coordinates",
            connections={"exposures": args.micrographs, "particles": (final.uid, "particles")},
        )
        cli_status(f"Queuing {project.uid}/{ctf_job.uid} to evaluate CTF on the original exposure grid.")
        ctf_job.queue(lane=args.lane, target=args.target)
        ctf_job.wait_for_done(error_on_incomplete=True)
        ctf_output = project.find_job(ctf_job.uid).load_output("particles")
        verify_slots(result, ctf_output, {"location", "blob"}, ctf_job.uid)
        if "ctf" not in ctf_output.prefixes():
            raise RuntimeError(f"{ctf_job.uid} did not publish per-particle CTF.")
        final = ctf_job
    elif "ctf" not in picks.prefixes():
        cli_status("CTF metadata was unavailable in both selected inputs.")
    cli_status(f"Verified {len(result):,} extracted particles at {output_box} px with original locations "
               f"in {project.uid}/{final.uid}:particles.")


def run():
    args = parse_args()
    if sys.version_info < (3, 10):
        raise RuntimeError("Use Python 3.10 or later.")
    require_packages(("numpy", "numpy"), ("cryosparc.tools:CryoSPARC", "cryosparc-tools"))
    import numpy as np

    if not args.dry_run:
        require_packages(("mrcfile:new_mmap", "'mrcfile>=1.5'"),
                         ("mrcfile.utils:dtype_from_mode", "'mrcfile>=1.5'"))
        from mrcfile.utils import dtype_from_mode

        try:
            dtype_from_mode(12)
        except ValueError as exc:
            raise RuntimeError("Float16 micrographs need mrcfile 1.5 or later. "
                               "Upgrade with `python -m pip install 'mrcfile>=1.5'`.") from exc
    cs, _ = connect_cryosparc(args.instance_info)
    target = validate_native_workflow(cs, args)
    project = cs.find_project(args.project)
    exposures, exposure_spec, args.micrographs = get_source(
        project, args.micrographs, "exposure", required=("micrograph_blob", "mscope_params"),
    )
    particles, particle_spec, args.particles = get_source(project, args.particles, "particle", required=("location",))
    junk_source = None
    if args.junk_masks:
        junk_exposures, junk_spec, args.junk_masks = get_source(
            project, args.junk_masks, "exposure", required=("annotation_blob",),
        )
        if "annotation_blob" not in junk_exposures.prefixes():
            raise ValueError("The selected junk-mask result does not contain annotations.")
        junk_source = junk_exposures, junk_spec
    rows_by_exposure, edge_count, unmatched = select_rows(
        exposures, particles, args.box, args.edge_only, args.max_exposures,
    )
    pick_rows = np.sort(np.concatenate(list(rows_by_exposure.values())))
    summary = (f"{len(rows_by_exposure):,} micrographs, {len(pick_rows):,} selected picks, "
               f"{edge_count:,} edge picks, {unmatched:,} picks outside the exposure input.")
    cli_status(summary)
    if not args.no_junk_rejection:
        cli_status(f"Native junk rejection distance is {args.junk_rejection_distance_A:g} Å "
                   "from the soft junk mask edge.")
    if args.dry_run:
        if junk_source is not None:
            match_junk_exposures(exposures, list(rows_by_exposure), junk_source[0])
        return
    project_dir = infer_project_dir(project, args.project_dir)
    project.find_workspace(args.workspace)
    staging_dir = choose_staging_directory(cs, args, target)
    prepare_and_extract(project, project_dir, args, exposures, exposure_spec,
                        particles, particle_spec, rows_by_exposure, pick_rows, summary,
                        staging_dir=staging_dir, junk_source=junk_source)


if __name__ == "__main__":
    try:
        run()
    except (OSError, RuntimeError, ValueError, AssertionError) as exc:
        sys.exit(f"Error: {exc}")
