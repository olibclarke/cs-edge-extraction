# Recover edge particles in CryoSPARC

`cs_edge_extraction.py` pads motion-corrected micrographs so picks near the detector boundary can pass native extraction. CryoSPARC noise-fills the labeled margins. The script publishes the retained particles with their original micrograph coordinates and available CTF.

## Example micrograph and particles

![Real padded cryo-EM micrograph and its junk mask. Cyan marks the added border, amber marks existing junk, and boxes A through C mark the illustrated particles.](docs/images/micrograph-mask.png)

The combined mask covers the added border (cyan) and existing junk annotations (amber). Boxes A–C mark particle crops that cross the original detector boundary.

![Three particle crops from the same micrograph. The top row shows the padded input, the bottom row shows native CryoSPARC junk fill, and dashed lines mark the detector boundary.](docs/images/edge-particles.png)

The top row shows Fourier-cropped references from the zero-padded input. The bottom row shows the matching particles from native CryoSPARC extraction. This pilot used a 1024 px box cropped to 256 px, a 50 Å junk-mask taper, and near-junk rejection disabled to illustrate the fill.

For display, all panels use a Gaussian low-pass with half-amplitude at 30 Å. The micrograph keeps the full field of view. Both particle rows use the micrograph’s contrast polarity, with a shared intensity scale within each pair.

## Setup

Download the single Python script. Run it with Python 3.10+ on a host with write access to the project directory. Use CryoSPARC 5.1+ and match the SDK to your server version. For CryoSPARC 5.1, install and sign in with these commands.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy 'mrcfile>=1.5' scipy
python -m cryosparc.tools login
```

An existing `~/instance_info.json` or a path passed with `--instance-info` also works. The script checks the required dependencies before creating jobs.

## Run a pilot

Use the job IDs for your dose-weighted MRC exposures and picks from the same micrographs. Substitute your project, workspace and job IDs.

```bash
python cs_edge_extraction.py P123 W1 J10 J20 \
  --box 1024 --fourier-crop 256 --max-exposures 2 --edge-only --dry-run
```

Give the micrograph job first and the particle job second. You can also name them with `--micrographs` and `--particles`. The script selects a sole compatible output automatically and prompts with a numbered list if several match. Use `JOB:OUTPUT`, such as `J10:micrographs`, to choose an output directly or run unattended. Native extraction uses CryoSPARC's `default` lane unless you pass `--lane` or `--target`.

Native GPU extraction is the default. Use `--extract-with cpu` to switch to CPU extraction. Add `--gpus 2` or `--cpus 8` to select the mode and request that many GPUs or CPU cores. Omit the count to use the native job's default. Use `--write-workers 2` to stage two micrographs concurrently.

Remove `--dry-run` to start. The pilot starts with picks that the original boundary check would reject. Remove `--edge-only` and `--max-exposures` for a full run. Keep the script running through extraction and coordinate restoration, then connect downstream jobs to the final `particles` output printed in the terminal. The script preserves per-particle CTF or evaluates it from the original exposures when available. Native junk rejections are published as `particles_rejected` on the padded grid.

## Masks and scratch

- Existing active junk regions are combined with the padded border. Use `--junk-masks J30` for separate annotations with matching exposure UIDs and geometry.
- The combined mask tapers 50 Å into the micrograph by default (`--junk-soft-edge-A`). Native junk rejection requires another 100 Å from the soft mask edge (`--junk-rejection-distance-A`). Together the defaults put the cutoff about 150 Å inside a clear, straight edge. `--no-junk-rejection` disables that distance filter.
- Padded inputs go to the scratch directory configured in CryoSPARC. For node-local scratch, run the script on the worker you select with `--target`. When staging to scratch in a multi-worker lane, its workers must share that directory. Add `--store-in-job` to put padded inputs in the External job directory on project storage. Keep the files available while jobs reference them.
- Use `--prepare-only` to publish padded inputs for manual extraction. In the native job, enable **Noise-fill junk regions** and **Reject particles near junk**, set the distance, and turn off **Recenter using aligned shifts**. Run the script with no arguments or with `--help` to see all options.
