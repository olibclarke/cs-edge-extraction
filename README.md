# Recover edge particles in CryoSPARC

`cs_edge_extraction.py` pads motion-corrected micrographs so picks near the detector boundary can pass native extraction. CryoSPARC noise-fills the labeled margins. The script publishes the retained particles with their original micrograph coordinates and available CTF.

## Setup

Download the single Python script. Run it with Python 3.10+ on a host with write access to the project directory. Use CryoSPARC 5.1+ and match the SDK to your server version. For CryoSPARC 5.1, install and sign in with these commands.

```bash
python -m pip install 'cryosparc-tools>=5.1,<5.2' numpy 'mrcfile>=1.5' scipy
python -m cryosparc.tools login
```

An existing `~/instance_info.json` or a path passed with `--instance-info` also works. The script checks the required dependencies before creating jobs.

## Run a pilot

Choose a dose-weighted MRC exposure output and picks from the same micrographs. Substitute your project, workspace, jobs and extraction settings.

```bash
python cs_edge_extraction.py P123 W1 \
  --micrographs J10 --particles J20 \
  --box 1024 --fourier-crop 256 --max-exposures 2 --edge-only \
  --dry-run
```

Remove `--dry-run` to start. The pilot starts with picks that the original boundary check would reject. Remove `--edge-only` and `--max-exposures` for a full run. Keep the script running through extraction and coordinate restoration, then connect downstream jobs to the final `particles` output printed in the terminal. Native junk rejections are published as `particles_rejected` on the padded grid.

## Masks and scratch

- Existing active junk regions are combined with the padded border. Use `--junk-masks J30:exposures` for separate annotations with matching exposure UIDs and geometry.
- The combined mask tapers 50 Å into the micrograph by default (`--junk-soft-edge-A`). Native junk rejection requires another 100 Å from the soft mask edge (`--junk-rejection-distance-A`). Together the defaults put the cutoff about 150 Å inside a clear, straight edge. `--no-junk-rejection` disables that distance filter.
- Padded inputs go to the scratch directory configured in CryoSPARC by default. For node-local scratch, run the script on the worker you select with `--target`. Use `--lane` when its workers share the configured scratch directory. Add `--store-in-job` to put padded inputs in the External job directory on project storage. Keep the files available while jobs reference them. Use `--write-workers 2` to try concurrent staging on fast storage.
- Use `--prepare-only` to publish padded inputs for manual extraction. In the native job, enable **Noise-fill junk regions** and **Reject particles near junk**, set the distance, and turn off **Recenter using aligned shifts**. Run the script with no arguments or with `--help` to see all options.
