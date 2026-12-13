 OSTRICH Object-Storage Pipeline for Radio Event discoverY

High-throughput, multi-telescope 4D `(time, frequency, y, x)` snapshot imaging and fast radio transient discovery engine built on `ducc0`, MPI, and object storage (`raw-daos`, `zarr-daos`, `zarr-s3`, and `zarr-posix`).

## Key Capabilities
- **Decoupled Object Storage (`CubeStore`):** Native chunked DAOS (`raw-daos`), S3/Ceph/MinIO (`zarr-s3`), POSIX (`zarr-posix`), and optional external [`zarr-DAOS`](https://github.com/adrianj/zarr-DAOS) (`zarr-daos`, enabled via `OSTRICH_ZARR_DAOS_PATH`).
- **Multi-Telescope Profiles:** Declarative YAML profiles for **ASKAP**, **MeerKAT**, **VLA**, and **LOFAR** (`profiles/*.yaml`).
- **On-Demand Archive Orchestration:** Pluggable `ArchiveAdapter` with CSIRO CASDA TAP/OPAL integration, SQLite state ledger, Singularity WSClean Stage 0 continuum modeling, and chained Slurm execution.

## Quick Start
```bash
pip install --no-build-isolation --no-deps -e .
ostrich profile list
ostrich query --telescope askap --project EMU --obs-id 75059 --sub-id 20
ostrich scan --telescope askap --obs-id 75059 --sub-id 20 --user your.email@org
ostrich status
```
=======
# OSTRICH Object-Storage Transient Radio Imaging and Cube Hunter
