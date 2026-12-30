# Installation

slipsolve needs Python 3.10 or later. It is pure Python on top of numpy and
scipy; nothing is compiled at install time (numba compiles the dislocation
kernels when they first run).

## With pip, from GitHub

```bash
pip install "slipsolve-python @ git+https://github.com/eitanrapa/SlipSolve-Python.git"
```

With optional extras (see below):

```bash
pip install "slipsolve-python[dev] @ git+https://github.com/eitanrapa/SlipSolve-Python.git"
```

The distribution is called `slipsolve-python`; the package you import is
`slipsolve`:

```python
import slipsolve
```

## With conda

The repository carries an environment file with every dependency, including the
optional ones:

```bash
git clone https://github.com/eitanrapa/SlipSolve-Python.git
cd SlipSolve-Python
conda env create -f environment.yml
conda activate slipsolve
pip install -e .
```

## Dependencies

The required dependencies are installed with the package: `numpy` (1.25 or later), `scipy`,
`xarray` (2025.6.1 or later, below 2026.9), `zarr` (2.18 or later; a saved model is a zipped Zarr
store), `h5py`, `rioxarray` (CRS handling and GMT `.grd` export), `pyproj` (map
projections), `matplotlib` (figures, and some interpolation), `numba` (the compiled
dislocation kernels) and `threadpoolctl` (see [Speed and cores](#speed-and-cores)).
On a Mac with an Intel processor pip leaves `numba` out, as there is no build of it
for them: install it from conda-forge, or run several times slower without it. xarray
2026.9 dropped zarr 2, which nisar_tools needs beside this package, so it is held below
that. The package works on points and meshes
and is eager throughout: it does not use dask, and it does not need a SAR
processing stack.

`h5py` reads GMT 6 `.grd` files, which are netCDF-4 (HDF5) files, in `read_grd`
and `LosGrid.from_grd`. Other `.grd` flavours are read through whichever xarray
backend is installed (`netcdf4`, `h5netcdf`, `scipy` or `rasterio`).

A model saved with either `zarr` version loads with the other.

## Optional dependencies

| Extra or package | What it enables |
|---|---|
| `[dev]` (`pytest`, `pytest-xdist`, `cutde`) | The test suite. `cutde` is an independent implementation of the triangular dislocation, used only as a cross-check; the tests that need it are skipped without it. |
| `[docs]` (`mkdocs-material`, `mkdocstrings[python]`) | Building this documentation. |

## Speed and cores

The triangular dislocation in a half-space, Okada's rectangle and the point sources
of the topography solution are compiled by [numba](https://numba.pydata.org) the
first time they run (a few seconds, once: the compiled code is cached for later
runs). The compiled code gives the same results as the numpy code it replaces, to
round-off, several times faster. numba tends to support a new Python some months
late: without it the package runs on numpy alone, and `SLIPSOLVE_NUMBA=0` asks for
that.

Independent work is spread over the cores: blocks of triangles and points in the
compiled kernels, the refinements and particles of the rectangle search, the
families of curved faults, and the noise fits of the tracks. BLAS is held to its
share meanwhile. The number of threads is `SLIPSOLVE_THREADS`, else
`OMP_NUM_THREADS`, else the cores the process may run on; a worker process
(`workers=`) uses one. The number changes how long a run takes, not what is
computed: results agree to round-off, though a sampler may then draw a different,
equivalent sample. Set `SLIPSOLVE_THREADS=1` to run on one core, for instance when
many inversions run side by side.

## Input data

Reading SAR products is not part of this package. A gridded LOS product is any
object with an xarray Dataset at `.ds` holding the displacement and the look
vectors (see [Observations](guide/observations.md#gridded-line-of-sight-products)).
`LosGrid` wraps a plain Dataset, and `LosGrid.from_grd` builds one from GMT `.grd`
grids. The LOS stacks of the companion package
[nisar_tools](https://github.com/eitanrapa/nisar_tools) can be passed directly.
