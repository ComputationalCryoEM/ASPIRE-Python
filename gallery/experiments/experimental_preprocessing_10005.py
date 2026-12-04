"""
Preprocessing Pipeline - Experimental Data EMPIAR 10005
=======================================================

This notebook introduces a selection of components corresponding to
using a `CentersCoordinateSource` in conjunction with CTF estimation
for real cryo-EM data.

Specifically this pipeline uses the EMPIAR 10005 TRPV1 summed frame
micrographs and particle coordinates available here:

https://www.ebi.ac.uk/empiar/EMPIAR-10005
"""

# %%
# Imports
# -------
# Import packages that will be used throughout this experiment.

import glob
import logging
import os
import re

import numpy as np

from aspire.ctf import estimate_ctf
from aspire.source import CentersCoordinateSource

logger = logging.getLogger(__name__)

# %%
# Parameters
# ---------------
#

# These parameters are taken from the published data.
PIXEL_SIZE = 1.2156
PRTCL_SIZE = 256

# Data location
root_data_dir = "10005/data/micrographs/summed_frames"
centers_dir = os.path.join(root_data_dir, "picked_coordinates/TRPV1_coords_35645")
# Build list of input files.
mrc_flist = glob.glob(os.path.join(root_data_dir, "*.mrc"))
centers_flist = glob.glob(os.path.join(centers_dir, "*.dat"))


# These are user configurable
DTYPE = np.float32
IMG_SIZE = 129  # Desired resolution for downsampled images


# %%
# CTF Estimation
# --------------
# This section demonstrates configuration and execution of CTF estimation using ASPIRE.
# The results are saved, and imported in a later stage.

ctf_result_dir = "./ctf_estimate_results_10005"


def ctf_globber(ctf_result_dir):
    return glob.glob(os.path.join(ctf_result_dir, "*.star"))


# Because CTF estimation may take some time, this code will skip
# re-running estimator if results already exist in the expected
# location and have the expected length.
# To force estimation, simply move them, or change ``ctf_result_dir`` above.
if not (
    os.path.exists(ctf_result_dir)
    and len(mrc_flist) == len(ctf_flist := ctf_globber(ctf_result_dir))
):
    # Most of these are default values, shown here for
    # convenience/reference, except `cs`, `amplitude_contrast`, and
    # `voltage`, which should correspond to the published dataset.
    estimate_ctf(
        data_folder=root_data_dir,
        pixel_size=PIXEL_SIZE,
        cs=2.0,
        amplitude_contrast=0.07,
        voltage=300,
        num_tapers=4,
        psd_size=1024,
        g_min=30,
        g_max=5,
        output_dir=ctf_result_dir,
        dtype=DTYPE,
        save_ctf_images=True,
        save_noise_images=True,
    )

    # Collect the resulting set of CTF estimation results.
    ctf_flist = ctf_globber(ctf_result_dir)


# %%
# Map Source Paths
# ----------------
# The following code handles organizing and mapping the MRC, centers,
# and CTF estimates into coherent lists for the
# `CentersCoordinateSource` to consume.  `CoordinateSource` classes
# generally expect an implicitly organized mapping of the input
# micrographs.  This code achieves that by using a helper function to
# parse out a unique and sortable identifier from the filenames.  This
# type of code may need to be customized for other datasets.


def extract_ids(paths, regex=r"stack_(\d{4})_"):
    """Return `{num_id: path,}` dict for every path matching the `regex`."""
    rx = re.compile(regex)

    res = {}
    for path in paths:
        m = rx.search(path)
        if m:
            res[m.group(1)] = path
    return res


# Convert each type of available data into dicts of {id:path...}
mrc_flist = extract_ids(mrc_flist)
centers_flist = extract_ids(centers_flist)
ctf_flist = extract_ids(ctf_flist)

# Define the set of ids where both the MRC and centers are provided.
# This handles the situation where no particles were chosen from some micrographs.
selected_ids = sorted(set(centers_flist.keys()) & set(mrc_flist.keys()))

# Every selected micrograph also requires a CTF estimate.  Missing
# estimates can occur when a previous CTF estimation run was
# interrupted or a poor CTF estimate was manually removed.  Skip
# those micrographs with a warning.
missing_ctf_ids = [i for i in selected_ids if i not in ctf_flist]
if missing_ctf_ids:
    logger.warning(
        f"Skipping {len(missing_ctf_ids)} micrographs without CTF estimates"
        f" in {ctf_result_dir}: {missing_ctf_ids}."
        " Remove or move that directory to re-run CTF estimation."
    )
    selected_ids = [i for i in selected_ids if i in ctf_flist]

# Loop over the `selected_ids` generating sorted lists of MRC, centers, and CTF input files.
selected_src_flist = []
selected_ctf_flist = []
for i in selected_ids:
    selected_src_flist.append((mrc_flist[i], centers_flist[i]))
    selected_ctf_flist.append(ctf_flist[i])

# %%
# Setup CentersCoordinateSource
# -----------------------------
# Besides correctly loading the source files, this dataset requires
# three additional customizations.
#
# The published data's centers were provided in a 3x bin coordinate
# system, so we use the `bin_multiplier=3` to remap them internally
# into the micrograph coordinate system.
#
# Additionally the published `.dat` files list the center coordinates
# in the last two columns as opposed to the default (first two).
# `xy_cols` is used to inform the source to parse alternative columns.
#
# Finally, the published Y coordinates are measured from the opposite
# edge of the micrograph to the RELION convention, so they are loaded
# with `flip_y_origin_coord=True`.

# Setup Source
src = CentersCoordinateSource(
    selected_src_flist,
    pixel_size=PIXEL_SIZE,
    particle_size=PRTCL_SIZE,
    bin_multiplier=3,
    xy_cols=(2, 3),
    flip_y_origin_coord=True,
).cache()

# Assign CTF estimates to src
# This file list order must match the src list in `CentersCoordinateSource`
src.import_aspire_ctf(selected_ctf_flist)

# %%
# Preprocessing
# -------------
# Execute the preprocessing stack, saving results

# Example preprocessing stack
legacy_src = src.phase_flip().cache()
legacy_src = legacy_src.crop_pad(src.L - 1).cache()
legacy_src = legacy_src.legacy_downsample(IMG_SIZE).cache()
legacy_src = legacy_src.legacy_normalize_background().cache()
legacy_src = legacy_src.legacy_whiten().cache()
legacy_src = legacy_src.invert_contrast().cache()
legacy_src.save(
    f"10005_legacy_preproc_{IMG_SIZE}.star", overwrite=True, save_mode="single"
)
