# -*- coding: utf-8 -*-
"""
Driver script for volume_weights.

Each `# %%` block below is a runnable cell (VSCode/Spyder/Jupyter) - run the
one you need instead of editing detector_instrument_function.py.
"""

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector_instrument_function import b_field_interpolation, volume_weights

# %% Plot the detector instrument function
# Used to generate and plot the detection probability (probability that a
# fusion proton born at a point reaches the detector) for a given magnetic
# equilibrium and detector geometry.
#
# This is useful for visualizing the response function and making sure it
# looks reasonable.

detPos = np.array([-0.257,  0.307,  0.5])
detPhi = (np.pi/180) * (280)
detRad = 0.5 # inches
detSize = (np.pi*detRad*detRad) / 1550 # m^2
bendRad = 0.7 # meters
tubeAng = 10 * np.pi/180 # radians

filenameEqdsk = '/home/sanwalka/synthetic_proton_detector/eqdsk/wham_hts_eqdsk_for_kunal'
b_field_interpolation(filenameEqdsk)

_, _ = volume_weights(detPos, detPhi, detSize, bendRad, tubeAng,
                      makeplot=True, savename='volume_weights_0.5m_10deg')
