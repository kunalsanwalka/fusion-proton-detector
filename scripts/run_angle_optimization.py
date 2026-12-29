# -*- coding: utf-8 -*-
"""
Driver script for detector_angle_optimization.

Each `# %%` block below is a runnable cell (VSCode/Spyder/Jupyter) - run the
one you need instead of editing detector_instrument_function.py.
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector_instrument_function import detector_angle_optimization, detector_array_angle_optimization

# %% Find the optimal angle for a given detector position

filenameEqdsk = '/home/sanwalka/synthetic_proton_detector/eqdsk/wham_hts_eqdsk_for_kunal'
# filenameEqdsk = '/mnt/n/whamdata/sanwalka/ips_runs/findGasBoxDensity/nneut_1e15_gb_1e18_NBI_800kW_ECH_0kW/simulation_results/9.000/components/eq__pleiades_3/eqdsk'

# Actual (XYZ) location of the detector
detPos = np.array([-25.905, -0.235, 42.6]) * 1e-2
detPos = np.array([0, -342.9, 232.8]) * 1e-3

# Positions from Pat V.
detPos = np.array([0, -301, 0]) * 1e-3

detRad = 0.5 # inches
detSize = (np.pi*detRad*detRad) / 1550

bendRad = 0.3

tubeAng = 10 * np.pi/180

optimalAngle = detector_angle_optimization(detPos, detSize, bendRad, tubeAng, filenameEqdsk, makeplot=True)

# %% Find the optimal angle for all of the detectors

filenameEqdsk = '/home/sanwalka/synthetic_proton_detector/eqdsk/wham_hts_eqdsk_for_kunal'
# filenameEqdsk = '/mnt/n/whamdata/sanwalka/ips_runs/findGasBoxDensity/nneut_1e15_gb_1e18_NBI_800kW_ECH_0kW/simulation_results/9.000/components/eq__pleiades_3/eqdsk'

# savename = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_5cm_spacing.npz'
# savename = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_5cm_spacing_whamr.npz'
# savename = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_5cm_spacing_whamhts.npz'
# savename = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_whamr_cdr.npz'

savename = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_whamhts_cdr.npz'

# Positions of the detectors for the SW 12in CF flange
# zDelta = 1.7 * 25.4 * 1e-3 # 1.7in apart
# zPosArr = -np.arange(0.323, 0.46, zDelta)
# xPos = 398 * 1e-3
# yPos = -12 * 1e-3

# Possible positions for the future array
zDelta = 0.04 # 4cm apart
zPosArr = 0.003 + np.arange(12)*zDelta # 12 detectors, 4cm apart, starting at 3mm from the midplane
xPos = 0 * 1e-3
yPos = -301 * 1e-3

detPosArr = np.array([[xPos, yPos, zPos] for zPos in zPosArr]) # meters

detRad = 0.5 # inches
detSize = (np.pi*detRad*detRad) / 1550

bendRad = 0.3

tubeAng = 10 * np.pi/180

# Runs every (detector, angle) pair in parallel
optimalAngleArr, scanAngleArr, scanImpactParamArr = detector_array_angle_optimization(detPosArr, detSize, bendRad, tubeAng, filenameEqdsk)

# Save the full detector geometry alongside the optimal angles so that anything
# loading this file uses the same geometry the angles were optimized for
np.savez(file = savename,
         zPosArr = zPosArr,
         optimalAngleArr = optimalAngleArr, # degrees
         detPosArr = detPosArr, # meters
         detSizeArr = np.full(len(zPosArr), detSize), # m^2
         bendRadArr = np.full(len(zPosArr), bendRad), # meters
         tubeAngArr = np.full(len(zPosArr), tubeAng), # radians
         scanAngleArr = np.tile(scanAngleArr, (len(zPosArr), 1)), # degrees, (nDet, nAngle)
         scanImpactParamArr = scanImpactParamArr) # meters, (nDet, nAngle)

# Print a table of the detector positions and their optimal angles
print(f'\n{"Det":>3}  {"x [m]":>8}  {"y [m]":>8}  {"z [m]":>8}  {"Angle [deg]":>11}')
print('-' * 46)
for i, (x, y, z) in enumerate(detPosArr):
    print(f'{i+1:>3}  {x:>8.4f}  {y:>8.4f}  {z:>8.4f}  {optimalAngleArr[i]:>11.1f}')

# Plot the angle scans (top) and the optimal angles (bottom), colored by z-position
cmap = plt.get_cmap('viridis')
norm = plt.Normalize(vmin=np.min(zPosArr), vmax=np.max(zPosArr))
zColors = cmap(norm(zPosArr))

fig, (axTop, axBot) = plt.subplots(2, 1, figsize=(12, 14), tight_layout=True)

for i in range(len(zPosArr)):
    axTop.plot(scanAngleArr, scanImpactParamArr[i], color=zColors[i], linewidth=3,
             label=f'{zPosArr[i]:.2f}')

axTop.set_title('Impact Parameter vs. Detector Angle')
axTop.set_xlabel('Detector angle [deg]')
axTop.set_ylabel('Impact Parameter [m]')
axTop.legend(title='Z Pos. [m]', loc=1, ncols=2)

axBot.plot(zPosArr, optimalAngleArr, color='black', linestyle='--', linewidth=2, zorder=1)
axBot.scatter(zPosArr, optimalAngleArr, s=200, c=zColors, edgecolors='black', zorder=2)

axBot.set_title('Optimal Angles for detectors')
axBot.set_xlabel('Z [m]')
axBot.set_ylabel('Angle [deg]')

plt.show()
