# -*- coding: utf-8 -*-
"""
Sensitivity analysis of the predicted detector response.

Question: What is the effect of a small misalignment on the predicted detector signal?

The array is assembled and installed as a unit, so every misalignment is applied
uniformly to all of the detectors (a rigid-body offset of the whole array).

Steps-
1. Monte Carlo noise: Repeat the base case (WHAM-R CDR geometry) with different
   random seeds and look at the spread in the predicted response of each detector.
2. Misalignment scan: Offset the whole array in x, y, z or phi and compare each
   run to a base case run that uses the same random seeds (paired seeds). The
   launches are drawn in the detector's own frame, so the paired runs launch the
   same particles and most of the Monte Carlo noise cancels in the difference.
   a. Paired-seed check: a single offset, to confirm that the noise cancels.
   b. Full scan over all of the parameters.

Misalignment parameters (lab frame, the detectors all sit at x=0, y<0)-
x   : Tangential shift. Moves every sightline sideways past the machine axis. [mm]
y   : Radial shift. Moves the array towards/away from the plasma. [mm]
z   : Axial shift. [mm]
phi : Rotation of the array about its own long axis. The detectors are collinear
      along z, so this changes every detector angle by the same amount with no
      change in position. [deg]

The base case uses the same files as run_detector_response.py.
"""

import os
import sys
import random

import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from functools import partial

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detector_instrument_function import absolute_detector_response, b_field_interpolation, load_detector_geometry

global plotDir, dataDir
plotDir = '/home/sanwalka/synthetic_proton_detector/plots/'
dataDir = '/home/sanwalka/synthetic_proton_detector/data/'

# =============================================================================
# Base case (same files as run_detector_response.py)
# =============================================================================

# Detector geometry (positions, angles, sizes, bend radii and tube angles) saved by run_angle_optimization.py
geometryFile = '/home/sanwalka/synthetic_proton_detector/data/optimal_angles_whamr_cdr.npz'

# 2D reactivity profile
filenameReactivity = 'predicted_reactivity_whamr_cdr.npz'

# eqdsk file
filenameEqdsk = '/mnt/n/whamdata/sanwalka/ips_runs/findGasBoxDensity/nneut_1e15_gb_1e18_NBI_800kW_ECH_0kW/simulation_results/9.000/components/eq__pleiades_3/eqdsk'

# Misalignment parameters, their units and plot labels
paramUnits = {'x': 'mm', 'y': 'mm', 'z': 'mm', 'phi': 'deg'}
paramLabels = {'x': r'$\Delta x$ (tangential) [mm]',
               'y': r'$\Delta y$ (radial) [mm]',
               'z': r'$\Delta z$ (axial) [mm]',
               'phi': r'$\Delta \phi$ [deg]'}

# =============================================================================
# Helper functions
# =============================================================================

def seeded_detector_response(task, filenameReactivity):
    """
    Calculate the response of a single detector with a fixed random seed.

    Both random number generators used by the particle launches are seeded-
    1. np.random (launch angles in generate_tracks_detector)
    2. random (launch positions on the detector surface from random_geometry_points)

    Seeding makes each run reproducible, and lets misaligned runs reuse the same
    random numbers as the base case so that the noise cancels in the difference.

    Parameters
    ----------
    task : tuple
        (key, seed, detPos, detPhi, detSize, bendRad, tubeAng)
        key is any label used to put the result back in place.
    filenameReactivity : str
        Name of the file that stores the 2D fusion reactivity profile.

    Returns
    -------
    key : tuple
        Same as the input key.
    detResponse : float
        Predicted rate of hits on the detector in counts/s.
    """

    key, seed, detPos, detPhi, detSize, bendRad, tubeAng = task

    np.random.seed(seed)
    random.seed(seed)

    detResponse = absolute_detector_response(filenameReactivity,
                                             detPos=detPos,
                                             detPhi=detPhi,
                                             detSize=detSize,
                                             bendRad=bendRad,
                                             tubeAng=tubeAng)

    return key, detResponse

def run_seeded_tasks(filenameReactivity, tasks):
    """
    Run every task (see seeded_detector_response) in parallel.

    b_field_interpolation must be called before this function so that the
    forked workers inherit the magnetic field global variables.

    Returns
    -------
    results : dict
        Detector response [counts/s] for each task key.
    """

    print(f'Running {len(tasks)} detector responses on {min(cpu_count(), len(tasks))} cores')

    worker = partial(seeded_detector_response, filenameReactivity=filenameReactivity)

    results = {}
    with Pool(min(cpu_count(), len(tasks))) as pool:
        for key, detResponse in pool.imap_unordered(worker, tasks):
            results[key] = detResponse

    return results

def misaligned_geometry(detPosArr, detPhiArr, param, offset):
    """
    Apply the same offset to every detector in the array.

    Parameters
    ----------
    detPosArr : np.array
        Positions of the detectors. [m]
    detPhiArr : np.array
        Detector angles. [radians]
    param : str
        'x', 'y', 'z' or 'phi'.
    offset : float
        Size of the offset. [mm] for x, y, z and [deg] for phi.

    Returns
    -------
    newDetPosArr : np.array
        Offset positions of the detectors. [m]
    newDetPhiArr : np.array
        Offset detector angles. [radians]
    """

    newDetPosArr = np.copy(detPosArr)
    newDetPhiArr = np.copy(detPhiArr)

    if param in ('x', 'y', 'z'):
        newDetPosArr[:, 'xyz'.index(param)] += offset * 1e-3
    elif param == 'phi':
        newDetPhiArr += offset * (np.pi/180)
    else:
        raise ValueError(f'Unknown misalignment parameter {param}. Use one of {list(paramUnits)}.')

    return newDetPosArr, newDetPhiArr

# =============================================================================
# 1. Monte Carlo noise
# =============================================================================

def monte_carlo_noise(filenameEqdsk, filenameReactivity, geometryFile, numRepeats=10, baseSeed=0,
                      makeplot=False, savename=None, plotname=None):
    """
    Repeat the base case detector response numRepeats times with different
    random seeds to quantify the Monte Carlo noise of the simulation.

    Parameters
    ----------
    filenameEqdsk : str
        Location of the eqdsk file.
    filenameReactivity : str
        Name of the file that stores the 2D fusion reactivity profile.
    geometryFile : str
        Location of the .npz with the detector geometry.
    numRepeats : int, optional
        Number of times to repeat the base case. The default is 10.
        The total number of runs is numRepeats * (number of detectors), all
        run in parallel.
    baseSeed : int, optional
        Seed used to generate the seed of each run. The default is 0.
    makeplot : bool, optional
        Plot the spread in the response of each detector. The default is False.
    savename : str, optional
        Name of the .npz (saved in dataDir) to store the results. The default is None.
    plotname : str, optional
        Name of the plot (saved in plotDir). The default is None.

    Returns
    -------
    zPosArr : np.array
        z-position of each detector. [m]
    responseArr : np.array
        Predicted response of each run. [counts/s]
        1st index - Repeat number
        2nd index - Detector number
    """

    # Get the detector geometry
    detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr = load_detector_geometry(geometryFile)
    numDetectors = len(detPosArr)
    zPosArr = detPosArr[:, 2]

    # Create the magnetic field global variables (inherited by the forked workers)
    b_field_interpolation(filenameEqdsk)

    # Independent seed for every (repeat, detector) pair
    seeds = np.random.SeedSequence(baseSeed).generate_state(numRepeats*numDetectors).reshape(numRepeats, numDetectors)
    tasks = [((rep, det), int(seeds[rep, det]),
              detPosArr[det], detPhiArr[det], detSizeArr[det], bendRadArr[det], tubeAngArr[det])
             for rep in range(numRepeats) for det in range(numDetectors)]

    # Run every (repeat, detector) pair in parallel
    results = run_seeded_tasks(filenameReactivity, tasks)

    responseArr = np.zeros(shape=(numRepeats, numDetectors))
    for (rep, det), detResponse in results.items():
        responseArr[rep, det] = detResponse

    # Statistics across the repeats
    meanArr = np.mean(responseArr, axis=0) # counts/s
    stdArr = np.std(responseArr, axis=0, ddof=1) # counts/s
    relStdArr = stdArr / meanArr # Fractional noise of a single run

    print('\nMonte Carlo noise of a single run')
    print(f'{"Z [m]":>8} {"Mean [counts/ms]":>18} {"Std [counts/ms]":>17} {"Rel. Std [%]":>14}')
    for i in range(numDetectors):
        print(f'{zPosArr[i]:>8.3f} {meanArr[i]/1e3:>18.4g} {stdArr[i]/1e3:>17.4g} {100*relStdArr[i]:>14.2f}')

    if savename is not None:
        np.savez(dataDir+savename,
                 zPosArr = zPosArr, # meters
                 responseArr = responseArr, # counts/s, (numRepeats, numDetectors)
                 meanArr = meanArr, # counts/s
                 stdArr = stdArr, # counts/s
                 relStdArr = relStdArr,
                 seeds = seeds,
                 geometryFile = geometryFile,
                 filenameReactivity = filenameReactivity,
                 filenameEqdsk = filenameEqdsk)

    if makeplot:

        fig, (axTop, axBot) = plt.subplots(2, 1, figsize=(12, 14), tight_layout=True)

        # Every run plotted at the true detector z-position
        for rep in range(numRepeats):
            axTop.scatter(zPosArr, responseArr[rep]/1e3, s=100, color='tab:blue', alpha=0.4,
                          label='Individual runs' if rep == 0 else None)

        axTop.errorbar(zPosArr, meanArr/1e3, yerr=stdArr/1e3, color='black', linewidth=2,
                       capsize=8, marker='o', markersize=10, label=r'Mean $\pm 1\sigma$')

        axTop.set_title(f'Monte Carlo noise ({numRepeats} runs)')
        axTop.set_xlabel('Z [m]')
        axTop.set_ylabel('Response [counts/ms]')
        axTop.set_ylim(0, None)
        axTop.legend()

        axBot.plot(zPosArr, 100*relStdArr, color='black', linestyle='--', linewidth=2, zorder=1)
        axBot.scatter(zPosArr, 100*relStdArr, s=200, color='tab:blue', edgecolors='black', zorder=2)

        axBot.set_title('Relative noise of a single run')
        axBot.set_xlabel('Z [m]')
        axBot.set_ylabel(r'$\sigma$ / Mean [%]')
        axBot.set_ylim(0, None)

        if plotname is not None:
            plt.savefig(plotDir+plotname)

        plt.show()

    return zPosArr, responseArr

# =============================================================================
# 2. Misalignment scan (paired seeds)
# =============================================================================

def misalignment_scan(filenameEqdsk, filenameReactivity, geometryFile, perturbations, numSeedSets=5, baseSeed=1,
                      makeplot=False, savename=None, plotname=None):
    """
    Offset the whole array by each of the given amounts and compare the
    predicted response to the base case.

    Every case (the base case and each offset) is run with the same numSeedSets
    sets of random seeds. Each misaligned run is compared to the base case run
    with the same seeds (paired seeds), and the spread of these paired
    differences across the seed sets gives the uncertainty.

    Three quantities are calculated for each case-
    1. Relative change in the response of each detector
       dS_i/S_i = S_i,misaligned / S_i,base - 1
    2. Relative change in the total response of the array
       dS_tot/S_tot
    3. Relative change in the profile shape, i.e. in each detector's fraction of the total
       f_i = S_i/S_tot, df_i/f_i = f_i,misaligned / f_i,base - 1
       To first order this is dS_i/S_i - dS_tot/S_tot.

    Parameters
    ----------
    filenameEqdsk : str
        Location of the eqdsk file.
    filenameReactivity : str
        Name of the file that stores the 2D fusion reactivity profile.
    geometryFile : str
        Location of the .npz with the detector geometry.
    perturbations : dict
        Offsets to apply for each misalignment parameter.
        Keys - 'x', 'y', 'z' [mm] and/or 'phi' [deg]
        Values - list of offsets (a 0 offset is skipped, since it is the base case)
        e.g. {'x': [-5, 5], 'phi': [-1, 1]}
    numSeedSets : int, optional
        Number of seed sets each case is run with (>= 2). The default is 5.
        The total number of runs is (1 + number of offsets) * numSeedSets * (number of detectors).
    baseSeed : int, optional
        Seed used to generate the seed sets. The default is 1.
    makeplot : bool, optional
        Plot the relative change vs. offset for each parameter. The default is False.
    savename : str, optional
        Name of the .npz (saved in dataDir) to store the results. The default is None.
    plotname : str, optional
        Name of the plot (saved in plotDir). The default is None.

    Returns
    -------
    caseParams : np.array
        Misalignment parameter of each case ('base' for the base case).
    caseOffsets : np.array
        Offset of each case. [mm] or [deg]
    responseArr : np.array
        Predicted response of each run. [counts/s]
        1st index - Case number (0 is the base case)
        2nd index - Seed set
        3rd index - Detector number
    """

    if numSeedSets < 2:
        raise ValueError('numSeedSets must be at least 2 to estimate the uncertainty.')

    # Get the detector geometry
    detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr = load_detector_geometry(geometryFile)
    numDetectors = len(detPosArr)
    zPosArr = detPosArr[:, 2]

    # List of cases, starting with the base case
    caseParams = ['base']
    caseOffsets = [0.0]
    for param, offsets in perturbations.items():
        if param not in paramUnits:
            raise ValueError(f'Unknown misalignment parameter {param}. Use one of {list(paramUnits)}.')
        for offset in offsets:
            if offset != 0:
                caseParams.append(param)
                caseOffsets.append(float(offset))
    caseParams = np.array(caseParams)
    caseOffsets = np.array(caseOffsets)
    numCases = len(caseParams)

    # Create the magnetic field global variables (inherited by the forked workers)
    b_field_interpolation(filenameEqdsk)

    # The same seed sets are used for every case
    seeds = np.random.SeedSequence(baseSeed).generate_state(numSeedSets*numDetectors).reshape(numSeedSets, numDetectors)

    tasks = []
    for case in range(numCases):

        if caseParams[case] == 'base':
            casePosArr, casePhiArr = detPosArr, detPhiArr
        else:
            casePosArr, casePhiArr = misaligned_geometry(detPosArr, detPhiArr, caseParams[case], caseOffsets[case])

        for seedSet in range(numSeedSets):
            for det in range(numDetectors):
                tasks.append(((case, seedSet, det), int(seeds[seedSet, det]),
                              casePosArr[det], casePhiArr[det], detSizeArr[det], bendRadArr[det], tubeAngArr[det]))

    # Run everything in parallel
    results = run_seeded_tasks(filenameReactivity, tasks)

    responseArr = np.zeros(shape=(numCases, numSeedSets, numDetectors))
    for (case, seedSet, det), detResponse in results.items():
        responseArr[case, seedSet, det] = detResponse

    # =========================================================================
    # Paired differences with respect to the base case (same seeds)
    # =========================================================================

    # 1. Each detector (case, seed set, detector)
    relChangeArr = responseArr / responseArr[0] - 1

    # 2. Array total (case, seed set)
    totalArr = np.sum(responseArr, axis=2)
    relTotalChangeArr = totalArr / totalArr[0] - 1

    # 3. Profile shape (case, seed set, detector)
    shapeArr = responseArr / totalArr[:, :, None]
    relShapeChangeArr = shapeArr / shapeArr[0] - 1

    # Mean over the seed sets and its standard error
    sqrtN = np.sqrt(numSeedSets)
    relChangeMean = np.mean(relChangeArr, axis=1)
    relChangeErr = np.std(relChangeArr, axis=1, ddof=1) / sqrtN
    relTotalChangeMean = np.mean(relTotalChangeArr, axis=1)
    relTotalChangeErr = np.std(relTotalChangeArr, axis=1, ddof=1) / sqrtN
    relShapeChangeMean = np.mean(relShapeChangeArr, axis=1)
    relShapeChangeErr = np.std(relShapeChangeArr, axis=1, ddof=1) / sqrtN

    # Noise of a single run without pairing (spread of the base case across the seed sets)
    unpairedRelStd = np.std(responseArr[0], axis=0, ddof=1) / np.mean(responseArr[0], axis=0)
    # Noise of a single paired difference
    pairedRelStd = np.std(relChangeArr, axis=1, ddof=1)

    # =========================================================================
    # Print the results
    # =========================================================================

    print(f'\nBase case noise of a single run without paired seeds ({numSeedSets} seed sets)')
    print(f'{"Z [m]":>8} {"Mean [counts/ms]":>18} {"Rel. Std [%]":>14}')
    for det in range(numDetectors):
        print(f'{zPosArr[det]:>8.3f} {np.mean(responseArr[0, :, det])/1e3:>18.4g} {100*unpairedRelStd[det]:>14.2f}')

    for case in range(1, numCases):

        # Noise of a paired difference relative to two independent runs (sqrt(2) * unpaired)
        cancellation = np.mean(pairedRelStd[case] / (np.sqrt(2)*unpairedRelStd))

        print(f'\nd{caseParams[case]} = {caseOffsets[case]:+g} {paramUnits[caseParams[case]]}')
        print(f'  Array total: dS/S = {100*relTotalChangeMean[case]:+.2f} +/- {100*relTotalChangeErr[case]:.2f} %')
        print(f'  Paired noise / unpaired noise = {cancellation:.2f}')
        print(f'{"Z [m]":>8} {"dS/S [%]":>10} {"+/- [%]":>9} {"df/f (shape) [%]":>18} {"+/- [%]":>9} {"Paired std [%]":>16}')
        for det in range(numDetectors):
            print(f'{zPosArr[det]:>8.3f} {100*relChangeMean[case, det]:>+10.2f} {100*relChangeErr[case, det]:>9.2f} '
                  f'{100*relShapeChangeMean[case, det]:>+18.2f} {100*relShapeChangeErr[case, det]:>9.2f} '
                  f'{100*pairedRelStd[case, det]:>16.2f}')

    if savename is not None:
        np.savez(dataDir+savename,
                 zPosArr = zPosArr, # meters
                 caseParams = caseParams,
                 caseOffsets = caseOffsets, # mm or deg (see paramUnits)
                 responseArr = responseArr, # counts/s, (case, seed set, detector)
                 relChangeArr = relChangeArr, # (case, seed set, detector)
                 relTotalChangeArr = relTotalChangeArr, # (case, seed set)
                 relShapeChangeArr = relShapeChangeArr, # (case, seed set, detector)
                 unpairedRelStd = unpairedRelStd, # (detector)
                 pairedRelStd = pairedRelStd, # (case, detector)
                 seeds = seeds, # (seed set, detector)
                 geometryFile = geometryFile,
                 filenameReactivity = filenameReactivity,
                 filenameEqdsk = filenameEqdsk)

    if makeplot:

        params = list(dict.fromkeys(caseParams[1:])) # Unique, in the order given
        numParams = len(params)

        # Colors based on the z-position of each detector
        cmap = plt.get_cmap('viridis')
        norm = plt.Normalize(vmin=np.min(zPosArr), vmax=np.max(zPosArr))
        zColors = cmap(norm(zPosArr))

        fig, axs = plt.subplots(numParams, 1, figsize=(12, 7*numParams), tight_layout=True, squeeze=False)
        axs = axs[:, 0]

        for ax, param in zip(axs, params):

            # Cases for this parameter plus the base case (0 offset), sorted by offset
            caseIdx = np.concatenate(([0], np.where(caseParams == param)[0]))
            caseIdx = caseIdx[np.argsort(caseOffsets[caseIdx])]
            offsets = caseOffsets[caseIdx]

            ax.axhline(0, color='grey', linewidth=1)

            for det in range(numDetectors):
                ax.errorbar(offsets, 100*relChangeMean[caseIdx, det], yerr=100*relChangeErr[caseIdx, det],
                            color=zColors[det], linewidth=2, marker='o', markersize=8, capsize=5,
                            label=f'{zPosArr[det]:.2f}')

            ax.errorbar(offsets, 100*relTotalChangeMean[caseIdx], yerr=100*relTotalChangeErr[caseIdx],
                        color='black', linestyle='--', linewidth=3, marker='s', markersize=10, capsize=5,
                        label='Total')

            ax.set_xlabel(paramLabels[param])
            ax.set_ylabel(r'$\Delta S / S$ [%]')

        axs[0].set_title(f'Array misalignment (mean $\\pm$ s.e. over {numSeedSets} paired seed sets)')
        axs[0].legend(title='Z Pos. [m]', fontsize=14, title_fontsize=16)

        if plotname is not None:
            plt.savefig(plotDir+plotname)

        plt.show()

    return caseParams, caseOffsets, responseArr

if __name__ == '__main__':

    # Choose which steps to run
    runNoise = False        # 1. Monte Carlo noise of the base case (done)
    runPairedCheck = True   # 2a. Check that paired seeds cancel the noise
    runScan = False         # 2b. Full misalignment scan

    #### 1. Monte Carlo noise of the base case

    if runNoise:
        zPosArr, responseArr = monte_carlo_noise(filenameEqdsk, filenameReactivity, geometryFile,
                                                 numRepeats=10,
                                                 makeplot=True,
                                                 savename='sensitivity_mc_noise_whamr_cdr.npz',
                                                 plotname='sensitivity_mc_noise_whamr_cdr.png')

    #### 2a. Paired-seed check
    # A single offset with 5 seed sets (2 cases * 5 seed sets * 8 detectors = 80 runs).
    # 'Paired noise / unpaired noise' should be well below 1 if the noise cancels.

    if runPairedCheck:
        misalignment_scan(filenameEqdsk, filenameReactivity, geometryFile,
                          perturbations={'x': [5]},
                          numSeedSets=5,
                          makeplot=True,
                          savename='sensitivity_paired_check_whamr_cdr.npz',
                          plotname='sensitivity_paired_check_whamr_cdr.png')

    #### 2b. Full misalignment scan
    # 25 cases * numSeedSets * 8 detectors runs (600 runs for 3 seed sets).
    # Choose numSeedSets based on the paired noise from 2a.

    if runScan:
        misalignment_scan(filenameEqdsk, filenameReactivity, geometryFile,
                          perturbations={'x': [-10, -8, -5, 5, 8, 10], # mm
                                         'y': [-10, -8, -5, 5, 8, 10], # mm
                                         'z': [-10, -8, -5, 5, 8, 10], # mm
                                         'phi': [-2, -1, -0.5, 0.5, 1, 2]}, # deg
                          numSeedSets=3,
                          makeplot=True,
                          savename='sensitivity_misalignment_scan_whamr_cdr.npz',
                          plotname='sensitivity_misalignment_scan_whamr_cdr.png')
