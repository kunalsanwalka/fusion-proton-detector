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
3. Combined misalignment: Randomly sample the 4D space of (x, y, z, phi) offsets
   within the given maximum errors, with all of the axes misaligned at once, and
   compare each sample to the base case (paired seeds). A quadratic response
   surface fitted to the samples splits the variance of the total response into
   the contribution of each axis, their interactions and the leftover noise.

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

# One thread per worker process (set before numpy is imported), so that the
# total number of cores used is the number of workers in run_seeded_tasks
for var in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[var] = '1'

import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from functools import partial
from itertools import combinations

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

    All of the launch positions and directions (generate_tracks_detector) come
    from np.random. Seeding makes each run reproducible, and lets misaligned runs reuse the same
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

    # Use at most half of the cores, since this is a shared machine
    numWorkers = max(1, min(cpu_count()//2, len(tasks)))

    print(f'Running {len(tasks)} detector responses on {numWorkers} of {cpu_count()} cores')

    worker = partial(seeded_detector_response, filenameReactivity=filenameReactivity)

    results = {}
    with Pool(numWorkers) as pool:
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

def combined_misaligned_geometry(detPosArr, detPhiArr, offsets):
    """
    Apply several offsets at once to every detector in the array.

    The shifts only move the positions and phi only changes the angles, so the
    order the offsets are applied in does not matter.

    Parameters
    ----------
    detPosArr : np.array
        Positions of the detectors. [m]
    detPhiArr : np.array
        Detector angles. [radians]
    offsets : dict
        Offset for each misalignment parameter, e.g. {'x': 2.1, 'phi': -0.4}.
        [mm] for x, y, z and [deg] for phi.

    Returns
    -------
    newDetPosArr : np.array
        Offset positions of the detectors. [m]
    newDetPhiArr : np.array
        Offset detector angles. [radians]
    """

    newDetPosArr, newDetPhiArr = detPosArr, detPhiArr
    for param, offset in offsets.items():
        newDetPosArr, newDetPhiArr = misaligned_geometry(newDetPosArr, newDetPhiArr, param, offset)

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

# =============================================================================
# 3. Combined misalignment (random samples of the 4D space, paired seeds)
# =============================================================================

def sample_misalignments(numSamples, maxErrors, sampling='lhs', sampleSeed=2):
    """
    Randomly sample the 4D space of misalignments, uniformly within
    [-maxError, +maxError] on each axis.

    Parameters
    ----------
    numSamples : int
        Number of samples.
    maxErrors : dict
        Maximum error for each misalignment parameter.
        Keys - 'x', 'y', 'z' [mm] and/or 'phi' [deg]
        A missing key (or 0) keeps that axis perfectly aligned.
        e.g. {'x': 5, 'y': 5, 'z': 5, 'phi': 1}
    sampling : str, optional
        'lhs' - Latin hypercube. Every axis is split into numSamples equal bins
                and each bin gets exactly one sample, so the samples cover each
                axis evenly even for a small number of samples.
        'uniform' - Independent uniform random samples.
        The default is 'lhs'.
    sampleSeed : int, optional
        Seed of the random samples. The default is 2.

    Returns
    -------
    sampleArr : np.array
        Offsets of each sample. [mm] or [deg]
        1st index - Sample number
        2nd index - Parameter, in the order of paramUnits (x, y, z, phi)
    maxErrArr : np.array
        Maximum error of each parameter, in the order of paramUnits. [mm] or [deg]
    """

    for param in maxErrors:
        if param not in paramUnits:
            raise ValueError(f'Unknown misalignment parameter {param}. Use one of {list(paramUnits)}.')

    maxErrArr = np.array([abs(float(maxErrors.get(param, 0))) for param in paramUnits])
    if np.all(maxErrArr == 0):
        raise ValueError('At least one of the maximum errors must be non-zero.')

    rng = np.random.default_rng(sampleSeed)
    numParams = len(paramUnits)

    # Samples in the unit hypercube [0, 1)
    if sampling == 'lhs':
        # Random permutation of the bins on each axis + a random position inside each bin
        binIdx = np.argsort(rng.random((numSamples, numParams)), axis=0)
        unitArr = (binIdx + rng.random((numSamples, numParams))) / numSamples
    elif sampling == 'uniform':
        unitArr = rng.random((numSamples, numParams))
    else:
        raise ValueError(f"Unknown sampling {sampling}. Use 'lhs' or 'uniform'.")

    sampleArr = (2*unitArr - 1) * maxErrArr

    return sampleArr, maxErrArr

def fit_response_surface(xNormArr, yArr, interactions=True):
    """
    Least-squares quadratic response surface
        y = c0 + sum_i a_i x_i + sum_i b_i x_i^2 [+ sum_{i<j} c_ij x_i x_j]
    with every x_i normalized to [-1, 1] (x_i = offset / maxError), so that the
    coefficients are the change at the maximum error on that axis.

    Parameters
    ----------
    xNormArr : np.array
        Normalized offsets, (sample, parameter).
    yArr : np.array
        Quantity to fit, (sample).
    interactions : bool, optional
        Include the cross terms x_i x_j. The default is True.

    Returns
    -------
    fit : dict
        const, lin (a_i), quad (b_i), inter (c_ij), pairs (i, j of each c_ij),
        residVar (variance of the residuals), r2 (coefficient of determination)
    """

    numSamples, numParams = xNormArr.shape
    pairs = list(combinations(range(numParams), 2)) if interactions else []

    cols = [np.ones(numSamples)]
    cols += [xNormArr[:, i] for i in range(numParams)]
    cols += [xNormArr[:, i]**2 for i in range(numParams)]
    cols += [xNormArr[:, i]*xNormArr[:, j] for i, j in pairs]
    designArr = np.column_stack(cols)

    coef = np.linalg.lstsq(designArr, yArr, rcond=None)[0]
    resid = yArr - designArr @ coef

    return {'const': coef[0],
            'lin': coef[1:1+numParams],
            'quad': coef[1+numParams:1+2*numParams],
            'inter': coef[1+2*numParams:],
            'pairs': pairs,
            'residVar': np.sum(resid**2) / (numSamples - designArr.shape[1]),
            'r2': 1 - np.sum(resid**2) / np.sum((yArr - np.mean(yArr))**2)}

def analyze_combined_misalignment(sampleArr, maxErrArr, relTotalChangeArr, makeplot=False, plotname=None):
    """
    Variance decomposition and plots of the change in the total response of the
    array for the combined misalignment samples.

    Variance decomposition-
    A quadratic response surface (see fit_response_surface) is fitted to the
    change in the total response. For offsets that are uniform and independent
    on each axis, the terms of the surface are uncorrelated, so the variance of
    the total response splits exactly into
        Axis i       : a_i^2/3 + 4 b_i^2/45  (first-order effect of that axis)
        Interactions : sum c_ij^2/9          (combined effect beyond the sum of the single axes)
        Residual     : variance not captured by the quadratic surface
    When there are at least 2 seed sets, the residual is split further into
    the Monte Carlo noise (spread across the seed sets) and the leftover
    higher-order effects.

    Parameters
    ----------
    sampleArr : np.array
        Offsets of each sample, (sample, parameter). [mm] or [deg]
    maxErrArr : np.array
        Maximum error of each parameter. [mm] or [deg]
    relTotalChangeArr : np.array
        Relative change in the total response of the array, (case, seed set).
        Case 0 is the base case and case k is sample k-1.
    makeplot : bool, optional
        Plot the samples and the variance decomposition. The default is False.
    plotname : str, optional
        Name of the plots (saved in plotDir). '_corner' and '_summary' are added
        before the extension. The default is None.

    Returns
    -------
    varFracs : dict
        Fraction of the variance of the total response from each source.
    """

    params = list(paramUnits)
    active = np.where(maxErrArr > 0)[0] # Parameters that are misaligned
    numActive = len(active)
    numSamples, numSeedSets = relTotalChangeArr.shape[0] - 1, relTotalChangeArr.shape[1]

    yArr = np.mean(relTotalChangeArr[1:], axis=1) # Mean over the seed sets, (sample)
    xNormArr = sampleArr[:, active] / maxErrArr[active]

    # Noise variance of the mean over the seed sets for a single sample
    if numSeedSets >= 2:
        noiseVar = np.mean(np.var(relTotalChangeArr[1:], axis=1, ddof=1)) / numSeedSets
    else:
        noiseVar = None

    # =========================================================================
    # Summary statistics
    # =========================================================================

    pctArr = np.percentile(yArr, [5, 50, 95])

    print(f'\nCombined misalignment ({numSamples} samples, {numSeedSets} seed set(s) each)')
    print('  Maximum errors: ' + ', '.join(f'{params[i]} = +/-{maxErrArr[i]:g} {paramUnits[params[i]]}' for i in active))
    print(f'  Array total dS/S: mean = {100*np.mean(yArr):+.2f} %, std = {100*np.std(yArr, ddof=1):.2f} %')
    print(f'                    5/50/95th percentiles = {100*pctArr[0]:+.2f} / {100*pctArr[1]:+.2f} / {100*pctArr[2]:+.2f} %')
    print(f'                    max |dS/S| = {100*np.max(np.abs(yArr)):.2f} %')
    if noiseVar is not None:
        print(f'  Monte Carlo noise of a single sample (std) = {100*np.sqrt(noiseVar):.2f} %')

    # =========================================================================
    # Response surface and variance decomposition
    # =========================================================================

    # Fit with the interactions only if there are at least 2 samples per coefficient
    numCoefFull = 1 + 2*numActive + numActive*(numActive-1)//2
    numCoefAdd = 1 + 2*numActive
    if numSamples >= 2*numCoefFull:
        interactions = True
    elif numSamples >= 2*numCoefAdd:
        interactions = False
        print(f'  Only {numSamples} samples: fitting without the interaction terms '
              f'(needs >= {2*numCoefFull} samples). Interactions are included in the residual.')
    else:
        interactions = None
        print(f'  Only {numSamples} samples: too few for the response surface (needs >= {2*numCoefAdd}).')

    fit = None
    varFracs = {}
    if interactions is not None:

        fit = fit_response_surface(xNormArr, yArr, interactions=interactions)
        fitAdd = fit_response_surface(xNormArr, yArr, interactions=False)

        mainVar = fit['lin']**2/3 + 4*fit['quad']**2/45
        interVar = np.sum(fit['inter']**2)/9
        residVar = fit['residVar']
        totalVar = np.sum(mainVar) + interVar + residVar

        for k, i in enumerate(active):
            varFracs[params[i]] = mainVar[k] / totalVar
        if interactions:
            varFracs['interactions'] = interVar / totalVar
        if noiseVar is not None:
            noiseFrac = min(noiseVar, residVar) / totalVar
            varFracs['MC noise'] = noiseFrac
            varFracs['higher order'] = residVar/totalVar - noiseFrac
        else:
            varFracs['residual'] = residVar / totalVar

        print(f'\n  Quadratic response surface (x normalized to the maximum error)')
        print(f'  R^2: additive (no interactions) = {fitAdd["r2"]:.3f}' +
              (f', with interactions = {fit["r2"]:.3f}' if interactions else ''))
        print(f'  {"Param":>8} {"Linear [%]":>12} {"Quad. [%]":>11} {"Var. frac. [%]":>16}')
        for k, i in enumerate(active):
            print(f'  {params[i]:>8} {100*fit["lin"][k]:>+12.2f} {100*fit["quad"][k]:>+11.2f} '
                  f'{100*varFracs[params[i]]:>16.1f}')
        for source in [s for s in varFracs if s not in params]:
            print(f'  {source:>32} {100*varFracs[source]:>8.1f}')
        if interactions:
            print(f'  Largest interactions (dS/S at both maximum errors) [%]: ' +
                  ', '.join(f'{params[active[i]]}-{params[active[j]]} = {100*c:+.2f}'
                            for c, (i, j) in sorted(zip(fit['inter'], fit['pairs']), key=lambda t: -abs(t[0]))[:3]))

    # =========================================================================
    # Plots
    # =========================================================================

    if makeplot:

        if plotname is not None:
            plotBase, plotExt = os.path.splitext(plotname)
            plotExt = plotExt or '.png'

        #### Corner plot
        # Diagonal - dS/S vs each axis, with the other axes misaligned at random.
        #            The spread around the line is the effect of the other axes + noise.
        # Lower    - Every pair of axes, colored by dS/S. Bands perpendicular to one
        #            axis mean only that axis matters, tilted bands mean both matter
        #            and a saddle/curved pattern means they interact.

        vLim = np.max(np.abs(100*yArr))
        norm = plt.Normalize(vmin=-vLim, vmax=vLim)
        cmap = plt.get_cmap('coolwarm')

        yPad = 0.05*(np.max(100*yArr) - np.min(100*yArr))
        yLimDiag = (np.min(100*yArr) - yPad, np.max(100*yArr) + yPad)

        fig, axs = plt.subplots(numActive, numActive, figsize=(6*numActive + 2, 6*numActive),
                                squeeze=False, constrained_layout=True)

        for row in range(numActive):
            for col in range(numActive):

                ax = axs[row, col]
                pRow, pCol = params[active[row]], params[active[col]]

                if col > row:
                    ax.axis('off')
                    continue

                if row == col:
                    ax.axhline(0, color='grey', linewidth=1)
                    ax.scatter(sampleArr[:, active[col]], 100*yArr, s=40, color='tab:blue', alpha=0.6,
                               edgecolors='none')

                    # Main effect of this axis, averaged over the other axes
                    if fit is not None:
                        uArr = np.linspace(-1, 1, 101)
                        others = np.arange(numActive) != col
                        mainEffect = (fit['const'] + np.sum(fit['quad'][others])/3
                                      + fit['lin'][col]*uArr + fit['quad'][col]*uArr**2)
                        ax.plot(uArr*maxErrArr[active[col]], 100*mainEffect, color='black', linewidth=2,
                                label='Fitted main effect' if row == 0 else None)

                    ax.set_ylim(yLimDiag)
                    ax.set_ylabel(r'$\Delta S_{tot} / S_{tot}$ [%]')
                else:
                    sc = ax.scatter(sampleArr[:, active[col]], sampleArr[:, active[row]], c=100*yArr,
                                    cmap=cmap, norm=norm, s=70, edgecolors='black', linewidths=0.3)
                    ax.set_ylim(-maxErrArr[active[row]], maxErrArr[active[row]])
                    if col == 0:
                        ax.set_ylabel(paramLabels[pRow])
                    else:
                        ax.set_yticklabels([])

                ax.set_xlim(-maxErrArr[active[col]], maxErrArr[active[col]])
                if row == numActive - 1:
                    ax.set_xlabel(paramLabels[pCol])
                else:
                    ax.set_xticklabels([])

        if fit is not None:
            axs[0, 0].legend(fontsize=14)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(sm, ax=axs[:, -1] if numActive > 1 else axs[0, 0], shrink=0.8)
        cbar.set_label(r'$\Delta S_{tot} / S_{tot}$ [%]')

        fig.suptitle(f'Combined array misalignment ({numSamples} samples)')

        if plotname is not None:
            plt.savefig(plotDir + plotBase + '_corner' + plotExt)

        plt.show()

        #### Summary: distribution of the total change + variance decomposition

        numPanels = 2 if varFracs else 1
        fig, axs = plt.subplots(1, numPanels, figsize=(12*numPanels, 9), tight_layout=True, squeeze=False)
        axs = axs[0]

        ax = axs[0]
        if noiseVar is not None:
            noiseStd = 100*np.sqrt(noiseVar)
            ax.axvspan(-noiseStd, noiseStd, color='grey', alpha=0.25, label=r'MC noise ($\pm 1\sigma$)')
        ax.hist(100*yArr, bins=max(10, int(np.sqrt(numSamples))), color='tab:blue', edgecolor='white')
        for pct, ls in zip(pctArr, ['--', '-', '--']):
            ax.axvline(100*pct, color='black', linestyle=ls, linewidth=2)
        ax.axvline(np.nan, color='black', linestyle='--', linewidth=2, label='5th / 95th percentile')
        ax.axvline(np.nan, color='black', linestyle='-', linewidth=2, label='Median')
        ax.set_xlabel(r'$\Delta S_{tot} / S_{tot}$ [%]')
        ax.set_ylabel('Number of samples')
        ax.set_title('Change in the total response')
        ax.legend(fontsize=14)

        if varFracs:
            ax = axs[1]
            sources = list(varFracs)
            fracs = 100*np.array([varFracs[s] for s in sources])
            colors = ['tab:blue' if s in params else 'tab:grey' for s in sources]
            labels = [paramLabels[s].split(' [')[0] if s in params else s.capitalize() for s in sources]
            yPos = np.arange(len(sources))[::-1]
            ax.barh(yPos, fracs, color=colors, height=0.6)
            for y, frac in zip(yPos, fracs):
                ax.text(frac + 1, y, f'{frac:.1f}%', va='center', fontsize=16)
            ax.set_yticks(yPos)
            ax.set_yticklabels(labels)
            ax.set_xlim(0, 115)
            ax.set_xlabel(r'Fraction of the variance of $\Delta S_{tot} / S_{tot}$ [%]')
            ax.set_title(f'Variance decomposition ($R^2$ = {fit["r2"]:.2f})')

        if plotname is not None:
            plt.savefig(plotDir + plotBase + '_summary' + plotExt)

        plt.show()

    return varFracs

def combined_misalignment_scan(filenameEqdsk, filenameReactivity, geometryFile, numSamples, maxErrors,
                               sampling='lhs', numSeedSets=1, baseSeed=1, sampleSeed=2,
                               makeplot=False, savename=None, plotname=None):
    """
    Misalign the whole array along all of the axes at once, at numSamples random
    points of the 4D (x, y, z, phi) space, and compare the predicted response to
    the base case.

    Every case (the base case and each sample) is run with the same numSeedSets
    sets of random seeds, and each sample is compared to the base case run with
    the same seeds (paired seeds), as in misalignment_scan.

    Since the noise is averaged out by the response surface fit over many
    samples, numSeedSets=1 is usually enough. Use numSeedSets >= 2 to also
    measure the noise of each sample and separate it from the higher-order
    effects in the variance decomposition.

    Parameters
    ----------
    filenameEqdsk : str
        Location of the eqdsk file.
    filenameReactivity : str
        Name of the file that stores the 2D fusion reactivity profile.
    geometryFile : str
        Location of the .npz with the detector geometry.
    numSamples : int
        Number of random samples of the 4D space.
        The total number of runs is (1 + numSamples) * numSeedSets * (number of detectors).
        At least 30 samples (4 axes) are needed to fit the interactions between the axes.
    maxErrors : dict
        Maximum error for each misalignment parameter. Each sample is drawn
        uniformly from [-maxError, +maxError] on every axis.
        Keys - 'x', 'y', 'z' [mm] and/or 'phi' [deg]
        A missing key (or 0) keeps that axis perfectly aligned.
        e.g. {'x': 5, 'y': 5, 'z': 5, 'phi': 1}
    sampling : str, optional
        'lhs' (Latin hypercube) or 'uniform'. See sample_misalignments. The default is 'lhs'.
    numSeedSets : int, optional
        Number of seed sets each case is run with. The default is 1.
    baseSeed : int, optional
        Seed used to generate the seed sets. The default is 1 (same seeds as misalignment_scan).
    sampleSeed : int, optional
        Seed of the random misalignment samples. The default is 2.
    makeplot : bool, optional
        Plot the results (see analyze_combined_misalignment). The default is False.
    savename : str, optional
        Name of the .npz (saved in dataDir) to store the results. The default is None.
    plotname : str, optional
        Name of the plots (saved in plotDir). The default is None.

    Returns
    -------
    sampleArr : np.array
        Offsets of each sample, (sample, parameter) with the parameters in the
        order x, y, z, phi. [mm] or [deg]
    responseArr : np.array
        Predicted response of each run. [counts/s]
        1st index - Case number (0 is the base case, k is sample k-1)
        2nd index - Seed set
        3rd index - Detector number
    """

    if numSeedSets < 1:
        raise ValueError('numSeedSets must be at least 1.')

    sampleArr, maxErrArr = sample_misalignments(numSamples, maxErrors, sampling=sampling, sampleSeed=sampleSeed)
    params = list(paramUnits)

    # Get the detector geometry
    detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr = load_detector_geometry(geometryFile)
    numDetectors = len(detPosArr)
    zPosArr = detPosArr[:, 2]

    # Create the magnetic field global variables (inherited by the forked workers)
    b_field_interpolation(filenameEqdsk)

    # The same seed sets are used for every case
    seeds = np.random.SeedSequence(baseSeed).generate_state(numSeedSets*numDetectors).reshape(numSeedSets, numDetectors)

    numCases = 1 + numSamples
    tasks = []
    for case in range(numCases):

        if case == 0:
            casePosArr, casePhiArr = detPosArr, detPhiArr
        else:
            offsets = {param: sampleArr[case-1, i] for i, param in enumerate(params) if maxErrArr[i] > 0}
            casePosArr, casePhiArr = combined_misaligned_geometry(detPosArr, detPhiArr, offsets)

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

    # Spread of each detector over the samples (mean over the seed sets first)
    relChangeMean = np.mean(relChangeArr[1:], axis=1) # (sample, detector)
    relShapeChangeMean = np.mean(relShapeChangeArr[1:], axis=1) # (sample, detector)

    print(f'\nCombined misalignment: change of each detector over the {numSamples} samples')
    print(f'{"Z [m]":>8} {"dS/S std [%]":>14} {"95th pct |dS/S| [%]":>21} {"df/f std [%]":>14} {"95th pct |df/f| [%]":>21}')
    for det in range(numDetectors):
        print(f'{zPosArr[det]:>8.3f} {100*np.std(relChangeMean[:, det], ddof=1):>14.2f} '
              f'{100*np.percentile(np.abs(relChangeMean[:, det]), 95):>21.2f} '
              f'{100*np.std(relShapeChangeMean[:, det], ddof=1):>14.2f} '
              f'{100*np.percentile(np.abs(relShapeChangeMean[:, det]), 95):>21.2f}')

    if savename is not None:
        np.savez(dataDir+savename,
                 zPosArr = zPosArr, # meters
                 params = np.array(params), # Order of the 2nd index of sampleArr
                 sampleArr = sampleArr, # mm or deg (see paramUnits), (sample, parameter)
                 maxErrArr = maxErrArr, # mm or deg, (parameter)
                 sampling = sampling,
                 sampleSeed = sampleSeed,
                 responseArr = responseArr, # counts/s, (case, seed set, detector), case 0 is the base case
                 relChangeArr = relChangeArr, # (case, seed set, detector)
                 relTotalChangeArr = relTotalChangeArr, # (case, seed set)
                 relShapeChangeArr = relShapeChangeArr, # (case, seed set, detector)
                 seeds = seeds, # (seed set, detector)
                 geometryFile = geometryFile,
                 filenameReactivity = filenameReactivity,
                 filenameEqdsk = filenameEqdsk)

    analyze_combined_misalignment(sampleArr, maxErrArr, relTotalChangeArr, makeplot=makeplot, plotname=plotname)

    return sampleArr, responseArr

if __name__ == '__main__':

    # Choose which steps to run
    runNoise = False         # 1. Monte Carlo noise of the base case
    runPairedCheck = False   # 2a. Check that paired seeds cancel the noise
    runScan = False         # 2b. Full misalignment scan
    runCombined = True     # 3. Combined misalignment (random samples of the 4D space)
    replotCombined = False  # 3. Re-analyze/re-plot a saved combined misalignment run without re-running it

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

    #### 3. Combined misalignment
    # (1 + numSamples) * numSeedSets * 8 detectors runs (808 runs for 100 samples and 1 seed set).
    # Every axis is drawn uniformly from [-maxError, +maxError]. Leave an axis out of maxErrors to keep it aligned.

    if runCombined:
        combined_misalignment_scan(filenameEqdsk, filenameReactivity, geometryFile,
                                   numSamples=100,
                                   maxErrors={'x': 10, # mm
                                              'y': 10, # mm
                                              'z': 10, # mm
                                              'phi': 2}, # deg
                                   sampling='lhs',
                                   numSeedSets=1,
                                   makeplot=True,
                                   savename='sensitivity_combined_misalignment_whamr_cdr.npz',
                                   plotname='sensitivity_combined_misalignment_whamr_cdr.png')

    if replotCombined:
        data = np.load(dataDir+'sensitivity_combined_misalignment_whamr_cdr.npz')
        analyze_combined_misalignment(data['sampleArr'], data['maxErrArr'], data['relTotalChangeArr'],
                                      makeplot=True,
                                      plotname='sensitivity_combined_misalignment_whamr_cdr.png')
