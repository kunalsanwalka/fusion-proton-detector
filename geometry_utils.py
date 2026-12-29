# -*- coding: utf-8 -*-
"""
Geometry helpers used by detector_instrument_function.py to check whether a
particle track hits the vessel wall, the collimator opening/detector plane,
or the plasma core.

through_the_core and hit_detector are vectorized over both timesteps and
particles: they take the whole batch of tracks from batch_particle_tracks and
evaluate the check for every track at once.
"""

import numpy as np


def hit_vessel(point):
    """
    This function tests if the particle has hit the vessel wall.

    Parameters
    ----------
    point : np.array
        Current position of the particle.
        Format- [x,y,z] in meters

    Returns
    -------
    bool
        Whether the particle has hit the detector.
        True- Particle has hit the vessel wall.
        False- Particle has not hit the vessel wall.
    """

    # Radial position
    radPos = np.sqrt(point[0]**2 + point[1]**2)

    # Radial boundary of the vessel
    if radPos >= 0.45:
        return True
    # Axial boundary of the vessel
    if abs(point[2]) >= 1.44:
        return True

    # Base case
    return False


def through_the_core(tracks, coreRad):
    """
    This function checks which particles went through the core of the plasma as
    defined by coreRad, i.e. entered the core and then left it again.

    Parameters
    ----------
    tracks : np.array
        Particle tracks. Shape- (N, 6, timesteps)
    coreRad : float
        Radius of the core [m].

    Returns
    -------
    throughTheCore : np.array
        Whether each particle went through the core. Shape- (N,)
    trackLens : np.array
        Number of timesteps upto (and including) the point of leaving the core.
        Shape- (N,)
        This is the full track for particles that did not go through the core.
    """

    numTimesteps = tracks.shape[2]

    # The last timestep is not checked
    radPos = np.sqrt(tracks[:, 0, :-1]**2 + tracks[:, 1, :-1]**2)

    # Has the particle entered the core at or before this timestep?
    enteredCore = np.logical_or.accumulate(radPos <= coreRad, axis=1)

    # Timesteps where the particle is back at or beyond coreRad after entering
    leftCore = enteredCore & (radPos >= coreRad)

    throughTheCore = np.any(leftCore, axis=1)
    trackLens = np.where(throughTheCore, np.argmax(leftCore, axis=1) + 1, numTimesteps)

    return throughTheCore, trackLens


def hit_detector(tracks, detPos, detNorm, detSize, trackLens=None, epsilonPlane=1e-6, epsilonLine=1e-4):
    """
    This function checks which particles hit the detector (or go through any
    other circular opening) before they hit the vessel wall.

    Parameters
    ----------
    tracks : np.array
        Particle tracks. Shape- (N, 6, timesteps)
    detPos : np.array
        Position of the center of the detector.
    detNorm : np.array
        Normal vector of the detector.
    detSize : float
        Size of the detector
    trackLens : np.array, optional
        Number of timesteps of each track to use. Shape- (N,)
        Default = None (use the full tracks)
    epsilonPlane : float, optional
        Tolerance for how parallel the segment can be to the plane before
        it's treated as non-intersecting. Default 1e-6.
    epsilonLine : float, optional
        Tolerance for how far the plane-intersection point can be from the
        segment before it's rejected. Default 1e-4.

    Returns
    -------
    detectorHit : np.array
        Whether each particle hit the detector. Shape- (N,)
    """

    numTracks, _, numTimesteps = tracks.shape

    if trackLens is None:
        trackLens = np.full(numTracks, numTimesteps)

    # (N, timesteps, 3)
    points = tracks[:, 0:3, :].transpose(0, 2, 1)

    # Segment j goes from point j to point j+1. It is only checked if it is
    # within the track and the particle has not hit the vessel wall by point j.
    radPos = np.sqrt(points[:, :-1, 0]**2 + points[:, :-1, 1]**2)
    vesselHit = (radPos >= 0.45) | (np.abs(points[:, :-1, 2]) >= 1.44)
    validSegment = ~np.logical_or.accumulate(vesselHit, axis=1)
    validSegment &= np.arange(numTimesteps - 1) < (trackLens[:, np.newaxis] - 1)

    # Flat list of every segment to check and the track it belongs to
    trackIdx, stepIdx = np.nonzero(validSegment)
    p0 = points[trackIdx, stepIdx]
    p1 = points[trackIdx, stepIdx + 1]

    with np.errstate(divide='ignore', invalid='ignore'):

        # Intersection of each segment with the detector plane
        u = p1 - p0
        dot = u @ detNorm
        validPlane = np.abs(dot) > epsilonPlane

        denom = np.where(validPlane, dot, 1.0)
        fac = -((p0 - detPos) @ detNorm) / denom
        intPoints = p0 + u * fac[:, np.newaxis]

        # Distance from the intersection point to the segment
        lineVec = p0 - p1
        pntVec = p0 - intPoints
        lineLen = np.linalg.norm(lineVec, axis=1)
        lineUnit = lineVec / lineLen[:, np.newaxis]
        pntVecScaled = pntVec / lineLen[:, np.newaxis]
        t = np.clip(np.einsum('ij,ij->i', lineUnit, pntVecScaled), 0.0, 1.0)
        nearest = lineVec * t[:, np.newaxis]
        onLine = np.linalg.norm(nearest - pntVec, axis=1) <= epsilonLine

    # Distance from the intersection point to the detector center
    detRad = np.sqrt(detSize / np.pi)
    onDetector = np.linalg.norm(intPoints - detPos, axis=1) <= detRad

    # A track hits the detector if any of its segments do
    detectorHit = np.zeros(numTracks, dtype=bool)
    detectorHit[trackIdx[validPlane & onLine & onDetector]] = True

    return detectorHit
