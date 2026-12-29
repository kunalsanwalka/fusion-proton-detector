# -*- coding: utf-8 -*-
"""
Created on Wed Jan 21 17:03:48 2026

@author: kunal

This code generates a predicted fusion proton detector response.

It takes as input- 
1. 2D fusion reactivity profile
2. Detector geometry and collimation
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import subprocess
import tempfile
import csv
import time
import pickle
import itertools
import numpy as np
import scipy as sc
import scipy.constants as const
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from multiprocessing import Pool, cpu_count
from functools import partial

from geometry_utils import hit_detector, through_the_core

plt.rcParams.update({'font.size': 22})
plt.switch_backend('TkAgg')

global plotDir, reactivityDir
plotDir = '/home/sanwalka/synthetic_proton_detector/plots/'
reactivityDir = '/home/sanwalka/synthetic_proton_detector/reactivity/'

# eqdsk (path, modification time, size) currently loaded by b_field_interpolation
loadedEqdsk = None

def charge_to_mass_ratio(species):
    """
    This function calculates the charge to mass ratio for a given species.
    
    Available Species (Code)
    1.  Hydrogen (H)
    2.  Deuterium (D)
    3.  Tritium (T)
    4.  Helium-3 (He3)
    5.  Helium-4 (He4)
    6.  TR Hydrogen (tH)
    7.  TR Deuterium (tD)
    8.  TR Tritium (tT)
    9.  TR Helium-3 (tHe3)
    10. TR Helium-4 (tHe4)
    
    The ones labelled as time reveral (TR) have the opposite charge. This is so
    we can track their orbits backwards in time while using the same
    integrating functions.

    Parameters
    ----------
    species : string
        Species code.

    Returns
    -------
    qm : float
        Charge to mass ratio (C/kg).
    """
    
    #Initialize
    qm=0
    
    if species=='H':
        qm=const.e/const.m_p
    elif species=='D':
        qm=const.e/(const.m_n+const.m_p)
    elif species=='T':
        qm=const.e/(2*const.m_n+const.m_p)
    elif species=='He3':
        qm=2*const.e/(const.m_n+2*const.m_p)
    elif species=='He4':
        qm=2*const.e/(2*const.m_n+2*const.m_p)
    elif species=='tH':
        qm=-const.e/const.m_p
    elif species=='tD':
        qm=-const.e/(const.m_n+const.m_p)
    elif species=='tT':
        qm=-const.e/(2*const.m_n+const.m_p)
    elif species=='tHe3':
        qm=-2*const.e/(const.m_n+2*const.m_p)
    elif species=='tHe4':
        qm=-2*const.e/(2*const.m_n+2*const.m_p)
    
    return qm

def particle_mass(species):
    """
    This function calculates the mass of the particle for a given species.
    
    Available Species (Code)
    1.  Hydrogen (H)
    2.  Deuterium (D)
    3.  Tritium (T)
    4.  Helium-3 (He3)
    5.  Helium-4 (He4)
    6.  TR Hydrogen (tH)
    7.  TR Deuterium (tD)
    8.  TR Tritium (tT)
    9.  TR Helium-3 (tHe3)
    10. TR Helium-4 (tHe4)
    
    The ones labelled at time reversal (TR) are used for orbit tracking
    backwards in time. The mass does not change in this case.

    Parameters
    ----------
    species : string
        Species code.

    Returns
    -------
    m : float
        Mass of the species (in kg).
    """
    
    #Initalize
    m=0
    
    if species=='H' or species=='tH':
        m=const.m_p
    elif species=='D' or species=='tD':
        m=const.m_n+const.m_p
    elif species=='T' or species=='tT':
        m=2*const.m_n+const.m_p
    elif species=='He3' or species=='tHe3':
        m=const.m_n+2*const.m_p
    elif species=='He4' or species=='tHe4':
        m=2*const.m_n+2*const.m_p
    
    return m

def fusion_energy(species):
    """
    This function calculates the energy of the fusion product.
    
    H,T and He3 assume they are products of DD fusion.
    He4 assume it is a product of DT fusion.
    
    Available Species (Code)
    1.  Hydrogen (H)
    2.  Tritium (T)
    3.  Helium-3 (He3)
    4.  Helium-4 (He4)
    5.  TR Hydrogen (tH)
    6.  TR Tritium (tT)
    7.  TR Helium-3 (tHe3)
    8.  TR Helium-4 (tHe4)
    
    The ones labelled at time reversal (TR) are used for orbit tracking
    backwards in time. The energy does not change in this case.
    
    All values are taken from- https://en.wikipedia.org/wiki/Nuclear_fusion

    Parameters
    ----------
    species : string
        Species code.

    Returns
    -------
    energy : float
        Energy of the species (in eV).
    """
    
    #Initalize
    energy=0
    
    if species=='H' or species=='tH':
        energy=3.02e6
    elif species=='T' or species=='tT':
        energy=1.01e6
    elif species=='He3' or species=='tHe3':
        energy=0.82e6
    elif species=='He4' or species=='tHe4':
        energy=3.52e6
    
    return energy

def initialize_particle(energy,theta,phi=0,species='D'):
    """
    This function converts energy and the angles to the cartesian components
    of the velocity vector.

    Parameters
    ----------
    energy : float
        Energy of the particle (eV).
    theta : float
        Angle with the z-axis (radians).
    phi : float, optional
        Angle with the x-axis (radians).
        The default is 0.
    species : string, optional
        Species code. 
        The default is 'D'.

    Returns
    -------
    velArr : np.array
        Initial velocty of the particle in cartesian coordinates (m/s).
    """
    
    #Convert energy to Joules
    eJ=energy*const.e
    
    #Mass of the particle
    m=particle_mass(species)
        
    #Magnitude of the velocity
    velMag=np.sqrt(2*eJ/m)
    
    #Cartesian conponents of each velocity
    vx=velMag*np.sin(theta)*np.cos(phi)
    vy=velMag*np.sin(theta)*np.sin(phi)
    vz=velMag*np.cos(theta)
    
    velArr=np.array([vx,vy,vz])
    
    return velArr

def batch_particle_tracks(xIniArr, energy, thetaArr, phiArr, species='H',
                          timesteps=50, steplength=1e-9):
    """
    This function tracks the motion of a whole batch of particles through the
    magnetic field at once, given their initial positions and velocities.

    This is the vectorized form of single_particle_track: instead of a
    Python loop calling the B-field interpolators once per particle per
    timestep, it steps every particle together and calls the interpolators
    once per timestep for the whole batch (via grid=False evaluation). The
    physics (relativistic Boris pusher, constant gamma) is identical to
    single_particle_track, just batched — trajectories match it bit-for-bit.

    Parameters
    ----------
    xIniArr : np.array
        Initial positions of the particles.
        Shape- (N, 3)
    energy : float
        Energy of the particles (eV). Shared across the batch.
    thetaArr : np.array
        Angle with the z-axis for each particle (radians). Shape- (N,)
    phiArr : np.array
        Angle with the x-axis for each particle (radians). Shape- (N,)
    species : string, optional
        Species code.
        The default is 'H'.
    timesteps : int
        Number of timesteps.
    steplength : float
        Size of each timestep (seconds)

    Returns
    -------
    stateVecs : np.array
        State vector as a function of time for every particle.
        Shape- (N, 6, timesteps), stacking [x,y,z,vx,vy,vz] per particle -
        the same layout as np.array([single_particle_track(...), ...]).
    """

    xIniArr = np.asarray(xIniArr, dtype=float)
    thetaArr = np.asarray(thetaArr, dtype=float)
    phiArr = np.asarray(phiArr, dtype=float)
    numParticles = xIniArr.shape[0]

    # Initial velocity of every particle in cartesian coordinates
    vIniArr = initialize_particle(energy, thetaArr, phi=phiArr, species=species).T

    # Gamma is constant per particle: Lorentz force does no work in a pure magnetic field
    speed = np.linalg.norm(vIniArr, axis=1)
    gamma = 1.0 / np.sqrt(1.0 - (speed**2 / const.c**2))

    # Effective charge-to-mass ratio (relativistic), per particle
    qm_gamma = charge_to_mass_ratio(species) / gamma

    # Pre-allocate output arrays (time-major for cheap per-step writes)
    positions  = np.empty((timesteps, numParticles, 3))
    velocities = np.empty((timesteps, numParticles, 3))

    x = xIniArr.copy()
    v = vIniArr.copy()

    positions[0]  = x
    velocities[0] = v

    dt = steplength
    half_qm_gamma_dt = 0.5 * qm_gamma * dt  # (N,)

    # Particles still inside the interpolation domain
    active = np.ones(numParticles, dtype=bool)

    for i in range(1, timesteps):

        r = np.sqrt(x[:, 0]**2 + x[:, 1]**2)
        z = x[:, 2]

        # Outside interpolation domain — particle has left the machine.
        # Freeze its position and zero its velocity from here on, exactly
        # like the per-particle break in single_particle_track.
        newlyOut = active & ((r > 0.45) | (np.abs(z) > 1.0))
        if np.any(newlyOut):
            v[newlyOut] = 0.0
            active = active & ~newlyOut

        if np.any(active):

            Br = BrInterpolator(z, r, grid=False)
            Bz = BzInterpolator(z, r, grid=False)

            with np.errstate(divide='ignore', invalid='ignore'):
                inv_r = np.where(r > 0.0, 1.0 / r, 0.0)
            Bx = Br * x[:, 0] * inv_r
            By = Br * x[:, 1] * inv_r

            # Boris rotation step (no electric field)
            tx = half_qm_gamma_dt * Bx
            ty = half_qm_gamma_dt * By
            tz = half_qm_gamma_dt * Bz
            t_dot = tx*tx + ty*ty + tz*tz
            sx = 2.0 * tx / (1.0 + t_dot)
            sy = 2.0 * ty / (1.0 + t_dot)
            sz = 2.0 * tz / (1.0 + t_dot)

            # v' = v + v × t
            vpx = v[:, 0] + v[:, 1]*tz - v[:, 2]*ty
            vpy = v[:, 1] + v[:, 2]*tx - v[:, 0]*tz
            vpz = v[:, 2] + v[:, 0]*ty - v[:, 1]*tx

            # v_new = v + v' × s
            vNew = np.empty_like(v)
            vNew[:, 0] = v[:, 0] + vpy*sz - vpz*sy
            vNew[:, 1] = v[:, 1] + vpz*sx - vpx*sz
            vNew[:, 2] = v[:, 2] + vpx*sy - vpy*sx

            xNew = x + vNew * dt

            v[active] = vNew[active]
            x[active] = xNew[active]

        positions[i]  = x
        velocities[i] = v

        if not np.any(active):
            positions[i+1:]  = x[np.newaxis, :, :]
            velocities[i+1:] = v[np.newaxis, :, :]
            break

    # (timesteps, N, 3) -> (N, 3, timesteps), then stack pos/vel -> (N, 6, timesteps)
    return np.concatenate([positions.transpose(1, 2, 0), velocities.transpose(1, 2, 0)], axis=1)

def single_particle_track(xIni, energy, theta, phi=0, species='H',
                          timesteps=50, steplength=1e-9):
    """
    This function tracks the motion of the particle through the magnetic field
    as a function of the inital position and velocity.

    Convenience wrapper around batch_particle_tracks for a single particle -
    see that function for the actual (relativistic Boris pusher) integration.

    Parameters
    ----------
    xIni : np.array
        Initial position of the particle.
        Shape- xIni=[x0,y0,z0]
    energy : float
        Energy of the particle (eV).
    theta : float
        Angle with the z-axis (radians).
    phi : float, optional
        Angle with the x-axis (radians).
        The default is 0.
    species : string, optional
        Species code.
        The default is 'H'.
    timesteps : int
        Number of timesteps.
    steplength : float
        Size of each timestep (seconds)

    Returns
    -------
    stateVec : np.array
        State vector as a function of time (positions and velocities).
        Shape- posArr[0]=x(t)
               posArr[1]=y(t)
               posArr[2]=z(t)
               posArr[3]=vx(t)
               posArr[4]=vy(t)
               posArr[5]=vz(t)
    """

    stateVecs = batch_particle_tracks(np.asarray([xIni]), energy,
                                      np.asarray([theta]), np.asarray([phi]),
                                      species=species, timesteps=timesteps,
                                      steplength=steplength)

    return stateVecs[0]

def generate_tracks_detector(detPos, detSize, detTheta, detPhi,
                             filenameEqdsk = '',
                             acceptAng = np.pi/4,
                             species = 'H',
                             numLaunchPos = 10,
                             numLaunchesPerPos = 10,
                             makeplot = False,
                             saveplot = False):
    """
    This function generates the fusion proton particle tracks for a given eqdsk
    output and a given detector position.

    Particles are launched backwards in time from numLaunchPos random points
    on the detector face, with numLaunchesPerPos random directions per point.
    - Launch points are uniformly distributed over the (circular) detector face.
    - Launch directions are within acceptAng of the detector normal and are
      distributed as cos(angle to the normal) per unit solid angle, which is
      the distribution of an isotropic flux crossing the detector face.
    Every launched particle therefore carries the same etendue-
        detSize * pi * sin(acceptAng)^2 / (numLaunchPos * numLaunchesPerPos)

    Parameters
    ----------
    detPos : np.array
        Position of the center of the detector.
    detSize : float
        Size of the detector in m^3. Assume circular shape.
    detTheta : float
        Angle with respect to the z axis (0 is radially outwards in cylindrical
                                          geometry)
    detPhi : float
        Angle with respect to the x axis
    filenameEqdsk : string
        Name of the eqdsk output file. Only used when plotting.
    acceptAng : float
        Half-angle of the cone (around the detector normal) that particles
        are launched into. [radians]
        The default is 45 degrees.
    species : string, optional
        Fusion product species. 
        The default is 'H'.
        This function applies the time reversal automatically.
    numLaunchPos : int, optional
        Number of launch positions from the detector.
        The default is 10.
    numLaunchesPerPos : int, optional
        Number of particles launched per launch position.
        The default is 10.
    makeplot : boolean, optional
        Make a plot of the data.
    saveplot : boolean, optional
        Save the plot.

    Returns
    -------
    particleTracks : np.array
        Data on the state vector for each fusion proton.
    """
    
    startTime = time.time()

    # Initial energy
    energy = fusion_energy(species)
    
    # Apply time reversal to the particle
    species = 't' + species
    
    # Normal vector of the detector
    detNorm = np.array([np.sin(detTheta)*np.cos(detPhi),
                        np.sin(detTheta)*np.sin(detPhi),
                        np.cos(detTheta)])

    # Two unit vectors spanning the detector face
    faceVec1 = np.array([-np.sin(detPhi), np.cos(detPhi), 0])
    faceVec2 = np.cross(detNorm, faceVec1)

    # Launch points uniformly distributed over the detector face
    detRad = np.sqrt(detSize/np.pi)
    launchRad = detRad * np.sqrt(np.random.uniform(0, 1, numLaunchPos))
    launchAng = np.random.uniform(0, 2*np.pi, numLaunchPos)
    planePoints = (detPos[np.newaxis, :]
                   + (launchRad*np.cos(launchAng))[:, np.newaxis] * faceVec1
                   + (launchRad*np.sin(launchAng))[:, np.newaxis] * faceVec2)

    # Launch directions, cosine-weighted within acceptAng of the detector normal
    numLaunches = numLaunchPos*numLaunchesPerPos
    offNormalAng = np.arcsin(np.sqrt(np.random.uniform(0, 1, numLaunches)) * np.sin(acceptAng))
    aroundNormalAng = np.random.uniform(0, 2*np.pi, numLaunches)
    launchDirs = (np.cos(offNormalAng)[:, np.newaxis] * detNorm
                  + (np.sin(offNormalAng)*np.cos(aroundNormalAng))[:, np.newaxis] * faceVec1
                  + (np.sin(offNormalAng)*np.sin(aroundNormalAng))[:, np.newaxis] * faceVec2)

    # Launch theta (angle with the z-axis) and phi (angle with the x-axis)
    thetaLaunchArr = np.arccos(np.clip(launchDirs[:, 2], -1, 1))
    phiLaunchArr = np.arctan2(launchDirs[:, 1], launchDirs[:, 0])

    # Launch position for every particle: numLaunchesPerPos particles per detector point
    xIniArr = np.repeat(planePoints, numLaunchesPerPos, axis=0)

    setupTime = time.time()
    # print('Time taken to set up track generation- '+str(setupTime-startTime)+' seconds')

    # Track every particle at once (vectorized Boris pusher)
    particleTracks = batch_particle_tracks(xIniArr, energy, thetaLaunchArr, phiLaunchArr, species=species)
    
    if makeplot==True:
        
        # eqdsk mesh arrays
        if filenameEqdsk != '':
            Rmesh,Zmesh,eqdsk_psi=eqTools.flux_surfaces(filename=filenameEqdsk)
        else:
            print('Cannot make plot, eqdsk filename not provided')
            return particleTracks
        
        #Create the plot
        fig=plt.figure(figsize=(21,8))
        ax=fig.add_subplot(111)
        
        #Plot the poloidal flux
        #Plot levels
        levels=np.linspace(0,psilim,40)
        
        pltobj=ax.contour(Zmesh,Rmesh,eqdsk_psi,levels=levels)
        pltobj=ax.contour(Zmesh,-Rmesh,eqdsk_psi,levels=levels)
        cbar=fig.colorbar(pltobj)
        cbar.set_label(r'$\Psi_B$ [$T \cdot m^2$]')
        
        #Plot each ray
        for i in range(len(particleTracks)):
            
            ax.plot(particleTracks[i][2],particleTracks[i][0],color='red')
            
            #Plot the end points
            #Only add label to 1 track
            if i==1:
                ax.scatter(particleTracks[i][2][-1],particleTracks[i][0][-1],zorder=5,color='blue',label='End Point')
            else:
                ax.scatter(particleTracks[i][2][-1],particleTracks[i][0][-1],zorder=5,color='blue')
            #Plot the start points
            #Only add label to 1 track
            if i==1:
                ax.scatter(particleTracks[i][2][0],particleTracks[i][0][0],s=75,zorder=5,color='black',label='Start Point')
            else:
                ax.scatter(particleTracks[i][2][0],particleTracks[i][0][0],s=75,zorder=5,color='black')
                
        #Plot the detector
        if type(detPos)!=int:
            
            #Detector normal
            ax.quiver(detPos[2],detPos[0],detNorm[2],detNorm[0],width=3e-3,zorder=10)
            # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
            
            #Detector boundary
            #100 points on a unit circle in the xy-plane
            detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
            #Scale unit circle to detector size
            detPosArr*=np.sqrt(detSize/np.pi)
            #Initialize the rotation
            rotObj=R.from_euler('ZYX',[detPhi,detTheta,0])
            #Apply the rotation to each point
            rotArr=[]
            for i in range(len(detPosArr[0])):
                rotArr.append(rotObj.apply(detPosArr[:,i]))
            rotArr=np.array(rotArr)
            #Move to the detector location
            rotArr+=detPos
            #Plot the detector boundary
            ax.plot(rotArr[:,2],rotArr[:,0],label='Detector',linewidth=6,zorder=10)
        
        ax.set_xlabel('Z [m]')
        ax.set_ylabel('X [m]')
        
        ax.set_xlim(np.min(Zmesh),np.max(Zmesh))
        ax.set_ylim(-np.max(Rmesh),np.max(Rmesh))
        
        ax.legend()
        ax.grid(True)
        
        if saveplot==True:
                
                #Generate the savename of the plot
                #Get the name of the .nc file
                ncName=filenameEqdsk.split('/')[-1]
                #Remove the .nc part
                ncName=ncName[0:-3]
                savename=ncName+'_launch_from_detector.png'
                
                plt.savefig(plotDest+savename,bbox_inches='tight')
        
        plt.show()
    
    endTime = time.time()
    # print('Time taken to generate tracks in generate_tracks_detector '+str(endTime-startTime)+' seconds')

    return particleTracks

def collimator_opening(detPos, detPhi, bendRad, tubeAng):
    """
    Position and normal vector of the opening of the bent collimating tube.

    Parameters
    ----------
    detPos : np.array
        Position of the center of the detector. [m]
    detPhi : float
        Angle the detector makes with the x-axis in the XY plane. [radians]
    bendRad : float
        Bend radius of the collimating tube. [m]
    tubeAng : float
        Angle subtended by the collimating tube. [radians]

    Returns
    -------
    openPos : np.array
        Position of the center of the opening. [m]
    openNorm : np.array
        Normal vector of the opening.
    """

    # Length of chord from tube opening to detector (law of cosines)
    chordLen = bendRad * np.sqrt(2*(1-np.cos(tubeAng)))

    # Net angle of the opening wrt the x-axis
    netAng = detPhi + tubeAng

    openNorm = np.array([np.cos(netAng), np.sin(netAng), 0])
    openPos = detPos + chordLen*openNorm

    return openPos, openNorm

def generate_tracks_aperture(detPos, detPhi, detSize, bendRad, tubeAng,
                             species='H', numLaunchPos=20, numLaunchesPerPos=20,
                             makeplot=False, saveplot=False, savename=None):
    """
    This function calculates the particle tracks that hit the detector and pass
    through the given aperture geometry.
    
    Essentially, this function is the same as generate_tracks_detector but with
    the added filtering of removing anything that doesn't pass through the
    specified aperture.
    
    The aperture geometry that is specified here is of the 'bent pipe' variety
    as that is the simplest to model and manufacture and gives good spatial
    localization for the detector.

    Parameters
    ----------
    detPos : np.array
        Position of the center of the detector.
        [x, y, z]
    detPhi : float
        Angle the detector makes with the x-axis in the XY plane. [radians]
    detSize : float
        Size of the detector (assume circular shape). [m^2]
    bendRad : float
        Bend radius of the collimating tube. [m]
    tubeAng : float
        Angle subtended by the collimating tube. [radians]
    species : string
        Name of the fusion product species.
        Default = 'H'
        This function applies the time reversal automatically.
    numLaunchPos : int
        Number of launch positions from the detector surface.
        Default = 20
    numLaunchPerPos : int
        Number of particles launch per launch position.
        Default = 20
    makeplot : boolean, optional
        Make a plot of the data.
    saveplot : boolean, optional
        Save the plot.
    savename : string, optional
        Name of the .pkl file to save the (x,y) of the particle tracks that pass through the aperture.
        Default = None (does not save).

    Returns
    -------
    openingTracks : list
        All the state vectors for the fusion products that hit the detector and
        make it through the aperture.
        1st index- Track number
    """
    
    # =============================================================================
    # Calculate the position/orientation of the tube opening
    # =============================================================================

    # Theta (angle wrt z axis)  ***DO NOT CHANGE***
    detTheta = (np.pi/180) * 90 # radians

    # Normal vector of the detector
    detNorm = np.array([np.sin(detTheta)*np.cos(detPhi),
                        np.sin(detTheta)*np.sin(detPhi),
                        np.cos(detTheta)])

    # Position and normal vector of the opening
    adjustedPos, openNorm = collimator_opening(detPos, detPhi, bendRad, tubeAng)

    # =============================================================================
    # Generate the particle tracks
    # =============================================================================

    # Particle species
    species='H'

    # Get the particle tracks
    startTime = time.time()

    particleTracks=generate_tracks_detector(detPos, detSize, detTheta, detPhi,
                                            species=species, acceptAng=(np.pi/180)*15,
                                            numLaunchPos=numLaunchPos, numLaunchesPerPos=numLaunchesPerPos)
    
    generationTime = time.time()
    # print('Time taken to generate tracks- '+str(generationTime-startTime)+' seconds')

    # =============================================================================
    # Analysis
    # =============================================================================

    #Radius of the core
    coreRad=0.1 #meters

    # Tracks that go through the core, and their length upto leaving the core
    throughTheCore, trackLens = through_the_core(particleTracks, coreRad)
    coreTracks = particleTracks[throughTheCore]
    trackLens = trackLens[throughTheCore]

    # Tracks that also go through the opening
    throughOpening = hit_detector(coreTracks, adjustedPos, openNorm, detSize, trackLens=trackLens)

    # Tracks that go through the opening, upto the point of leaving the core
    openingTracks = [coreTracks[i][:, :trackLens[i]] for i in np.flatnonzero(throughOpening)]

    # Save the (x,z) of the tracks that go through the opening
    if savename != None:

        # Get the (x,z) of the tracks that go through the opening
        xzTracks = []
        for track in openingTracks:
            xzTracks.append([track[0], track[1]])
        
        # Save the (x,z) of the tracks that go through the opening
        with open(savename, 'wb') as f:
            pickle.dump(xzTracks, f)

    # =============================================================================
    # Plotting
    # =============================================================================
    
    if makeplot == True:
        
        plt.rcParams.update({'font.size': 32})

        # Relative sizes of each plot
        relSize = dict(width_ratios=[1.5,1],height_ratios=[1,1])

        detectorLoc = detPos
        detectorVec = detNorm
        detectorArea = detSize

        fig, axs = plt.subplot_mosaic([['upper left','right'],['lower left','right']],
                                      gridspec_kw = relSize,
                                      figsize=(28,11),
                                      constrained_layout = True)

        # Go over each subplot
        for label,ax in axs.items():
            
            # XZ plot
            if label == 'lower left':
                 
                # Plot each ray
                if len(openingTracks) != 0:
                    for i in range(len(openingTracks)):
                        
                        ax.plot(openingTracks[i][2],openingTracks[i][0],color='red')
                    
                        #Plot the endpoints
                        #Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][2][-1],openingTracks[i][0][-1],zorder=5,color='blue',label='End Point')
                        else:
                            ax.scatter(openingTracks[i][2][-1],openingTracks[i][0][-1],zorder=5,color='blue')
                        #Plot the startpoints
                        #Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][2][0],openingTracks[i][0][0],s=75,zorder=5,color='black',label='Start Point')
                        else:
                            ax.scatter(openingTracks[i][2][0],openingTracks[i][0][0],s=75,zorder=5,color='black')
                
                #Plot the poloidal flux
                #Plot levels
                levels=np.linspace(0,psilim,40)
                
                pltobj=ax.contour(Zmesh,Rmesh,eqdsk_psi,levels=levels)
                pltobj=ax.contour(Zmesh,-Rmesh,eqdsk_psi,levels=levels)
                
                #Plot the detector
                if type(detectorLoc)!=int:
                    
                    #Detector normal
                    ax.quiver(detectorLoc[2],detectorLoc[0],detectorVec[2],detectorVec[0],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(detectorVec[2])
                    phi=np.arctan2(detectorVec[1],detectorVec[0])
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=detectorLoc
                    #Plot the detector boundary
                    ax.plot(rotArr[:,2],rotArr[:,0],label='Detector',linewidth=6,zorder=10)
                    
                #Plot the tube opening
                if type(adjustedPos)!=int:
                    
                    #Detector normal
                    ax.quiver(adjustedPos[2],adjustedPos[0],openNorm[2],openNorm[0],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(openNorm[2])
                    phi=np.arctan2(openNorm[1],openNorm[0])
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=adjustedPos
                    #Plot the detector boundary
                    ax.plot(rotArr[:,2],rotArr[:,0],label='Opening',linewidth=6,zorder=10)
                
                #Axes labels
                ax.set_xlabel('Z [m]')
                ax.set_ylabel('X [m]')
                
                #Subplot title
                ax.set_title('XZ Plane')
                
                # #Zoom into the area with particle tracks
                # if len(openingTracks)!=0:
                #     #x points of each track
                #     xVals=[openingTracks[i][0][:] for i in range(0,len(openingTracks))]                
                #     #Pad array with nan values
                #     xVals=pad_array(xVals)
                #     xMax=np.nanmax(xVals)
                #     xMin=np.nanmin(xVals)
                #     #z points of each track
                #     zVals=[openingTracks[i][2][:] for i in range(0,len(openingTracks))]
                #     #Pad array with nan values
                #     zVals=pad_array(zVals)
                #     zMax=np.nanmax(zVals)
                #     zMin=np.nanmin(zVals)
                    
                #     ax.set_xlim(zMin-0.25,zMax+0.25)
                #     ax.set_ylim(xMin-0.05,xMax+0.05)
                
                ax.set_ylim(-0.3,0.3)
                ax.set_xlim(-0.8,0.8)
                
                # ax.legend()
                ax.grid(True)

            #YZ plot
            if label=='upper left':
                
                #Plot each ray
                if len(openingTracks)!=0:
                    for i in range(len(openingTracks)):
                        
                        ax.plot(openingTracks[i][2],openingTracks[i][1],color='red')
                    
                        #Plot the endpoints
                        #Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][2][-1],openingTracks[i][1][-1],zorder=5,color='blue',label='End Point')
                        else:
                            ax.scatter(openingTracks[i][2][-1],openingTracks[i][1][-1],zorder=5,color='blue')
                        #Plot the startpoints
                        #Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][2][0],openingTracks[i][1][0],s=75,zorder=5,color='black',label='Start Point')
                        else:
                            ax.scatter(openingTracks[i][2][0],openingTracks[i][1][0],s=75,zorder=5,color='black')
                
                #Plot the poloidal flux
                #Plot levels
                levels=np.linspace(0,psilim,40)
                
                pltobj=ax.contour(Zmesh,Rmesh,eqdsk_psi,levels=levels)
                pltobj=ax.contour(Zmesh,-Rmesh,eqdsk_psi,levels=levels)
                
                #Plot the detector
                if type(detectorLoc)!=int:
                    
                    #Detector normal
                    ax.quiver(detectorLoc[2],detectorLoc[1],detectorVec[2],detectorVec[1],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(detectorVec[2])
                    phi=np.arctan2(detectorVec[1],detectorVec[0])
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=detectorLoc
                    #Plot the detector boundary
                    ax.plot(rotArr[:,2],rotArr[:,1],label='Detector',linewidth=6,zorder=10)
                    
                #Plot the tube opening
                if type(adjustedPos)!=int:
                    
                    #Detector normal
                    ax.quiver(adjustedPos[2],adjustedPos[1],openNorm[2],openNorm[1],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(openNorm[2])
                    phi=np.arctan2(openNorm[1],openNorm[0])            
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=adjustedPos
                    #Plot the detector boundary
                    ax.plot(rotArr[:,2],rotArr[:,1],label='Opening',linewidth=6,zorder=10)
                
                ax.set_xlabel('Z [m]')
                ax.set_ylabel('Y [m]')
                
                #Subplot title
                ax.set_title('YZ Plane')
                
                # #Zoom into the area with particle tracks
                # if len(openingTracks)!=0:
                #     #x points of each track
                #     xVals=[openingTracks[i][1][:] for i in range(0,len(openingTracks))]                
                #     #Pad array with nan values
                #     xVals=pad_array(xVals)
                #     xMax=np.nanmax(xVals)
                #     xMin=np.nanmin(xVals)
                #     #z points of each track
                #     zVals=[openingTracks[i][2][:] for i in range(0,len(openingTracks))]
                #     #Pad array with nan values
                #     zVals=pad_array(zVals)
                #     zMax=np.nanmax(zVals)
                #     zMin=np.nanmin(zVals)
                    
                #     ax.set_xlim(zMin-0.25,zMax+0.25)
                #     ax.set_ylim(xMin-0.05,xMax+0.05)
                
                ax.set_ylim(-0.3,0.3)
                ax.set_xlim(-0.8,0.8)
                
                # ax.legend()
                ax.grid(True)

            # XY plot
            if label == 'right':
                
                # Plot each ray
                if len(openingTracks) != 0:
                    for i in range(len(openingTracks)):
                        
                        ax.plot(openingTracks[i][0], openingTracks[i][1], color='red')
                    
                        # Plot the endpoints
                        # Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][0][-1], openingTracks[i][1][-1], zorder=5,color='blue',label='End Point')
                        else:
                            ax.scatter(openingTracks[i][0][-1],openingTracks[i][1][-1],zorder=5,color='blue')
                        # Plot the startpoints
                        # Only add label to 1 track
                        if i==1:
                            ax.scatter(openingTracks[i][0][0],openingTracks[i][1][0],s=75,zorder=5,color='black',label='Start Point')
                        else:
                            ax.scatter(openingTracks[i][0][0],openingTracks[i][1][0],s=75,zorder=5,color='black')
                
                # Plot the r=10cm circle
                # Create the circle object
                circ=plt.Circle((0,0),  # Center
                          0.1,          # Radius in m
                          color='g',    # Color
                          linewidth=5,  # Line width
                          fill=False)   # Only make an outline
                # Add to the plot
                ax.add_patch(circ)
                
                # Plot the detector
                if type(detectorLoc)!=int:
                    
                    # Detector normal
                    ax.quiver(detectorLoc[0],detectorLoc[1],-detectorVec[0],detectorVec[1],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(detectorVec[2])
                    phi=np.arctan2(detectorVec[1],detectorVec[0])
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=detectorLoc
                    #Plot the detector boundary
                    ax.plot(rotArr[:,0],rotArr[:,1],label='Detector',linewidth=6,zorder=10)
                    
                #Plot the tube opening
                if type(adjustedPos)!=int:
                    
                    #Detector normal
                    ax.quiver(adjustedPos[0],adjustedPos[1],-openNorm[0],openNorm[1],width=3e-3,zorder=10)
                    # ax.quiverkey(detNormalObj,0.9,0.9,1,label='Detector Normal',labelpos='E')
                    
                    #Detector boundary
                    #100 points on a unit circle in the xy-plane
                    detPosArr=np.array([np.cos(np.linspace(0,2*np.pi,100)),np.sin(np.linspace(0,2*np.pi,100)),np.zeros(100)])
                    #Scale unit circle to detector size
                    detPosArr*=np.sqrt(detectorArea/np.pi)
                    #Angles by which to rotate this circle based on the detector normal
                    theta=np.arccos(openNorm[2])
                    phi=np.arctan2(openNorm[1],openNorm[0])
                    #Initialize the rotation
                    rotObj=R.from_euler('ZYX',[phi,theta,0])
                    #Apply the rotation to each point
                    rotArr=[]
                    for i in range(len(detPosArr[0])):
                        rotArr.append(rotObj.apply(detPosArr[:,i]))
                    rotArr=np.array(rotArr)
                    #Move to the detector location
                    rotArr+=adjustedPos
                    #Plot the detector boundary
                    ax.plot(rotArr[:,0],rotArr[:,1],label='Opening',linewidth=6,zorder=10)
                
                ax.set_xlabel('X [m]')
                ax.set_ylabel('Y [m]')
                
                #Subplot title
                ax.set_title('XY Plane')
                
                #Zoom in to make plots clearer
                ax.set_xlim(0.4,-0.4)
                ax.set_ylim(-0.4,0.4)
                
                ax.legend()
                ax.grid(True)
                
            #Plot title
            fig.suptitle(r'$\phi$='+str(int(detPhi*180/np.pi))+r'$^{\circ}$'+
                         r'; Bend Radius= '+str(bendRad)+'m; Tube Section= '+str(int(tubeAng*180/np.pi))+r'$^{\circ}$')

        # =============================================================================
        # Save the plot
        # =============================================================================
        if saveplot == True:

            # Get the name of the eqdsk file
            ncName = filenameEqdsk.split('/')[-1]
    
            # Generate the savename
            savename = ncName+'_proton_detector_r_'+str(int(detPos[0]*100))+'cm_z_'+str(int(detPos[2]*100))+'cm_theta_'+str(int(detTheta*180/np.pi))+'deg_phi_'+str(int(detPhi*180/np.pi))+'deg_with_collimator.png'
    
            print(savename)
            plt.savefig('/home/sanwalka/synthetic_proton_detector/plots/' + savename + '.png', 
                        bbox_inches='tight')

            plt.close()
        
        elif saveplot == False:
            
            plt.show()
    
    endTime = time.time()
    # print('Time taken to analyze and plot tracks- '+str(endTime-generationTime)+' seconds')

    return openingTracks

def _deposit_path_lengths(tracks, volumeWeights, gridMin, gridSpacing, gridShape):
    """
    Deposits the path length of every step of every track onto the nodes of a
    regular 3D grid with trilinear (cloud-in-cell) weights.

    sum(volumeWeights * eps) is then the line integral, along every track, of
    eps trilinearly interpolated between the grid nodes. Since the weights
    vary smoothly with the track position, there are no jumps when a track
    moves by less than a grid cell.

    Parameters
    ----------
    tracks : np.array
        Particle tracks. Shape- (numTracks, 6, numTimesteps)
    volumeWeights : np.array
        Flattened (C-order over (x, y, z)) grid that the path lengths are added to. [m]
        Modified in place.
    gridMin : np.array
        Coordinates of the first grid node. [m]
    gridSpacing : np.array
        Grid spacing in x, y and z. [m]
    gridShape : tuple
        Number of grid nodes in x, y and z.
    """

    positions = np.transpose(tracks[:, :3, :], (0, 2, 1)) # (numTracks, numTimesteps, 3)
    steps = np.diff(positions, axis=1)
    stepStart = positions[:, :-1].reshape(-1, 3)
    steps = steps.reshape(-1, 3)
    stepLen = np.linalg.norm(steps, axis=1)

    # Split each step into sub-steps shorter than a grid cell
    numSub = max(1, int(np.ceil(np.max(stepLen, initial=0) / np.min(gridSpacing))))

    shapeArr = np.array(gridShape)

    for sub in range(numSub):

        points = stepStart + ((sub + 0.5)/numSub) * steps
        gridCoord = (points - gridMin) / gridSpacing
        lowIdx = np.floor(gridCoord).astype(int)
        frac = gridCoord - lowIdx

        # Skip frozen steps (particle left the machine) and points outside the grid
        valid = (stepLen > 0) & np.all((lowIdx >= 0) & (lowIdx < shapeArr - 1), axis=1)
        lowIdx = lowIdx[valid]
        frac = frac[valid]
        subLen = stepLen[valid] / numSub

        # Add to the 8 surrounding grid nodes
        for corner in itertools.product((0, 1), repeat=3):
            corner = np.array(corner)
            weights = np.prod(np.where(corner == 1, frac, 1 - frac), axis=1)
            linIdx = np.ravel_multi_index((lowIdx + corner).T, gridShape)
            volumeWeights += np.bincount(linIdx, weights=subLen*weights, minlength=volumeWeights.size)

    return

def volume_weights(detPos, detPhi, detSize, bendRad, tubeAng,
                   numLaunches=40000, launchesPerBatch=2000, acceptAng=(np.pi/180)*40,
                   cellSize=1e-2, zSpacing=2e-2, gridRad=0.2, gridLen=1.0,
                   makeplot=False, savename=None):
    """
    This function calculates the instrument function of a detector, i.e. how
    much each point in the plasma contributes to the detector count rate.

    Fusion protons are born isotropically, so the count rate of the detector is
        C = 1/(4 pi) * int_A dA int dOmega cos(alpha) int_track eps ds
    i.e. the line integral of the fusion proton emissivity eps [1/(m^3 s)]
    along every trajectory that reaches the detector through the collimator,
    weighted by the etendue (alpha is the angle to the detector normal).

    This is calculated with backward Monte Carlo. numLaunches particles are
    launched backwards in time from the detector face (see
    generate_tracks_detector), each carrying the same etendue
        detSize * pi * sin(acceptAng)^2 / numLaunches
    Particles that do not pass through the collimator opening contribute
    nothing. The path length of every particle that does is deposited onto a
    3D grid (see _deposit_path_lengths), so that
        C = sum(volumeWeights * eps)
    with eps evaluated at the grid points.

    volumeWeights / (grid cell volume) is the probability that a proton born
    at that point reaches the detector.

    acceptAng must be large enough that every direction which passes through
    the collimator is launched (~30 degrees for a 10 degree, 0.3 m bend
    radius tube).

    Parameters
    ----------
    detPos : np.array
        Position of the center of the detector.
        [x, y, z]
    detPhi : float
        Angle the detector makes with the x-axis in the XY plane. [radians]
    detSize : float
        Size of the detector (assume circular shape). [m^2]
    bendRad : float
        Bend radius of the collimating tube. [m]
    tubeAng : float
        Angle subtended by the collimating tube. [radians]
    numLaunches : int, optional
        Number of particles launched from the detector. The default is 40000.
    launchesPerBatch : int, optional
        Number of particles tracked at once. The default is 2000.
    acceptAng : float, optional
        Half-angle of the launch cone around the detector normal. [radians]
        The default is 40 degrees.
    cellSize : float, optional
        Grid spacing in x and y. [m] The default is 1e-2.
    zSpacing : float, optional
        Grid spacing in z. [m] The default is 2e-2.
    gridRad : float, optional
        The grid spans -gridRad to gridRad in x and y. [m] The default is 0.2.
        Must cover the plasma.
    gridLen : float, optional
        The grid spans -gridLen to gridLen in z. [m] The default is 1.0.
    makeplot : boolean, optional
        Plot the detection probability in the XY plane closest to the detector. Default is False.
    savename : string, optional
        Save the data that is being plotted. Default is None.

    Returns
    -------
    threeDPoints : np.array
        Coordinates of the grid points. [m]
        Shape- (number of grid points, 3)
    volumeWeights : np.array
        Weight of each grid point [m^3], such that the count rate is
        sum(volumeWeights * eps) for an emissivity eps [1/(m^3 s)].
        All zeros if no particle made it through the aperture.
    """

    # Theta (angle wrt z axis)  ***DO NOT CHANGE***
    detTheta = (np.pi/180) * 90 # radians

    # Position and normal vector of the collimator opening
    openPos, openNorm = collimator_opening(detPos, detPhi, bendRad, tubeAng)

    # Grid
    numXY = int(round(2*gridRad/cellSize)) + 1
    numZ = int(round(2*gridLen/zSpacing)) + 1
    xArr = np.linspace(-gridRad, gridRad, numXY)
    yArr = np.linspace(-gridRad, gridRad, numXY)
    zArr = np.linspace(-gridLen, gridLen, numZ)
    gridShape = (numXY, numXY, numZ)
    gridMin = np.array([xArr[0], yArr[0], zArr[0]])
    gridSpacing = np.array([xArr[1]-xArr[0], yArr[1]-yArr[0], zArr[1]-zArr[0]])

    xGrid, yGrid, zGrid = np.meshgrid(xArr, yArr, zArr, indexing='ij')
    threeDPoints = np.stack((xGrid.ravel(), yGrid.ravel(), zGrid.ravel()), axis=1)

    # Total path length deposited on each grid point
    volumeWeights = np.zeros(len(threeDPoints))

    # Launch the particles in batches
    numLaunched = 0
    numPassed = 0
    while numLaunched < numLaunches:

        batchSize = min(launchesPerBatch, numLaunches - numLaunched)

        tracks = generate_tracks_detector(detPos, detSize, detTheta, detPhi,
                                          acceptAng=acceptAng, species='H',
                                          numLaunchPos=batchSize, numLaunchesPerPos=1)
        numLaunched += batchSize

        # Keep the particles that pass through the collimator opening
        passed = hit_detector(tracks, openPos, openNorm, detSize)
        numPassed += np.sum(passed)

        if np.any(passed):
            _deposit_path_lengths(tracks[passed], volumeWeights, gridMin, gridSpacing, gridShape)

    # Etendue carried by each launched particle, including the 1/(4 pi) of isotropic emission
    volumeWeights *= detSize * np.pi * np.sin(acceptAng)**2 / (4*np.pi*numLaunched)

    print(f'{numPassed} of {numLaunched} particles passed through the collimator')

    if makeplot == True:

        # Probability that a proton born at each grid point reaches the detector
        cellVol = np.prod(gridSpacing)
        detectProb = volumeWeights / cellVol

        # Grid points in the XY plane closest to the detector
        zIdx = np.argmin(np.abs(zArr - detPos[2]))
        idx = zGrid.ravel() == zArr[zIdx]

        xPosPlotting = threeDPoints[idx, 0]
        yPosPlotting = threeDPoints[idx, 1]
        plottingWeights = detectProb[idx]

        # Detector normal
        detNorm = np.array([np.cos(detPhi), np.sin(detPhi), 0])

        # Circle with the size of the detector, rotated to lie in a plane with the given normal
        def rotated_circle(center, normal):
            circle = np.array([np.cos(np.linspace(0, 2*np.pi, 100)),
                               np.sin(np.linspace(0, 2*np.pi, 100)),
                               np.zeros(100)]).T * np.sqrt(detSize/np.pi)
            rotObj = R.from_euler('ZYX', [np.arctan2(normal[1], normal[0]), np.arccos(normal[2]), 0])
            return rotObj.apply(circle) + center

        detCircle = rotated_circle(detPos, detNorm)
        openCircle = rotated_circle(openPos, openNorm)

        fig = plt.figure(figsize=(12, 10), tight_layout='True')
        ax = fig.add_subplot(111)
        ax.set_aspect('equal', adjustable='box')

        pltObj = ax.tricontourf(xPosPlotting, yPosPlotting, plottingWeights,
                                levels=100, cmap='inferno')

        ax.plot(detCircle[:, 0], detCircle[:, 1], label='Detector', linewidth=6, zorder=10)
        ax.plot(openCircle[:, 0], openCircle[:, 1], label='Opening', linewidth=6, zorder=10)

        ax.legend()
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_title(f'Detection probability (z={np.round(zArr[zIdx], 2)}m)')

        fig.colorbar(pltObj, label='Probability')

        plt.show()

        if savename != None:

            # Save the data being plotted
            np.savez('/home/sanwalka/synthetic_proton_detector/reactivity/'+savename+'.npz',
                     detPosX = detCircle[:, 0],
                     detPosY = detCircle[:, 1],

                     openingPosX = openCircle[:, 0],
                     openingPosY = openCircle[:, 1],

                     xPosWeights = xPosPlotting,
                     yPosWeights = yPosPlotting,
                     weights = plottingWeights, # Detection probability

                     detZLoc = zArr[zIdx])

    return threeDPoints, volumeWeights

def three_d_fusion_reactivity(filenameReactivity, threeDPoints, makeplot=False):
    """
    This function computes the fusion reactivity at each point specified by
    threeDPoints. Usually, threeDPoints is obtained from the output of the
    volume_weights function.

    fusionReactivity has units- # of particles / (m^3 * s)

    Parameters
    ----------
    filenameReactivity: string
        Name of the file that stores the 2D fusion reactivity profile.
        If it is a directory, it opens the 3 files associated with the .csv
        files. Else, it opens the .npz.
        
    threeDPoints : np.array
        Points at which to calculate the reactivity. [m]
        Shape - (number of points, 3)
        1st index- Point index number
        2nd index- [x, y, z]
        
    makeplot : boolean
        Make a contour plot of the neutral reactivity profile as provided via
        CQL3D.
        Default - False

    Returns
    -------
    fusionReactivity : np.array
        Units = # of particles / (s m^3)
        Absolute fusion reactivity at each point.
        Shape - 1D where each index matches the 1st index of threeDPoints
    """
    
    #### Load the neutron rate from a simulation
    
    # Load data from the csv files
    if filenameReactivity[-1] == '/':
        
        # r values
        rArr = []
        with open(dataDest+'WHAM_r_2d_real.csv', 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                rArr.append(row)
        rArr = np.array(rArr)
        rArr = rArr.astype(np.float64)
    
        # z values
        zArr = []
        with open(dataDest+'WHAM_z_2d_real.csv', 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                zArr.append(row)
        zArr = np.array(zArr)
        zArr = zArr.astype(np.float64)
    
        # Fusion reactivity
        neutronRate = []
        with open(dataDest+'WHAM_neutron_rate_2d_real.csv', 'r') as file:
            csv_reader = csv.reader(file)
            for row in csv_reader:
                neutronRate.append(row)
        neutronRate = np.array(neutronRate)
        neutronRate = neutronRate.astype(np.float64)
    
        # Interpolation function for the reactivity map
        interpolationFunction = sc.interpolate.RectBivariateSpline(rArr[:, 0], zArr[0], neutronRate)
    
    # Load from an .npz created from predicted_fusion_reactivity
    if filenameReactivity[-3:] == 'npz':
        
        dataObj = np.load(reactivityDir+filenameReactivity)
        rArr2D = dataObj['rArr2D']
        zArr2D = dataObj['zArr2D']
        protonRate = dataObj['reactivity2D']
        
        rArrFlat = rArr2D.flatten()
        zArrFlat = zArr2D.flatten()
        protonRateFlat = protonRate.flatten()
        points = np.vstack((rArrFlat, zArrFlat)).T
        
        # Interpolation function for the reactivity map
        interpolationFunction = sc.interpolate.LinearNDInterpolator(points, protonRateFlat, fill_value=0)
    
    #### Get the fusion reactivity on each point as defined by threeDPoints
    
    fusionReactivity = np.zeros(shape=len(threeDPoints))

    rVals = np.sqrt(threeDPoints[:, 0]**2 + threeDPoints[:, 1]**2)
    zVals = np.abs(threeDPoints[:, 2])
    fusionReactivity = interpolationFunction(rVals, zVals)
    
    if makeplot == True:
        
        # x-z plane
        y0 = np.where(threeDPoints[:, 1] == -5.551115123125783e-17)
        y0 = np.where(threeDPoints[:, 1] == np.min(np.abs(threeDPoints[:, 1])))
        xzPoints = threeDPoints[y0]
        twoDReactivity = fusionReactivity[y0]

        fig = plt.figure(figsize=(17, 8), tight_layout='True')
        ax = fig.add_subplot(111)

        pltObj = ax.tricontourf(xzPoints[:, 2], xzPoints[:, 0], twoDReactivity, levels=100)
        ax.set_xlabel('Z [m]')
        ax.set_ylabel('X [m]')
        ax.set_title('2D Fusion reactivity profile')
        cbar = fig.colorbar(pltObj, ticks = np.linspace(0, np.max(twoDReactivity), 5))

        plt.show()
    
    return fusionReactivity

def absolute_detector_response(filenameReactivity, detPos, detPhi, detSize, bendRad, tubeAng):
    """
    This function calculates the estimated counts/s for a given detector
    geometry. This is done by calculating the detector instrument function
    (volume_weights) for the current magnetic equilibrium and detector
    geometry and integrating it against the fusion reactivity profile.

    Parameters
    ----------
    filenameReactivity: string
        Name of the file that stores the 2D fusion reactivity profile.
        If it is a directory, it opens the 3 files associated with the .csv
        files. Else, it opens the .npz.
    detPos : np.array
        Position of the center of the detector.
        [x, y, z]
    detPhi : float
        Angle the detector makes with the x-axis in the XY plane. [radians]
    detSize : float
        Size of the detector (assume circular shape). [m^2]
    bendRad : float
        Bend radius of the collimating tube. [m]
    tubeAng : float
        Angle subtended by the collimating tube. [radians]

    Returns
    -------
    detectorRate : float
        Rate of hits on the detector in counts/s.
    """

    # Instrument function [m^3]
    threeDPoints, volumeWeights = volume_weights(detPos, detPhi, detSize, bendRad, tubeAng)

    # Fusion reactivity [1/(m^3 s)], only needed where the detector sees the plasma
    seen = volumeWeights > 0
    fusionReactivity = three_d_fusion_reactivity(filenameReactivity, threeDPoints[seen])

    detectorRate = np.sum(volumeWeights[seen] * fusionReactivity)

    return detectorRate

def b_field_interpolation(filenameEqdsk):
    """
    This function defines the magnetic field interpolation global variables
    used by a bunch of other functions in this script.

    The eqdsk is only ever read. If the same (unchanged) eqdsk is already
    loaded, this function returns immediately.

    Parameters
    ----------
    filenameEqdsk : str
        Location of the eqdsk file being used to generate the magnetic field
        interpolation variables.
    """
    
    global psilim, Rmesh, Zmesh, eqdsk_psi, BzInterpolator, BrInterpolator, BmagInterpolator
    global loadedEqdsk

    # Nothing to do if this eqdsk is already loaded and has not changed on disk
    eqdskStat = os.stat(filenameEqdsk)
    eqdskID = (os.path.abspath(filenameEqdsk), eqdskStat.st_mtime_ns, eqdskStat.st_size)
    if eqdskID == loadedEqdsk:
        return

    print('Initializing magnetic field interpolation variables')
    
    # Start the script to create an .npz file with the quantities of interest
    # in the shared pleiades_env
    # Resolved relative to this file (not the caller's cwd) so it still works
    # when called from driver scripts living outside the root directory.
    eqdskScriptPath = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eqdsk_analysis_functions.py')
    # The .npz goes in a private temporary folder so that calls running at the
    # same time cannot overwrite each other's file.
    with tempfile.TemporaryDirectory() as tempDir:

        tempSavename = os.path.join(tempDir, 'eqdskFields')

        subprocess.run(['/share/envs/pleiades_env/bin/python',
                        eqdskScriptPath,
                        '-filename', filenameEqdsk,
                        '-savename', tempSavename], check=True)

        # Read everything into memory before the temporary folder is deleted
        with np.load(tempSavename+'.npz') as npzFile:
            npzFilename = {key: npzFile[key] for key in
                           ['Rmesh', 'Zmesh', 'Br', 'Bz', 'Bmag', 'magneticFlux', 'psilim']}

    # These are all 2D arrays with regular spacing for r and z.
    Rmesh = npzFilename['Rmesh']
    Zmesh = npzFilename['Zmesh']
    Br = npzFilename['Br']
    Bz = npzFilename['Bz']
    Bmag = npzFilename['Bmag']
    eqdsk_psi = npzFilename['magneticFlux']
    psilim = npzFilename['psilim']

    r1D = Rmesh[0]
    z1D = Zmesh[:, 0]

    # Interpolation function for magnetic field data
    # Converts the grid data into a function which can return Br and Bz at any
    # given (r,z)
    BzInterpolator = sc.interpolate.RectBivariateSpline(z1D, r1D, Bz)
    BrInterpolator = sc.interpolate.RectBivariateSpline(z1D, r1D, Br)
    BmagInterpolator = sc.interpolate.RectBivariateSpline(z1D, r1D, Bmag)

    loadedEqdsk = eqdskID

    return

def compute_row_detector(i, filenameReactivity, detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr):
    """
    Used to calculate the detector response in parallel. This is purely a
    helper function used by generate_detector_response to run things in
    parallel.
    """

    detResponse = absolute_detector_response(filenameReactivity,
                                             detPos=detPosArr[i],
                                             detPhi=detPhiArr[i],
                                             detSize=detSizeArr[i],
                                             bendRad=bendRadArr[i],
                                             tubeAng=tubeAngArr[i])
    
    return i, detResponse

def load_detector_geometry(geometryFile):
    """
    Load the detector geometry from the .npz saved by
    scripts/run_angle_optimization.py, so that the optimal angles are always
    used with the same geometry they were optimized for.

    Parameters
    ----------
    geometryFile : str
        Location of the .npz with the detector geometry.

    Returns
    -------
    detPosArr : np.array
        2D array with the positions of the center of the detectors. [m]
        1st index - Detector number
        2nd index - [x, y, z]
    detPhiArr : np.array
        Angle the detector makes with the x-axis in the XY plane. [radians]
    detSizeArr : np.array
        Size of the detector (assume circular shape). [m^2]
    bendRadArr : np.array
        Bend radius of the collimating tube. [m]
    tubeAngArr : np.array
        Angle subtended by the collimating tube. [radians]
    """

    file = np.load(geometryFile)

    requiredKeys = ['detPosArr', 'optimalAngleArr', 'detSizeArr', 'bendRadArr', 'tubeAngArr']
    missingKeys = [key for key in requiredKeys if key not in file]
    if missingKeys:
        raise KeyError(f'{geometryFile} is missing {missingKeys}. '
                       f'Re-run scripts/run_angle_optimization.py to save the full detector geometry.')

    detPosArr = file['detPosArr'] # meters
    detPhiArr = file['optimalAngleArr'] * (np.pi/180) # radians
    detSizeArr = file['detSizeArr'] # m^2
    bendRadArr = file['bendRadArr'] # meters
    tubeAngArr = file['tubeAngArr'] # radians

    return detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr

def generate_detector_response(filenameEqdsk, filenameReactivity,
                               detPosArr, detPhiArr, detSizeArr, bendRadArr, tubeAngArr, makeplot=False, savename=None):
    """
    This function generates the detector response for a given set of-
    1. Magnetic equilibirum (as given in filenameEqdsk)
    2. Fusion reactivity profile (as given in filenameReactivity)
    3. Detector geoemtry (as specified by all the other parameters)
    
    detResponse is the predicted rate of each detector in counts/s

    Parameters
    ----------
    filenameEqdsk : str
        Location of the eqdsk file being used to generate the magnetic field
        interpolation variables.
    filenameReactivity: string
        Name of the file that stores the 2D fusion reactivity profile.
        If it is a directory, it opens the 3 files associated with the .csv
        files. Else, it opens the .npz.
    detPos : np.array
        2D array with the positions of the center of the detectors.
        1st index - Detector number
        2nd index - [x, y, z]
    detPhiArr : np.array
        Angle the detector makes with the x-axis in the XY plane. [radians]
    detSizeArr : np.array
        Size of the detector (assume circular shape). [m^2]
    bendRadArr : np.array
        Bend radius of the collimating tube. [m]
    tubeAngArr : np.array
        Angle subtended by the collimating tube. [radians]
    makeplot : boolean, optional
        Make a plot of the detector response function. The default is False.
    savename : str, optional
        Name of the file to save the detector response as a .npz file. The default is None.

    Returns
    -------
    detResponseArr : np.array
        Predicted measurement rate for each detector in counts/s.
    """
    
    # Create the magnetic field global variables
    b_field_interpolation(filenameEqdsk)

    # Initialize
    detResponseArr = np.zeros_like(detSizeArr)
    
    # Setup so that compute_row_detector can only be called with i
    worker = partial(compute_row_detector,
                     filenameReactivity=filenameReactivity,
                     detPosArr=detPosArr,
                     detPhiArr=detPhiArr,
                     detSizeArr=detSizeArr,
                     bendRadArr=bendRadArr,
                     tubeAngArr=tubeAngArr)
    
    # Run each detector in parallel on at most half of the cores, since this is a shared machine
    numWorkers = max(1, min(cpu_count()//2, len(detResponseArr)))
    with Pool(numWorkers) as pool:
        results = pool.map(worker, range(len(detResponseArr)))

        for i, detResponse in results:
            detResponseArr[i] = detResponse
        
    if makeplot == True:
        
        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)
        
        ax.plot(detPosArr[:, 2], detResponseArr/1e3, linewidth=3)
        ax.scatter(detPosArr[:, 2], detResponseArr/1e3, s=200)
        
        ax.set_ylim(0, None)
        ax.set_xlabel('Z [m]')
        ax.set_ylabel('Response [counts/ms]')
        
        plt.show()
    
    if savename is not None:
        np.savez('/home/sanwalka/synthetic_proton_detector/reactivity/'+savename, 
                 detResponseArr=detResponseArr/1e3,
                 detPosArr=detPosArr)
    
    return detResponseArr

def compute_impact_parameter(job, detSize, bendRad, tubeAng, filenameEqdsk):
    """
    Average impact parameter of the tracks seen by a detector at a given angle.
    This is purely a helper function used by detector_array_angle_optimization
    to run things in parallel.

    job is (detector position [m], detector angle [radians]).
    """

    detPos, detPhi = job

    # Returns immediately if the worker already has this eqdsk loaded
    b_field_interpolation(filenameEqdsk)

    # Reuse the same random launches (relative to the detector) for every job, so
    # that the sampling noise is common to the whole scan and does not move the
    # minimum around.
    np.random.seed(0)

    tracks = generate_tracks_aperture(detPos = detPos,
                                      detPhi = detPhi,
                                      detSize = detSize,
                                      bendRad = bendRad,
                                      tubeAng = tubeAng,
                                      numLaunchPos = 400,
                                      numLaunchesPerPos = 10)

    # No tracks make it through the opening, set to a large number
    if len(tracks) == 0:
        return 0.1

    return np.average([np.min(np.sqrt(track[0]**2 + track[1]**2)) for track in tracks])

def detector_array_angle_optimization(detPosArr, detSize, bendRad, tubeAng, filenameEqdsk):
    """
    This function finds the best angle for every detector in an array. See
    detector_angle_optimization for the definition of best.

    Every (detector, angle) pair is independent, so they are all run in parallel
    as one flat list of jobs.

    Parameters
    ----------
    detPosArr : np.array
        Position of the center of each detector. [m]
        Shape- (nDet, 3)
    detSize : float
        Size of the detectors (assume circular shape). [m^2]
    bendRad : float
        Bend radius of the collimating tubes. [m]
    tubeAng : float
        Angle subtended by the collimating tubes. [radians]
    filenameEqdsk : string
        Name/location of the eqdsk file.

    Returns
    -------
    optimalAngleArr : np.array
        Optimal angle of each detector. [deg]
        Shape- (nDet,)
    angleArr : np.array
        Detector angles that were scanned. [deg]
        Shape- (nAngle,)
    impactParamArr : np.array
        Average impact parameter for each detector and angle. [m]
        Shape- (nDet, nAngle)
    """

    # Angle array
    angleArr = np.arange(45, 90, 1)

    # Load the magnetic field before starting the workers so that they inherit it
    b_field_interpolation(filenameEqdsk)

    jobs = [(detPos, detPhi) for detPos in detPosArr for detPhi in np.deg2rad(angleArr)]

    worker = partial(compute_impact_parameter,
                     detSize=detSize,
                     bendRad=bendRad,
                     tubeAng=tubeAng,
                     filenameEqdsk=filenameEqdsk)

    # Use at most 24 workers and half of the cores, since this is a shared machine
    numWorkers = max(1, min(24, cpu_count()//2, len(jobs)))
    print(f'Scanning {len(angleArr)} angles for {len(detPosArr)} detector(s) on {numWorkers} workers')
    with Pool(numWorkers) as pool:
        impactParams = pool.map(worker, jobs, chunksize=1)

    impactParamArr = np.array(impactParams).reshape(len(detPosArr), len(angleArr))

    # Calculate the optimal angles
    optimalAngleArr = angleArr[np.argmin(impactParamArr, axis=1)].astype(float)

    return optimalAngleArr, angleArr, impactParamArr

def detector_angle_optimization(detPos, detSize, bendRad, tubeAng, filenameEqdsk, makeplot=False, return_scan=False):
    """
    This function generates particle tracks for a set of detector angles and finds the best one.

    Here, best is defined as the angle which minimizes the impact parameter of each particle track.
    i.e. The angle that gives the best view into the core of the plasma

    Parameters
    ----------
    detPos : np.array
        Position of the center of the detector. [m]
        [x, y, z]
    detSize : float
        Size of the detector (assume circular shape). [m^2]
    bendRad : float
        Bend radius of the collimating tube. [m]
    tubeAng : float
        Angle subtended by the collimating tube. [radians]
    filenameEqdsk : string
        Name/location of the eqdsk file.
    makeplot : bool
        Plot the impact parameter vs. detector angle.
    return_scan : bool
        Also return the scanned angles and their impact parameters.

    Returns
    -------
    optimalAngle : float
        Optimal angle for the detector to view the core plasma.
        Units - deg
    angleArr : np.array
        Only if return_scan. Detector angles that were scanned. [deg]
    minImpactParams : np.array
        Only if return_scan. Average impact parameter at each angle. [m]
    """

    optimalAngleArr, angleArr, impactParamArr = detector_array_angle_optimization([detPos], detSize, bendRad, tubeAng, filenameEqdsk)
    optimalAngle = int(optimalAngleArr[0])
    minImpactParams = impactParamArr[0]

    if makeplot:

        fig = plt.figure(figsize=(12, 8), tight_layout=True)
        ax = fig.add_subplot(111)

        ax.plot(angleArr, minImpactParams)

        ax.set_xlabel('Detector angle [deg]')
        ax.set_ylabel('Impact Parameter [m]')

        plt.show()

    if return_scan:
        return optimalAngle, angleArr, minImpactParams

    return optimalAngle