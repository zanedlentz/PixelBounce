#!/usr/bin/env python
# coding: utf-8

# In[5]:


#import wrapper


# In[1]:


import argparse
import os
from pathlib import Path

import numpy as np
import astropy.io
from astropy.io import fits
import matplotlib.pyplot as plt
import emcee
import corner
import pandas as pd
from scipy.optimize import curve_fit
import itertools
import autofit as af
from Analysis import Analysis
from Trails import Trail


# In[2]:


#Read in fits file and seperate CCDs
inj_1709='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001709-03-2.fits'
inj_1712='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001712-03-2.fits'
inj_1715='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001715-03-2.fits'
inj_1717='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001717-03-2.fits'
inj_1719='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001719-03-2.fits'
inj_1722='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001722-03-2.fits'
inj_1725='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001725-03-2.fits'
inj_1727='/cosma7/data/dp004/dc-lent1/Euclid/6239-3038/cti_20240525_groupA/EUC_VIS_EXP_001727-03-2.fits'



filenames=[inj_1709,inj_1712,inj_1717,inj_1715,inj_1719,inj_1727,inj_1722,inj_1725]
#filenames=[inj_1709,inj_1712,inj_1717, inj_1715]

import json

def load_cti_parameters(cti_file, row, column, quadrant):
    """Look up fixed serial-CTI parameters for one CCD quadrant."""
    with open(cti_file) as f:
        cti_data = json.load(f)

    key = f"{row}-{column}{quadrant}"
    if key not in cti_data:
        available = sorted(k for k in cti_data if k != "Time")
        raise KeyError(
            f"No CTI entry for {key} in {cti_file}. "
            f"File contains {len(available)} quadrants."
        )

    serial = cti_data[key]["serial"]
    traps = serial["traps"]
    if len(traps) < 4:
        raise ValueError(f"{key}: expected 4 serial traps, found {len(traps)}")

    return {
        "density_A": traps[0]["density"],
        "density_B": traps[1]["density"],
        "density_C": traps[2]["density"],
        "density_D": traps[3]["density"],
        "release_time_C": traps[2]["release_timescale"],
        "well_notch_depth": serial["well_notch_depth"],
        "well_fill_power": serial["well_fill_power"],
    }

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fit the ARCTIC pixel-bounce model to Euclid charge-injection data."
    )
    parser.add_argument("--cti-file",
                        default=os.environ.get("ARCTIC_CTI_FILE", "CTI_DATA.txt"),
                        help="JSON file containing per-quadrant CTI parameters.",
                       )
    parser.add_argument("--row", type=int, default=5)
    parser.add_argument("--column", type=int, default=5)
    parser.add_argument("--quadrant", default="G", choices=("E", "F", "G", "H"))
    parser.add_argument(
        "--output-root",
        default=os.environ.get("ARCTIC_OUTPUT_ROOT", "pixel_bounce_runs"),
        help="Directory in which this run's unique output directory is created.",
    )
    parser.add_argument(
        "--run-id",
        default=(
            f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
            if "SLURM_ARRAY_JOB_ID" in os.environ and "SLURM_ARRAY_TASK_ID" in os.environ
            else os.environ.get("SLURM_JOB_ID", "local")
        ),
        help="Unique identifier used to separate outputs from other runs.",
    )
    parser.add_argument(
        "--ncores",
        type=int,
        default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
        help="Number of CPU processes used for parallel likelihood evaluations.",
    )
    parser.add_argument("--nwalkers", type=int, default=100)
    parser.add_argument("--nsteps", type=int, default=2000)
    return parser.parse_args()


# In[3]:


def CCD_twoD(files,row,col,quadrant):
    ccd_data = {}
    data=[]
    for filename in files:
        hdulist = fits.open(filename)
        hdu_names = [hdu.name for hdu in hdulist]

#create a dictionary to call inidividual quadrants
        hdu_name = f"{row}-{col}.{quadrant}"
        if hdu_name in hdu_names:
            header = hdulist[hdu_name].header
            bias_value = header.get('BZERO', 0)
            ccd_data[hdu_name] = hdulist[hdu_name].data
            data.append(ccd_data[hdu_name])
    data_copy=[]
    for item in data:
        index=0
        copy=item
        avg=np.mean(item[:,1000:1001]) #central column to find areas of low signal
        for i in range(len(item)):
            if item[i,1000:1001] < avg: #delete rows of low signal
                copy = np.delete(copy, (index), axis=0)
                index-=1
            index+=1
        data_copy.append(copy)
    return data_copy
        
def Serial_overscan_oneD(data):
    average_serial_arr = []
    std = []
    gain=3.48
    
    for item in data:
        row_average = np.mean(item, axis=0) * gain
        std_devs = np.std(item, axis=0) * gain

        num_rows = item.shape[0]
        standard_errors = std_devs / np.sqrt(num_rows)
        sigma_q = (gain) / np.sqrt(12*num_rows)

        # Add quantisation noise in quadrature
        standard_errors = np.sqrt(standard_errors**2 + sigma_q**2)

        if row_average[28] > row_average[30]:
            serial_overscan = row_average[2099:]
            std.append(standard_errors[2099:])
        else:
            serial_overscan = row_average[:29] 
            serial_overscan = np.flip(serial_overscan)
            std.append(standard_errors[:29])

        bias_estimate = np.mean(serial_overscan[20:])
        serial_overscan = serial_overscan - bias_estimate
        average_serial_arr.append(serial_overscan.tolist())

    return average_serial_arr, std



# In[4]:


#while True:
#        try:
 #           row = int(input('Enter CCD row: '))
  #          column=int(input('Enter CCD column: '))
   #         quad=input('Enter CCD quad: ')
    #        break
     #   except:
      #      print("That's not a valid option!")

args = parse_args()
row = args.row
column = args.column
quad = args.quadrant
output_dir = Path(args.output_root) / f"ccd_{row}_{column}_quad_{quad}_run_{args.run_id}"
output_dir.mkdir(parents=True, exist_ok=True)

print(f"CCD: {row}-{column}.{quad}")
print(f"Output directory: {output_dir}")
print(f"PyAutoFit processes: {args.ncores}")
cti_parameters = load_cti_parameters(args.cti_file, row, column, quad)
print(f"Fixed CTI parameters: {cti_parameters}")



trail = af.Model(Trail)
#trail.density_A=af.UniformPrior(0.001,0.5)
#trail.density_B=af.UniformPrior(0.001,0.5)
#trail.density_C=af.UniformPrior(0.001,0.5)
trail.density_A = af.Constant(cti_parameters["density_A"])
trail.density_B = af.Constant(cti_parameters["density_B"])
trail.density_C = af.Constant(cti_parameters["density_C"])
trail.density_D = af.Constant(cti_parameters["density_D"])
trail.release_time_C = af.Constant(cti_parameters["release_time_C"])
trail.well_notch_depth = af.Constant(cti_parameters["well_notch_depth"])
trail.well_fill_power = af.Constant(cti_parameters["well_fill_power"])


trail.xi = af.UniformPrior(0.0, 5.0)
trail.phi = af.UniformPrior(0.0,np.pi)
trail.gamma = af.UniformPrior(0.5,2)
trail.omega = af.Constant(np.pi)
trail.alpha = af.Constant(0.5)
trail.beta = af.UniformPrior(0.0,1.0)
trail.xi_units= af.Constant(0.5)

print(trail.info)


# In[8]:


twoD_array=CCD_twoD(filenames,row,column,quad)
oneD_array,std_array=Serial_overscan_oneD(twoD_array)


# In[9]:


data=np.array(oneD_array)
std=np.array(std_array)
#plt.plot(np.zeros(twoD_array[4].shape[0]),'r--',alpha=0.5)
#plt.plot(oneD_array[0])
#plt.xlabel("Pixel Number")
#plt.ylabel("Pixel Value (ADU)")
#plt.savefig('1D_par.pdf')
#print(data)
signal_level=[]
for i in range (len(filenames)):
    signal_level.append(np.mean(twoD_array[i][:,500:2000])*3.48)
analysis = Analysis(signal_level,data=data, noise_map=std)


# In[ ]:





# In[10]:


search = af.Emcee(
    name=f"emcee_{row}_{column}_{quad}_{args.run_id}",
    path_prefix=str(output_dir),
    iterations_per_update=5000,
    number_of_cores=args.ncores,
    nwalkers=args.nwalkers,
    nsteps=args.nsteps,
)

print(
    """
    The non-linear search has begun running.
    This Jupyter notebook cell with progress once the search has completed - this could take a few minutes!
    """
)


result = search.fit(model=trail, analysis=analysis)

print("The search has finished run - you may now continue the notebook.")

print(result.info)


# In[12]:


model_instance = result.max_log_likelihood_instance

print(model_instance)
# Get parameter samples (shape: [n_walkers*n_steps, n_params])
samples_array = np.array(result.samples.parameter_lists)
log_likelihoods = np.array(result.samples.log_likelihood_list)


# Optionally, get parameter names
#param_names = []
#for trail in pixel_model.__dict__.values():
 #   if hasattr(trail, 'priors'):
  #      param_names.extend([prior.name for prior in trail.priors])
param_names = ["xi","phi","gamma","beta"]

# Create the corner plot
fig = corner.corner(
    samples_array,
    labels=param_names,
    show_titles=True,
    title_fmt=".5f",
    quantiles=[0.16, 0.5, 0.84],
    title_kwargs={"fontsize": 12}
)

# Save the plot
fig.savefig(output_dir / f"corner_pb_plot_{quad}.pdf")

np.save(output_dir / "samples.npy", samples_array)
np.save(output_dir / "log_likelihoods.npy", log_likelihoods)

# In[21]:

fig, axs = plt.subplots(2, 4, figsize=(20, 10))  # 2 rows x 4 columns
axs = axs.flatten()  # Flatten to easily index with i


for i in range(len(filenames)):
    ax = axs[i]
    
    mean_val = np.mean(twoD_array[i][:, 1000:1001])
    

    model_trail = model_instance.model_data_from(signal_level[i])
    
    ax.plot(model_trail, label='Best Fit Model', color='r')
    ax.errorbar(np.arange(len(data[i])), data[i], yerr=std[i], color='b', label='Data')
    ax.errorbar(np.arange(len(data[i])), data[i]-model_trail, yerr=std[i], color='black', label='Residuals')
    ax.set_title('DATA '+str(row)+str(column)+quad+f' Serial ({mean_val:.2f})', fontsize=10)
    ax.set_xlabel("Pixel Number")
    ax.set_ylabel("Pixel Value (ADU)")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(output_dir / f"combined_pb_plot_{quad}.pdf")
plt.close(fig)

