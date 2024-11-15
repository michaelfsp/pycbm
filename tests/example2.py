import copy
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as scio

import pycbm
from pycbm import model_hybrid, model_mb, model_mf

# %% 26
example_2step_task_dir = "/home/michael/git/pycbm/pycbm/examples/example_2step_task/"

# load data from all_data.mat file
fdata = scio.loadmat(
    os.path.join(example_2step_task_dir, "all_data.mat"), simplify_cells=True
)
data = fdata["data"]

subj1 = data[0]
# subj2 = data[1]

# print(pycbm.model_hybrid(np.array([1, 1, 1, 1, 1, 1, 1]), subj1))
# print(pycbm.model_mb(np.array([1, 1, 1, 1]), subj1))
# print(pycbm.model_mf(np.array([1, 1, 1, 1, 1, 1]), subj1))

## %% 27
v = 6.25
prior_mb = {"mean": np.zeros(4), "variance": v}
fname_mb = os.path.join(example_2step_task_dir, "lap_mb.pickle")

pconfig_def = {
    "parallel": False,
    "explicit_hess": False,
    "interface": "scipy",
}

# cbm, success = pycbm.cbm_lap(
#    data,
#    model_mb,
#    prior_mb,
#    fname_mb,
#    pconfig=copy.deepcopy(pconfig_def),
# )

# %% 28
lap_subjects_dir = (
    "/home/michael/git/pycbm/pycbm/examples/example_2step_task/lap_subjects/"
)

# 1st input: data
# now the input data should be the data of subject 1
data_subj = data[0]

# 2nd input: function handle of model (i.e. model_mf)

# 3rd input: a prior struct. The size of mean should
# be equal to the number of parameters
prior_mf = {"mean": np.zeros(6), "variance": v}

# 4th input: output file
# note that here the output is associated with subject 1
# we save all output files in the lap_subjects directory
fname_mf_subj = os.path.join(lap_subjects_dir, "lap_mf_1.pickle")

# cbm, success = pycbm.cbm_lap(
#    data_subj, model_mf, prior_mf, fname_mf_subj, pconfig=copy.deepcopy(pconfig_def)
# )

for n in range(1, 21):
    data_subj = data[n - 1]
    fname_mf_subj = os.path.join(lap_subjects_dir, "lap_mf_{}.pickle".format(n))
    cbm, success = pycbm.cbm_lap(
        data_subj, model_mf, prior_mf, fname_mf_subj, pconfig=copy.deepcopy(pconfig_def)
    )


# %% 29
# first make a list of lap_mf_* files:
fname_subjs = []
for n in range(1, 21):
    fname_subjs.append(os.path.join(lap_subjects_dir, "lap_mf_{}.pickle".format(n)))

# %% 30
fname_mf = "lap_mf.pickle"
pycbm.cbm_lap_aggregate(fname_subjs, fname_mf)
# Running this command prints a report on your matlab output
# (e.g. on the command window)

# %% 31
"""
% 1st input: data for all subjects
fdata = load('all_data.mat');
data  = fdata.data;

% 2nd input: a cell input containing function handle to models
models = {@model_hybrid, @model_mb, @model_mf};
% note that by handle, I mean @ before the name of the function

% 3rd input: another cell input containing file-address to files saved by cbm_lap
fcbm_maps = {'lap_hybrid.mat','lap_mb.mat','lap_mf.mat'};
% note that they corresponds to models (so pay attention to the order)

% 4th input: a file address for saving the output
fname_hbi = 'hbi_2step.mat';

cbm_hbi(data,models,fcbm_maps,fname_hbi);
% Running this command prints a report on your matlab output
% (e.g. on the command window)

# %% 32
fname_hbi = load('hbi_2step.mat');
cbm   = fname_hbi.cbm;

# %% 33
cbm.output.model_frequency

# %% 34
cbm.output.exceedance_prob

# %% 35
cd(fullfile('..','example_2step_task'))

% 1st input is the file-address of the file saved by cbm_hbi
fname_hbi = 'hbi_2step.mat';

% 2nd input: a cell input containing model names
model_names = {'Hybrid', 'MB', 'MF'};
% note that they corresponds to models (so pay attention to the order)

% 3rd input: another cell input containing parameter names of the winning model
param_names = {'\alpha_1','\alpha_2','\lambda','\beta_1','w','p','\beta_2'};

% 4th input: another cell input containing transformation function associated with each parameter of the winning model
transform = {'sigmoid','sigmoid','sigmoid','exp','sigmoid','none','exp'};
% note that no transformation applied to parameter p (i.e perserveration) in the hybrid model, so we just pass 'none'.

cbm_hbi_plot(fname_hbi, model_names, param_names, transform)
% this function creates a model comparison plot (exceednace probability and model frequency) as well as 
% a plot of transformed parameters of the most frequent model.

# %% 36
% 1st input: the fitted cbm by cbm_hbi
fname_hbi = 'hbi_2step';

% 2nd input: the index of the model of interest in the cbm file
k = 1; % as the hybrid is the first model fed to cbm_hbi

% 3rd input: the test will be done compared with this value (i.e. this value indicates the null hypothesis)
m = 0; % here the weight parameter should be tested against m=0

% 4th input: the index of the parameter of interest 
i = 5; % here the weight parameter is the 5th parameter of the hybrid model

[p,stats] = cbm_hbi_ttest(cbm,k,m,i)

# %% 37
% 1st input: the fitted cbm by cbm_hbi
fname_hbi = 'hbi_2step';

% 2nd input: the index of the model of interest in the cbm file
k = 1; % as the hybrid is the first model fed to cbm_hbi

% 3rd input: the test will be done compared with this value (i.e. this value indicates the null hypothesis)
m = 0; % here the perseveration parameter should be tested against m=0

% 4th input: the index of the parameter of interest 
d = 6; % here the perseveration parameter is the 6th parameter of the hybrid model

[p,stats] = cbm_hbi_ttest(cbm,k,m,d)

# %% 38
% 1st input is the file-address of the file saved by cbm_hbi
fname_hbi = 'hbi_2step.mat';

% 2nd input: a cell input containing model names
model_names = {'Hybrid', 'MB', 'MF'};
% note that they corresponds to models (so pay attention to the order)

% 3rd input: another cell input containing parameter names of the winning model
param_names = {'\alpha_1','\alpha_2','\lambda','\beta_1','p','\beta_2'};

% 4th input: another cell input containing transformation function associated with each parameter of the winning model
transform = {'sigmoid','sigmoid','sigmoid','exp','none','exp'};
% note that no transformation applied to parameter p (i.e perserveration) in the hybrid model, so we just pass 'none'.

cbm_hbi_plot(fname_hbi, model_names, param_names, transform, 3)
% this function creates a model comparison plot (exceednace probability and model frequency) as well as 
% a plot of transformed parameters of the most frequent model.
"""
