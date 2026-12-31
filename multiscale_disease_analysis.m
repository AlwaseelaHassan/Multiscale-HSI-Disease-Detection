%[text] # Disease information across scales informs sensing system and deep learning model design for hyperspectral detection of plant diseases
%[text] Computational analysis of matched Leaf, ground canopy (GC), and UAS hyperspectral observations. The six input arrays are supplied in three MAT files. All three measurements from each of the 113 physical plots remain together in a partition.
%%
%[text] ## Load the datasets
%[text] Prepare an isolated workspace. Intermediate model files and tables are temporary; the repository contains only data and source code.
repo = fileparts(which('multiscale_disease_analysis'));
assert(isfolder(fullfile(repo,'MultiscaleDatasets')),'Open multiscale_disease_analysis.m from the repository folder.');
addpath(fullfile(repo,'Code'));
clear workCleanup
work = prepare_analysis(repo);
workCleanup = onCleanup(@() rmdir(work,'s'));
%%
%[text] ## Figure 1. Within-scale disease discriminability
%[text] Train the common baselines and multiscale models over ten grouped repetitions. Compare absolute accuracy and matched changes from baseline.
run_analysis_section(work,"Figure1");
%%
%[text] ## Figure 2. Cross-scale transferability
%[text] Evaluate pairwise transfer and leave-one-scale-out generalization, including alignment and shared-representation effects.
run_analysis_section(work,"Figure2");
%%
%[text] ## Figure 3. Multiscale fusion
%[text] Reuse the models trained for Figure 1 to quantify fusion gain, added-scale contributions, and shared versus scale-specific contributions.
run_analysis_section(work,"Figure3");
%%
%[text] ## Figure 4. Representation-level evidence
%[text] Train representation models and evaluate disease transfer, scale predictability, UMAP embeddings, and disease-direction consistency.
run_analysis_section(work,"Figure4");
%%
%[text] ## Supplementary Figure 2. Spectral changes across scales and time
run_analysis_section(work,"Supplementary2");
%%
%[text] ## Supplementary Figure 3. Classification metrics
run_analysis_section(work,"Supplementary3");
%%
%[text] ## Finish
%[text] Remove temporary calculations. The figures remain available in the Live Editor. Save this live script if you want to retain its displayed figures.
clear workCleanup work

%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"inline"}
%---
