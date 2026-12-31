function folder = dataset_directory(root)
% Three aligned MAT datasets for the analysis.
folder = fullfile(root,'MultiscaleDatasets');
assert(isfolder(folder),'MultiscaleDatasets folder not found.');
end
