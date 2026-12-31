function work = prepare_analysis(repo)
% Create an isolated temporary workspace for training and intermediate tables.
assert(~isempty(which('umap')), 'MATLAB R2026a with Statistics and Machine Learning Toolbox is required.');
assert(~isempty(which('dlnetwork')), 'Deep Learning Toolbox is required.');
source = fullfile(repo,'MultiscaleDatasets');
files = {'Leaf.mat','GC.mat','UAS.mat'};
X = {'Leaf_Data','Ground_Canopy_Data','UAV_Canopy_Data'};
Y = {'Leaf_Labels','Ground_Canopy_Labels','UAV_Canopy_Labels'};
W = {'Leaf_Wavelengths','Ground_Canopy_Wavelengths','UAV_Canopy_Wavelengths'};
sizes = [1695 995;1695 1024;2034 599];
ranges = [350 2500;350 2500;400 2500];
plots = repelem((1:113)',3);
ids = "P"+string(plots)+"-"+string(repmat((1:3)',113,1));
for k = 1:3
    A = load(fullfile(source,files{k}));
    assert(isequal(size(A.(X{k})),sizes(k,:)) && all(isfinite(A.(X{k})),'all'),'Invalid spectral data.');
    assert(isequal(A.Plot_ID,plots) && isequal(string(A.Sample_ID(:)),ids),'Invalid plot/sample identifiers.');
    w = A.(W{k});
    expectedW = linspace(ranges(k,1),ranges(k,2),sizes(k,2));
    assert(numel(w)==numel(expectedW) && all(abs(w(:)-expectedW(:))<1e-9),'Unexpected wavelength vector.');
    labels = string(A.(Y{k}));
    labels = labels(:);
    assert(numel(labels)==339 && all(ismember(labels,["0","1"])),'Invalid labels.');
    assert(all(labels==labels(3*plots-2)),'Within-plot labels must match.');
    if k==1, reference=labels; else, assert(isequal(labels,reference),'Cross-scale labels differ.'); end
end
work = tempname;
mkdir(work);
try
    copyfile(fullfile(repo,'Code','*'),work);
    copyfile(source,fullfile(work,'MultiscaleDatasets'));
catch ME
    rmdir(work,'s'); rethrow(ME);
end
end
