function validateDiscriminabilityFusionEnvironment(cfg)
%VALIDATEDISCRIMINABILITYFUSIONENVIRONMENT Early toolbox/API validation.
required = {'dlnetwork','sequenceInputLayer','convolution1dLayer','bilstmLayer', ...
    'featureInputLayer','fullyConnectedLayer','dropoutLayer','reluLayer','tanhLayer', ...
    'dlarray','adamupdate','cvpartition','perfcurve','ttest','tinv','fitclinear', ...
    'writetable','exportgraphics'};
missing = strings(0,1);
for i=1:numel(required)
    ok = ~isempty(which(required{i}));
    if ~ok
        try, ok = exist(required{i},'class')~=0; catch, ok=false; end
    end
    if ~ok, missing(end+1,1)=string(required{i}); end %#ok<AGROW>
end
if ~isempty(missing)
    error('Required MATLAB functionality could not be located: %s',strjoin(missing,', '));
end
try
    x=dlarray(single([1 2 3])); g=dlfeval(@autodiffSmoke,x);
    if any(~isfinite(gather(extractdata(g))),'all'), error('invalid gradient'); end
catch ME
    error('Automatic differentiation smoke test failed: %s',ME.message);
end
if ~isfolder(cfg.outputDir), mkdir(cfg.outputDir); end
if ~isfolder(cfg.cacheDir), mkdir(cfg.cacheDir); end
if ~isfolder(cfg.modelCacheDir), mkdir(cfg.modelCacheDir); end
fprintf('Environment check passed, including dlgradient and fitclinear availability.\n');
end
function g=autodiffSmoke(x)
y=sum(x.^2,'all'); g=dlgradient(y,x);
end
