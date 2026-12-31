function run_analysis_section(root,section)
% Run a paper section in isolation to avoid conflicting model helper names.
oldPath = path; oldDir = pwd; oldMode = getenv('HSI_RESULT_MODE');
cleanup = onCleanup(@() restore(oldPath,oldDir,oldMode)); %#ok<NASGU>
addpath(root,'-begin');
setenv('HSI_RESULT_MODE','computed');
B = fullfile(root,'03_Backbone_and_training');
mode = "computed";
switch string(section)
    case "Figure1"
        train(fullfile(B,'discriminability_and_fusion','train_discriminability_and_fusion.m'));
        execute(fullfile(root,'04_Discriminability_Figure1','plot_discriminability.m'));
    case "Figure2"
        train(fullfile(B,'cross_scale_temporal','train_cross_scale_transfer.m'));
        addpath(fullfile(root,'05_Cross_scale_transfer_Figure2'));
        export_cross_scale_transfer(mode);
        plot_cross_scale_transfer(mode);
    case "Figure3"
        addpath(fullfile(root,'06_Multiscale_fusion_Figure3'));
        plot_multiscale_fusion(mode);
    case "Figure4"
        train(fullfile(B,'representation_learning','train_representation_embeddings.m'));
        folder = fullfile(root,'07_Representation_evidence_Figure4');
        addpath(folder);
        plot_representation_evidence(fullfile(folder,'results',mode,'embeddings'),fullfile(folder,'results','rendered_computed'));
    case "Supplementary2"
        addpath(fullfile(root,'02_Spectral_changes'));
        plot_spectral_changes;
    case "Supplementary3"
        execute(fullfile(root,'08_Supplementary','plot_supplementary_figure3_all_metrics.m'));
    otherwise
        error('Unknown analysis section.');
end
end

function train(file)
% Suppress lengthy training progress in the Live Editor; errors still propagate.
log = evalc('execute(file)'); %#ok<NASGU>
end

function execute(file)
run(file);
end

function restore(p,d,m)
path(p); cd(d); setenv('HSI_RESULT_MODE',m);
end
