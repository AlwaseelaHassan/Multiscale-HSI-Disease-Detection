function plot_multiscale_fusion(mode)
% Plot the three multiscale fusion panels.
root=fileparts(mfilename('fullpath')); src=fullfile(root,'results',mode);out=fullfile(root,'results',"rendered_"+mode);
if ~isfolder(out),mkdir(out);end
A=readtable(fullfile(src,'fusion_gain_by_run.csv'),'TextType','string'); B=readtable(fullfile(src,'individual_scale_contribution_by_run.csv'),'TextType','string'); C=readtable(fullfile(src,'shared_scale_specific_contribution_by_run.csv'),'TextType','string');
A=A(A.Metric=="F1",:); B=B(B.Metric=="F1",:); C=C(C.Metric=="F1",:);
fig=figure('Color','w','Position',[60 60 1300 650]); tiledlayout(fig,1,3,'TileSpacing','compact');
ax=nexttile; boxchart(ax,categorical(A.Fusion),A.FusionGain,'GroupByColor',categorical(A.Model));yline(ax,0,':'); ylabel(ax,'F1 fusion gain (pp)');title(ax,'(a)  Fusion gain');legend(ax,'Location','best');xtickangle(ax,30);
ax=nexttile; labels=B.BaseConfiguration+" + "+B.AddedScale; [G,K]=findgroups(labels); M=splitapply(@mean,B.IncrementalContribution,G);barh(ax,categorical(K),M);xline(ax,0,':');xlabel(ax,'Change in F1 (pp)');title(ax,'(b)  Added scale');
ax=nexttile; C.ContributionType=replace(C.ContributionType,"Private","Scale-specific");boxchart(ax,categorical(C.Fusion),C.Contribution,'GroupByColor',categorical(C.ContributionType));yline(ax,0,':');ylabel(ax,'Change in F1 (pp)');title(ax,'(c)  Component contribution');legend(ax,'Location','best');xtickangle(ax,30);
fig.Name = 'Figure 3 - Multiscale fusion'; drawnow;
end
