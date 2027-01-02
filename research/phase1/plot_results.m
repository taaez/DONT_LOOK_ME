% DON'T LOOK ME - 45-run phase 1, MATLAB R2020a+ recommended.
% Run this script from any directory. All input files are beside it.
clear; close all; clc
root=fileparts(mfilename('fullpath'));
T=readtable(fullfile(root,'summary.csv'),'TextType','string');
R=readtable(fullfile(root,'runs.csv'),'TextType','string');
U=readtable(fullfile(root,'resource_trace.csv'),'TextType','string');
K=readtable(fullfile(root,'tracking_states.csv'),'TextType','string');
L=readtable(fullfile(root,'limits.csv'),'TextType','string');
out=fullfile(root,'matlab_figures'); if ~exist(out,'dir'), mkdir(out); end
pal=[0 .447 .741; .850 .325 .098; .929 .694 .125; .494 .184 .556; .466 .674 .188; .301 .745 .933; .635 .078 .184];
set(groot,'defaultAxesColorOrder',pal,'defaultAxesBox','on','defaultAxesTickDir','in','defaultAxesFontSize',11,'defaultFigureColor','w','defaultLineLineWidth',1.5);
S=sortrows(T(T.mode=="base" & T.cores==4 & T.cap==0,:),'size');
C=sortrows(T(T.mode=="base" & T.size==320 & T.cap==0,:),'cores');
F=sortrows(T(T.mode=="base" & T.size==320 & T.cores==4,:),'cap');
fig=figure('Name','Input size','Position',[100 100 1030 390]); tiledlayout(1,2);
nexttile; hold on; errorbar(S.size,S.fps,S.fps_sd,'o-','CapSize',7);
q=R(R.mode=="base" & R.cores==4 & R.cap==0,:); scatter(q.size,q.fps,18,pal(2,:),'filled');
yline(15,'--'); yline(30,'--'); ylim([0 33]); xticks(S.size); grid on; xlabel('Requested input size'); ylabel('FPS'); title('Throughput (mean +/- SD)');
nexttile; errorbar(S.size,S.inf_ms,S.inf_ms_sd,'o-'); hold on; plot(S.size,S.wall_ms,'s--'); xticks(S.size); grid on; xlabel('Requested input size'); ylabel('ms/frame'); legend('Inference','Total wall time','Location','northwest'); title('Inference vs total'); savepair(fig,out,'01_size');
fig=figure('Name','Cores & cap','Position',[100 100 1030 390]); tiledlayout(1,2);
nexttile; errorbar(C.cores,C.fps,C.fps_sd,'o-'); hold on; q=R(R.mode=="base" & R.size==320 & R.cap==0,:); scatter(q.cores,q.fps,18,pal(2,:),'filled'); xticks([1 2 4]); ylim([0 10.5]); grid on; xlabel('Allowed cores'); ylabel('FPS'); title('Affinity scaling');
nexttile; bar(1:3,F.fps); hold on; errorbar(1:3,F.fps,F.fps_sd,'k.'); xticks(1:3); xticklabels({'Unlimited','15','30'}); ylim([0 10.5]); grid on; xlabel('FPS cap'); ylabel('FPS'); title('FPS cap setting'); savepair(fig,out,'02_core_cap');
fig=figure('Name','Stage timing','Position',[100 100 1030 450]); X=[S.pre_ms S.inf_ms S.post_ms S.predict_overhead_ms S.mask_ms];
bar(categorical(string(S.size)),[X S.wall_ms-sum(X,2)],'stacked'); hold on; yline(1000/30,'--','30 FPS budget'); grid on; xlabel('Requested input size'); ylabel('ms/frame'); title('Non-overlapping time breakdown'); legend('Pre','Inference','Post','Predict overhead','Mask','Other wall time','Location','northwest'); savepair(fig,out,'03_stages');
fig=figure('Name','Resources','Position',[100 100 1030 390]); tiledlayout(1,2);
nexttile; errorbar(S.size,S.rss_peak_mib,S.rss_peak_mib_sd,'o-'); hold on; plot(S.size,S.rss_mean_mib,'s--'); xticks(S.size); ylim([400 505]); grid on; xlabel('Requested input size'); ylabel('RSS (MiB)'); title('Resident memory'); legend('Sampled peak','Mean','Location','northwest');
nexttile; bar(categorical(string(C.cores)),[C.cpu_pct 100*C.cores]); grid on; xlabel('Allowed cores'); ylabel('CPU % (1 core=100%)'); title('Process use vs capacity'); legend('Process CPU','Affinity capacity','Location','northwest'); savepair(fig,out,'04_memory_cpu');
fig=figure('Name','Thermal','Position',[100 100 1030 390]); tiledlayout(1,2);
sizes=S.size; q=U(U.mode=="base",:);
nexttile; hold on; for i=1:numel(sizes), t=q(q.size==sizes(i),:); plot(t.elapsed_s/60,t.temp_c,'DisplayName',string(sizes(i))); end; grid on; title('Temperature (repeat 1)'); xlabel('Elapsed (min)'); ylabel('deg C'); legend('Location','best');
nexttile; hold on; for i=1:numel(sizes), t=q(q.size==sizes(i),:); plot(t.elapsed_s/60,t.rss_mib,'DisplayName',string(sizes(i))); end; grid on; title('RSS (repeat 1)'); xlabel('Elapsed (min)'); ylabel('MiB'); legend('Location','best'); savepair(fig,out,'05_thermal');
fig=figure('Name','Tracking','Position',[100 100 1030 390]); tiledlayout(1,2);
V=sortrows(T(T.size==320 & T.cores==4 & T.cap==0,:),'mode');
nexttile; bar(1:2,V.fps); hold on; errorbar(1:2,V.fps,V.fps_sd,'k.'); xticks(1:2); xticklabels({'Base','Tracking'}); ylim([0 10.5]); grid on; ylabel('FPS'); title('Tracking cost');
nexttile; states=["DETECTED","TRACKED","COVERED"]; counts=arrayfun(@(i)sum(K.count(K.state==states(i))),1:3); bar(1:3,counts/sum(counts)*100); xticks(1:3); xticklabels(states); grid on; ylabel('Tracking frames (%)'); title('States (not exposure rate)'); savepair(fig,out,'06_tracking');
fig=figure('Name','Input limit','Position',[100 100 1030 390]); tiledlayout(1,2);
area=S.size.*ceil(S.size*9/16/32)*32/1e6; coeff=polyfit(area,S.wall_ms,1);
nexttile; hold on; x=linspace(min(area),max(area),100); plot(x,polyval(coeff,x)); x=linspace(0,min(area),50); plot(x,polyval(coeff,x),'--'); scatter(area,S.wall_ms,30,'k','filled'); yline(1000/30,':'); grid on; xlabel('Estimated padded area (Mpixel)'); ylabel('ms/frame'); title('Model estimate (shape assumed)'); legend('Within data range','Extrapolation','Measured','30 FPS budget','Location','northwest');
nexttile; plot(L.target_fps,L.estimated_size,'o--'); hold on; plot(L.target_fps,L.measured_size,'s-'); yline(256,':'); grid on; xlabel('Target FPS'); ylabel('Requested input size'); title('Performance limit (not accuracy)'); legend('Model candidate','Measured feasible','Lowest tested size'); savepair(fig,out,'07_limits');
disp('Saved .fig and .png to matlab_figures. Estimates are not actual measurements.')
function savepair(fig,out,name)
    savefig(fig,fullfile(out,[name '.fig']));
    exportgraphics(fig,fullfile(out,[name '.png']),'Resolution',250);
end
