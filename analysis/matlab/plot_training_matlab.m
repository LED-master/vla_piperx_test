% plot_training_matlab.m
% 用 MATLAB 画 pi0.5 训练过程图（loss / lr / grad norm / step time）
%
% 用法：把 train_metrics.csv 和本文件放同一目录，在 MATLAB 里直接运行本脚本。
% 输出：matlab_fig_train_loss.png
%       matlab_fig_train_lr_grad.png
%       matlab_fig_train_speed.png
%       matlab_fig_train_dashboard.png

clear; clc; close all;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end

csv_path = fullfile(script_dir, 'train_metrics.csv');
if ~isfile(csv_path)
    error('找不到 %s，请把 train_metrics.csv 放在与本脚本同一目录', csv_path);
end

T = readtable(csv_path);
step = T.step;

blue   = [31 119 180]/255;
orange = [255 127 14]/255;
green  = [44 160 44]/255;
red    = [214 39 40]/255;

% ---------- 1. Loss ----------
f1 = figure('Color', 'w', 'Position', [100 100 1100 460]);
plot(step, T.loss, '-', 'Color', blue, 'LineWidth', 1.8);
grid on;
xlabel('Step', 'FontSize', 12);
ylabel('Loss', 'FontSize', 12);
title(sprintf('pi0.5 Training Loss   (final = %.4f)', T.loss(end)), ...
      'FontWeight', 'bold', 'FontSize', 13);
set(gca, 'FontSize', 11, 'Box', 'on');
save_png(f1, fullfile(script_dir, 'matlab_fig_train_loss.png'));

% ---------- 2. Learning rate + Gradient norm ----------
f2 = figure('Color', 'w', 'Position', [100 100 1240 460]);

subplot(1, 2, 1);
plot(step, T.lr, '-', 'Color', orange, 'LineWidth', 1.8);
grid on;
xlabel('Step', 'FontSize', 12);
ylabel('Learning rate', 'FontSize', 12);
title('Learning rate', 'FontWeight', 'bold', 'FontSize', 13);
set(gca, 'FontSize', 11, 'Box', 'on');

subplot(1, 2, 2);
plot(step, T.grdn, '-', 'Color', green, 'LineWidth', 1.8);
grid on;
xlabel('Step', 'FontSize', 12);
ylabel('Gradient norm', 'FontSize', 12);
title('Gradient norm', 'FontWeight', 'bold', 'FontSize', 13);
set(gca, 'FontSize', 11, 'Box', 'on');

save_png(f2, fullfile(script_dir, 'matlab_fig_train_lr_grad.png'));

% ---------- 3. Step time ----------
f3 = figure('Color', 'w', 'Position', [100 100 1100 460]);
plot(step, T.updt_s, '-', 'Color', blue, 'LineWidth', 1.8); hold on;
plot(step, T.data_s, '-', 'Color', orange, 'LineWidth', 1.2);
grid on;
xlabel('Step', 'FontSize', 12);
ylabel('Seconds per step', 'FontSize', 12);
legend({'update time (updt\_s)', 'data loading (data\_s)'}, 'Location', 'best');
title(sprintf('Training speed   (median update = %.3f s/step)', median(T.updt_s)), ...
      'FontWeight', 'bold', 'FontSize', 13);
set(gca, 'FontSize', 11, 'Box', 'on');
save_png(f3, fullfile(script_dir, 'matlab_fig_train_speed.png'));

% ---------- 4. 2x2 Dashboard for slides ----------
f4 = figure('Color', 'w', 'Position', [100 50 1400 820]);

subplot(2, 2, 1);
plot(step, T.loss, '-', 'Color', blue, 'LineWidth', 1.8); grid on;
xlabel('Step'); ylabel('Loss');
title(sprintf('Loss (final %.4f)', T.loss(end)), 'FontWeight', 'bold');
set(gca, 'FontSize', 10, 'Box', 'on');

subplot(2, 2, 2);
plot(step, T.lr, '-', 'Color', orange, 'LineWidth', 1.8); grid on;
xlabel('Step'); ylabel('Learning rate'); title('Learning rate', 'FontWeight', 'bold');
set(gca, 'FontSize', 10, 'Box', 'on');

subplot(2, 2, 3);
plot(step, T.grdn, '-', 'Color', green, 'LineWidth', 1.8); grid on;
xlabel('Step'); ylabel('Gradient norm'); title('Gradient norm', 'FontWeight', 'bold');
set(gca, 'FontSize', 10, 'Box', 'on');

subplot(2, 2, 4);
plot(step, T.updt_s, '-', 'Color', blue, 'LineWidth', 1.8); grid on;
xlabel('Step'); ylabel('Seconds / step'); title('Step time', 'FontWeight', 'bold');
set(gca, 'FontSize', 10, 'Box', 'on');

sgtitle('pi0.5 Fine-tuning on Piper X (L40S, batch 8, 3000 steps, 1.02 epoch)', ...
        'FontWeight', 'bold', 'FontSize', 14);
save_png(f4, fullfile(script_dir, 'matlab_fig_train_dashboard.png'));

disp('MATLAB figures saved:');
disp(['  ' fullfile(script_dir, 'matlab_fig_train_loss.png')]);
disp(['  ' fullfile(script_dir, 'matlab_fig_train_lr_grad.png')]);
disp(['  ' fullfile(script_dir, 'matlab_fig_train_speed.png')]);
disp(['  ' fullfile(script_dir, 'matlab_fig_train_dashboard.png')]);

% ---------- Local helper ----------
function save_png(fig, filename)
    try
        exportgraphics(fig, filename, 'Resolution', 300);
    catch
        print(fig, filename, '-dpng', '-r300');
    end
end
