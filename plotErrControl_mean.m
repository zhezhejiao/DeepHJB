close all
clear
clc

control_it = load('data\control_it.mat');
control_ref = load('data\control_ref.mat');
t= load('data\time.mat');

T_arr = t.time;
control_PINN_it = control_it.control;
control_Ref = single(control_ref.control);

select_axis=[4,8,12,16,21,24];

[Num_it,Num_t,Num_dim] = size(control_PINN_it);
l2_err = zeros(Num_it,Num_dim);
for it=1:Num_it
   PINN_it =  squeeze(control_PINN_it(it,:,:));
   it_err = trapz(T_arr,(PINN_it - control_Ref).^2,1);
   l2_err(it,:) = it_err;
end
l2_err_mean = mean(l2_err,2);

it_num_arr = [1:Num_it]*100;

%% Extract folder suffix number
curr_dir = pwd;
tokens = regexp(curr_dir, '_(\d+)$', 'tokens');
folder_suffix = tokens{1}{1};

%% Parse training_log.txt
fid = fopen('data\training_log.txt', 'r');
log_text = fread(fid, '*char')';
fclose(fid);

% Adam iterations
adam_tokens = regexp(log_text, 'iter is (\d+),', 'tokens');
adam_iters = str2double(adam_tokens{end}{1}) + 100;

% LBFGS iterations
lbfgs_tokens = regexp(log_text, '\[LBFGS\] Iter: (\d+)', 'tokens');
lbfgs_iters = str2double(lbfgs_tokens{end}{1});

% Total training time
time_token = regexp(log_text, 'All steps finished,total_time is ([\d.]+)s', 'tokens');
total_time = str2double(time_token{1}{1});

%% Save to .mat file
save(['results_' folder_suffix '.mat'], 'l2_err_mean', 'it_num_arr', ...
    'adam_iters', 'lbfgs_iters', 'total_time');

figure(1)
semilogy(it_num_arr,l2_err(:,select_axis(1)),'r-', 'LineWidth', 1.5)
hold on
semilogy(it_num_arr,l2_err(:,select_axis(2)),'k-', 'LineWidth', 1.5)
semilogy(it_num_arr,l2_err(:,select_axis(3)),'m-', 'LineWidth', 1.5)
semilogy(it_num_arr,l2_err(:,select_axis(4)),'b-', 'LineWidth', 1.5)
semilogy(it_num_arr,l2_err(:,select_axis(5)),'c-', 'LineWidth', 1.5)
semilogy(it_num_arr,l2_err(:,select_axis(6)),'g-', 'LineWidth', 1.5)

xlabel('$iteration$','Interpreter','latex','FontSize',16) % Sets the font size and type for the x-axis label
ylabel('$L_2 \ error$','Interpreter','latex','FontSize',16) % Sets the font size and type for the y-axis label
set(gca,'FontSize',16,'FontName','Times New Roman')

saveas(gcf, 'l2.fig')
saveas(gcf, 'l2.eps')
saveas(gcf, 'l2.png')


figure(2)
semilogy(it_num_arr,l2_err_mean,'r-', 'LineWidth', 1.5)
axis([0 16000 0.00001 1.0])
xlabel('$iteration$','Interpreter','latex','FontSize',16) % Sets the font size and type for the x-axis label
ylabel('$mean \ L_2 \ error$','Interpreter','latex','FontSize',16) % Sets the font size and type for the y-axis label
set(gca,'FontSize',16,'FontName','Times New Roman')
grid on
saveas(gcf, 'l2_mean.fig')
saveas(gcf, 'l2_mean.eps')
saveas(gcf, 'l2_mean.png')



