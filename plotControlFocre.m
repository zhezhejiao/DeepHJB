close all
clear
clc

control = load('data\control.mat');
control_ref = load('data\control_ref.mat');
t= load('data\time.mat');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
control_PINN = squeeze(mean(control.control,2));
control_Ref = control_ref.control;
T_arr = t.time;

select_axis=[4,8,12,16,21,24];

figure(1)
plot(T_arr,control_PINN(:,select_axis(1)),'r-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(1)),'ro', 'MarkerSize', 4, 'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'r');

plot(T_arr,control_PINN(:,select_axis(2)),'k-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(2)),'k^', 'MarkerSize', 4, 'MarkerFaceColor', 'k', 'MarkerEdgeColor', 'k');

plot(T_arr,control_PINN(:,select_axis(3)),'m-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(3)),'ms', 'MarkerSize', 5, 'MarkerFaceColor', 'm', 'MarkerEdgeColor', 'm');

plot(T_arr,control_PINN(:,select_axis(4)),'b-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(4)),'bd', 'MarkerSize', 5, 'MarkerFaceColor', 'b', 'MarkerEdgeColor', 'b');

plot(T_arr,control_PINN(:,select_axis(5)),'c-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(5)),'cp', 'MarkerSize', 6, 'MarkerFaceColor', 'c', 'MarkerEdgeColor', 'c');


plot(T_arr,control_PINN(:,select_axis(6)),'g-', 'LineWidth', 2)
hold on
plot(T_arr(1:2:end),control_Ref(1:2:end,select_axis(6)),'gs', 'MarkerSize', 5, 'MarkerFaceColor', 'g', 'MarkerEdgeColor', 'g');

axis([0 1 -2.0 1.0])
xlabel('$time$','Interpreter','latex','FontSize',16) % Sets the font size and type for the x-axis label
ylabel('$control$','Interpreter','latex','FontSize',16) % Sets the font size and type for the y-axis label
set(gca,'FontSize',16,'FontName','Times New Roman')
% 
% legend('boxon', 'Location', 'best')
% 
% name1 = ['u_',num2str(select_axis(1))];
% name2 = ['u_',num2str(select_axis(2))];
% name3 = ['u_',num2str(select_axis(3))];
% name4 = ['u_',num2str(select_axis(4))];
% name5 = ['u_',num2str(select_axis(5))];
% name6 = ['u_',num2str(select_axis(6))];
% legend([name1,' PINN'],[name1,' Ref'],[name2,' PINN'],[name2,' Ref'],[name3,' PINN'],[name3,' Ref'],[name4,' PINN'],[name4,' Ref'],...
%     [name5,' PINN'],[name5,' Ref'],[name6,' PINN'],[name6,' Ref'],'Interpreter','latex','FontSize',10, 'FontWeight', 'bold','Orientation', 'vertical');

saveas(gcf, 'u.fig')
saveas(gcf, 'u.eps')
saveas(gcf, 'u.png')




