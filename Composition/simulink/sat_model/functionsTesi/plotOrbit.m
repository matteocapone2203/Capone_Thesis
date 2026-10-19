function plotOrbit(a, e, i, OM, om, th0, thf, dth, mu, color)

% 3D orbit plot
%
%------------------------------------------------------
%
% Input arguments:
% a         [1x1]   semi-major axis         [km]
% e         [1x1]   eccentricity            [-]
% i         [1x1]   inclination             [rad]
% OM        [1x1]   RAAN                    [rad]
% om        [1x1]   pericenter anomaly      [rad]
% th0       [1x1]   initial true anomaly          [rad]
% thf       [1x1]   final true anomaly            [rad]
% dth       [1x1]   true anomaly step size        [rad]
% mu        [3x1]   gravitational parameter       [km^3/s^2]

%% 1
th_plot = th0: dth: thf;


%% 2 
rr_plot = zeros(3,length(th_plot));

for j = 1: length(th_plot)
    [rr_plot(:,j), ~] = kep2car(a, e, i, OM, om,th_plot(j),mu);
end

%% 3

plot3(rr_plot(1,:),rr_plot(2,:),rr_plot(3,:),color,'LineWidth',1.5)
axis equal
grid on
xlabel('x [km]'), ylabel('y [km]'), zlabel('z [km]')


end