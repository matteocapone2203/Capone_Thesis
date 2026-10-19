function [rr, vv] = kep2car (a, e, i, OM, om, th, mu)

% Transformation from Keplerian parameters to cartesian coordinates
%
% ----------------------------------------------------------------
% Input arguments:
% a         [1x1]   semi-major axis         [km]
% e         [1x1]   eccentricity            [-]
% i         [1x1]   inclination             [rad]
% OM        [1x1]   RAAN                    [rad]
% om        [1x1]   pericenter anomaly      [rad]
% th        [1x1]   true anomaly            [rad]
% mu        [3x1]   gravitational parameter         [km^3/s^2]
%
% For parabolic trajectories input semi-latus rectum instead of a
% ----------------------------------------------------------------
% Output arguments:
% rr        [3x1]   position vector         [km]
% vv        [3x1]   velocity vector         [km/s]
% ----------------------------------------------------------------

R_OM = [cos(OM), sin(OM), 0;
        -sin(OM),cos(OM), 0;
        0,  0,  1];

R_i = [1,  0,  0;
       0, cos(i), sin(i);
       0, -sin(i), cos(i)];

R_om = [cos(om), sin(om), 0;
        -sin(om),cos(om), 0;
        0,  0,  1];

T = R_om * R_i * R_OM;
Tinv = T';

if e == 1
    p = a;
else
    p = a * (1 - e^2);
end

r = p / (1 + e * cos(th));

rpf = r * [cos(th); sin(th); 0];
vpf = sqrt(mu / p) * [- sin(th); e + cos(th); 0];

rr = Tinv * rpf;
vv = Tinv * vpf;

end