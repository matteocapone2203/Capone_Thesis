function [a, e, i, OM, om, th] = car2kep(rr, vv, mu)

% Transformation from cartesian coordinates to Keplerian parameters
%
% ----------------------------------------------------------------
% Input arguments:
% rr        [3x1]   position vector         [km]
% vv        [3x1]   velocity vector         [km/s]
% mu        [3x1]   gravitational parameter         [km^3/s^2]
%
% ----------------------------------------------------------------
% Output arguments:
% a         [1x1]   semi-major axis         [km]
% e         [1x1]   eccentricity            [-]
% i         [1x1]   inclination             [rad]
% OM        [1x1]   RAAN                    [rad]
% om        [1x1]   pericenter anomaly      [rad]
% th        [1x1]   true anomaly            [rad]
% ----------------------------------------------------------------

r = norm(rr); 
v = norm(vv);
vr = (vv' * rr) / r;

hv = cross(rr,vv);
h = norm(hv);

i = acos(hv(3)/h);

if i == 0
    N = [1;0;0];
    % warning("Since i = 0, N has been set conventionally to [1;0;0]")
else
    N = cross([0;0;1],hv) / norm(cross([0;0;1],hv));
end

if (N(2) >= 0)
    OM = acos(N(1));
else
    OM = 2 * pi - acos(N(1));
end

ev = 1/mu * ((v^2 - mu/r)*rr - vr * r * vv);
e = norm(ev);

if e == 0
    ev = N;
    warning("Since e = 0, e_vector has been set equal to N")
    p_hat = cross(hv/h,ev);

    om = 0;
    th = atan2((rr' * p_hat) / r, (rr' * ev) / r);
else
    if ev(3) == 0 && ev(2) >= 0
        om = acos((N' * ev) / e);
    elseif (ev(3) > 0)
        om = acos((N' * ev) / e);
    else
        om = 2 * pi - acos(N' * ev / e);
    end

    if (vr >= 0)
        th = acos( (rr' * ev) / (e * r));
    else
        th = 2 * pi - acos( (rr' * ev) / (e * r));
    end
end

eps = 1/2 * v^2 - mu/r;
if eps == 0
    a = r;
    warning("Orbit is parabolic (a -> inf), returned p semi-latus rectum")
else
    a = - mu / (2 * eps);
end


end