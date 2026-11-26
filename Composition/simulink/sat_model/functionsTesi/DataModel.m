% Satellite
sat.M = 10; % kg

sat.Ix = 0.05875745; % kg*m2
sat.Iy = 0.30797179;
sat.Iz = 0.31588100;
sat.I = diag([sat.Ix,sat.Iy,sat.Iz]);
sat.Iinv = sat.I\eye(3);

rng(0)
sat.Jb = rand(3,1);
sat.Jb = 4e-3 * sat.M * sat.Jb / norm(sat.Jb); % Residual magnetic induction A * m2

R = [0.00000000,  0.49988958,  0.86608914;
     1.00000000,  0.00000000,  0.00000000; 
     0.00000000,  0.86608914, -0.49988958]; % From original to inertial
sat.N = (R * [0 -cos(pi/4) cos(pi/4); 0 cos(pi/4) -cos(pi/4); 0 -cos(pi/4) cos(pi/4); 0 cos(pi/4) -cos(pi/4)]')';
sat.A = 1e-2 * [6; 6; 12; 12]; %m2
sat.rf = ( R * [0 (0.05 + 0.15 * cos(pi/4)) (0.15 + 0.15 * sin(pi/4)); 0 (0.05 + 0.15 * cos(pi/4)) (0.15 + 0.15 * sin(pi/4));
                0 -(0.05 + 0.3 * cos(pi/4)) -(0.15 + 0.3 * sin(pi/4)); 0 -(0.05 + 0.3 * cos(pi/4)) -(0.15 + 0.3 * sin(pi/4))]')'; % m
clear R
sat.rhos = [0.1; 0.1; 0.1; 0.1];
sat.rhod = 0.1 * ones(4,1);

sat.Cd = 2.2;

% Sensors
sens.r_ss = [1/sqrt(3); 1/sqrt(3); -1/sqrt(3)];

rng("shuffle")
am = -0.0001;
bm = 0.0001;
sens.theta = am + (bm-am)*rand();
sens.psi = am + (bm-am)*rand();
sens.phi = am + (bm-am)*rand();
clear am bm

sens.Ts = 0.10; 
sens.Dw = [1.00*2.9089*1e-5; 1.00*2.9089*1e-5];

a = -3.99971*1e-5;
b = 3.99971*1e-5;
biasx = a + (b-a)*rand();
biasy = a + (b-a)*rand();
sens.bias = [biasx; biasy];
clear a b biasx biasy

sens.bias_p = 0.001; %1 meter
sens.Dw_p = 1e-7;
sens.Db_p = 1;
sens.bias_v = 3e-5; %3 cm per second (km/s)
sens.scaleFactorV = 0.001;
sens.Dw_v = 1e-5;
sens.Db_v = 1e-2;

sens.gyro_bias = [1e-5; -1e-5; 0.5e-5]; % [rad/s]
sens.gyro_noise = [1e-9; 1e-9; 1e-9]; % [(rad/s)^2]

%Attitude Det
control.alpha = diag([0.2 0.2 0.2 0.2 0.2]);


% Orbit Data
orbit.a = astroConstants(23) + 540;
orbit.e = 0;
orbit.inc = deg2rad(98);
orbit.OM = deg2rad(337.5);
orbit.om = 0;
orbit.th = 0;
environment.mu = astroConstants(13);

[orbit.r0, orbit.v0] = kep2car(orbit.a, orbit.e, orbit.inc, orbit.OM, orbit.om, orbit.th, environment.mu);

orbit.n = sqrt(environment.mu / orbit.a^3);
orbit.T = 2*pi / orbit.n;

% Environment Data
environment.G = astroConstants(1) * 10^9;   %6.67259 * 10^-11;  N * m2 / kg2
environment.Mt = 5.972 * 10^24; %kg
environment.Rt = astroConstants(23); %km
environment.we = 2 * pi / (86164.0905); % rad/s

environment.S_w = 2 * pi / (365.25 * 24 * 60 * 60); %rad/s
environment.S_eps = deg2rad(23.45); %rad
environment.au = 149597870.707; %km

environment.P_sun = 1358 / (astroConstants(5) * 1000); % N/m2

environment.H0 = sqrt((-29404.8)^2 + (-1450.9)^2 + (4652.5)^2); % nanoT
environment.alpha_mag = deg2rad(11.5);

environment.rho = 2.26e-13; %kg/m3

% Control
control.control_options = ["De-tumbling", "Slew", "Tracking", "No Control"];
control.K =  [ 0.0128768701500845	  3.63776721960005e-08	 8.65763152104331e-18	0.000572945176632527	-1.87490169515756e-06	1.55272934014915e-19
               6.94043845853560e-09	  0.0212279961211426	 4.07629136814325e-17	1.87489729056237e-06	 0.000571714092311625	1.30998559145592e-18
               5.21949480302827e-19	 -2.92514006407046e-18	 0.0214449813893329	    5.05284885569737e-20	-1.58509503307577e-19	0.000572055673320777];
control.L =  [ 0.689291131925880	 -0.517748053495111	   0	               -1.62548650808200e-07	0	                    0
               0.518517594343529	  0.689291131925880	   0	                0	                   -4.03277610972432e-06	0
               0	                  0	                   0.678894311127700  -0.514431405499450	    0	                    -2.85814317802744e-06
               1	                  0	                   0.514431405499450	0.678894311127700	    0	                    0
               0	                  1	                   0	                0	                    3.14140452717206	    0
               0                	  0	                   1	                0	                    0	                    1.24164034078750];

control.A_hat = [ -0.172322782981470    0.129674757390199	0	                0	                0	                0
                  -0.129674757390199   -0.172322782981470	0	                0	                0	                0
                   0	                0	               -0.169723577781925	0.128607851374862	0	                0
                   0	                0	               -0.128607851374862  -0.169723577781925	0	                0
                   0	                0	                0	                0	               -0.785351131793015	0
                   0	                0	                0	                0	                0	               -0.310410085196875];
control.B_hat = [ 17.0191184266846	0	                0	                0.172322782981470  -0.128723781324514	0	               -1.62548650808200e-07	0	                    0
                  0	                3.24705064707388	0	                0.129493322172932	0.172322782981470	0	                0	                   -4.03277610972432e-06	0
                  0	                0	                3.16574912704468	0	                0	                0.169723577781925  -0.128607851374862	    0	                   -2.85814317802744e-06
                  0	                0	                0	                1	                0	                0.128607851374862	0.169723577781925	    0	                    0
                  0	                0	                0	                0	                1	                0	                0	                    0.785351131793015	    0
                  0	                0	                0	                0	                0	                1	                0	                    0	                    0.310410085196875];

control.C_hat = eye(6);
control.D_hat = zeros(6,9);

control.A_target = -1 * ones(3);
control.w_target = [-1 -1 -1];

%Actuator
act.beta = deg2rad(54.73);
act.W = [1;2;3;4];
act.hr = [0.2288; 0.2288; 0.2288; 0.2288];
act.deltai = [deg2rad(0); deg2rad(0); deg2rad(0); deg2rad(0)];

act.A_hat = [-0.785500000000000	0	                0
              0	               -0.310500000000000	0
              0	                0	               -0.172500000000000];
act.B_hat = [ 17.0191184266846	0	                0	                0.785500000000000	0	                0
              0	                3.24705064707388	0	                0	                0.310500000000000	0
              0	                0	                3.16574912704468	0	                0	                0.172500000000000];
act.C_hat = eye(3);
act.D_hat = zeros(3,6);

% Simulation
sm.w_toll = -1;
sm.alpha_toll = -1;
