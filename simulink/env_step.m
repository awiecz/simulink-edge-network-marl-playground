function [env, obs, reward, done, info] = env_step(env, action)

    if nargin < 1
        error("env_step requires an env struct. Call [env,~] = env_reset() first.");
    end

    %  Default action if empty
    if nargin < 2 || isempty(action)
        action = [1 1 1 1 1];
    end

    % Ensure correct action vector size
    action = double(action(:)');  % row vector
    if numel(action) ~= 5
        error("Action must be a 1x5 vector [actA actB actC actD actE].");
    end

    % Read action argument and set the five MATLAB action values
    actA = action(1);
    actB = action(2);
    actC = action(3);
    actD = action(4);
    actE = action(5);

    % Get the model and start/end times
    mdl = env.modelName;
    t0  = env.t;
    t1  = min(env.t + env.dt, env.tEnd);

    % ---- Build SimulationInput ----
    simin = Simulink.SimulationInput(mdl);

    simin = simin.setModelParameter( ...
        "StartTime", num2str(t0), ...
        "StopTime",  num2str(t1), ...
        "SaveFinalState","on", ...
        "ReturnWorkspaceOutputs","on");

    % ---- Inject actions via MATLAB globals ----
    set_edge_actions(actA, actB, actC, actD, actE);
    assignin('base', 'actA', actA);
    assignin('base', 'actB', actB);
    assignin('base', 'actC', actC);
    assignin('base', 'actD', actD);
    assignin('base', 'actE', actE);

    % ---- Set previous state ----
    % Read the SimState from the MATLAB base workspace
    simin = simin.setInitialState(evalin('base', 'marl_sim_x'));

    % ---- Run simulation step ----
    try
        out = sim(simin);
    catch ME
        fprintf('[env_step ERROR] sim() failed at t=[%.1f, %.1f]\n', t0, t1);
        fprintf('  Primary: %s\n', ME.message);
        for k = 1:numel(ME.cause)
            fprintf('  Cause %d: %s\n', k, ME.cause{k}.message);
        end
        rethrow(ME);
    end

    % Write the new SimState back to the base workspace
    assignin('base', 'marl_sim_x', out.xFinal);
    env.t = t1;

    % Extract observation
    obs = extract_obs_from_out(out);

    % Persist queue lengths and link delays for load-aware routing in the next step.
    assignin('base', 'qNb_A_last', obs.qA);
    assignin('base', 'qNb_B_last', obs.qB);
    assignin('base', 'qNb_C_last', obs.qC);
    assignin('base', 'qNb_D_last', obs.qD);
    assignin('base', 'qNb_E_last', obs.qE);
    assignin('base', 'lNb_A_last', obs.lA);
    assignin('base', 'lNb_B_last', obs.lB);
    assignin('base', 'lNb_C_last', obs.lC);
    assignin('base', 'lNb_D_last', obs.lD);
    assignin('base', 'lNb_E_last', obs.lE);

    % ---- Latency computation ----
    % Instantaneous per-node latency: queue wait + service time at end of step.
    LA = obs.wA + obs.sA;
    LB = obs.wB + obs.sB;
    LC = obs.wC + obs.sC;
    LD = obs.wD + obs.sD;
    LE = obs.wE + obs.sE;

    % Per-node step departures (for logging and drop-rate normalisation).
    stepDepartedA = max(0, obs.dA - env.prevDA);
    stepDepartedB = max(0, obs.dB - env.prevDB);
    stepDepartedC = max(0, obs.dC - env.prevDC);
    stepDepartedD = max(0, obs.dD - env.prevDD);
    stepDepartedE = max(0, obs.dE - env.prevDE);
    stepDeparted  = stepDepartedA + stepDepartedB + stepDepartedC + stepDepartedD + stepDepartedE;

    % Departure-weighted combined latency for logging (not used in reward).
    stepLatency = (LA * max(stepDepartedA,1) + ...
                   LB * max(stepDepartedB,1) + ...
                   LC * max(stepDepartedC,1) + ...
                   LD * max(stepDepartedD,1) + ...
                   LE * max(stepDepartedE,1)) / max(stepDeparted, 1);

    env.prevDA = obs.dA;  env.prevDB = obs.dB;  env.prevDC = obs.dC;
    env.prevDD = obs.dD;  env.prevDE = obs.dE;

    % ---- Drop computation ----
    dropTot = obs.dropA + obs.dropB + obs.dropC + obs.dropD + obs.dropE;

    stepDropA = max(0, obs.dropA - env.prevDropA);
    stepDropB = max(0, obs.dropB - env.prevDropB);
    stepDropC = max(0, obs.dropC - env.prevDropC);
    stepDropD = max(0, obs.dropD - env.prevDropD);
    stepDropE = max(0, obs.dropE - env.prevDropE);
    stepDrops = stepDropA + stepDropB + stepDropC + stepDropD + stepDropE;

    env.prevDropA = obs.dropA;
    env.prevDropB = obs.dropB;
    env.prevDropC = obs.dropC;
    env.prevDropD = obs.dropD;
    env.prevDropE = obs.dropE;

    % Per-node drop rates
    stepDropRateA = min(1.0, stepDropA / max(stepDepartedA + stepDropA, 1));
    stepDropRateB = min(1.0, stepDropB / max(stepDepartedB + stepDropB, 1));
    stepDropRateC = min(1.0, stepDropC / max(stepDepartedC + stepDropC, 1));
    stepDropRateD = min(1.0, stepDropD / max(stepDepartedD + stepDropD, 1));
    stepDropRateE = min(1.0, stepDropE / max(stepDepartedE + stepDropE, 1));

    % Combined drop rate for logging
    stepArrivals = stepDeparted + stepDrops;
    stepDropRate = min(1.0, stepDrops / max(stepArrivals, 1));

    % ---- Reward ----
    % alpha: latency weight per node.  beta: drop-rate penalty.
    alpha = 1.0;
    beta  = 2.5;
    rewardA = -(alpha * LA + beta * stepDropRateA);
    rewardB = -(alpha * LB + beta * stepDropRateB);
    rewardC = -(alpha * LC + beta * stepDropRateC);
    rewardD = -(alpha * LD + beta * stepDropRateD);
    rewardE = -(alpha * LE + beta * stepDropRateE);
    reward  = (rewardA + rewardB + rewardC + rewardD + rewardE) / 5.0;

    % Determine if done
    done = (env.t >= env.tEnd - 1e-12);

    % Dump information statistics for agent training or debugging
    info = struct("stepLatency",stepLatency, ...
                  "stepDeparted",stepDeparted, ...
                  "LA",LA,"LB",LB,"LC",LC,"LD",LD,"LE",LE, ...
                  "lA",obs.lA,"lB",obs.lB,"lC",obs.lC,"lD",obs.lD,"lE",obs.lE, ...
                  "t0",t0,"t1",t1, ...
                  "stepDropA",stepDropA,"stepDropB",stepDropB,"stepDropC",stepDropC, ...
                  "stepDropD",stepDropD,"stepDropE",stepDropE, ...
                  "stepDrops",stepDrops,"stepDropRate",stepDropRate,"dropTot",dropTot, ...
                  "rewardA",rewardA,"rewardB",rewardB,"rewardC",rewardC, ...
                  "rewardD",rewardD,"rewardE",rewardE, ...
                  "echoActA",actA,"echoActB",actB,"echoActC",actC, ...
                  "echoActD",actD,"echoActE",actE);
end

function obs = extract_obs_from_out(out)
    % Creates the struct obs from observed MATLAB workspace variables
    obs = struct();
    obs.wA = safeLastTS(out.qA_w);   obs.wB = safeLastTS(out.qB_w);   obs.wC = safeLastTS(out.qC_w);
    obs.wD = safeLastTS(out.qD_w);   obs.wE = safeLastTS(out.qE_w);
    obs.sA = safeLastTS(out.srvA_s); obs.sB = safeLastTS(out.srvB_s); obs.sC = safeLastTS(out.srvC_s);
    obs.sD = safeLastTS(out.srvD_s); obs.sE = safeLastTS(out.srvE_s);
    % lX = mean outgoing offload delay from each edge node (ring: 2 neighbours each)
    obs.lA = (safeLastTS(out.linkAB_s) + safeLastTS(out.linkAE_s)) / 2;
    obs.lB = (safeLastTS(out.linkBA_s) + safeLastTS(out.linkBC_s)) / 2;
    obs.lC = (safeLastTS(out.linkCB_s) + safeLastTS(out.linkCD_s)) / 2;
    obs.lD = (safeLastTS(out.linkDC_s) + safeLastTS(out.linkDE_s)) / 2;
    obs.lE = (safeLastTS(out.linkED_s) + safeLastTS(out.linkEA_s)) / 2;

    obs.dA = safeLastTS(out.depA);   obs.dB = safeLastTS(out.depB);   obs.dC = safeLastTS(out.depC);
    obs.dD = safeLastTS(out.depD);   obs.dE = safeLastTS(out.depE);

    obs.dropA = safeLastTS(out.dropA);
    obs.dropB = safeLastTS(out.dropB);
    obs.dropC = safeLastTS(out.dropC);
    obs.dropD = safeLastTS(out.dropD);
    obs.dropE = safeLastTS(out.dropE);

    % Queue lengths
    if isfield(out, 'qA_n')
        obs.qA = safeLastTS(out.qA_n);
        obs.qB = safeLastTS(out.qB_n);
        obs.qC = safeLastTS(out.qC_n);
        obs.qD = safeLastTS(out.qD_n);
        obs.qE = safeLastTS(out.qE_n);
    else
        obs.qA = obs.wA;
        obs.qB = obs.wB;
        obs.qC = obs.wC;
        obs.qD = obs.wD;
        obs.qE = obs.wE;
    end
end

function v = safeLastTS(ts)
    % Returns last sample of a timeseries, or 0 if empty/missing
    v = 0;
    try
        if isa(ts, "timeseries") && ~isempty(ts.Data)
            v = ts.Data(end);
        end
    catch
        v = 0;
    end
end