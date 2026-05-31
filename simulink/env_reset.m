function [env, obs] = env_reset(modelName, dt, tEnd, seed)
    if nargin < 1, modelName = "edge_network"; end
    if nargin < 2, dt = 10.0; end
    if nargin < 3, tEnd = 40.0; end
    if nargin < 4, seed = -1; end  % -1 = do not reseed

    % Load the model once and keep it loaded for the entire training run.
    freshLoad = ~bdIsLoaded(modelName);
    if freshLoad
        load_system(modelName);
        % Clear any SimState cached in a previous session.
        if evalin('base', 'exist(''marl_sim_x0'', ''var'')')
            evalin('base', 'clear marl_sim_x0');
        end
    end

    % Seed MATLAB's RNG for reproducibility.
    if seed >= 0
        rng(seed);
    end

    % Create the new environment struct
    env = struct();
    env.modelName = modelName;
    env.dt = dt;
    env.t = 0.0;
    env.tEnd = tEnd;

    env.prevDA = 0.0;  env.prevDB = 0.0;  env.prevDC = 0.0;
    env.prevDD = 0.0;  env.prevDE = 0.0;

    env.prevDropA = 0.0;
    env.prevDropB = 0.0;
    env.prevDropC = 0.0;
    env.prevDropD = 0.0;
    env.prevDropE = 0.0;

    % Auto-configure NodeId on each EdgeDecisionA block so PacketEntry knows
    % which actX variable to read from the base workspace.
    nodeLetters = {'A', 'B', 'C', 'D', 'E'};
    for k = 1:5
        subsysPath = [modelName '/EdgeNode ' nodeLetters{k}];
        try
            blks = find_system(subsysPath, 'SearchDepth', 2);
            for j = 1:numel(blks)
                try
                    get_param(blks{j}, 'NodeId');   % throws if not EdgeDecisionA
                    set_param(blks{j}, 'NodeId', num2str(k));
                catch
                end
            end
        catch
        end
    end

    % Reset per-episode routing diagnostics (read back via get_route_stats).
    assignin('base', 'EDGE_ROUTE_COUNTS', zeros(1, 4));
    assignin('base', 'EDGE_QLEN_MAX', 0);

    % Initialise neighbour-queue and link-delay workspace vars.
    assignin('base', 'qNb_A_last', 0.0);
    assignin('base', 'qNb_B_last', 0.0);
    assignin('base', 'qNb_C_last', 0.0);
    assignin('base', 'qNb_D_last', 0.0);
    assignin('base', 'qNb_E_last', 0.0);
    assignin('base', 'lNb_A_last', 0.0);
    assignin('base', 'lNb_B_last', 0.0);
    assignin('base', 'lNb_C_last', 0.0);
    assignin('base', 'lNb_D_last', 0.0);
    assignin('base', 'lNb_E_last', 0.0);

    % edge_network_complex: burst disabled.
    % INTER_GEN_MU_X values are intentionally NOT overridden here — the
    % Simulink model's own values produce ~900 packets/40 s which is the
    % correct load regime. Overriding would silently change that.
    if modelName == "edge_network_complex"
        assignin('base', 'BURST_FACTOR',  0.0);
        assignin('base', 'BURST_PROB_A',  0.0);
        assignin('base', 'BURST_PROB_B',  0.0);
        assignin('base', 'BURST_PROB_C',  0.0);
        assignin('base', 'BURST_PROB_D',  0.0);
        assignin('base', 'BURST_PROB_E',  0.0);
    end

    % Run the 0-length capture sim once (first episode only) and cache the
    % t=0 SimState as 'marl_sim_x0' in the base workspace.
    if ~evalin('base', 'exist(''marl_sim_x0'', ''var'')')
        simin0 = Simulink.SimulationInput(modelName);
        simin0 = simin0.setModelParameter( ...
            "StartTime","0","StopTime","0", ...
            "SaveFinalState","on", ...
            "ReturnWorkspaceOutputs","on");
        out0 = sim(simin0);
        % Cache the clean t=0 initial state permanently for this session.
        assignin('base', 'marl_sim_x0', out0.xFinal);
    end

    % env_step.m reads 'marl_sim_x' via evalin and updates it each step.
    assignin('base', 'marl_sim_x', evalin('base', 'marl_sim_x0'));

    % No samples at t=0, return zeros
    obs = struct("wA",0,"wB",0,"wC",0,"wD",0,"wE",0, ...
                 "sA",0,"sB",0,"sC",0,"sD",0,"sE",0, ...
                 "lA",0,"lB",0,"lC",0,"lD",0,"lE",0, ...
                 "dA",0,"dB",0,"dC",0,"dD",0,"dE",0, ...
                 "dropA",0,"dropB",0,"dropC",0,"dropD",0,"dropE",0, ...
                 "qA",0,"qB",0,"qC",0,"qD",0,"qE",0);
end