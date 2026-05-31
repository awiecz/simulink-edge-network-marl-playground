function t = get_drop_threshold(nodeId)
%GET_DROP_THRESHOLD  Return the safety drop threshold for nodeId (1-5).
%
%   Reads T_DROP_SAFE_{nodeId} from the MATLAB base workspace.
%   The Python SimulinkEnv wrapper pushes these values from the env config
%   (per-node queue capacities) before each training run.
%   Falls back to 9 (45% of cap=20, the simple-network default) if the
%   workspace variable is not present — useful for manual Simulink runs.

    varName = ['T_DROP_SAFE_' num2str(nodeId)];
    if evalin('base', ['exist(''' varName ''',''var'')'])
        t = double(evalin('base', varName));
    else
        t = 9.0;
    end
end
