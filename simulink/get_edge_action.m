function v = get_edge_action(nodeId)
%GET_EDGE_ACTION  Return the current action (1-5) for node nodeId (1=A,...,5=E).
%
%   Primary path (RL training driver): reads EDGE_ACT_x from the base workspace,
%   set by set_edge_actions.  Uses evalin instead of globals to avoid Simulink
%   System object warnings in PacketEntry.
%   Fallback path (manual Simulink run): reads actA/actB/actC/actD/actE from the
%   base workspace as set by the model InitFcn, unwrapping Simulink.Parameter
%   if needed.

    nodeLetters = {'A','B','C','D','E'};
    varName = ['EDGE_ACT_' nodeLetters{nodeId}];

    if evalin('base', ['exist(''' varName ''',''var'')'])
        v = double(evalin('base', varName));
        return;
    end

    % Fallback for manual Simulink runs where EDGE_ACT_x is not set.
    raw = evalin('base', ['act' nodeLetters{nodeId}]);
    if isa(raw, 'Simulink.Parameter')
        raw = raw.Value;
    end
    v = double(raw);
end
