function set_edge_actions(a, b, c, d, e)
%SET_EDGE_ACTIONS  Store per-node actions in the base workspace.
%
%   Call this immediately before sim() in env_step.m.
%   Uses assignin('base',...) instead of globals to avoid Simulink System
%   object warnings about undeclared globals in PacketEntry.
%
%   EdgeDecisionA.PacketEntry reads actions via get_edge_action(nodeId).

    assignin('base', 'EDGE_ACT_A', double(a));
    assignin('base', 'EDGE_ACT_B', double(b));
    assignin('base', 'EDGE_ACT_C', double(c));
    assignin('base', 'EDGE_ACT_D', double(d));
    assignin('base', 'EDGE_ACT_E', double(e));
end
