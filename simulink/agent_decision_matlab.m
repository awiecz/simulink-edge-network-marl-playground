function r = agent_decision_matlab(action, nodeId)
%AGENT_DECISION_MATLAB  Pure-MATLAB stochastic packet routing decision.
%
%   Called per-packet by EdgeDecisionA.PacketEntry inside the SimEvents
%   model. Pure MATLAB so SimEvents stays in the interpreter and never
%   crosses the Python boundary in the hot path.
%
%   Safety drop (qLen >= threshold) and hop >= HMAX fast-path are both
%   handled in EdgeDecisionA.PacketEntry before this function is called,
%   so neither needs to be checked here.
%
%   action : MATLAB 1-indexed action (1..5)
%   nodeId : 1=A, 2=B, 3=C, 4=D, 5=E
%
%   r : 1=serve locally, 2=offload to nb1 (output 2), 3=offload to nb2 (output 3)

    % Offload probability per action.
    P_OFFLOAD = [0.00, 0.25, 0.50, 0.75, 1.00];

    % Processing rates (bits/s) per neighbour.
    % Ring topology: A-B-C-D-E-A
    %   output 2 (nb1): A→B,  B→A,  C→B,  D→C,  E→D
    %   output 3 (nb2): A→E,  B→C,  C→D,  D→E,  E→A
    NB1_RATE = [52000, 69000, 52000, 43000, 35000];
    NB2_RATE = [26000, 43000, 35000, 26000, 69000];

    % Neighbour letter lookup for base-workspace queue / link reads.
    NB1_LETTER  = {'B', 'A', 'B', 'C', 'D'};
    NB2_LETTER  = {'E', 'C', 'D', 'E', 'A'};
    NODE_LETTER = {'A', 'B', 'C', 'D', 'E'};

    a = max(1, min(5, round(double(action))));

    % Serve locally if the random roll says so (no evalin needed).
    if rand() >= P_OFFLOAD(a)
        r = 1;
        return;
    end

    % Offload: pick the neighbour with the lower effective wait.
    % Only 3 evalin calls, and only when actually offloading.
    qNb1  = double(evalin('base', ['qNb_' NB1_LETTER{nodeId} '_last']));
    qNb2  = double(evalin('base', ['qNb_' NB2_LETTER{nodeId} '_last']));
    lLink = double(evalin('base', ['lNb_' NODE_LETTER{nodeId} '_last']));

    nb1_ew = (qNb1 + 1.0) / NB1_RATE(nodeId) + lLink;
    nb2_ew = (qNb2 + 1.0) / NB2_RATE(nodeId) + lLink;

    if nb1_ew <= nb2_ew
        r = 2;
    else
        r = 3;
    end
end
