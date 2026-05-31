function track_routing(r, qLen)
%TRACK_ROUTING  Diagnostic: accumulate route decisions and max qLen.
%
%   Called from EdgeDecisionA.PacketEntry via coder.extrinsic so it runs in
%   the MATLAB interpreter rather than being code-generated.
%
%   EDGE_ROUTE_COUNTS(1..4) = cumulative entity counts for each output port.
%   EDGE_QLEN_MAX            = highest qLen value seen across all events.
%
%   Uses evalin/assignin('base',...) instead of globals to avoid Simulink
%   System object warnings in PacketEntry.
%
%   env_reset.m resets these variables per episode during training/eval, but
%   this function also self-initialises them so direct model runs do not fail.

    % Fast path is still one evalin call; initialise only when missing.
    try
        counts = evalin('base', 'EDGE_ROUTE_COUNTS');
    catch
        counts = zeros(1, 4);
        assignin('base', 'EDGE_ROUTE_COUNTS', counts);
    end
    idx = round(double(r));
    if idx >= 1 && idx <= 4
        counts(idx) = counts(idx) + 1;
    end
    assignin('base', 'EDGE_ROUTE_COUNTS', counts);

    q = double(qLen);
    try
        curMax = evalin('base', 'EDGE_QLEN_MAX');
    catch
        curMax = 0;
        assignin('base', 'EDGE_QLEN_MAX', curMax);
    end
    if q > curMax
        assignin('base', 'EDGE_QLEN_MAX', q);
    end
end
