function [counts, maxQ] = get_route_stats()
%GET_ROUTE_STATS  Read back the routing diagnostic variables.
%
%   [counts, maxQ] = get_route_stats()
%
%   counts : 1x4 double  — cumulative entity counts for routes 1..4
%                           1=local, 2=offload-B, 3=offload-C, 4=drop
%   maxQ   : double       — highest qLen value seen since last reset

    if evalin('base', 'exist(''EDGE_ROUTE_COUNTS'',''var'')')
        counts = double(evalin('base', 'EDGE_ROUTE_COUNTS'));
    else
        counts = zeros(1, 4);
    end

    if evalin('base', 'exist(''EDGE_QLEN_MAX'',''var'')')
        maxQ = double(evalin('base', 'EDGE_QLEN_MAX'));
    else
        maxQ = 0;
    end
end
