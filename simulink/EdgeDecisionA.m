classdef EdgeDecisionA < matlab.DiscreteEventSystem
    properties
        % NodeId identifies which node this block belongs to: 1=A, 2=B, 3=C, 4=D, 5=E.
        NodeId (1,1) double = 1;
    end

    % Required methods for MATLAB Discrete Event System
    methods (Access = protected)
        % 2 inputs: 1 entity port + 1 signal port (qLen).

        function n = getNumInputsImpl(~),  n = 2; end
        function n = getNumOutputsImpl(~), n = 4; end

        function entityTypes = getEntityTypesImpl(obj)
            etype = 'Packet';
            entityTypes = obj.entityType(etype);
        end

        function [inputTypes, outputTypes] = getEntityPortsImpl(~)
            etype = 'Packet';
            inputTypes  = {etype, ''};   % entity + qLen signal
            outputTypes = {etype, etype, etype, etype};
        end

        function [storageSpecs, I, O] = getEntityStorageImpl(obj)
            etype = 'Packet';
            storageSpecs = obj.queueFIFO(etype, 100);
            I = [1 0];   % input 1 → storage 1; input 2 is a signal (not entity)
            O = [1 1 1 1];
        end
    end

    methods
        function [entity, events] = PacketEntry(obj, ~, entity, source, qLen)
            % Declare helpers extrinsic so SimEvents runs them in the MATLAB interpreter.
            % All routing logic stays in pure MATLAB — no Python in the per-packet hot path.
            coder.extrinsic('get_edge_action', 'agent_decision_matlab', 'track_routing', 'get_drop_threshold');

            % Pre-declare output variables with their types
            a = 1.0;   % scalar double
            r = 1.0;   % routing port (1=local, 2=nb1, 3=nb2, 4=drop)

            hop  = entity.data.hop;
            qLen = double(qLen);

            % Universal safety drop — applies to ALL packets, including already-offloaded
            % (hop>=2) ones that the fast-path would otherwise send unconditionally to the
            % local server queue. Without this, stale-qLen simultaneous arrivals under
            % multi-hop routing overflow the SimEvents Entity Queue and stall the simulation.
            % Thresholds are pushed as T_DROP_SAFE_{nodeId} by the Python SimulinkEnv wrapper.
            persistent threshByNode_;
            if isempty(threshByNode_)
                threshByNode_ = zeros(1, 5);
            end
            if threshByNode_(obj.NodeId) == 0
                threshByNode_(obj.NodeId) = get_drop_threshold(obj.NodeId);
            end
            if qLen >= threshByNode_(obj.NodeId)
                entity.data.route = 4;
                track_routing(4, qLen);
                events = obj.eventForward('output', 4, 0);
                return;
            end

            % Fast path: packets already offloaded twice must be served locally (HMAX=2).
            % No routing decision needed — skip even the MATLAB call.
            if hop >= 2
                entity.data.route = 1;
                track_routing(1, qLen);
                events = obj.eventForward('output', 1, 0);
                return;
            end

            % Routing decision via pure-MATLAB function.
            % Works for both hop=0 (first-hop) and hop=1 (relay-hop) packets.
            a = get_edge_action(obj.NodeId);
            r = agent_decision_matlab(a, obj.NodeId);
            r = max(1, min(3, round(r)));  % clamp to valid output ports (drop handled above)

            % Diagnostic: accumulate route decisions and max qLen per episode.
            track_routing(r, qLen);

            % Update the entity's data
            entity.data.route = r;

            % Add to hop counter if offloading
            if r == 2 || r == 3
                entity.data.hop = hop + 1;
            end

            events = obj.eventForward('output', r, 0);
        end
    end
end