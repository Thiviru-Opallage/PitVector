function seconds = reference_lap_times(laps, tyreAge, tyreOffset, wear, baseline, pitLap, pitLoss)
% Independent deterministic green-flag reference for precomputed stint ages.
% Each pit entry lap uses the old tyres. The out-lap starts at tyre age 1.
% Example:
%   t = reference_lap_times(19:21, [19 1 2], [0 .45 .45], ...
%       [.052 .032 .032], 91, 19, 22);
%   assert(abs(t(1) - (91 + .052*19 + .00075*19^2 + 22 - .018)) < 1e-9)
    arguments
        laps (1,:) double
        tyreAge (1,:) double
        tyreOffset (1,:) double
        wear (1,:) double
        baseline (1,1) double
        pitLap (1,:) double
        pitLoss (1,1) double
    end
    assert(isequal(size(laps), size(tyreAge), size(tyreOffset), size(wear)));
    progress = 1:numel(laps);
    seconds = baseline + tyreOffset + wear .* tyreAge + .00075 .* tyreAge.^2 ...
        - .018 .* progress + pitLoss .* ismember(laps, pitLap);
end

