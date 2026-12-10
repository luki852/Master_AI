% Exercise 4: compare constrained and ordinary least squares.
% Pass both estimators the same simulated measurements in each trial.
rng(42, 'twister');
u = [1; 0.5; 0; 0; 1; 0.8; 0.2];
h = [1; -1; 0.5; -0.5];
a = ones(4, 1);
b = 0;
noiseVariance = 1e-2;
numRuns = 100000;

H = zeros(10, 4);
for k = 1:4
    H(k:k+6, k) = u;
end
G = H.' * H;
q = G \ a;
constraintScale = a.' * q;

W = sqrt(noiseVariance) * randn(10, numRuns);
X = repmat(H * h, 1, numRuns) + W;
hLS = G \ (H.' * X);
hCLS = hLS - (q / constraintScale) * (a.' * hLS - b);

errorLS = hLS - repmat(h, 1, numRuns);
errorCLS = hCLS - repmat(h, 1, numRuns);
mseLS = mean(errorLS(:).^2);
mseCLS = mean(errorCLS(:).^2);
theoryLS = noiseVariance / 4 * trace(G \ eye(4));
theoryCLS = theoryLS - noiseVariance / 4 * (q.' * q) / constraintScale;

fprintf('LS:  simulated %.9f, theoretical %.9f\n', mseLS, theoryLS);
fprintf('CLS: simulated %.9f, theoretical %.9f\n', mseCLS, theoryCLS);
fprintf('Max constraint residual: %.3e\n', max(abs(a.' * hCLS - b)));
