/* Embedded previews use the float16 coefficients from inspector_rank.describe.
 * Keep the scorer independent of the displayed images and browser state.
 * Input order is [particle, angular harmonic, radius, real/imaginary].
 */
function offlineRank(base64, count, positive, negative = []) {
    const modes = 16, radii = 16, angles = 64, stride = 2 * radii * modes;
    if (!Number.isSafeInteger(count) || count < 1 || typeof base64 !== "string" ||
        base64.length !== 4 * Math.ceil(2 * stride * count / 3))
        throw new Error("Descriptor size does not match the particle count.");
    if (!Array.isArray(positive) || !Array.isArray(negative) || !positive.length ||
        positive.length + negative.length > 64)
        throw new Error("Provide a positive example and up to 64 examples in total.");
    const ids = positive.concat(negative), m = ids.length, p = positive.length;
    if (new Set(ids).size !== m || ids.some(i => !Number.isInteger(i) || i < 0 || i >= count))
        throw new Error("Examples must be distinct particle row indices within the dataset.");
    const bytes = atob(base64);
    if (bytes.length !== count * stride * 2)
        throw new Error("Descriptor size does not match the particle count.");

    // Decode IEEE half floats explicitly, including subnormals and signed zero.
    // Expansion per candidate keeps extra memory bounded when browsing offline.
    const scale = Array.from({length: 31}, (_, e) => 2 ** (Math.max(1, e) - 25));
    function decode(index, row) {
        let norm = 0;
        for (let i = 0, b = index * stride * 2; i < stride; i++, b += 2) {
            const bits = bytes.charCodeAt(b) | (bytes.charCodeAt(b + 1) << 8);
            const exp = (bits >> 10) & 31;
            if (exp === 31) throw new Error("Non-finite descriptor value.");
            const value = ((bits & 1023) + (exp ? 1024 : 0)) * scale[exp];
            row[i] = (bits & 32768) ? -value : value;
            norm += value * value;
        }
        if (norm > 0) {
            const inv = 1 / Math.sqrt(norm);
            for (let i = 0; i < stride; ++i) row[i] *= inv;
        }
        return row;
    }

    // Evaluate the real inverse DFT at the same 64 rotations as the Python
    // scorer. Both coefficients already include the positive-frequency weight.
    const rotation = new Float64Array(angles * 2 * modes);
    const cross = new Float64Array(2 * modes);
    for (let t = 0; t < angles; ++t) {
        for (let k = 0; k < modes; ++k) {
            const theta = 2 * Math.PI * k * t / angles, i = 2 * (t * modes + k);
            rotation[i] = Math.cos(theta);
            rotation[i + 1] = -Math.sin(theta);
        }
    }
    function ncc(a, b) {
        for (let k = 0, i = 0; k < modes; ++k) {
            let re = 0, im = 0;
            for (let r = 0; r < radii; ++r, i += 2) {
                re += a[i] * b[i] + a[i + 1] * b[i + 1];
                im += a[i] * b[i + 1] - a[i + 1] * b[i];
            }
            cross[2 * k] = re;
            cross[2 * k + 1] = im;
        }
        let best = -1;
        for (let t = 0, i = 0; t < angles; ++t) {
            let sum = 0;
            for (let j = 0; j < 2 * modes; ++j) sum += rotation[i++] * cross[j];
            best = Math.max(best, sum);
        }
        return Math.fround(Math.min(1, best));
    }

    const refs = ids.map(i => decode(i, new Float32Array(stride)));
    const vector = () => new Float64Array(m);
    function fit() {
        const weights = vector();
        if (p === m) return weights.fill(1 / p);
        // Solve (Dᵀ D + λI)w = Dᵀ1 for the differences in exemplar responses
        // between each positive and counterexample. Only marks enter the fit.
        const basis = refs.map(a => refs.map(b => ncc(a, b)));
        const matrix = Array.from({length: m}, vector), d = vector();
        for (let a = 0; a < p; ++a) {
            for (let b = p; b < m; ++b) {
                for (let i = 0; i < m; ++i) {
                    d[i] = basis[a][i] - basis[b][i];
                    weights[i] += d[i];
                    for (let j = 0; j <= i; ++j) matrix[i][j] += d[i] * d[j];
                }
            }
        }
        // Ridge regularization keeps the matrix positive definite, including
        // with duplicate appearances. Cholesky and forward/back substitution.
        for (let i = 0; i < m; ++i) {
            matrix[i][i] += 0.05 * p * (m - p);
            for (let j = 0; j <= i; ++j) {
                let v = matrix[i][j];
                for (let k = 0; k < j; ++k) v -= matrix[i][k] * matrix[j][k];
                matrix[i][j] = (i === j) ? Math.sqrt(v) : v / matrix[j][j];
            }
            for (let j = 0; j < i; ++j) weights[i] -= matrix[i][j] * weights[j];
            weights[i] /= matrix[i][i];
        }
        for (let i = m - 1; i >= 0; --i) {
            for (let j = i + 1; j < m; ++j) weights[i] -= matrix[j][i] * weights[j];
            weights[i] /= matrix[i][i];
        }
        return weights;
    }

    const weights = fit(), candidate = new Float32Array(stride), scores = new Array(count);
    for (let i = 0; i < count; ++i) {
        decode(i, candidate);
        let best = -1, learned = 0;
        for (let j = 0; j < m; ++j) {
            const response = ncc(refs[j], candidate);
            if (j < p) best = Math.max(best, response);
            learned += weights[j] * response;
        }
        scores[i] = Math.fround(0.5 * (best + learned));
    }
    return scores;
}
