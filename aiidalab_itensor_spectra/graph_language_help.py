"""User-facing reference and loadable examples for the exact-preview language."""

from .graph_language import DEFAULT_EXPRESSION

# Each example carries its own coefficients; loading one never changes the drawing.
EXAMPLES = {
    "Heisenberg": (DEFAULT_EXPRESSION, ""),
    "Bilinear–biquadratic": (
        "sum_edges(J * dot(i,j) + K * dot(i,j)**2)",
        "K = 0.2  # meV, same K on every drawn connection",
    ),
    "XXZ": (
        "sum_edges(J * (Sx(i)*Sx(j) + Sy(i)*Sy(j) + Delta*Sz(i)*Sz(j)))",
        "Delta = 1.2  # dimensionless",
    ),
    "Anisotropy + field": (
        "sum_edges(J * dot(i,j)) + sum_sites(D * Sz(i)**2 - h * Sx(i))",
        "D = 0.2  # meV\nh = 0.1  # meV (energy coefficient, not tesla)",
    ),
}

OPERATOR_GUIDE = """
<details><summary><b>Operator language guide — syntax, units and examples</b></summary>
<p>1. Draw or import your graph and review every spin and J.
2. Load an example below, or enter H in the expression field.
3. Set any named coefficients, then choose <b>Solve small graph</b>.
Loading an example replaces the expression and coefficients; it keeps your drawing.</p>
<table style="border-collapse:collapse;width:100%;text-align:left">
<tr><th>Write</th><th>Meaning</th></tr>
<tr><td><code>sum_edges(...)</code></td><td>Sum once over each drawn, undirected connection. Inside it, <code>i</code> and <code>j</code> are the endpoint labels (i &lt; j) and <code>J</code> is that connection's J in meV. No extra nearest-neighbour bonds are inferred.</td></tr>
<tr><td><code>sum_sites(...)</code></td><td>Sum once over every site. Inside it, <code>i</code> is the site label; j and J are unavailable.</td></tr>
<tr><td><code>dot(i,j)</code></td><td>Sᵢ·Sⱼ = Sx(i)Sx(j) + Sy(i)Sy(j) + Sz(i)Sz(j).</td></tr>
<tr><td><code>Sx(i), Sy(i), Sz(i)</code></td><td>Cartesian spin operators on site i.</td></tr>
<tr><td><code>Sp(i), Sm(i)</code></td><td>Raising/lowering operators: S⁺ = Sx + i Sy, S⁻ = Sx − i Sy.</td></tr>
<tr><td><code>Sz(1), dot(1,3)</code></td><td>Explicit site labels start at 1. Explicit terms may couple sites without a drawn line; only sum_edges follows the drawing.</td></tr>
<tr><td><code>+, -, *, /, **</code></td><td>Use * explicitly. Operator multiplication keeps the written order. Powers **0 to **4 mean repeated operator multiplication; **2 is not an element-wise square. Division requires a nonzero scalar.</td></tr>
<tr><td><code>I, 1j</code></td><td>Identity operator and imaginary unit. A scalar added to H multiplies I and shifts every energy equally.</td></tr>
<tr><td><code>K = 0.2</code></td><td>Define named, finite real coefficients below, one per line. Fractions such as 1/2 and # comments work. Names are case-sensitive. i, j, J, I and function names are reserved.</td></tr>
</table>
<p><b>Units and conventions.</b> Spin operators use ℏ = 1. Every term in H must have units of meV; the preview does not perform dimensional analysis.
J, K, D and h in the examples are energies in meV; Delta is dimensionless.
The field example uses −h Sx: convert a field in tesla to its energy coefficient first.
Named coefficients such as K are uniform over the sum. J is the per-connection value in the drawing.
For H = +J Sᵢ·Sⱼ, positive J is antiferromagnetic.</p>
<p><b>Bilinear–biquadratic.</b> The example uses J(Sᵢ·Sⱼ) + K(Sᵢ·Sⱼ)².
For the alternative J[(Sᵢ·Sⱼ) + beta(Sᵢ·Sⱼ)²], replace K with <code>J*beta</code> and define dimensionless beta.
Use spin 1 or higher to explore an independent biquadratic interaction:
for two spin-½ sites, (Sᵢ·Sⱼ)² = 3/16 I − ½(Sᵢ·Sⱼ).</p>
<p><b>Checks and limits.</b> Undefined names, missing sites, unsupported syntax and non-Hermitian H produce an error before diagonalization.
For instance <code>Sp(1)</code> alone is not Hermitian; <code>(Sp(1)+Sm(1))/2</code> is Sx(1).
Use **2 rather than ^2. Nested sums, loops, indexing, attributes and Python code are unavailable.
The ED option uses the full Hilbert space (up to 256 basis states), so anisotropy and transverse fields do not require conservation of Sz.
ED runs at T=0 and gives equal weight to all degenerate ground states.
The ED site selector measures the local x+y+z spin spectrum; it does not change H.
The DMRG option compiles the same language to local operator products without a full Hilbert matrix. It returns one ground-state candidate and convergence diagnostics; see its separate guide for ordering and limitations.
These custom expressions are available only in this isolated preview, pending physics review.</p>
</details>
"""
