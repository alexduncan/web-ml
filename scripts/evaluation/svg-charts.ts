export type CoverageStatus =
	'pass' | 'warn' | 'fail' | 'unsupported' | 'not-comparable' | 'error' | 'not-run';
export interface QualityPlotRow {
	model: string;
	values: number[];
}
export interface TimingPlotRow {
	runtime: 'browser-chromium-web-ml' | 'native-python-sklearn';
	n: number;
	median: number;
	q1: number;
	q3: number;
	count: number;
}
export interface CoveragePlotRow {
	model: string;
	layers: Record<'A' | 'B' | 'C' | 'D', CoverageStatus>;
}
export function xml(value: unknown): string {
	return String(value)
		.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\uFFFE\uFFFF]/g, '\uFFFD')
		.replaceAll('&', '&amp;')
		.replaceAll('<', '&lt;')
		.replaceAll('>', '&gt;')
		.replaceAll('"', '&quot;')
		.replaceAll("'", '&apos;');
}
function fmt(n: number): string {
	return Number(n.toPrecision(5)).toString();
}
function quantile(values: readonly number[], p: number): number {
	const sorted = [...values].sort((a, b) => a - b),
		pos = (sorted.length - 1) * p,
		lo = Math.floor(pos),
		hi = Math.ceil(pos);
	return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}
const header = (width: number, height: number, label: string) =>
	`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${xml(label)}"><rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="12" fill="#172033">`;
const footer = '</g></svg>\n';
export function renderPairedQualityDiffSvg(rows: readonly QualityPlotRow[]): string {
	const clean = rows
		.map((r) => ({ ...r, values: r.values.filter(Number.isFinite) }))
		.filter((r) => r.values.length)
		.sort((a, b) => a.model.localeCompare(b.model));
	const width = 820,
		height = Math.max(180, 100 + clean.length * 34),
		all = clean.flatMap((r) => r.values),
		low = Math.min(0, ...all),
		high = Math.max(0, ...all),
		span = high - low || 1,
		x = (n: number) => 220 + ((n - low) / span) * 540;
	let body =
		header(width, height, 'Paired predictive-quality differences') +
		`<text x="410" y="22" text-anchor="middle" font-size="16">Paired quality differences</text><text x="490" y="${height - 14}" text-anchor="middle">web-ml − scikit-learn (metric units)</text><line x1="220" x2="760" y1="${height - 45}" y2="${height - 45}" stroke="#344054"/><line x1="${fmt(x(0))}" x2="${fmt(x(0))}" y1="38" y2="${height - 45}" stroke="#aab2bf"/>`;
	if (!clean.length)
		body += '<text x="490" y="80" text-anchor="middle">No paired quality data</text>';
	for (const [i, r] of clean.entries()) {
		const y = 52 + i * 34,
			v = [...r.values].sort((a, b) => a - b),
			min = v[0]!,
			max = v.at(-1)!,
			q1 = quantile(v, 0.25),
			q3 = quantile(v, 0.75),
			med = quantile(v, 0.5);
		body += `<text x="210" y="${y + 4}" text-anchor="end">${xml(r.model)} (n=${v.length})</text><line x1="${fmt(x(min))}" x2="${fmt(x(max))}" y1="${y}" y2="${y}" stroke="#2457a7"/><rect x="${fmt(x(q1))}" y="${y - 6}" width="${fmt(Math.max(1, x(q3) - x(q1)))}" height="12" fill="#9ec5f6"/><circle cx="${fmt(x(med))}" cy="${y}" r="4" fill="#173d79"/>`;
	}
	body += `<text x="220" y="${height - 27}">${fmt(low)}</text><text x="760" y="${height - 27}" text-anchor="end">${fmt(high)}</text><text x="690" y="22" text-anchor="end">● median · box IQR · line min–max</text>`;
	return body + footer;
}
export function renderTimingScalingSvg(
	rows: readonly TimingPlotRow[],
	model = 'all models'
): string {
	const clean = rows.filter(
			(r) =>
				Number.isFinite(r.n) &&
				Number.isFinite(r.median) &&
				Number.isFinite(r.q1) &&
				Number.isFinite(r.q3) &&
				r.n > 0 &&
				r.median >= 0
		),
		width = 820,
		height = 360,
		maxN = Math.max(1, ...clean.map((r) => r.n)),
		maxY = Math.max(1, ...clean.map((r) => r.q3)),
		x = (n: number) => 90 + (n / maxN) * 670,
		y = (v: number) => 290 - (v / maxY) * 185;
	let body =
		header(width, height, 'Timing scaling by runtime') +
		`<text x="410" y="22" text-anchor="middle" font-size="16">${xml(model)}: median duration versus dataset size</text><line x1="90" y1="290" x2="760" y2="290" stroke="#344054"/><line x1="90" y1="105" x2="90" y2="290" stroke="#344054"/><text x="425" y="342" text-anchor="middle">Dataset size n (samples)</text><text transform="translate(24 190) rotate(-90)" text-anchor="middle">Wall-clock duration (ms)</text>`;
	if (!clean.length)
		body += '<text x="425" y="175" text-anchor="middle">No warm timing data</text>';
	for (const [runtime, color] of [
		['browser-chromium-web-ml', '#2457a7'],
		['native-python-sklearn', '#b24a2f']
	] as const) {
		const group = clean.filter((r) => r.runtime === runtime).sort((a, b) => a.n - b.n);
		if (group.length) {
			const band = [
				...group.map((r) => `${fmt(x(r.n))},${fmt(y(r.q1))}`),
				...[...group].reverse().map((r) => `${fmt(x(r.n))},${fmt(y(r.q3))}`)
			].join(' ');
			body += `<polygon points="${band}" fill="${color}" opacity=".15"/><polyline fill="none" stroke="${color}" points="${group.map((r) => `${fmt(x(r.n))},${fmt(y(r.median))}`).join(' ')}"/>`;
		}
		for (const r of group)
			body += `<line x1="${fmt(x(r.n))}" x2="${fmt(x(r.n))}" y1="${fmt(y(r.q1))}" y2="${fmt(y(r.q3))}" stroke="${color}" stroke-width="5" opacity=".45"/><circle cx="${fmt(x(r.n))}" cy="${fmt(y(r.median))}" r="4" fill="${color}"><title>${runtime === 'browser-chromium-web-ml' ? 'Browser end-to-end training' : 'Native estimator fit'} (ms), n=${r.n}, samples=${r.count}</title></circle>`;
	}
	body += `<text x="90" y="310">0</text><text x="760" y="310" text-anchor="end">${maxN}</text><text x="80" y="109" text-anchor="end">${fmt(maxY)}</text><text x="90" y="43" fill="#2457a7">● Browser Chromium web-ml: end-to-end training (ms)</text><text x="90" y="59" fill="#b24a2f">● Native Python scikit-learn: estimator fit (ms)</text><text x="90" y="75">Different runtime boundaries; not a direct fit-time comparison.</text><text x="90" y="91">Whiskers: IQR; circles: median (sample count in title)</text>`;
	return body + footer;
}
export function renderCoverageMatrixSvg(rows: readonly CoveragePlotRow[]): string {
	const colors: Record<CoverageStatus, string> = {
			pass: '#2e7d52',
			warn: '#d7991e',
			fail: '#b3261e',
			unsupported: '#7d6a9d',
			'not-comparable': '#3f7d89',
			error: '#8a2b70',
			'not-run': '#c7ced8'
		},
		sorted = [...rows].sort((a, b) => a.model.localeCompare(b.model)),
		width = 820,
		height = 140 + sorted.length * 28;
	let body =
		header(width, height, 'Model evaluation coverage matrix') +
		`<text x="410" y="22" text-anchor="middle" font-size="16">Evaluation coverage by model and layer</text><text x="470" y="45" text-anchor="middle">Layers: A numerical · B quality · C robustness · D browser</text>`;
	for (const [i, r] of sorted.entries()) {
		const y = 70 + i * 28;
		body += `<text x="290" y="${y + 14}" text-anchor="end">${xml(r.model)}</text>`;
		for (const [j, layer] of (['A', 'B', 'C', 'D'] as const).entries()) {
			const status = r.layers[layer];
			body += `<rect x="${320 + j * 105}" y="${y}" width="98" height="21" fill="${colors[status]}"/><text x="${369 + j * 105}" y="${y + 15}" text-anchor="middle" fill="white">${xml(status)}</text>`;
		}
	}
	body += `<text x="410" y="${height - 35}" text-anchor="middle">Status is the worst observed raw case; missing evidence is not-run.</text><text x="410" y="${height - 14}" text-anchor="middle">Legend: pass · warn · fail · unsupported · not-comparable · error · not-run</text>`;
	return body + footer;
}
