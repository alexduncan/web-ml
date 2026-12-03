// typedoc-mathjax.mjs
import { JSX } from 'typedoc';

/**
 * @param {import('typedoc').Application} app
 */
export function load(app) {
	app.renderer.hooks.on('body.end', () => {
		return JSX.createElement(JSX.Raw, {
			html: `
						<script>
							window.MathJax = {
								tex: {
									inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
									displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]
								}
							};
						</script>
						<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
				`
		});
	});
}
