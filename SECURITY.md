# Security policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| `0.4.x` | Yes       |
| `< 0.4` | No        |

Before `1.0.0`, only the latest `0.MINOR` line receives security fixes.

## Reporting a vulnerability

Report vulnerabilities privately through GitHub Private Vulnerability Reporting: open the repository's **Security** tab and choose **Report a vulnerability** (a Security Advisory draft).

**Do not file a public issue, pull request, or discussion for a suspected vulnerability.**

Please include:

- The affected `web-ml` version and the algorithm or API involved.
- The browser, operating system, and whether cross-origin isolation is enabled.
- Steps or a minimal reproduction that demonstrates the problem.
- The impact you believe it has.

## What to expect

- Acknowledgement within 7 days of the report.
- An initial assessment within 14 days, stating whether the report is accepted and how it will be handled.
- Coordinated disclosure: a fix and advisory are published together, and reporters are credited unless they ask otherwise.

`web-ml` is a browser library with no server component and no runtime dependencies. Reports about memory safety in the bundled WebAssembly kernels, worker message handling, or packaging and supply-chain integrity are in scope.
