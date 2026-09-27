# Developing and publishing the documentation

## Local builds

The documentation has its own Julia environment and requires Julia 1.11 or
newer. From the repository root:

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

The `[sources]` entry `SNOOPJ = {path = ".."}` makes the documentation use this
checkout rather than a registered or previously installed version. The path is
relative to `docs/Project.toml`, so it also works in fresh CI checkouts.
Open `docs/build/index.html` to read the site.
Local builds use file-style URLs so navigation works when opening HTML directly.
Builds with `CI=true` use directory-style URLs for hosting. To inspect that
output locally, serve `docs/build` with an HTTP server, for example
`python3 -m http.server --directory docs/build 8000`.

`docs/make.jl` only builds the site. Publishing is a separate call to
`docs/deploy.jl`, made by CI after the tests and build succeed.

## Editing pages and examples

| Content | Source |
| --- | --- |
| Home page | Root `README.md` |
| Manual and maintainer guide | Markdown files in `docs/src/` |
| API reference | `docs/src/api.md` and docstrings in `src/` |
| Navigation and HTML settings | `docs/make.jl` |
| Documentation dependencies | `docs/Project.toml` |
| Test, build, and deployment jobs | `.github/workflows/CI.yml` |

Do not edit the generated `docs/src/index.md`. Each build recreates it from
the README and makes its edit link point back to `README.md`. The home page,
HTML output, and documentation manifest are excluded from Git.

The README's main Julia example is marked with the HTML comment
`<!-- example: readme -->` immediately before its code fence. The build converts
that fence into a named Documenter example; the original README remains readable
on GitHub. Installation and shell-command snippets are displayed without being
executed.

Use named `@example` blocks for runnable manual examples. Blocks with the same
name share a sandbox within their page. Use `jldoctest` for examples with stable
expected output. Seed random number generators and check numerical results with
tolerances. Builds fail on example errors, doctest failures, unresolved internal
references, or undocumented exported API entries. External link checking is
not enabled, so transient network failures do not break ordinary builds.
See the [Documenter manual](https://documenter.juliadocs.org/stable/man/guide/)
for the supported Markdown syntax.

## Continuous integration

CI runs on pushes to `main`, tags beginning with `v`, pull requests, and manual
dispatches. It uses the latest stable Julia 1.x, with two test jobs on Linux and
Windows. Package tests run with bounds checking; the Linux job collects coverage
and saves `lcov.info` as a workflow artifact. No Codecov account or token is
required.

The documentation job waits for both test jobs. It installs the local package
in the docs environment, builds with `CI=true`, runs examples and doctests, and
saves the HTML as the `documentation` artifact. For a pull request, download
this artifact and serve it locally to review the site. Pull requests and forks
do not publish documentation.

Actions use versioned releases, and Dependabot checks for action updates weekly.
Julia package dependencies resolve from their project files; neither a package
nor a documentation manifest is committed. Julia compatibility bounds and
registry release automation can be maintained separately from this site setup.

## One-time GitHub Pages configuration

The deployment target is
[`Nicoljno/SNOOPJ.jl`](https://github.com/Nicoljno/SNOOPJ.jl). After pushing the
documentation commits to `main`:

1. Let the CI workflow complete successfully. Its deployment step creates or
   updates the `gh-pages` branch using the repository's automatic `GITHUB_TOKEN`.
2. In [Settings → Pages](https://github.com/Nicoljno/SNOOPJ.jl/settings/pages),
   select **Deploy from a branch**, branch **gh-pages**, folder **/ (root)**.
3. The development manual is served at
   [nicoljno.github.io/SNOOPJ.jl/dev/](https://nicoljno.github.io/SNOOPJ.jl/dev/).

The documentation job requests `contents: write`; repository or organization
policy must permit that permission. No custom deployment secret is needed when
deploying to this same repository. The token is passed only to the deployment
step. The workflow publishes from the upstream repository on pushes to `main`
or matching tags, and on manual dispatches for `main`; PR builds are artifacts
only. These settings follow Documenter's
[GitHub Actions hosting guide](https://documenter.juliadocs.org/stable/man/hosting/#GitHub-Actions).

## Versioned documentation

Development builds update `/dev/`. A successful build for a release tag such as
`v0.1.0` adds versioned documentation and updates `/stable/` to the latest release.
The version selector is maintained by Documenter. Before the first release
deployment, use the `/dev/` link from the README.

If TagBot is introduced later, configure its SSH authentication as described
in the [Documenter hosting guide](https://documenter.juliadocs.org/stable/man/hosting/#GitHub-Actions):
tags created with only the default `GITHUB_TOKEN` do not trigger further
workflows. Human-pushed release tags trigger the configured CI normally.
