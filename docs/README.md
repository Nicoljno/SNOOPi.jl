# Building the documentation

Run from the repository root with Julia 1.11 or newer:

```sh
julia --startup-file=no --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --startup-file=no --project=docs docs/make.jl
```

Open `docs/build/index.html`. The home page is generated from the root README;
edit `README.md`, not `docs/src/index.md`. Generated HTML, the generated home
page, and the documentation manifest are ignored by Git.

The [maintainer guide](src/development.md) explains executable examples, CI,
deployment, and the one-time GitHub Pages configuration.
