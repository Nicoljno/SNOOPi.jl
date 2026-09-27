using Documenter

# CI runs this separately, after package tests and the documentation build pass.
deploydocs(;
    root=@__DIR__,
    repo="github.com/Nicoljno/SNOOPJ.jl.git",
    devbranch="main",
    push_preview=false,
)
