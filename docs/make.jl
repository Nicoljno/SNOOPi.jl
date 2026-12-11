using Documenter
using Snoopi

DocMeta.setdocmeta!(Snoopi, :DocTestSetup, :(using Snoopi); recursive=true)

# README.md is the single source for both the repository and website home page.
readme = read(joinpath(@__DIR__, "..", "README.md"), String)
# Marked Julia fences remain readable on GitHub and execute in the website build.
readme = replace(readme, "<!-- example: readme -->\n```julia" => "```@example readme")
index_path = joinpath(@__DIR__, "src", "index.md")
open(index_path, "w") do io
    println(io, """
    ```@meta
    EditURL = "https://github.com/Nicoljno/Snoopi.jl/blob/main/README.md"
    ```
    """)
    print(io, readme)
end

makedocs(;
    root=@__DIR__,
    modules=[Snoopi],
    authors="Nicola",
    sitename="Snoopi.jl",
    repo=Documenter.Remotes.GitHub("Nicoljno", "Snoopi.jl"),
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://nicoljno.github.io/Snoopi.jl/",
        edit_link="main",
    ),
    checkdocs=:exports,
    doctest=true,
    warnonly=false,
    pages=[
        "Home" => "index.md",
        "Manual" => [
            "Fitting behaviors" => "workflow.md",
            "Scenarios and trust" => "scenarios.md",
            "Membership certification" => "certification.md",
        ],
        "API reference" => "api.md",
        "Maintainer guide" => "development.md",
    ],
)
