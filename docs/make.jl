using SNOOPi
using Documenter

DocMeta.setdocmeta!(SNOOPi, :DocTestSetup, :(using SNOOPi); recursive = true)

generated_path = joinpath(@__DIR__, "src")
base_url = "https://github.com/Nicoljno/SNOOPi.jl/blob/main/"
isdir(generated_path) || mkdir(generated_path)

open(joinpath(generated_path, "index.md"), "w") do io
    # Point to source license file
    println(
        io,
        """
        ```@meta
        EditURL = "$(base_url)README.md"
        ```
        """,
    )
    # Write the contents out below the meta block
    for line in eachline(joinpath(dirname(@__DIR__), "README.md"))
        println(io, line)
    end
end

makedocs(;
    modules = [SNOOPi],
    authors = "Nicola D'Alessandro and collaborators",
    repo = Documenter.Remotes.GitHub("Nicoljno", "SNOOPi.jl"),
    sitename = "SNOOPi.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://Nicoljno.github.io/SNOOPi.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = ["Home" => "index.md", "API reference" => "api.md"],
)

deploydocs(; repo = "github.com/Nicoljno/SNOOPi.jl", devbranch = "main", push_preview = true)
