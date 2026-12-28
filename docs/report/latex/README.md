# Learning to Win at Bomberman: report source

Main file: `main.tex`. Compiler: **XeLaTeX**. Bibliography: BibTeX (runs by itself).

## Overleaf
1. New Project > Upload Project > choose a zip of this folder.
2. Menu > Settings > Compiler > XeLaTeX, main document `main.tex`.
3. For real Arial: copy `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf` from
   `C:\Windows\Fonts` into the `fonts` folder of the project, then recompile.

## On a computer
`latexmk main.tex` (the `latexmkrc` file selects XeLaTeX). On Windows and Mac the installed Arial is found by itself.

If Arial is missing, the report still compiles with Liberation Sans or TeX Gyre Heros, which look close to Arial
but are not Arial. The Arial files are not in this folder because their licence does not allow passing them on this way.

## Where things are
- `sections/` text, one file per section; `titlepage.tex` holds the names
- `tables/`, `figures/` one file each; `data/` numbers behind the training curves; `images/` the two screenshots
- `references.bib` references; `report.bst` reference style
