"""dsr - shared research core for the data science research portfolio.

Every project uses the same small set of tools so that results are produced
the same way everywhere:

* ``fetch``  - download data once, record URL, date and SHA-256 in a manifest
* ``stats``  - metrics with bootstrap confidence intervals, multiplicity control
* ``plots``  - one figure style, colour-blind-safe palette, consistent saving
* ``report`` - collect numbers once; write JSON, Markdown and LaTeX from them
* ``paper``  - compile the LaTeX manuscript with generated tables and macros
* ``env``    - seeds, timing and software versions for the reproducibility record
"""
__version__ = "1.0.0"
