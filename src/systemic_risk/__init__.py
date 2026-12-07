"""systemic_risk: nonlinear systemic financial contagion research engine.

Conventions used throughout the package (see METHODOLOGY.md §1):

* ``L[i, j]`` is the nominal amount institution ``i`` OWES institution ``j``
  (debtor -> creditor orientation). Row sums are interbank liabilities,
  column sums are interbank assets.
* Monetary amounts in Canadian experiments are CAD billions.
* Every array indexed by institution follows the order of ``FinancialSystem.names``.
"""

__version__ = "1.0.0"
