Modelling the asymmetric cell growth and fragmentation mechanism with PDMPs
===========================================================================

This repository is the official implementation of Chapter 3 `Modelling the asymmetric cell growth and fragmentation mechanism` from my PhD thesis. This repository is a work in progress.

:Authors:
    Alice Cleynen,
    Benoîte de Saporta,
    Amélie Vernay

Illustration of the mechanism
-----------------------------

Below is an illustration of the growth-fragmentation mechanism described in Section 3.1 of the manuscript.

.. image:: https://github.com/AmelieVernay/pdmp_cell_div/blob/main/assets/cell_scheme.pdf
    :alt: lifecycle
    :align: center


Reproducing results from paper
------------------------------

Requires Python 3.6+.

**Note:** The column `spike` in the file containing real data corresponds to the M-protein levels.

1. Clone the benchmark repository and ``cd`` to it

.. code-block:: bash

   git clone https://github.com/AmelieVernay/pdmp_cell_div.git
   cd pdmp_relapse_time

2. Run the estimation process

.. code-block:: bash
   
   cd code
   python estimate_parameters.py


Citing
------
